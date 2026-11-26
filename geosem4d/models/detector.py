"""Complete GeoSem4D detector and tracker.

Read this file for model construction, the current/history forward pass and
the joint objectives. Building blocks live in models/; the optimizer loop is
in train.py. Frozen VGGT/Qwen caches are inputs, not independently merged boxes.
"""
import copy
import pickle
from contextlib import nullcontext

import numpy as np
import torch
from mmcv.runner import load_checkpoint
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F

from mmdet3d.models import build_model
from geosem4d.data.geometry import lidar_to_world
from geosem4d.data.inputs import FOUNDATION_KEYS, camera_args
from geosem4d.models.temporal.temporal_bev import JointTemporalBEV
from geosem4d.models.temporal.physical_motion import (
    PhysicalMotionRefiner, extract_proposals, evidence_context, sample_evidence,
    transform_boxes, causal_motion, motion_loss, apply_corrections,
)


class JointTemporalDetector(nn.Module):
    def __init__(self, cfg, checkpoint, mode='temporal'):
        super().__init__()
        self.mode = mode
        cfg = copy.deepcopy(cfg)
        cfg.model.pretrained = None
        cfg.model.encoders.camera.backbone.init_cfg = None
        self.detector = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
        load_checkpoint(self.detector, str(checkpoint), map_location='cpu', strict=True)
        self.temporal = JointTemporalBEV(channels=80)
        if mode == 'current_only':
            self.temporal.requires_grad_(False)

    def _freeze_batch_norm(self):
        for module in self.detector.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()

    def train(self, mode=True):
        super().train(mode)
        self._freeze_batch_norm()
        return self

    def _feature(self, data):
        feature, _, semantic, prior = self.detector.extract_camera_features(
            *camera_args(data), **{key: data[key] for key in FOUNDATION_KEYS})
        return feature, semantic, prior

    def forward(self, current, history, transforms, valid, train_mode=True):
        old_features = []
        detector_was_training = self.detector.training
        self.detector.eval()
        # Detached AMP casts must not be reused by the current-frame graph.
        with torch.no_grad(), torch.cuda.amp.autocast(
                enabled=torch.is_autocast_enabled(), cache_enabled=False):
            for slot, past in enumerate(history if self.mode == 'temporal' else []):
                if past is None:
                    old_features.append(None)
                else:
                    old_features.append(self._feature(past)[0].detach())
        self.detector.train(detector_was_training)
        self._freeze_batch_norm()
        feature, semantic, prior = self._feature(current)
        old_features = [value if value is not None else torch.zeros_like(feature)
                        for value in old_features]
        if self.mode == 'temporal':
            fused, consistency = self.temporal(feature, torch.stack(old_features, 1),
                                               transforms, valid)
        else:
            fused, consistency = feature, feature.new_zeros(())
        x = self.detector.decoder['neck'](self.detector.decoder['backbone'](fused))
        head = self.detector.heads['object']
        predictions = head(x, current['metas'], heatmap_features=semantic,
                           heatmap_priors=prior)
        branch = self.detector.geometry_branch
        if getattr(branch, 'refines_centerhead_proposals', False):
            refine_kwargs = {}
            if train_mode and getattr(branch, 'uses_teacher_forcing', False):
                refine_kwargs = dict(gt_bboxes_3d=current['gt_bboxes_3d'],
                                     gt_labels_3d=current['gt_labels_3d'])
            predictions = branch.refine_predictions(predictions, x, prior, **refine_kwargs)
        if train_mode:
            losses = head.loss(current['gt_bboxes_3d'], current['gt_labels_3d'], predictions)
            detection = sum(value for value in losses.values() if value.requires_grad)
            return detection + .001 * consistency, detection.detach(), consistency.detach()
        boxes = head.get_bboxes(predictions, current['metas'])
        return [dict(boxes_3d=box.to('cpu'), scores_3d=score.cpu(), labels_3d=label.cpu())
                for box, score, label in boxes]


class GeoSem4DDetector(JointTemporalDetector):
    def __init__(self, cfg, checkpoint):
        super().__init__(cfg, checkpoint, mode='current_only')
        self.mode = 'motion'
        bev = self.temporal.requires_grad_(True)
        self.temporal = PhysicalMotionRefiner(feature_channels=256)
        self.temporal.bev = bev
        self.last_motion_stats = {}

    def _predict_frame(self, data, train_mode=False, history_bev=None, transforms=None, valid=None):
        feature, semantic, prior = self._feature(data)
        fused, consistency = feature, feature.new_zeros(())
        if history_bev is not None:
            history_bev = [item if item is not None else torch.zeros_like(feature) for item in history_bev]
            fused, consistency = self.temporal.bev(feature, torch.stack(history_bev, 1), transforms, valid)
        decoded = self.detector.decoder['neck'](self.detector.decoder['backbone'](fused))
        head = self.detector.heads['object']
        prediction = head(decoded, data['metas'], heatmap_features=semantic, heatmap_priors=prior)
        branch = self.detector.geometry_branch
        if getattr(branch, 'refines_centerhead_proposals', False):
            # Association inputs use autoregressive predictions even during training.
            prediction = branch.refine_predictions(prediction, decoded, prior)
        with torch.cuda.amp.autocast(enabled=False):
            decoded_feature = decoded if torch.is_tensor(decoded) else decoded[0]
            proposals, native = extract_proposals(head, prediction, decoded_feature, data['metas'])
            context = evidence_context(branch, data)
            proposals['evidence'] = sample_evidence(proposals['boxes'][..., :3], context)
        return prediction, proposals, context, native, feature, consistency

    def forward(self, current, history, transforms, valid, train_mode=True, auxiliary_only=False):
        if len(history) != 2:
            raise ValueError('Physical motion experiment requires two strictly past frames')
        old, history_bev = [], []
        was_training = self.detector.training
        self.detector.eval()
        with torch.no_grad(), torch.cuda.amp.autocast(
                enabled=torch.is_autocast_enabled(), cache_enabled=False):
            for slot, frame in enumerate(history):
                if frame is None:
                    old.append(None)
                    history_bev.append(None)
                else:
                    _, proposals, _, _, bev, _ = self._predict_frame(frame)
                    proposals['boxes'] = transform_boxes(proposals['boxes'], transforms[:, slot])
                    old.append({key: value.detach() for key, value in proposals.items()})
                    history_bev.append(bev.detach())
        self.detector.train(was_training)
        self._freeze_batch_norm()
        predictions, proposals, context, native, _, consistency = self._predict_frame(
            current, train_mode=train_mode, history_bev=history_bev, transforms=transforms, valid=valid)
        for slot in range(2):
            if old[slot] is None:
                old[slot] = {key: value.detach().clone() for key, value in proposals.items()}
                old[slot]['scores'].zero_()
        with torch.cuda.amp.autocast(enabled=False):
            motion = causal_motion(proposals, old[0], old[1], current['_history_seconds'], valid)
            forecast = motion['last'][..., :3].clone()
            forecast[..., :2] += motion['velocity'] * motion['age'][..., None]
            forecast_evidence = sample_evidence(forecast, context)
            corrected, diagnostics = self.temporal(proposals, motion, forecast_evidence)
            matched = diagnostics['valid'].bool()
            self.last_motion_stats = dict(
                motion_tracks=int(matched.sum()), motion_candidates=int((proposals['scores'] > .01).sum()),
                motion_gate_mean=float(diagnostics['gate'][matched].detach().mean()) if matched.any() else 0.,
                history_speed_mean=float(motion['velocity'][matched].norm(dim=-1).mean()) if matched.any() else 0.,
                history_interval_seconds=float((current['_history_seconds'][:, 0] - current['_history_seconds'][:, 1]).mean()),
                bev_consistency=float(consistency.detach()),
                correction_xy_mean=float((corrected[..., :2] - proposals['boxes'][..., :2]).detach().norm(dim=-1).mean()))
            auxiliary = corrected.sum() * 0
            if train_mode:
                auxiliary, matched_gt = motion_loss(corrected, proposals, diagnostics,
                                                    current['gt_bboxes_3d'], current['gt_labels_3d'])
                self.last_motion_stats['motion_matched_gt'] = matched_gt
        head = self.detector.heads['object']
        if train_mode:
            losses = head.loss(current['gt_bboxes_3d'], current['gt_labels_3d'], predictions)
            detection = sum(value for value in losses.values() if value.requires_grad)
            objective = .2 * auxiliary if auxiliary_only else detection + .001 * consistency + .2 * auxiliary
            return objective, detection.detach(), auxiliary.detach()
        boxes = apply_corrections(native, proposals, corrected)
        return [dict(boxes_3d=box.to('cpu'), scores_3d=score.cpu(), labels_3d=label.cpu())
                for box, score, label in boxes]


def pack_large_activation(tensor):
    # Exact value copies, not quantization or gradient truncation. Limit PCIe
    # traffic to the large LSS/image activations that dominate peak memory.
    if tensor.is_cuda and not tensor.is_leaf and tensor.numel() * tensor.element_size() >= 32 * 2**20:
        return tensor.device, tensor.detach().cpu()
    return None, tensor.detach()


def unpack_large_activation(packed):
    device, tensor = packed
    return tensor.to(device) if device is not None else tensor


def identity_loss(current, previous, current_ids, previous_ids, temperature=.1):
    """Symmetric instance discrimination; unmatched proposals are not positives."""
    zero = (current.sum() + previous.sum()) * 0.
    if min(len(current_ids), len(previous_ids)) < 2:
        return zero, 0
    previous_lookup = {identity: index for index, identity in enumerate(previous_ids)}
    pairs = [(index, previous_lookup[identity]) for index, identity in enumerate(current_ids)
             if identity in previous_lookup]
    if not pairs:
        return zero, 0
    rows, cols = zip(*pairs)
    rows = torch.as_tensor(rows, device=current.device)
    cols = torch.as_tensor(cols, device=current.device)
    logits = current.float() @ previous.float().T / temperature
    loss = .5 * (F.cross_entropy(logits[rows], cols) + F.cross_entropy(logits.T[cols], rows))
    return loss, len(pairs)


class GeoSem4DTracker(GeoSem4DDetector):
    def __init__(self, cfg, checkpoint):
        super().__init__(cfg, checkpoint)
        self.mode = 'tracking'
        self.activation_cpu_offload = 'saved non-leaf tensors >= 32 MiB, exact dtype'
        self.temporal.tracking_head = nn.Sequential(
            nn.Linear(264, 128), nn.LayerNorm(128), nn.ReLU(), nn.Linear(128, 64))
        self.tracking_targets = {}
        self.tracking_world = {}
        self._tracking_frames = []

    def set_training_targets(self, dataset, path):
        with open(path, 'rb') as stream:
            targets = pickle.load(stream)
        if set(targets) != set(dataset.indices) or len(targets) != 14000:
            raise ValueError('Tracking ID supervision must be the exact official train split')
        self.tracking_targets = targets
        self.tracking_world = {info['token']: lidar_to_world(info)
                               for info in dataset.base.data_infos}
        # Verify the cached global GT centers against independent detector labels.
        for info in dataset.base.data_infos:
            centers = np.asarray(info['gt_boxes'])[:, :3]
            world = self.tracking_world[info['token']]
            transformed = centers @ world[:3, :3].T + world[:3, 3]
            cached = targets[info['token']]['centers']
            if len(cached) and (not len(transformed) or
                    np.linalg.norm(cached[:, None, :2] - transformed[None, :, :2], axis=-1).min(1).max() > .05):
                raise ValueError('Tracking GT/detector coordinates disagree: ' + info['token'])

    def _predict_frame(self, data, *args, **kwargs):
        context = (torch.autograd.graph.saved_tensors_hooks(pack_large_activation, unpack_large_activation)
                   if torch.is_grad_enabled() and self.activation_cpu_offload else nullcontext())
        with context:
            output = super()._predict_frame(data, *args, **kwargs)
        proposals = output[1]
        self._tracking_frames.append(dict(
            tokens=[meta['token'] for meta in data['metas']],
            boxes=proposals['boxes'].detach().clone(), scores=proposals['scores'].detach(),
            features=proposals['features'], evidence=proposals['evidence']))
        return output

    def _embed(self, frame):
        with torch.cuda.amp.autocast(enabled=False):
            inputs = torch.cat([frame['features'].float(), frame['evidence'].float()], -1)
            return F.normalize(self.temporal.tracking_head(inputs), dim=-1, eps=1e-6)

    @torch.no_grad()
    def _labels(self, frame, batch):
        token = frame['tokens'][batch]
        if token not in self.tracking_targets:
            raise ValueError('Refusing ID supervision outside the official training split')
        gt = self.tracking_targets[token]
        boxes = frame['boxes'][batch]
        world = boxes.new_tensor(self.tracking_world[token])
        xyz = boxes[:, :3] @ world[:3, :3].T + world[:3, 3]
        selected = torch.where(frame['scores'][batch] > .1)[0]
        if not len(selected) or not len(gt['centers']):
            return selected[:0], []
        distance = torch.cdist(xyz[selected, :2].float(), boxes.new_tensor(gt['centers']).float())
        # Invalid pairs cannot steal an otherwise valid assignment.
        costs = distance.masked_fill(distance > 2., 1e6)
        costs = torch.cat([costs, costs.new_full((len(selected), len(selected)), 2.01)], dim=1)
        rows, cols = linear_sum_assignment(costs.cpu().numpy())
        pairs = [(r, c) for r, c in zip(rows, cols) if c < len(gt['centers']) and distance[r, c] <= 2.]
        index = torch.as_tensor([r for r, _ in pairs], device=boxes.device, dtype=torch.long)
        return selected[index], [gt['instance_ids'][c] for _, c in pairs]

    def forward(self, current, history, transforms, valid, train_mode=True, auxiliary_only=False):
        self._tracking_frames = []
        output = super().forward(current, history, transforms, valid, train_mode=train_mode)
        frames = self._tracking_frames
        now = frames[-1]
        embedding = self._embed(now)
        if not train_mode:
            for batch, result in enumerate(output):
                count = len(result['scores_3d'])
                result['tracking_embeddings'] = embedding[batch, :count].detach().cpu()
                result['tracking_reliability'] = now['evidence'][batch, :count, 1].detach().cpu()
            self._tracking_frames = []
            return output
        terms, positives = [], 0
        for past in frames[:-1]:
            old_embedding = self._embed(past)
            for batch in range(len(current['metas'])):
                if past['tokens'][batch] == now['tokens'][batch]:
                    continue
                current_index, current_ids = self._labels(now, batch)
                old_index, old_ids = self._labels(past, batch)
                term, count = identity_loss(embedding[batch, current_index],
                                           old_embedding[batch, old_index], current_ids, old_ids)
                if count:
                    terms.append(term)
                    positives += count
        association = torch.stack(terms).mean() if terms else embedding.sum() * 0.
        self.last_motion_stats.update(tracking_loss=float(association.detach()),
                                      tracking_positive_pairs=positives,
                                      tracking_loss_weight=.1)
        self._tracking_frames = []
        objective = .1 * association if auxiliary_only else output[0] + .1 * association
        return objective, output[1], association.detach()


# Historical names remain aliases of these actual models for source compatibility.
JointPhysicalMotionDetector = GeoSem4DDetector
JointTrackingDetector = GeoSem4DTracker


def build_geosem4d_model(cfg, checkpoint, mode="motion"):
    """Construct the complete method or its declared matched temporal controls."""
    if mode == "motion":
        return GeoSem4DDetector(cfg, checkpoint)
    if mode == "tracking":
        return GeoSem4DTracker(cfg, checkpoint)
    if mode in ("current_only", "temporal"):
        return JointTemporalDetector(cfg, checkpoint, mode=mode)
    raise ValueError("Unknown GeoSem4D mode: " + str(mode))
