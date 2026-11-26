"""Causal proposal motion with foundation-conditioned association and correction.

Historical proposals are detached observations. Hungarian association is discrete;
current-frame features, correction gates and corrected states are differentiable.
All boxes use lidar-frame gravity centers, radians and seconds.
"""

from scipy.optimize import linear_sum_assignment
from mmcv.runner.fp16_utils import cast_tensor_type
import torch
from torch import nn
from torch.nn import functional as F


def angle_wrap(x):
    return torch.atan2(torch.sin(x), torch.cos(x))


def extract_proposals(head, predictions, feature, metas):
    """Native proposal selection is detached; sampled current BEV keeps gradients."""
    # NMS and full-grid inference decoding are not part of the differentiable
    # correction path. In particular exp(background size logits) can overflow.
    with torch.no_grad():
        native = head.get_bboxes(cast_tensor_type(predictions, torch.float16, torch.float32), metas)
    count = max(1, max(len(item[1]) for item in native))
    box_rows, score_rows = [], []
    for boxes, scores, labels in native:
        if (labels != 0).any() or boxes.tensor.shape[-1] != 9:
            raise ValueError('Expected nine-dimensional UAV3D car boxes')
        gravity_boxes = torch.cat([boxes.gravity_center, boxes.tensor[:, 3:]], -1).float()
        box_rows.append(F.pad(gravity_boxes, (0, 0, 0, count - len(scores))))
        score_rows.append(F.pad(scores.detach().float(), (0, count - len(scores))))
    packed = torch.stack(box_rows)
    origin = packed.new_tensor(head.bbox_coder.pc_range[:2])
    stride = packed.new_tensor(head.bbox_coder.voxel_size[:2]) * head.bbox_coder.out_size_factor
    coords = (packed[..., :2] - origin) / stride
    height, width = feature.shape[-2:]
    grid = torch.stack([2 * (coords[..., 1] + .5) / width - 1,
                        2 * (coords[..., 0] + .5) / height - 1], -1)
    features = F.grid_sample(feature.float(), grid[:, :, None], align_corners=False)
    return dict(boxes=packed, scores=torch.stack(score_rows),
                features=features[..., 0].transpose(1, 2)), native


@torch.no_grad()
def evidence_context(branch, data):
    depth = data['vggt_depth'].float()
    _, metric, confidence = branch._backproject_depth(
        depth, data['vggt_conf'], data['vggt_image_shapes'],
        data['camera_intrinsics'], data['camera2lidar'], data['lidar_aug_matrix'], depth.shape[-2:])
    return dict(depth=metric, confidence=confidence,
                semantic=data['qwen_3d_hybrid_prior'].float().clamp(0, 1),
                shapes=data['vggt_image_shapes'].float(),
                intrinsics=data['camera_intrinsics'][..., :3, :3].float(),
                camera2lidar=data['camera2lidar'].float(),
                augmentation=data['lidar_aug_matrix'].float())


@torch.no_grad()
def sample_evidence(centers, context):
    """FOV, confidence, surface, occlusion, free-space, vehicle, visible, occluded.

VGGT scale calibration reuses the detector's altitude-based backprojection.
Qwen probabilities and depth are sampled in their original image coordinates.
"""
    centers = centers.float()
    b, k = centers.shape[:2]
    xyz = torch.cat([centers, torch.ones_like(centers[..., :1])], -1)
    xyz = torch.einsum('bij,bkj->bki', torch.linalg.inv(context['augmentation']), xyz)
    carla = torch.einsum('bnij,bkj->bnki', torch.linalg.inv(context['camera2lidar']), xyz)
    cv = torch.stack([carla[..., 1], -carla[..., 2], carla[..., 0]], -1)
    expected = cv[..., 2]
    pixel = torch.einsum('bnij,bnkj->bnki', context['intrinsics'], cv)
    uv = pixel[..., :2] / expected[..., None].clamp_min(1e-4)
    shapes = context['shapes']
    grid = torch.stack([2 * uv[..., 0] / shapes[..., 1, None] - 1,
                        2 * uv[..., 1] / shapes[..., 0, None] - 1], -1)
    valid = (expected > .1) & (grid.abs() < 1).all(-1)
    n = grid.shape[1]
    def sample(value):
        channels = value.shape[2]
        sampled = F.grid_sample(value.reshape(b*n, channels, *value.shape[-2:]),
                                grid.reshape(b*n, k, 1, 2), align_corners=False)
        return sampled[..., 0].reshape(b, n, channels, k).permute(0, 1, 3, 2)
    observed = sample(context['depth'])[..., 0]
    conf = sample(context['confidence'])[..., 0].clamp(0, 1) * valid
    semantic = sample(context['semantic']).clamp(0, 1)
    if semantic.shape[-1] < 3:
        raise ValueError('Expected Qwen vehicle/visible/occluded prior channels')
    relative = (observed - expected) / expected.clamp_min(1.)
    surface = torch.exp(-relative.abs() / .1) * conf
    occlusion = torch.sigmoid((-relative - .02) / .02) * conf
    conflict = torch.sigmoid((relative - .04) / .02) * conf
    evidence = torch.stack([valid.float(), conf, surface, occlusion, conflict,
                            semantic[..., 0] * valid, semantic[..., 1] * valid,
                            semantic[..., 2] * valid], -1)
    # Keep pooled mean and strongest views from the same valid-view set.
    pooled = evidence.sum(1) / valid.sum(1).clamp_min(1)[..., None]
    pooled[..., 0] = valid.float().mean(1)
    return pooled.clamp(0, 1)


@torch.no_grad()
def transform_boxes(boxes, current_to_past):
    matrix = torch.linalg.inv(current_to_past.float())
    out = boxes.float().clone()
    xyz = torch.cat([boxes[..., :3].float(), torch.ones_like(boxes[..., :1])], -1)
    out[..., :3] = torch.einsum('bij,bkj->bki', matrix, xyz)[..., :3]
    heading = torch.stack([boxes[..., 6].cos(), boxes[..., 6].sin()], -1).float()
    direction = torch.einsum('bij,bkj->bki', matrix[:, :2, :2], heading)
    out[..., 6] = torch.atan2(direction[..., 1], direction[..., 0])
    out[..., 7:9] = torch.einsum('bij,bkj->bki', matrix[:, :2, :2], boxes[..., 7:9].float())
    return out


@torch.no_grad()
def associate(source, target, radius):
    """One-to-one prediction association with explicit unmatched dummy columns."""
    src, dst = source['boxes'], target['boxes']
    distance = torch.cdist(src[:, :2].float(), dst[:, :2].float())
    appearance = 1 - F.normalize(source['features'].float(), dim=-1) @ F.normalize(
        target['features'].float(), dim=-1).T
    dims = (src[:, None, 3:6].clamp_min(.1).log() -
            dst[None, :, 3:6].clamp_min(.1).log()).abs().mean(-1)
    axis = 1 - torch.cos(2 * (src[:, None, 6] - dst[None, :, 6]))
    semantic = torch.cdist(source['evidence'][:, 5:], target['evidence'][:, 5:])
    cost = distance / radius + .3 * appearance + .2 * dims + .1 * axis + .1 * semantic
    allowed = ((distance < radius) & (source['scores'][:, None] > .1) &
               (target['scores'][None, :] > .01) & torch.isfinite(cost))
    cost = cost.masked_fill(~allowed, 1e6)
    dummy = torch.full((len(src), len(src)), 1.5, device=src.device)
    rows, cols = linear_sum_assignment(torch.cat([cost, dummy], 1).cpu().numpy())
    keep = cols < len(dst)
    rows = torch.as_tensor(rows[keep], device=src.device)
    cols = torch.as_tensor(cols[keep], device=src.device)
    return rows, cols, torch.exp(-cost[rows, cols])


@torch.no_grad()
def causal_motion(current, old, recent, ages, frame_valid):
    """Associate t-2 to t-1, then match extrapolated states to current proposals."""
    boxes = current['boxes']
    b, k = boxes.shape[:2]
    output = dict(last=boxes.detach().clone(), velocity=boxes.new_zeros(b, k, 2),
                  yaw_rate=boxes.new_zeros(b, k), valid=boxes.new_zeros(b, k),
                  quality=boxes.new_zeros(b, k), age=boxes.new_zeros(b, k),
                  interval=boxes.new_zeros(b, k),
                  features=torch.zeros_like(current['features']),
                  old_evidence=boxes.new_zeros(b, k, 8), recent_evidence=boxes.new_zeros(b, k, 8))
    for batch in range(b):
        if not bool(frame_valid[batch].all()):
            continue
        age_old, age_recent = ages[batch]
        dt = age_old - age_recent
        if not (float(dt) > 1e-4 and float(age_recent) > 0):
            raise ValueError('Motion requires two strictly past timestamps in seconds')
        first = {name: value[batch] for name, value in old.items() if name != 'stride'}
        last = {name: value[batch] for name, value in recent.items() if name != 'stride'}
        i, j, quality = associate(first, last, radius=1.5 + 35. * float(dt))
        if not len(i):
            continue
        velocity = (last['boxes'][j, :2] - first['boxes'][i, :2]) / dt
        rate = angle_wrap(last['boxes'][j, 6] - first['boxes'][i, 6]) / dt
        physical = (velocity.norm(dim=-1) <= 35.) & (rate.abs() <= 1.5)
        i, j, quality, velocity, rate = [value[physical] for value in (i, j, quality, velocity, rate)]
        if not len(i):
            continue
        prediction = {name: value[j].clone() for name, value in last.items()}
        prediction['boxes'][:, :2] += velocity * age_recent
        prediction['boxes'][:, 6] = angle_wrap(prediction['boxes'][:, 6] + rate * age_recent)
        target = {name: value[batch] for name, value in current.items() if name != 'stride'}
        track, query, second_quality = associate(prediction, target, radius=4.)
        output['last'][batch, query] = last['boxes'][j[track]]
        output['velocity'][batch, query] = velocity[track]
        output['yaw_rate'][batch, query] = rate[track]
        output['valid'][batch, query] = 1
        output['quality'][batch, query] = quality[track] * second_quality
        output['age'][batch, query] = age_recent
        output['interval'][batch, query] = dt
        output['features'][batch, query] = last['features'][j[track]]
        output['old_evidence'][batch, query] = first['evidence'][i[track]]
        output['recent_evidence'][batch, query] = last['evidence'][j[track]]
    return output


class PhysicalMotionRefiner(nn.Module):
    def __init__(self, feature_channels=256):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(feature_channels, 64), nn.LayerNorm(64), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(128 + 32 + 10, 128), nn.SiLU(),
                                  nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 10))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, current, motion, forecast_evidence):
        boxes = current['boxes'].float()
        velocity, age = motion['velocity'], motion['age']
        forecast_xy = motion['last'][..., :2] + velocity * age[..., None]
        forecast_yaw = motion['last'][..., 6] + motion['yaw_rate'] * age
        innovation = torch.cat([forecast_xy - boxes[..., :2],
                                angle_wrap(forecast_yaw - boxes[..., 6])[..., None]], -1)
        prior = torch.cat([innovation / boxes.new_tensor([4., 4., 1.]), velocity / 35.,
                           motion['yaw_rate'][..., None], age[..., None],
                           motion['interval'][..., None], motion['quality'][..., None],
                           current['scores'][..., None]], -1)
        evidence = torch.cat([current['evidence'], motion['old_evidence'],
                              motion['recent_evidence'], forecast_evidence], -1)
        encoded = torch.cat([self.encode(current['features'].float()),
                             self.encode(motion['features'].float()), evidence, prior], -1)
        raw = self.head(encoded).float()
        moving = raw[..., 8].sigmoid()
        historic_support = torch.sqrt((motion['old_evidence'][..., 2] *
                                       motion['recent_evidence'][..., 2]).clamp_min(0))
        semantic = torch.sqrt((motion['old_evidence'][..., 5] *
                               motion['recent_evidence'][..., 5]).clamp_min(0))
        reliability = (motion['quality'] * (.25 + .75 * historic_support) *
                       (.25 + .75 * semantic) * (1 - forecast_evidence[..., 4]))
        gate = raw[..., 9].sigmoid() * reliability * motion['valid']
        xy_prior = motion['last'][..., :2] + moving[..., None] * velocity * age[..., None] - boxes[..., :2]
        yaw_prior = angle_wrap(motion['last'][..., 6] + moving * motion['yaw_rate'] * age - boxes[..., 6])
        velocity_prior = moving[..., None] * velocity - boxes[..., 7:9]
        xy = 2. * torch.tanh(raw[..., :2] + raw[..., 5:6].tanh() * xy_prior / 2.)
        yaw = .6 * torch.tanh(raw[..., 2] + raw[..., 6].tanh() * yaw_prior / .6)
        vel = 10. * torch.tanh(raw[..., 3:5] + raw[..., 7:8].tanh() * velocity_prior / 10.)
        corrected = torch.cat([boxes[..., :2] + gate[..., None] * xy, boxes[..., 2:6],
                               (boxes[..., 6] + gate * yaw)[..., None],
                               boxes[..., 7:9] + gate[..., None] * vel], -1)
        return corrected, dict(gate=gate, moving_logit=raw[..., 8], valid=motion['valid'],
                               velocity=velocity, innovation=innovation)


def motion_loss(corrected, current, diagnostics, gt_boxes, gt_labels):
    total = corrected.sum() * 0 + diagnostics['moving_logit'].sum() * 0
    matches = 0
    for batch, gt in enumerate(gt_boxes):
        target = torch.cat([gt.gravity_center, gt.tensor[:, 3:]], -1).float()
        target = target[gt_labels[batch] == 0]
        eligible = (current['scores'][batch] > .01) & diagnostics['valid'][batch].bool()
        indices = torch.where(eligible)[0]
        if not len(indices) or not len(target):
            continue
        with torch.no_grad():
            cost = torch.cdist(current['boxes'][batch, indices, :2].detach().float(), target[:, :2])
            row, col = linear_sum_assignment(cost.cpu().numpy())
            row, col = torch.as_tensor(row, device=cost.device), torch.as_tensor(col, device=cost.device)
            good = cost[row, col] < 3.
            selected, target = indices[row[good]], target[col[good]]
        if not len(selected):
            continue
        estimate = corrected[batch, selected]
        loss = F.smooth_l1_loss(estimate[:, :2], target[:, :2], reduction='sum', beta=.5)
        loss += .5 * (1 - torch.cos(estimate[:, 6] - target[:, 6])).sum()
        if target.shape[1] >= 9:
            finite = torch.isfinite(target[:, 7:9]).all(-1)
            loss += .05 * F.smooth_l1_loss(estimate[finite, 7:9], target[finite, 7:9], reduction='sum')
            moving = (target[finite, 7:9].norm(dim=-1) > .5).float()
            loss += .1 * F.binary_cross_entropy_with_logits(
                diagnostics['moving_logit'][batch, selected[finite]], moving, reduction='sum')
        total = total + loss
        matches += len(selected)
    delta = corrected[..., :2] - current['boxes'][..., :2]
    return total / max(matches, 1) + .01 * delta.square().mean(), matches


def apply_corrections(native, current, corrected):
    result = []
    for batch, (boxes, scores, labels) in enumerate(native):
        count = len(scores)
        delta = corrected[batch, :count] - current['boxes'][batch, :count]
        tensor = boxes.tensor.clone()
        # Height/dimensions and native candidate count, labels and scores are unchanged.
        tensor[:, :2] = tensor[:, :2] + delta[:, :2]
        tensor[:, 6:9] = tensor[:, 6:9] + delta[:, 6:9]
        result.append((boxes.new_box(tensor), scores, labels))
    return result
