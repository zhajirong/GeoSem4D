"""Complete online causal GeoSem4D joint training on full UAV3D.

The frozen VGGT/Qwen maps are loaded as in V15. Current-frame detector
features and the temporal fusion are optimized together. Historical images
are re-encoded online with truncated backpropagation through time.
"""

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import pickle
import random
import sys
import time
from collections import OrderedDict
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / 'tools'))

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, Sampler

from mmdet3d.datasets import build_dataset
from geosem4d.models.detector import JointTemporalDetector, build_geosem4d_model
from geosem4d.data.inputs import TENSOR_KEYS, FOUNDATION_KEYS, camera_args
from geosem4d.data.geometry import lidar_to_world
from geosem4d.data.config import load_config


def sample_to_device(samples, device, with_labels=False):
    out = {key: torch.stack([sample[key].data for sample in samples]).to(device, non_blocking=True)
           for key in TENSOR_KEYS}
    out['metas'] = [sample['metas'].data for sample in samples]
    out['points'] = None
    if with_labels:
        out['gt_bboxes_3d'] = [sample['gt_bboxes_3d'].data.to(device) for sample in samples]
        out['gt_labels_3d'] = [sample['gt_labels_3d'].data.to(device) for sample in samples]
    return out


def uav3d_elapsed_seconds(current_timestamp, past_timestamp):
    # UAV3D stores AirSim epoch nanoseconds, not nuScenes microseconds.
    current_timestamp, past_timestamp = int(current_timestamp), int(past_timestamp)
    if not (10**17 <= past_timestamp < current_timestamp < 10**20):
        raise ValueError('Expected strictly causal UAV3D epoch timestamps in nanoseconds')
    return (current_timestamp - past_timestamp) / 1e9


class OnlineClipDataset(Dataset):
    def __init__(self, cfg, split, metadata, nas, history=2, load_history=True):
        self.history = history
        self.load_history = load_history
        ds_cfg = copy.deepcopy(cfg.data.test)
        ds_cfg.ann_file = str(metadata / ('uav3d_infos_' + split + '.pkl'))
        ds_cfg.dataset_root = str(metadata)
        ds_cfg.use_valid_flag = True
        ds_cfg.pop('samples_per_gpu', None)
        for step in ds_cfg.pipeline:
            if 'root_dir' in step:
                cache = Path(step['root_dir'])
                if not cache.is_absolute():
                    try:
                        cache = nas / cache.relative_to('data/storage')
                    except ValueError:
                        cache = Path.cwd() / cache
                step['root_dir'] = str(cache)
            if 'allow_missing' in step:
                step['allow_missing'] = False
        self.base = build_dataset(ds_cfg)
        for info in self.base.data_infos:
            for camera in info['cams'].values():
                old = camera['data_path']
                prefix = './__UAV3D_DATA_ROOT__/'
                if Path(old).is_absolute():
                    continue
                if not old.startswith(prefix):
                    raise ValueError('Unexpected UAV3D image prefix: ' + old)
                camera['data_path'] = str(nas / 'v1.0' / old[len(prefix):])
        self.indices = {info['token']: index for index, info in enumerate(self.base.data_infos)}
        self.split = split
        version = 'v1.0-test' if split == 'test' else 'v1.0-trainval'
        sample_path = metadata / version / 'sample.json'
        samples = json.loads(sample_path.read_text())
        self.samples = {sample['token']: sample for sample in samples}
        self.scene_indices = {}
        for index, info in enumerate(self.base.data_infos):
            scene = self.samples[info['token']]['scene_token']
            self.scene_indices.setdefault(scene, []).append(index)
        for indices in self.scene_indices.values():
            indices.sort(key=lambda index: self.samples[self.base.data_infos[index]['token']]['timestamp'])
        self._frame_cache = OrderedDict()
        self.clips, self.transforms, self.valid, self.ages = [], [], [], []
        for info in self.base.data_infos:
            sample = self.samples[info['token']]
            past = []
            token = sample['prev']
            for _ in range(history):
                old = self.samples.get(token)
                if old is None or old['scene_token'] != sample['scene_token']:
                    break
                if old['timestamp'] >= sample['timestamp']:
                    raise ValueError('Noncausal UAV3D sample link')
                if token in self.indices:
                    past.append(self.indices[token])
                token = old['prev']
            past = list(reversed(past))
            padded = [None] * (history - len(past)) + past
            current_to_global = lidar_to_world(info)
            matrices = [np.linalg.inv(lidar_to_world(self.base.data_infos[index])) @ current_to_global
                        if index is not None else np.eye(4) for index in padded]
            self.clips.append(padded)
            self.transforms.append(np.stack(matrices).astype(np.float32))
            self.valid.append(np.array([index is not None for index in padded], dtype=np.bool_))
            self.ages.append(np.array([
                uav3d_elapsed_seconds(sample['timestamp'],
                                      self.samples[self.base.data_infos[index]['token']]['timestamp'])
                if index is not None else 0. for index in padded], dtype=np.float32))

    def __len__(self):
        return len(self.base)

    def _frame(self, index):
        if index not in self._frame_cache:
            self._frame_cache[index] = self.base[index]
            if len(self._frame_cache) > self.history + 2:
                self._frame_cache.popitem(last=False)
        self._frame_cache.move_to_end(index)
        return self._frame_cache[index]

    def __getitem__(self, index):
        # Caching only decoded inputs, never predictions or gradients, is safe
        # across optimizer steps and avoids rereading overlapping frame windows.
        past = [self._frame(old) if self.load_history and old is not None else None
                for old in self.clips[index]]
        current = self._frame(index)
        valid = self.valid[index] if self.load_history else np.zeros_like(self.valid[index])
        return current, past, self.transforms[index], valid, index, self.ages[index]


def collate_rows(rows):
    return rows


def device_batch(rows, device, train):
    current = sample_to_device([row[0] for row in rows], device, with_labels=train)
    current['_history_seconds'] = torch.as_tensor(np.stack([row[5] for row in rows]), device=device)
    valid = torch.as_tensor(np.stack([row[3] for row in rows]), device=device)
    transforms = torch.as_tensor(np.stack([row[2] for row in rows]), device=device)
    history = []
    for slot in range(len(rows[0][1])):
        if valid[:, slot].any():
            samples = [row[1][slot] if row[1][slot] is not None else row[0] for row in rows]
            history.append(sample_to_device(samples, device))
        else:
            history.append(None)
    return current, history, transforms, valid, [row[4] for row in rows]




class WeightedFrameSampler(Sampler):
    def __init__(self, length, capacities, rank, seed):
        self.length = length
        self.capacities = capacities
        self.rank = rank
        self.seed = seed
        self.epoch = 0
        self.start_step = 0
        self.steps = length // sum(capacities)
        if not self.steps:
            raise ValueError('Dataset smaller than one distributed batch')

    def __iter__(self):
        permutation = np.random.RandomState(self.seed + self.epoch).permutation(self.length)
        global_batch = sum(self.capacities)
        offset = sum(self.capacities[:self.rank])
        for step in range(self.start_step, self.steps):
            start = step * global_batch + offset
            yield from permutation[start:start + self.capacities[self.rank]].tolist()

    def __len__(self):
        return (self.steps - self.start_step) * self.capacities[self.rank]


class SceneOrderedSampler(Sampler):
    def __init__(self, dataset, world, rank, seed):
        self.dataset = dataset
        self.world = world
        self.rank = rank
        self.seed = seed
        self.epoch = 0
        self.start_step = 0
        self.scenes = sorted(dataset.scene_indices)
        if len(self.scenes) % world:
            raise ValueError('Scene count must divide the DDP world size')
        self.steps = len(dataset) // world
        sizes = {len(indices) for indices in dataset.scene_indices.values()}
        if len(sizes) != 1:
            raise ValueError('Scene lengths differ; cannot keep equal DDP steps')

    def __iter__(self):
        order = np.random.RandomState(self.seed + self.epoch).permutation(len(self.scenes))
        skipped = 0
        for position in order[self.rank::self.world]:
            for index in self.dataset.scene_indices[self.scenes[position]]:
                if skipped < self.start_step:
                    skipped += 1
                    continue
                yield index

    def __len__(self):
        return self.steps - self.start_step


class SerialEquivalentSampler(Sampler):
    """Preserve the single-GPU accumulated global batches across physical ranks."""
    def __init__(self, dataset, world, rank, seed):
        self.serial = SceneOrderedSampler(dataset, 1, 0, seed)
        self.world, self.rank = world, rank
        self.steps = len(dataset) // world
        self.epoch = self.start_step = 0
        if len(dataset) % world:
            raise ValueError('Full dataset must divide world size')

    def __iter__(self):
        self.serial.epoch = self.epoch
        order = list(self.serial)
        yield from order[self.start_step * self.world + self.rank::self.world]

    def __len__(self):
        return self.steps - self.start_step


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(data, indent=2))
    temporary.replace(path)


def random_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())


def restore_random_state(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state(state['cuda'])


def save_training_state(path, epoch, step, model, optimizer, scaler, rank, world):
    states = [None] * world
    if world > 1:
        dist.all_gather_object(states, random_state())
    else:
        states[0] = random_state()
    if rank == 0:
        path = Path(path)
        temporary = path.with_suffix('.tmp')
        torch.save(dict(epoch=epoch, step=step, model=model.state_dict(),
                        optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                        random_states=states), temporary)
        temporary.replace(path)
    if world > 1:
        dist.barrier()


def probe_capacity(model, dataset, device, cap, amp=False):
    # Probe the complete current+history forward/backward on this physical GPU.
    gc.collect()
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info(device)
    baseline_allocated = torch.cuda.memory_allocated(device)
    if free < 30 * 2**30:
        cap = min(cap, 1)
    full_history = [index for index, mask in enumerate(dataset.valid) if mask.all()]
    if len(full_history) < cap:
        raise ValueError('Insufficient full-history probe frames')
    for size in range(cap, 0, -1):
        rows = batch = loss = None
        torch.cuda.reset_peak_memory_stats(device)
        try:
            rows = [dataset[index] for index in full_history[:size]]
            batch = device_batch(rows, device, train=True)
            model.train()
            with torch.cuda.amp.autocast(enabled=amp):
                loss = model(*batch[:4], train_mode=True)[0]
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite probe loss')
            loss.backward()
            peak = torch.cuda.max_memory_allocated(device)
            detector_gradient = sum(float(p.grad.detach().abs().sum())
                                    for p in model.detector.parameters() if p.grad is not None)
            temporal_gradient = sum(float(p.grad.detach().abs().sum())
                                    for p in model.temporal.parameters() if p.grad is not None)
            if not math.isfinite(detector_gradient) or not math.isfinite(temporal_gradient):
                raise FloatingPointError('Non-finite gradients during capacity probe')
            if detector_gradient <= 0 or (model.mode != 'current_only' and temporal_gradient <= 0):
                raise RuntimeError('Joint loss did not reach detector and temporal parameters')
            camera_gradients = {}
            for name in ('backbone', 'neck', 'vtransform'):
                parameters = [p for p in model.detector.encoders['camera'][name].parameters()
                              if p.requires_grad]
                received = sum(p.grad is not None for p in parameters)
                camera_gradients[name] = dict(trainable=len(parameters), with_grad=received)
                if received != len(parameters):
                    raise RuntimeError('Incomplete current-frame {} gradients: {}/{}'.format(
                        name, received, len(parameters)))
            model.zero_grad(set_to_none=True)
            rows = batch = loss = None
            torch.cuda.empty_cache()
            remaining, _ = torch.cuda.mem_get_info(device)
            headroom = free - (peak - baseline_allocated)
            if headroom < 6 * 2**30:
                raise RuntimeError('Probe headroom {:.2f} GiB < 6 GiB (free {:.2f}, peak {:.2f}, baseline {:.2f})'.format(
                    headroom / 2**30, free / 2**30, peak / 2**30, baseline_allocated / 2**30))
            return size, dict(free_before_gib=round(free / 2**30, 2),
                              total_gib=round(total / 2**30, 2),
                              peak_allocated_gib=round(peak / 2**30, 2),
                              peak_headroom_gib=round(headroom / 2**30, 2),
                              free_after_gib=round(remaining / 2**30, 2),
                              detector_grad_l1=detector_gradient,
                              temporal_grad_l1=temporal_gradient,
                              camera_gradients=camera_gradients,
                              motion_diagnostics=getattr(model, 'last_motion_stats', None))
        except RuntimeError as error:
            if 'out of memory' not in str(error).lower() and 'headroom' not in str(error):
                raise
            print('[capacity probe] gpu={} batch={} rejected: {}'.format(device, size, error),
                  flush=True)
            model.zero_grad(set_to_none=True)
            rows = batch = loss = None
            gc.collect()
            torch.cuda.empty_cache()
    raise RuntimeError('Even batch size 1 cannot run on GPU {} without disturbing other jobs'.format(device))


def evaluate(model, dataset, device, run_dir, epoch, max_samples=0, rank=0, world=1, batch_size=1):
    model.eval()
    results = []
    count = min(len(dataset), max_samples) if max_samples else len(dataset)
    split = getattr(dataset, 'split', 'val')
    started = time.monotonic()
    indices = list(range(rank, count, world))
    offset = 0
    with torch.no_grad():
        while offset < len(indices):
            selected = indices[offset:offset + batch_size]
            batch = predictions = None
            try:
                batch = device_batch([dataset[index] for index in selected], device, train=False)
                predictions = model(*batch[:4], train_mode=False)
            except RuntimeError as error:
                if 'out of memory' not in str(error).lower() or batch_size == 1:
                    raise
                batch = predictions = None
                batch_size = max(1, batch_size // 2)
                gc.collect()
                torch.cuda.empty_cache()
                print('[val rank {}] retry batch_size={}'.format(rank, batch_size), flush=True)
                continue
            if len(predictions) != len(selected):
                raise ValueError('Inference batch lost samples')
            results.extend(zip(selected, predictions))
            previous_offset = offset
            offset += len(selected)
            batch = predictions = None
            if offset // 100 != previous_offset // 100 or offset == len(indices):
                print('[val epoch {} rank {}] {}/{} {:.1f}s'.format(
                    epoch, rank, offset, len(indices), time.monotonic() - started), flush=True)
    shard = run_dir / ('{}_epoch_{}_rank{}.pkl'.format(split, epoch, rank))
    with shard.open('wb') as handle:
        pickle.dump(results, handle, protocol=pickle.HIGHEST_PROTOCOL)
    if world > 1:
        dist.barrier()
    metrics = None
    if rank == 0:
        merged = [None] * count
        for source_rank in range(world):
            with (run_dir / ('{}_epoch_{}_rank{}.pkl'.format(split, epoch, source_rank))).open('rb') as handle:
                part = pickle.load(handle)
            for index, result in part:
                if merged[index] is not None:
                    raise AssertionError('Duplicate val sample {}'.format(index))
                merged[index] = result
        if any(result is None for result in merged):
            raise AssertionError('Missing val sample')
        if max_samples:
            metrics = dict(samples=count, official=False, distributed_merge_verified=True)
            print('[smoke val] {}'.format(metrics), flush=True)
        else:
            prefix = str(run_dir / ('{}_epoch_{}'.format(split, epoch)))
            metrics = dataset.base.evaluate(merged, jsonfile_prefix=prefix)
            save_json(run_dir / ('{}_epoch_{}_metrics.json'.format(split, epoch)), metrics)
            print('[official val epoch {}] {}'.format(epoch, metrics), flush=True)
    if world > 1:
        dist.barrier()
    return metrics


def verify_identity(model, dataset, device):
    index = next(i for i, mask in enumerate(dataset.valid) if mask.all())
    batch = device_batch([dataset[index]], device, train=False)
    model.eval()
    with torch.no_grad():
        joint = model(*batch[:4], train_mode=False)[0]
        native = model.detector(**batch[0])[0]
    box_difference = (joint['boxes_3d'].tensor - native['boxes_3d'].tensor).abs().max().item()
    score_difference = (joint['scores_3d'] - native['scores_3d']).abs().max().item()
    if not torch.equal(joint['labels_3d'], native['labels_3d']):
        raise AssertionError('Zero-initialized temporal branch changed class labels')
    if box_difference > 1e-4 or score_difference > 1e-5:
        raise AssertionError('Zero-initialized temporal branch is not V15-equivalent: '
                             '{} {}'.format(box_difference, score_difference))
    return dict(frame=int(index), boxes=len(joint['scores_3d']),
                max_box_difference=box_difference,
                max_score_difference=score_difference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('__RECORDED_RESOURCE_002__/configs.yaml'))
    parser.add_argument('--initial', type=Path, default=Path('__RECORDED_RESOURCE_001__.pth'))
    parser.add_argument('--metadata', type=Path,
                        default=Path('__UAV3D_DATA_ROOT__'))
    parser.add_argument('--nas', type=Path, default=Path('data/storage'))
    parser.add_argument('--output', type=Path, default=Path('runs/uav3d_full_joint_temporal'))
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--history', type=int, default=2)
    parser.add_argument('--batch-cap', type=int, default=2)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--eval-every', type=int, default=2)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--checkpoint-steps', type=int, default=300)
    parser.add_argument('--mode', choices=['temporal', 'current_only', 'motion', 'tracking'], default='temporal')
    parser.add_argument('--joint-initial', type=Path,
                        help='Initialize existing detector/temporal modules without resuming optimizer')
    parser.add_argument('--tracking-targets', type=Path,
                        default=Path('__RECORDED_RESOURCE_002__/tracking_gt_train.pkl'))
    parser.add_argument('--accumulation-steps', type=int, default=1)
    parser.add_argument('--seed', type=int, default=20260922)
    parser.add_argument('--serial-global-order', action='store_true')
    parser.add_argument('--expected-views', type=int)
    parser.add_argument('--expected-image-hw', type=int, nargs=2)
    parser.add_argument('--tracking-memory-fraction', type=float, default=.4)
    parser.add_argument('--no-tracking-cpu-offload', action='store_true')
    parser.add_argument('--eval-batch-size', type=int, default=1,
                        help='0 uses the probed training capacity; OOM retries smaller batches')
    args = parser.parse_args()
    rank = int(os.environ.get('RANK', 0))
    world = int(os.environ.get('WORLD_SIZE', 1))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    if args.mode == 'tracking':
        # Bound allocator reservations as well as live activations on shared GPUs.
        if not 0 < args.tracking_memory_fraction <= 1:
            raise ValueError('tracking-memory-fraction must be in (0, 1]')
        torch.cuda.set_per_process_memory_fraction(args.tracking_memory_fraction, device)
    if world > 1:
        dist.init_process_group('nccl', timeout=timedelta(hours=12))
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    if args.accumulation_steps < 1:
        raise ValueError('accumulation-steps must be positive')
    if args.checkpoint_steps % args.accumulation_steps:
        raise ValueError('Checkpoints must be saved at accumulation boundaries')
    seed = args.seed
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    torch.cuda.manual_seed_all(seed + rank)
    cfg = load_config(args.config)
    train = OnlineClipDataset(cfg, 'train', args.metadata, args.nas, args.history,
                              load_history=args.mode != 'current_only')
    val = OnlineClipDataset(cfg, 'val', args.metadata, args.nas, args.history,
                            load_history=args.mode != 'current_only')
    if len(train) != 14000 or len(val) != 3000:
        raise ValueError('Expected complete UAV3D full train/val splits')
    if set(train.indices) & set(val.indices) or set(train.scene_indices) & set(val.scene_indices):
        raise ValueError('Train/val frames or scenes overlap')
    input_audit = {}
    if args.expected_views is not None or args.expected_image_hw is not None:
        for split, dataset in [('train', train), ('val', val)]:
            sample = dataset[0][0]
            shape = list(sample['img'].data.shape)
            if args.expected_views is not None:
                for key in ('img', 'vggt_depth', 'vggt_conf', 'qwen_features', 'qwen_3d_hybrid_prior'):
                    if sample[key].data.shape[0] != args.expected_views:
                        raise ValueError('{} {} has unexpected view count'.format(split, key))
            if args.expected_image_hw is not None and shape[-2:] != args.expected_image_hw:
                raise ValueError('{} image shape mismatch: {}'.format(split, shape))
            input_audit[split] = dict(image_shape=shape, foundation_views=int(sample['qwen_features'].data.shape[0]))
    model = build_geosem4d_model(cfg, args.initial, mode=args.mode).to(device)
    if args.mode == 'tracking':
        if args.no_tracking_cpu_offload:
            model.activation_cpu_offload = None
        model.set_training_targets(train, args.tracking_targets)
    if args.joint_initial:
        initial = torch.load(args.joint_initial, map_location='cpu')['model']
        incompatible = model.load_state_dict(initial, strict=False)
        expected = {key for key in model.state_dict() if key.startswith('temporal.tracking_head.')}
        if incompatible.unexpected_keys or set(incompatible.missing_keys) != expected:
            raise ValueError('Unexpected joint initialization mismatch: {}'.format(incompatible))
        del initial
    start_epoch = 0
    start_step = 0
    resumed_state = None
    optimizer = torch.optim.AdamW([
        dict(params=[p for p in model.detector.parameters() if p.requires_grad], lr=1e-5),
        dict(params=model.temporal.parameters(), lr=1e-4)], weight_decay=.01)
    scaler = torch.cuda.amp.GradScaler(init_scale=1024., enabled=args.amp)
    if args.resume:
        ckpt = torch.load(args.resume, map_location='cpu')
        model.load_state_dict(ckpt['model'], strict=True)
        optimizer.load_state_dict(ckpt['optimizer'])
        scaler.load_state_dict(ckpt['scaler'])
        start_epoch = ckpt['epoch']
        start_step = ckpt.get('step', 0)
        resumed_state = ckpt.get('random_states', [None] * world)[rank]
    capacity, probe = probe_capacity(model, train, device, args.batch_cap, args.amp)
    reports = [None] * world
    if world > 1:
        dist.all_gather_object(reports, (capacity, probe))
    else:
        reports[0] = capacity, probe
    capacities = [item[0] for item in reports]
    if args.eval_batch_size < 0:
        raise ValueError('eval-batch-size must be nonnegative')
    eval_batch_size = args.eval_batch_size or capacity
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
        identity = verify_identity(model, train, device) if not args.resume and not args.joint_initial else None
        save_json(args.output / 'protocol.json', dict(
            model={'temporal': 'V15 + online causal BEV joint fine-tune',
                   'current_only': 'V15 current-only matched fine-tune',
                   'motion': 'V15 + temporal BEV + causal object motion + VGGT/Qwen physical gating',
                   'tracking': 'Joint detector + causal physical motion + trainable instance association'}[args.mode],
            mode=args.mode,
            input_audit=input_audit, config=str(args.config),
            initialization=str(args.joint_initial or args.initial), foundation='frozen cached VGGT/Qwen per frame',
            tracking_loss_weight=.1 if args.mode == 'tracking' else 0.,
            activation_cpu_offload=getattr(model, 'activation_cpu_offload', None),
            cuda_allocator_fraction=args.tracking_memory_fraction if args.mode == 'tracking' else None,
            history=args.history, history_gradient='truncated', timestamp_unit='nanoseconds',
            motion_time_unit='seconds', train_frames=len(train),
            val_frames=len(val), epochs=args.epochs, capacities=capacities,
            eval_batch_size=eval_batch_size,
            probe=reports, seed=seed, metadata=str(args.metadata), nas=str(args.nas),
            lr_detector=1e-5, lr_temporal=1e-4,
            temporal_loss_weight=.001 if args.mode != 'current_only' else 0.,
            motion_loss_weight=.2 if args.mode in ('motion', 'tracking') else 0.,
            motion_association='Hungarian on predictions only' if args.mode in ('motion', 'tracking') else None,
            serial_global_order=args.serial_global_order,
            mixed_precision=args.amp, zero_init_identity=identity,
            accumulation_steps=args.accumulation_steps,
            effective_batch=sum(capacities) * args.accumulation_steps,
            preprocessing='deterministic cfg.data.test pipeline on train split',
            batch_norm='frozen running statistics',
            train_val_scene_overlap=0, train_val_token_overlap=0,
            train_token_sha256=hashlib.sha256('\n'.join(train.indices).encode()).hexdigest(),
            val_token_sha256=hashlib.sha256('\n'.join(val.indices).encode()).hexdigest()))
        print('[DDP] rank capacities {} probe {}'.format(capacities, reports), flush=True)
    if world > 1:
        dist.barrier()
    if resumed_state is not None:
        restore_random_state(resumed_state)
    else:
        # Capacity probing must not change the training RNG of either control.
        random.seed(seed + rank)
        np.random.seed(seed + rank)
        torch.manual_seed(seed + rank)
        torch.cuda.manual_seed_all(seed + rank)
    if args.smoke:
        smoke_model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], find_unused_parameters=True,
            broadcast_buffers=False) if world > 1 else model
        smoke_model.train()
        full_history = [index for index, mask in enumerate(train.valid) if mask.all()]
        row = train[full_history[rank]]
        optimizer.zero_grad(set_to_none=True)
        for microstep in range(args.accumulation_steps):
            current, history, transform, valid, _ = device_batch([row], device, train=True)
            with torch.cuda.amp.autocast(enabled=args.amp):
                loss, detection, consistency = smoke_model(current, history, transform, valid)
            scaler.scale(loss / args.accumulation_steps).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        parameter = (model.temporal.tracking_head[-1].weight if args.mode == 'tracking' else
                     model.temporal.head[-1].weight if args.mode == 'motion' else
                     model.temporal.update.weight if args.mode == 'temporal' else
                     next(p for p in model.detector.parameters() if p.requires_grad))
        before = parameter.detach().clone()
        scaler.step(optimizer)
        scaler.update()
        change = float((parameter.detach() - before).abs().sum())
        if change <= 0:
            raise AssertionError('AMP optimizer skipped the smoke update')
        auxiliary_backbone_gradient = None
        if args.mode in ('motion', 'tracking'):
            model.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=args.amp):
                auxiliary_objective = model(current, history, transform, valid, auxiliary_only=True)[0]
            scaler.scale(auxiliary_objective).backward()
            auxiliary_backbone_gradient = sum(
                float(p.grad.detach().abs().sum())
                for p in model.detector.encoders['camera']['backbone'].parameters()
                if p.grad is not None)
            if not math.isfinite(auxiliary_backbone_gradient) or auxiliary_backbone_gradient <= 0:
                raise AssertionError('Auxiliary loss alone did not reach the current camera backbone')
            model.zero_grad(set_to_none=True)
            del auxiliary_objective
        if rank == 0:
            save_json(args.output / 'smoke_step.json', dict(loss=float(loss.detach()),
                detection=float(detection), temporal=float(consistency), ranks=world,
                optimizer_step_completed=True, parameter_update_l1=change,
                mode=args.mode, accumulation_steps=args.accumulation_steps,
                motion_diagnostics=getattr(model, 'last_motion_stats', None),
                motion_loss_backbone_gradient_l1=auxiliary_backbone_gradient,
                tracking_loss_backbone_gradient_l1=auxiliary_backbone_gradient if args.mode == 'tracking' else None,
                official=False))
        smoke_checkpoint = args.output / 'smoke_resume.pth'
        save_training_state(smoke_checkpoint, 0, 1, model, optimizer, scaler, rank, world)
        if rank == 0:
            saved = torch.load(smoke_checkpoint, map_location='cpu')
            assert saved['epoch'] == 0 and saved['step'] == 1
            assert len(saved['random_states']) == world
            smoke_checkpoint.unlink()
        if world > 1:
            dist.barrier()
        del smoke_model
        if world > 1:
            dist.barrier()
        evaluate(model, val, device, args.output, start_epoch, max_samples=8,
                 rank=rank, world=world, batch_size=eval_batch_size)
        if world > 1:
            dist.barrier()
            dist.destroy_process_group()
        return
    wrapped = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[local_rank], find_unused_parameters=True,
        broadcast_buffers=False) if world > 1 else model
    scene_ordered = len(set(capacities)) == 1 and capacities[0] == 1
    if args.serial_global_order and (len(set(capacities)) != 1 or capacities[0] != 1):
        raise ValueError('Serial-equivalent sampling requires batch=1 on every rank')
    sampler = (SerialEquivalentSampler(train, world, rank, seed) if args.serial_global_order else
               SceneOrderedSampler(train, world, rank, seed) if scene_ordered else
               WeightedFrameSampler(len(train), capacities, rank, seed))
    if rank == 0:
        save_json(args.output / 'sampler.json', dict(scene_ordered=scene_ordered,
            serial_global_order=args.serial_global_order,
            scenes=len(train.scene_indices), steps=len(sampler),
            samples_per_epoch=len(sampler) * sum(capacities) // capacity,
            history_cache_frames=train.history + 2))
    loader = DataLoader(train, batch_size=capacity, sampler=sampler,
                        num_workers=args.workers, collate_fn=collate_rows,
                        pin_memory=False, persistent_workers=args.workers > 0)
    if sampler.steps % args.accumulation_steps or start_step % args.accumulation_steps:
        raise ValueError('Epoch/resume must align with gradient accumulation boundaries')
    started = time.monotonic()
    skipped_updates, consecutive_skips = 0, 0
    for epoch in range(start_epoch, args.epochs):
        sampler.epoch = epoch
        sampler.start_step = start_step if epoch == start_epoch else 0
        wrapped.train()
        optimizer.zero_grad(set_to_none=True)
        for partial_step, rows in enumerate(loader, 1):
            step = sampler.start_step + partial_step
            current, history, transform, valid, _ = device_batch(rows, device, train=True)
            update = step % args.accumulation_steps == 0
            sync = wrapped.no_sync() if world > 1 and not update else nullcontext()
            with sync:
                with torch.cuda.amp.autocast(enabled=args.amp):
                    loss, detection, consistency = wrapped(current, history, transform, valid)
                    loss = loss * capacity * world / sum(capacities)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite joint loss at epoch {} step {}'.format(epoch + 1, step))
                scaler.scale(loss / args.accumulation_steps).backward()
            if update:
                scaler.unscale_(optimizer)
                gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                finite_gradients = bool(torch.isfinite(gradient_norm))
                if not finite_gradients and not args.amp:
                    raise FloatingPointError('Non-finite FP32 gradients')
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                skipped_updates += int(not finite_gradients)
                consecutive_skips = 0 if finite_gradients else consecutive_skips + 1
                if consecutive_skips >= 3:
                    raise FloatingPointError('Three consecutive AMP updates skipped; inspect gradients')
            if rank == 0 and (step == args.accumulation_steps or step % 50 == 0 or step == sampler.steps):
                record = dict(epoch=epoch + 1, step=step, steps=sampler.steps,
                              loss=float(loss.detach()), detection=float(detection),
                              temporal=float(consistency), mode=args.mode,
                              optimizer_step=step // args.accumulation_steps,
                              skipped_updates=skipped_updates,
                              grad_norm=float(gradient_norm), amp_scale=scaler.get_scale(),
                              seconds=round(time.monotonic() - started, 1))
                if args.mode in ('motion', 'tracking'):
                    record.update(model.last_motion_stats)
                print('[joint train] {}'.format(record), flush=True)
                with (args.output / 'train.jsonl').open('a') as handle:
                    handle.write(json.dumps(record) + '\n')
            if step % args.checkpoint_steps == 0 and step < sampler.steps:
                save_training_state(args.output / 'latest.pth', epoch, step,
                                    model, optimizer, scaler, rank, world)
        save_training_state(args.output / ('epoch_{}.pth'.format(epoch + 1)),
                            epoch + 1, 0, model, optimizer, scaler, rank, world)
        start_step = 0
        if (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
            evaluate(model, val, device, args.output, epoch + 1, rank=rank, world=world,
                     batch_size=eval_batch_size)
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
