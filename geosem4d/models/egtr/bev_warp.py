"""Causal pre-decoder temporal fusion; independent of the legacy BEVFusion path."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def cell_grid(height, width, device, dtype=torch.float32):
    row, col = torch.meshgrid(torch.arange(height, device=device, dtype=dtype),
                             torch.arange(width, device=device, dtype=dtype))
    return torch.stack([col, row], -1)


def normalized_grid(pixels, height, width):
    return pixels * pixels.new_tensor([2. / (width - 1), 2. / (height - 1)]) - 1.


def warp_to_current(source, current_to_source, origin=-102.4, stride=1.6):
    """Pull sampling: rows=x, columns=y, matrices map current lidar to source."""
    batch, channels, height, width = source.shape
    pixels = cell_grid(height, width, source.device)
    xyz = torch.stack([pixels[..., 1] * stride + origin,
                       pixels[..., 0] * stride + origin,
                       torch.zeros_like(pixels[..., 0]), torch.ones_like(pixels[..., 0])], -1)
    old = torch.einsum('bij,hwj->bhwi', current_to_source.float(), xyz)
    grid = normalized_grid(torch.stack([(old[..., 1] - origin) / stride,
                                        (old[..., 0] - origin) / stride], -1), height, width)
    valid = (grid.abs() <= 1).all(-1).unsqueeze(1)
    return F.grid_sample(source, grid, align_corners=True), valid


def shift_sample(source, shift):
    """Backward flow is [delta_x(row), delta_y(column)] in BEV cells."""
    height, width = source.shape[-2:]
    pixels = cell_grid(height, width, source.device)[None] + shift[:, [1, 0]].permute(0, 2, 3, 1)
    return F.grid_sample(source, normalized_grid(pixels, height, width), align_corners=True)


def at_points(maps, xy):
    """Sample one map at x/y cell coordinates, preserving gradient to the map."""
    if not len(xy):
        return maps.new_zeros((0, maps.shape[1]))
    grid = normalized_grid(xy[:, [1, 0]], *maps.shape[-2:])[None, None]
    return F.grid_sample(maps, grid, align_corners=True)[0, :, 0].T


class TemporalBEVFusion(nn.Module):
    """Agent/time attention, optionally motion- and visibility-conditioned.

    Memory consists of actual past features, never predicted or recovered boxes.
    A zero-initialized residual initially preserves the current detector exactly.
    Inputs contain no annotations, identities, or future frames.
    """

    def __init__(self, variant='temporal', channels=80, hidden=32, history=2):
        super().__init__()
        if variant not in ('current_only', 'temporal', 'motion', 'physics'):
            raise ValueError(variant)
        self.variant, self.history = variant, history
        self.query = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.GroupNorm(8, hidden), nn.SiLU())
        self.key = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.GroupNorm(8, hidden), nn.SiLU())
        self.attention = nn.Sequential(nn.Conv2d(hidden * 2 + 1, hidden, 1), nn.SiLU(),
                                       nn.Conv2d(hidden, 1, 1))
        self.output = nn.Conv2d(hidden, channels, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.flow = None
        if variant in ('motion', 'physics'):
            self.flow = nn.Sequential(nn.Conv2d(hidden * 2, hidden, 3, padding=1), nn.SiLU(),
                                      nn.Conv2d(hidden, 3, 3, padding=1))
            nn.init.zeros_(self.flow[-1].weight)
            nn.init.zeros_(self.flow[-1].bias)
        if variant == 'physics':
            self.evidence_score = nn.Sequential(nn.Conv2d(6, 16, 1), nn.SiLU(), nn.Conv2d(16, 1, 1))
            nn.init.zeros_(self.evidence_score[-1].weight)
            nn.init.zeros_(self.evidence_score[-1].bias)

    def forward(self, current, agents, evidence, transforms, frame_mask,
                disable_history=False, disable_physics=False):
        batch, times, n_agents, channels, height, width = agents.shape
        if times != self.history + 1:
            raise ValueError('Wrong clip length')
        q = self.query(current)
        encoded = self.key(agents.reshape(-1, channels, height, width)).reshape(
            batch, times, n_agents, -1, height, width)
        sources, evidences, validity, motion = [], [], [], []
        for time in range(times):
            matrix = transforms[:, time, None].expand(-1, n_agents, -1, -1).reshape(-1, 4, 4)
            source, valid = warp_to_current(encoded[:, time].reshape(batch * n_agents, -1, height, width), matrix)
            ev, _ = warp_to_current(evidence[:, time].reshape(batch * n_agents, 6, height, width), matrix)
            source = source.reshape(batch, n_agents, -1, height, width)
            ev = ev.reshape(batch, n_agents, 6, height, width)
            valid = valid.reshape(batch, n_agents, 1, height, width).float()
            valid = valid * frame_mask[:, time, None, None, None, None]
            # The camera-FOV mask is shared by all variants, not a physics-only advantage.
            valid = valid * ev[:, :, 0:1].clamp(0, 1)
            sigma = current.new_zeros((batch, 1, height, width))
            flow = current.new_zeros((batch, 2, height, width))
            if time and self.flow is not None:
                raw = self.flow(torch.cat([q, source.mean(1)], 1))
                flow = 3. * torch.tanh(raw[:, :2])
                sigma = .25 + 1.75 * torch.sigmoid(raw[:, 2:3])
                fields = torch.cat([source, ev, valid], 2).reshape(batch * n_agents, -1, height, width)
                displacement = flow[:, None].expand(-1, n_agents, -1, -1, -1).reshape(-1, 2, height, width)
                spread = sigma[:, None].expand(-1, n_agents, -1, -1, -1).reshape(-1, 1, height, width)
                # Marginalize a small motion neighborhood instead of committing to one offset.
                sampled = .5 * shift_sample(fields, displacement)
                for direction in ((1., 0.), (-1., 0.), (0., 1.), (0., -1.)):
                    sampled = sampled + .125 * shift_sample(
                        fields, displacement + spread * current.new_tensor(direction)[None, :, None, None])
                sampled = sampled.reshape(batch, n_agents, -1, height, width)
                source, ev, valid = sampled[:, :, :-7], sampled[:, :, -7:-1], sampled[:, :, -1:]
            if time and (disable_history or self.variant == 'current_only'):
                valid = valid * 0.
            sources.append(source)
            evidences.append(ev)
            validity.append(valid)
            motion.append((flow, sigma))
        keys = torch.stack(sources, 1)
        ev = torch.stack(evidences, 1)
        valid = torch.stack(validity, 1)
        hidden = keys.shape[3]
        age = torch.arange(times, device=current.device, dtype=current.dtype)[None, :, None, None, None, None]
        age = age.expand(batch, -1, n_agents, 1, height, width)
        query = q[:, None, None].expand(-1, times, n_agents, -1, -1, -1)
        logits = self.attention(torch.cat([query, keys, age / self.history], 3).reshape(
            -1, hidden * 2 + 1, height, width)).reshape(batch, times, n_agents, 1, height, width)
        if self.variant == 'physics' and not disable_physics:
            # channels: FOV, depth confidence, surface support, occlusion,
            # free-space contradiction, Qwen visible-center probability.
            learned = self.evidence_score(ev.reshape(-1, 6, height, width)).reshape_as(logits)
            reliable = ev[:, :, :, 1:2] * (.25 + .75 * ev[:, :, :, 2:3])
            reliable = reliable * (.5 + .5 * ev[:, :, :, 5:6])
            contradiction = (ev[:, 0, :, 1:2] * ev[:, 0, :, 4:5]).max(1)[0]
            obscured = ev[:, 0, :, 3:4].max(1)[0]
            # Occlusion alone does not erase history; current reliable free space does.
            stale_penalty = age * (contradiction[:, None, None] * (1. - obscured[:, None, None]))
            uncertainty = torch.stack([m[1] for m in motion], 1)[:, :, None]
            logits = logits + learned + .5 * reliable.clamp_min(.05).log() - stale_penalty - .1 * uncertainty
        logits = logits + valid.clamp_min(1e-8).log()
        weights = logits.flatten(1, 2).softmax(1) * (valid.flatten(1, 2) > 0).float()
        weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-8)
        residual = (weights * keys.flatten(1, 2)).sum(1)
        # No temporal update without actual history, including each scene's first frame.
        history_available = (frame_mask[:, 1:].sum(1) > 0).to(current.dtype)[:, None, None, None]
        if disable_history:
            history_available = history_available * 0.
        fused = current + self.output(residual) * history_available
        return fused, dict(query=q, keys=encoded, motion=motion, attention=weights)

    def correspondence_loss(self, auxiliary, pairs):
        reference = auxiliary['query']
        if self.variant == 'current_only':
            return reference.sum() * 0., reference.sum() * 0.
        match_loss = reference.sum() * 0.
        motion_loss = reference.sum() * 0.
        count = 0
        for batch_index, frame_pairs in enumerate(pairs):
            for time, current_xy, old_xy, displacement in frame_pairs:
                if len(current_xy) < 2:
                    continue
                now = at_points(auxiliary['query'][batch_index:batch_index + 1], current_xy)
                old = at_points(auxiliary['keys'][batch_index:batch_index + 1, time].mean(1), old_xy)
                similarity = F.normalize(now, dim=-1) @ F.normalize(old, dim=-1).T / .1
                match_loss = match_loss + F.cross_entropy(similarity, torch.arange(len(now), device=now.device))
                if self.flow is not None:
                    mean, sigma = auxiliary['motion'][time]
                    mean = at_points(mean[batch_index:batch_index + 1], current_xy)
                    sigma = at_points(sigma[batch_index:batch_index + 1], current_xy).clamp_min(.25)
                    motion_loss = motion_loss + ((mean - displacement).abs() / sigma + sigma.log()).mean()
                count += 1
        return .05 * match_loss / max(count, 1), .1 * motion_loss / max(count, 1)
