"""Causal BEV fusion for joint detector fine-tuning.

The current frame remains differentiable. Past frames are encoded online with
the same detector under no_grad, which is truncated backpropagation through
time, not an offline frozen-feature cache.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .bev_warp import warp_to_current


class JointTemporalBEV(nn.Module):
    def __init__(self, channels=80, hidden=32):
        super().__init__()
        self.current = nn.Sequential(nn.Conv2d(channels, hidden, 1),
                                     nn.GroupNorm(8, hidden), nn.SiLU())
        self.memory = nn.Sequential(nn.Conv2d(channels, hidden, 1),
                                    nn.GroupNorm(8, hidden), nn.SiLU())
        self.score = nn.Conv2d(hidden * 2 + 1, 1, 1)
        self.update = nn.Conv2d(hidden, channels, 1)
        nn.init.zeros_(self.update.weight)
        nn.init.zeros_(self.update.bias)

    def forward(self, current, history, transforms, valid):
        """history is oldest-to-newest past BEV, transforms map current to past.

        Args:
            current: [B,C,H,W] trainable current-frame feature.
            history: [B,T,C,H,W] detached past features.
            transforms: [B,T,4,4] current lidar to each past lidar.
            valid: [B,T] real same-scene past-frame flags.
        """
        if history.ndim != 5 or history.shape[0] != current.shape[0]:
            raise ValueError('History must have shape [B,T,C,H,W]')
        if transforms.shape[:2] != history.shape[:2] or valid.shape != history.shape[:2]:
            raise ValueError('Temporal transform/mask shape mismatch')
        query = self.current(current)
        values, logits, supports = [], [], []
        for step in range(history.shape[1]):
            source, in_bounds = warp_to_current(history[:, step], transforms[:, step])
            key = self.memory(source)
            age = current.new_full((len(current), 1, *current.shape[-2:]),
                                   float(history.shape[1] - step) / history.shape[1])
            logit = self.score(torch.cat((query, key, age), dim=1))
            support = in_bounds & valid[:, step, None, None, None].bool()
            values.append(key)
            logits.append(logit.masked_fill(~support, -1e4))
            supports.append(support)
        support = torch.stack(supports, dim=1)
        weights = torch.stack(logits, dim=1).softmax(dim=1)
        weights = weights * support.to(weights.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        memory = (weights * torch.stack(values, dim=1)).sum(dim=1)
        available = support.any(dim=1).to(current.dtype)
        fused = current + available * self.update(memory)
        # An input-only regularizer preserves support in uncertain/unseen areas.
        consistency = F.smooth_l1_loss(query * available, memory.detach() * available,
                                       reduction='sum') / available.sum().clamp_min(1)
        return fused, consistency
