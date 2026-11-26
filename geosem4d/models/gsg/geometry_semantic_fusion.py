"""Frozen foundation-model priors projected into the UAV3D BEV frame.

VGGT and Qwen3-VL run in an offline preprocessing environment.  The detector
only reads their compact caches here, which keeps regular MMDetection training
independent from the foundation-model runtime and lets DDP use the usual
BEVFusion environment.
"""

from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F


class GeometryBEVBranch(nn.Module):
    """Fuse frozen VGGT geometry and Qwen visual semantics with LSS BEV.

    ``vggt_depth`` is expressed in the original camera image frame.  It is
    back-projected with UAV3D's camera-to-lidar calibration, aligned with the
    same lidar augmentation used by LSS, and splatted into a per-camera BEV.
    Five camera maps are averaged into one UAV/agent map before the selected
    agents are combined.  Qwen feature maps use the same calibrated depth and
    are therefore projected into exactly the same BEV lattice.

    The old image-proxy path remains only for legacy smoke configs.  A real
    experiment should set ``source: vggt_maps`` and ``fallback_to_image_proxy:
    false`` so missing caches fail loudly instead of silently changing the
    experiment.
    """

    def __init__(
        self,
        bev_channels: int = 80,
        geometry_channels: int = 6,
        semantic_channels: int = 64,
        hidden_channels: int = 64,
        source: str = "auto",
        num_cams_per_agent: int = 5,
        xbound: Tuple[float, float, float] = (-102.4, 102.4, 1.6),
        ybound: Tuple[float, float, float] = (-102.4, 102.4, 1.6),
        zbound: Tuple[float, float] = (-20.0, 20.0),
        max_depth: float = 181.0,
        default_source_hw: Tuple[int, int] = (450, 800),
        init_residual_scale: float = 0.1,
        detach_inputs: bool = True,
        use_qwen: bool = True,
        fallback_to_image_proxy: bool = True,
        require_vggt_cache: bool = False,
        require_qwen_cache: bool = False,
    ) -> None:
        super().__init__()
        assert source in ["auto", "vggt_bev", "vggt_maps", "image_proxy"], source
        self.bev_channels = bev_channels
        self.geometry_channels = geometry_channels
        self.semantic_channels = semantic_channels
        self.source = source
        self.num_cams_per_agent = num_cams_per_agent
        self.xbound = xbound
        self.ybound = ybound
        self.zbound = zbound
        self.max_depth = max_depth
        self.default_source_hw = default_source_hw
        self.detach_inputs = detach_inputs
        self.use_qwen = use_qwen
        self.fallback_to_image_proxy = fallback_to_image_proxy
        self.require_vggt_cache = require_vggt_cache
        self.require_qwen_cache = require_qwen_cache

        self.geometry_encoder = self._make_encoder(geometry_channels, hidden_channels, bev_channels)
        self.semantic_encoder = self._make_encoder(semantic_channels, hidden_channels, bev_channels)
        self.gate = nn.Sequential(
            nn.Conv2d(bev_channels * 3, bev_channels * 2, 1, bias=True),
            nn.Sigmoid(),
        )
        # Preserve the pretrained/baseline LSS path at initialization.  The
        # foundation priors enter only through small learnable residuals;
        # adding a random post-fusion convolution here would destroy that fair
        # baseline starting point before either adapter has learned anything.
        self.out = nn.Identity()
        self.geometry_residual_scale = nn.Parameter(
            torch.tensor(float(init_residual_scale), dtype=torch.float32)
        )
        self.semantic_residual_scale = nn.Parameter(
            torch.tensor(float(init_residual_scale), dtype=torch.float32)
        )

    @staticmethod
    def _make_encoder(in_channels: int, hidden_channels: int, bev_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, bev_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(bev_channels),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        lss_bev: torch.Tensor,
        img: Optional[torch.Tensor] = None,
        vggt_bev: Optional[torch.Tensor] = None,
        vggt_depth: Optional[torch.Tensor] = None,
        vggt_points: Optional[torch.Tensor] = None,
        vggt_conf: Optional[torch.Tensor] = None,
        vggt_image_shapes: Optional[torch.Tensor] = None,
        qwen_features: Optional[torch.Tensor] = None,
        qwen_image_shapes: Optional[torch.Tensor] = None,
        qwen_vehicle_prior: Optional[torch.Tensor] = None,
        qwen_lss_bev: Optional[torch.Tensor] = None,
        camera_intrinsics: Optional[torch.Tensor] = None,
        camera2lidar: Optional[torch.Tensor] = None,
        lidar_aug_matrix: Optional[torch.Tensor] = None,
        cooperating_agents: Optional[int] = None,
    ) -> torch.Tensor:
        """Return a BEV with the same shape as ``lss_bev``.

        All cached tensors arrive as [B, cameras, channels, height, width].
        ``camera2lidar`` and ``lidar_aug_matrix`` arrive through Collect3D's
        meta path, so this branch remains aligned with image/3D augmentation.
        """
        geom_prior = None
        semantic_prior = None

        if self.source in ["auto", "vggt_bev"] and vggt_bev is not None:
            geom_prior = self._prepare_map(vggt_bev, lss_bev.shape[-2:])
        elif self.source in ["auto", "vggt_maps"]:
            if vggt_depth is None:
                if self.require_vggt_cache:
                    raise FileNotFoundError("VGGT cache was required but vggt_depth is absent from this batch")
            else:
                if camera_intrinsics is None or camera2lidar is None or lidar_aug_matrix is None:
                    raise ValueError("VGGT BEV projection requires camera calibration and lidar augmentation")
                geom_prior = self._build_geometry_bev(
                    vggt_depth,
                    vggt_conf,
                    vggt_points,
                    vggt_image_shapes,
                    camera_intrinsics,
                    camera2lidar,
                    lidar_aug_matrix,
                    lss_bev.shape[-2:],
                    cooperating_agents,
                )

                if self.use_qwen:
                    if qwen_features is None and self.require_qwen_cache:
                        raise FileNotFoundError("Qwen cache was required but qwen_features is absent from this batch")
                    if qwen_features is not None:
                        semantic_prior = self._build_semantic_bev(
                            qwen_features,
                            vggt_depth,
                            vggt_conf,
                            qwen_image_shapes,
                            camera_intrinsics,
                            camera2lidar,
                            lidar_aug_matrix,
                            lss_bev.shape[-2:],
                            cooperating_agents,
                        )
        elif self.source == "image_proxy" or self.fallback_to_image_proxy:
            if img is not None:
                geom_prior = self._image_proxy(img, lss_bev.shape[-2:])

        if geom_prior is None and semantic_prior is None:
            return lss_bev

        if geom_prior is None:
            geom_feature = torch.zeros_like(lss_bev)
        else:
            if self.detach_inputs:
                geom_prior = geom_prior.detach()
            geom_feature = self.geometry_encoder(self._match_channels(geom_prior, self.geometry_channels))

        if semantic_prior is None:
            semantic_feature = torch.zeros_like(lss_bev)
        else:
            if self.detach_inputs:
                semantic_prior = semantic_prior.detach()
            semantic_feature = self.semantic_encoder(
                self._match_channels(semantic_prior, self.semantic_channels)
            )

        geometry_gate, semantic_gate = self.gate(
            torch.cat([lss_bev, geom_feature, semantic_feature], dim=1)
        ).chunk(2, dim=1)
        fused = lss_bev
        if geom_prior is not None:
            fused = fused + self.geometry_residual_scale.to(lss_bev.dtype) * geometry_gate * geom_feature
        if semantic_prior is not None:
            fused = fused + self.semantic_residual_scale.to(lss_bev.dtype) * semantic_gate * semantic_feature
        return self.out(fused)

    def _build_geometry_bev(
        self,
        depth: torch.Tensor,
        confidence: Optional[torch.Tensor],
        points: Optional[torch.Tensor],
        image_shapes: Optional[torch.Tensor],
        camera_intrinsics: torch.Tensor,
        camera2lidar: torch.Tensor,
        lidar_aug_matrix: torch.Tensor,
        bev_size: Tuple[int, int],
        cooperating_agents: Optional[int],
    ) -> torch.Tensor:
        size = depth.shape[-2:]
        xyz, metric_depth, weights = self._backproject_depth(
            depth,
            confidence,
            image_shapes,
            camera_intrinsics,
            camera2lidar,
            lidar_aug_matrix,
            size,
        )
        features = [
            (metric_depth / self.max_depth).clamp(0.0, 2.0),
            weights,
            (xyz[:, :, 2:3] / max(abs(self.zbound[0]), abs(self.zbound[1]))).clamp(-2.0, 2.0),
        ]
        if points is not None:
            points = self._resize_maps(points, size)
            features.append(torch.tanh(points.float()))
        geometry = torch.cat(features, dim=2)
        per_camera = self._splat_per_camera(geometry, xyz, weights, bev_size)
        return self._reduce_agents(per_camera, cooperating_agents)

    def _build_semantic_bev(
        self,
        qwen_features: torch.Tensor,
        depth: torch.Tensor,
        confidence: Optional[torch.Tensor],
        image_shapes: Optional[torch.Tensor],
        camera_intrinsics: torch.Tensor,
        camera2lidar: torch.Tensor,
        lidar_aug_matrix: torch.Tensor,
        bev_size: Tuple[int, int],
        cooperating_agents: Optional[int],
    ) -> torch.Tensor:
        size = qwen_features.shape[-2:]
        xyz, _, weights = self._backproject_depth(
            depth,
            confidence,
            image_shapes,
            camera_intrinsics,
            camera2lidar,
            lidar_aug_matrix,
            size,
        )
        per_camera = self._splat_per_camera(qwen_features.float(), xyz, weights, bev_size)
        return self._reduce_agents(per_camera, cooperating_agents)

    def _backproject_depth(
        self,
        depth: torch.Tensor,
        confidence: Optional[torch.Tensor],
        image_shapes: Optional[torch.Tensor],
        camera_intrinsics: torch.Tensor,
        camera2lidar: torch.Tensor,
        lidar_aug_matrix: torch.Tensor,
        size: Tuple[int, int],
    ):
        """Back-project frozen depth with the exact CARLA axis convention of LSS."""
        depth = self._resize_maps(depth, size).float()
        if depth.dim() != 5 or depth.shape[2] != 1:
            raise ValueError("Expected cached depth with shape [B, N, 1, H, W]")
        bsz, ncam, _, height, width = depth.shape
        confidence = self._resize_maps(confidence, size) if confidence is not None else None
        if confidence is None:
            weights = torch.ones_like(depth)
        else:
            # VGGT confidence is positive (expp1). Log compression avoids a
            # small number of pixels dominating the splat normalizer.
            weights = (torch.log1p(confidence.float()) / 4.0).clamp(0.05, 1.0)

        source_hw = self._source_hw(image_shapes, bsz, ncam, depth.device, depth.dtype)
        source_h = source_hw[..., 0].view(bsz, ncam, 1, 1)
        source_w = source_hw[..., 1].view(bsz, ncam, 1, 1)
        yy = (torch.arange(height, device=depth.device, dtype=depth.dtype) + 0.5).view(1, 1, height, 1)
        xx = (torch.arange(width, device=depth.device, dtype=depth.dtype) + 0.5).view(1, 1, 1, width)
        uu = xx / float(width) * source_w
        vv = yy / float(height) * source_h
        ones = torch.ones_like(uu + vv)
        pixels = torch.stack([uu.expand_as(ones), vv.expand_as(ones), ones], dim=-1)

        intrins = camera_intrinsics[..., :3, :3].float()
        rays_cv = torch.matmul(torch.linalg.inv(intrins).view(bsz, ncam, 1, 1, 3, 3), pixels.unsqueeze(-1)).squeeze(-1)
        # UAV3D's LSS transform converts OpenCV [x, y, z] to CARLA [z, x, -y].
        rays_camera = torch.stack([rays_cv[..., 2], rays_cv[..., 0], -rays_cv[..., 1]], dim=-1)
        rotation = camera2lidar[..., :3, :3].float()
        translation = camera2lidar[..., :3, 3].float()
        rays_lidar = torch.matmul(rotation.view(bsz, ncam, 1, 1, 3, 3), rays_camera.unsqueeze(-1)).squeeze(-1)

        # VGGT monocular depth has arbitrary scale.  UAV altitude/calibration
        # give a robust per-view scale: rays hitting z=0 define ground depth.
        ground_depth = -translation[..., 2].view(bsz, ncam, 1, 1) / rays_lidar[..., 2].clamp(max=-1e-4)
        valid_ground = (rays_lidar[..., 2] < -1e-4) & (ground_depth > 0.0)
        raw_depth = depth[:, :, 0]
        ratio = ground_depth / raw_depth.clamp_min(1e-4)
        ratio = torch.where(valid_ground, ratio, torch.full_like(ratio, float("nan")))
        scale = torch.nanmedian(ratio.flatten(2), dim=-1).values
        scale = torch.where(torch.isfinite(scale) & (scale > 0.0), scale, torch.ones_like(scale))
        scale = scale.clamp(1.0, self.max_depth * 4.0)
        metric_depth = raw_depth * scale[:, :, None, None]

        xyz = rays_lidar * metric_depth.unsqueeze(-1) + translation.view(bsz, ncam, 1, 1, 3)
        aug_rot = lidar_aug_matrix[..., :3, :3].float()
        aug_trans = lidar_aug_matrix[..., :3, 3].float()
        xyz = torch.matmul(aug_rot.view(bsz, 1, 1, 1, 3, 3), xyz.unsqueeze(-1)).squeeze(-1)
        xyz = xyz + aug_trans.view(bsz, 1, 1, 1, 3)
        xyz = xyz.permute(0, 1, 4, 2, 3).contiguous()
        return xyz, metric_depth.unsqueeze(2), weights

    def _splat_per_camera(
        self,
        features: torch.Tensor,
        xyz: torch.Tensor,
        weights: torch.Tensor,
        bev_size: Tuple[int, int],
    ) -> torch.Tensor:
        """Confidence-weighted mean splat, independently for each camera."""
        bsz, ncam, channels, height, width = features.shape
        out_h, out_w = bev_size
        total = bsz * ncam
        x = xyz[:, :, 0].reshape(total, -1)
        y = xyz[:, :, 1].reshape(total, -1)
        z = xyz[:, :, 2].reshape(total, -1)
        xbin = torch.floor((x - self.xbound[0]) / self.xbound[2]).long()
        ybin = torch.floor((y - self.ybound[0]) / self.ybound[2]).long()
        valid = (
            (xbin >= 0)
            & (xbin < out_h)
            & (ybin >= 0)
            & (ybin < out_w)
            & (z >= self.zbound[0])
            & (z <= self.zbound[1])
        )
        flat_index = (xbin * out_w + ybin).clamp(0, out_h * out_w - 1)
        weight = weights.reshape(total, -1) * valid.to(weights.dtype)
        source = features.reshape(total, channels, -1) * weight.unsqueeze(1)
        out = features.new_zeros((total, channels, out_h * out_w))
        out.scatter_add_(2, flat_index.unsqueeze(1).expand(-1, channels, -1), source)
        normalizer = features.new_zeros((total, 1, out_h * out_w))
        normalizer.scatter_add_(2, flat_index.unsqueeze(1), weight.unsqueeze(1))
        out = out / normalizer.clamp_min(1e-4)
        return out.view(bsz, ncam, channels, out_h, out_w)

    def _reduce_agents(self, per_camera: torch.Tensor, cooperating_agents: Optional[int]) -> torch.Tensor:
        bsz, ncam = per_camera.shape[:2]
        if ncam < self.num_cams_per_agent:
            return per_camera.mean(dim=1)
        usable = (ncam // self.num_cams_per_agent) * self.num_cams_per_agent
        per_agent = per_camera[:, :usable].view(
            bsz, usable // self.num_cams_per_agent, self.num_cams_per_agent, *per_camera.shape[2:]
        ).mean(dim=2)
        active = per_agent.shape[1] if cooperating_agents is None else min(cooperating_agents, per_agent.shape[1])
        return per_agent[:, :active].mean(dim=1)

    def _prepare_map(self, x: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
        if isinstance(x, (list, tuple)):
            x = x[0]
        if x.dim() == 5:
            x = x.mean(dim=1)
        elif x.dim() == 3:
            x = x.unsqueeze(1)
        if x.dim() != 4:
            raise ValueError("Unsupported frozen-map shape: {}".format(tuple(x.shape)))
        x = x.float()
        if x.shape[-2:] != tuple(size):
            x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        return x

    def _resize_maps(self, x: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
        if x is None:
            return None
        if isinstance(x, (list, tuple)):
            x = x[0]
        if x.dim() == 4:
            x = x.unsqueeze(2)
        if x.dim() != 5:
            raise ValueError("Expected [B, N, C, H, W], got {}".format(tuple(x.shape)))
        bsz, ncam, channels = x.shape[:3]
        if x.shape[-2:] == tuple(size):
            return x.float()
        x = F.interpolate(x.float().reshape(bsz * ncam, channels, *x.shape[-2:]), size=size, mode="bilinear", align_corners=False)
        return x.view(bsz, ncam, channels, *size)

    def _source_hw(self, x, bsz, ncam, device, dtype):
        if x is None:
            return torch.tensor(self.default_source_hw, device=device, dtype=dtype).view(1, 1, 2).expand(bsz, ncam, 2)
        if isinstance(x, (list, tuple)):
            x = x[0]
        x = x.to(device=device, dtype=dtype)
        if x.dim() == 2:
            x = x.unsqueeze(0)
        if x.shape[1] != ncam:
            raise ValueError("Cache has {} image shapes but batch has {} cameras".format(x.shape[1], ncam))
        return x

    def _image_proxy(self, img: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
        img = img.float()
        mean = img.mean(dim=2, keepdim=True)
        std = img.std(dim=2, keepdim=True, unbiased=False)
        grad_x = F.pad((mean[..., 1:] - mean[..., :-1]).abs(), (0, 1, 0, 0))
        grad_y = F.pad((mean[..., 1:, :] - mean[..., :-1, :]).abs(), (0, 0, 0, 1))
        proxy = torch.cat([mean, std, grad_x, grad_y, torch.sigmoid(mean)], dim=2)
        bsz, nview, channels, height, width = proxy.shape
        proxy = F.interpolate(proxy.view(bsz * nview, channels, height, width), size=size, mode="bilinear", align_corners=False)
        proxy = proxy.view(bsz, nview, channels, *size)
        return self._reduce_agents(proxy, None)

    @staticmethod
    def _match_channels(x: torch.Tensor, channels: int) -> torch.Tensor:
        if x.shape[1] == channels:
            return x
        if x.shape[1] > channels:
            return x[:, :channels]
        return torch.cat([x, x.new_zeros(x.shape[0], channels - x.shape[1], *x.shape[2:])], dim=1)


class GeometryBEVBranchV2(GeometryBEVBranch):
    """Validity-aware, signed fusion for frozen geometry and semantic priors.

    V1 independently normalized every camera map, averaged empty and observed
    cells together, and then added two non-negative residuals.  V2 preserves a
    support map through bilinear splatting, aggregates only observed cells, and
    uses a three-way softmax gate with an explicit baseline/null path.  Adapter
    outputs are signed, so a prior may correct or suppress an LSS activation.
    """

    def __init__(
        self,
        branch_dropout: float = 0.2,
        semantic_fill_steps: int = 1,
        gate_hidden_channels: int = 80,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.branch_dropout = float(branch_dropout)
        self.semantic_fill_steps = int(semantic_fill_steps)

        self.geometry_encoder = self._make_signed_encoder(
            self.geometry_channels, kwargs.get("hidden_channels", 64), self.bev_channels
        )
        self.semantic_encoder = self._make_signed_encoder(
            self.semantic_channels, kwargs.get("hidden_channels", 64), self.bev_channels
        )
        gate_in_channels = self.bev_channels * 3 + 2
        self.gate = nn.Sequential(
            nn.Conv2d(gate_in_channels, gate_hidden_channels, 3, padding=1, bias=False),
            nn.GroupNorm(self._group_count(gate_hidden_channels), gate_hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(gate_hidden_channels, self.bev_channels * 3, 1, bias=True),
        )
        nn.init.zeros_(self.gate[-1].weight)
        with torch.no_grad():
            gate_bias = self.gate[-1].bias.view(3, self.bev_channels)
            gate_bias[0].fill_(1.0)
            gate_bias[1:].fill_(-1.0)

    @staticmethod
    def _group_count(channels: int) -> int:
        for groups in (8, 4, 2, 1):
            if channels % groups == 0:
                return groups
        return 1

    @classmethod
    def _make_signed_encoder(cls, in_channels: int, hidden_channels: int, bev_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1, bias=False),
            nn.GroupNorm(cls._group_count(hidden_channels), hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, bev_channels, 3, padding=1, bias=False),
            nn.GroupNorm(cls._group_count(bev_channels), bev_channels),
        )

    def forward(
        self,
        lss_bev: torch.Tensor,
        img: Optional[torch.Tensor] = None,
        vggt_bev: Optional[torch.Tensor] = None,
        vggt_depth: Optional[torch.Tensor] = None,
        vggt_points: Optional[torch.Tensor] = None,
        vggt_conf: Optional[torch.Tensor] = None,
        vggt_image_shapes: Optional[torch.Tensor] = None,
        qwen_features: Optional[torch.Tensor] = None,
        qwen_image_shapes: Optional[torch.Tensor] = None,
        qwen_vehicle_prior: Optional[torch.Tensor] = None,
        qwen_lss_bev: Optional[torch.Tensor] = None,
        camera_intrinsics: Optional[torch.Tensor] = None,
        camera2lidar: Optional[torch.Tensor] = None,
        lidar_aug_matrix: Optional[torch.Tensor] = None,
        cooperating_agents: Optional[int] = None,
    ) -> torch.Tensor:
        geom_prior = None
        semantic_prior = None
        geom_valid = None
        semantic_valid = None

        if self.source in ["auto", "vggt_bev"] and vggt_bev is not None:
            geom_prior = self._prepare_map(vggt_bev, lss_bev.shape[-2:])
            geom_valid = (geom_prior.abs().sum(dim=1, keepdim=True) > 0).to(geom_prior.dtype)
        elif self.source in ["auto", "vggt_maps"]:
            if vggt_depth is None:
                if self.require_vggt_cache:
                    raise FileNotFoundError("VGGT cache was required but vggt_depth is absent from this batch")
            else:
                if camera_intrinsics is None or camera2lidar is None or lidar_aug_matrix is None:
                    raise ValueError("VGGT BEV projection requires camera calibration and lidar augmentation")
                geom_prior, geom_valid = self._build_geometry_bev_v2(
                    vggt_depth,
                    vggt_conf,
                    vggt_image_shapes,
                    camera_intrinsics,
                    camera2lidar,
                    lidar_aug_matrix,
                    lss_bev.shape[-2:],
                    cooperating_agents,
                )
                if self.use_qwen:
                    if qwen_features is None and self.require_qwen_cache:
                        raise FileNotFoundError("Qwen cache was required but qwen_features is absent from this batch")
                    if qwen_features is not None:
                        semantic_prior, semantic_valid = self._build_semantic_bev_v2(
                            qwen_features,
                            vggt_depth,
                            vggt_conf,
                            qwen_image_shapes,
                            camera_intrinsics,
                            camera2lidar,
                            lidar_aug_matrix,
                            lss_bev.shape[-2:],
                            cooperating_agents,
                        )
        elif self.source == "image_proxy" or self.fallback_to_image_proxy:
            if img is not None:
                geom_prior = self._image_proxy(img, lss_bev.shape[-2:])
                geom_valid = torch.ones_like(geom_prior[:, :1])

        if geom_prior is None and semantic_prior is None:
            return lss_bev

        if geom_prior is None:
            geom_feature = torch.zeros_like(lss_bev)
            geom_valid = torch.zeros_like(lss_bev[:, :1])
        else:
            geom_prior = geom_prior.detach() if self.detach_inputs else geom_prior
            geom_feature = self.geometry_encoder(self._match_channels(geom_prior, self.geometry_channels))

        if semantic_prior is None:
            semantic_feature = torch.zeros_like(lss_bev)
            semantic_valid = torch.zeros_like(lss_bev[:, :1])
        else:
            semantic_prior = semantic_prior.detach() if self.detach_inputs else semantic_prior
            semantic_feature = self.semantic_encoder(
                self._match_channels(semantic_prior, self.semantic_channels)
            )

        drop_geometry = self.training and torch.rand((), device=lss_bev.device) < self.branch_dropout
        drop_semantic = self.training and torch.rand((), device=lss_bev.device) < self.branch_dropout
        if drop_geometry:
            geom_valid = torch.zeros_like(geom_valid)
        if drop_semantic:
            semantic_valid = torch.zeros_like(semantic_valid)

        logits = self.gate(
            torch.cat([lss_bev, geom_feature, semantic_feature, geom_valid, semantic_valid], dim=1)
        ).view(lss_bev.shape[0], 3, self.bev_channels, *lss_bev.shape[-2:])
        logits = torch.stack(
            [
                logits[:, 0],
                logits[:, 1].masked_fill(geom_valid <= 0, -1e4),
                logits[:, 2].masked_fill(semantic_valid <= 0, -1e4),
            ],
            dim=1,
        )
        gates = torch.softmax(logits, dim=1)

        fused = lss_bev
        if geom_prior is not None and not drop_geometry:
            fused = fused + self.geometry_residual_scale.to(lss_bev.dtype) * gates[:, 1] * geom_feature
        if semantic_prior is not None and not drop_semantic:
            fused = fused + self.semantic_residual_scale.to(lss_bev.dtype) * gates[:, 2] * semantic_feature
        return fused

    def _build_geometry_bev_v2(
        self,
        depth: torch.Tensor,
        confidence: Optional[torch.Tensor],
        image_shapes: Optional[torch.Tensor],
        camera_intrinsics: torch.Tensor,
        camera2lidar: torch.Tensor,
        lidar_aug_matrix: torch.Tensor,
        bev_size: Tuple[int, int],
        cooperating_agents: Optional[int],
    ):
        size = depth.shape[-2:]
        xyz, metric_depth, weights = self._backproject_depth(
            depth,
            confidence,
            image_shapes,
            camera_intrinsics,
            camera2lidar,
            lidar_aug_matrix,
            size,
        )
        x_scale = max(abs(self.xbound[0]), abs(self.xbound[1]))
        y_scale = max(abs(self.ybound[0]), abs(self.ybound[1]))
        z_scale = max(abs(self.zbound[0]), abs(self.zbound[1]))
        geometry = torch.cat(
            [
                (metric_depth / self.max_depth).clamp(0.0, 2.0),
                weights,
                (xyz[:, :, 0:1] / x_scale).clamp(-2.0, 2.0),
                (xyz[:, :, 1:2] / y_scale).clamp(-2.0, 2.0),
                (xyz[:, :, 2:3] / z_scale).clamp(-2.0, 2.0),
                torch.exp(-xyz[:, :, 2:3].abs() / 2.0),
            ],
            dim=2,
        )
        per_camera, support = self._bilinear_splat_per_camera(geometry, xyz, weights, bev_size)
        return self._reduce_agents_with_support(per_camera, support, cooperating_agents)

    def _build_semantic_bev_v2(
        self,
        qwen_features: torch.Tensor,
        depth: torch.Tensor,
        confidence: Optional[torch.Tensor],
        image_shapes: Optional[torch.Tensor],
        camera_intrinsics: torch.Tensor,
        camera2lidar: torch.Tensor,
        lidar_aug_matrix: torch.Tensor,
        bev_size: Tuple[int, int],
        cooperating_agents: Optional[int],
    ):
        size = qwen_features.shape[-2:]
        xyz, _, weights = self._backproject_depth(
            depth,
            confidence,
            image_shapes,
            camera_intrinsics,
            camera2lidar,
            lidar_aug_matrix,
            size,
        )
        semantic = F.normalize(qwen_features.float(), dim=2, eps=1e-6)
        per_camera, support = self._bilinear_splat_per_camera(semantic, xyz, weights, bev_size)
        prior, valid = self._reduce_agents_with_support(per_camera, support, cooperating_agents)
        for _ in range(self.semantic_fill_steps):
            numerator = F.avg_pool2d(prior * valid, 3, stride=1, padding=1)
            denominator = F.avg_pool2d(valid, 3, stride=1, padding=1)
            filled = numerator / denominator.clamp_min(1e-4)
            prior = torch.where(valid > 0, prior, filled)
            valid = F.max_pool2d(valid, 3, stride=1, padding=1)
        return prior, valid

    def _bilinear_splat_per_camera(
        self,
        features: torch.Tensor,
        xyz: torch.Tensor,
        weights: torch.Tensor,
        bev_size: Tuple[int, int],
    ):
        bsz, ncam, channels = features.shape[:3]
        out_h, out_w = bev_size
        total = bsz * ncam
        x = xyz[:, :, 0].reshape(total, -1)
        y = xyz[:, :, 1].reshape(total, -1)
        z = xyz[:, :, 2].reshape(total, -1)
        gx = (x - self.xbound[0]) / self.xbound[2]
        gy = (y - self.ybound[0]) / self.ybound[2]
        x0 = torch.floor(gx).long()
        y0 = torch.floor(gy).long()
        fx = gx - x0.to(gx.dtype)
        fy = gy - y0.to(gy.dtype)
        base_weight = weights.reshape(total, -1)
        source_features = features.reshape(total, channels, -1)
        out = features.new_zeros((total, channels, out_h * out_w))
        normalizer = features.new_zeros((total, 1, out_h * out_w))

        for offset_x, offset_y, interpolation in (
            (0, 0, (1.0 - fx) * (1.0 - fy)),
            (1, 0, fx * (1.0 - fy)),
            (0, 1, (1.0 - fx) * fy),
            (1, 1, fx * fy),
        ):
            xbin = x0 + offset_x
            ybin = y0 + offset_y
            valid = (
                (xbin >= 0)
                & (xbin < out_h)
                & (ybin >= 0)
                & (ybin < out_w)
                & (z >= self.zbound[0])
                & (z <= self.zbound[1])
            )
            splat_weight = base_weight * interpolation * valid.to(base_weight.dtype)
            flat_index = (xbin * out_w + ybin).clamp(0, out_h * out_w - 1)
            out.scatter_add_(
                2,
                flat_index.unsqueeze(1).expand(-1, channels, -1),
                source_features * splat_weight.unsqueeze(1),
            )
            normalizer.scatter_add_(2, flat_index.unsqueeze(1), splat_weight.unsqueeze(1))

        out = out / normalizer.clamp_min(1e-4)
        return (
            out.view(bsz, ncam, channels, out_h, out_w),
            normalizer.view(bsz, ncam, 1, out_h, out_w),
        )

    def _reduce_agents_with_support(
        self,
        per_camera: torch.Tensor,
        support: torch.Tensor,
        cooperating_agents: Optional[int],
    ):
        bsz, ncam = per_camera.shape[:2]
        if ncam < self.num_cams_per_agent:
            weight = support.clamp(0.0, 1.0)
            prior = (per_camera * weight).sum(dim=1) / weight.sum(dim=1).clamp_min(1e-4)
            return prior, weight.sum(dim=1).clamp(0.0, 1.0)

        usable = (ncam // self.num_cams_per_agent) * self.num_cams_per_agent
        agent_count = usable // self.num_cams_per_agent
        camera_features = per_camera[:, :usable].view(
            bsz, agent_count, self.num_cams_per_agent, *per_camera.shape[2:]
        )
        camera_support = support[:, :usable].view(
            bsz, agent_count, self.num_cams_per_agent, *support.shape[2:]
        ).clamp(0.0, 1.0)
        camera_denominator = camera_support.sum(dim=2)
        per_agent = (camera_features * camera_support).sum(dim=2) / camera_denominator.clamp_min(1e-4)

        active = agent_count if cooperating_agents is None else min(cooperating_agents, agent_count)
        agent_weight = camera_denominator[:, :active].clamp(0.0, 1.0)
        prior = (per_agent[:, :active] * agent_weight).sum(dim=1) / agent_weight.sum(dim=1).clamp_min(1e-4)
        valid = agent_weight.sum(dim=1).clamp(0.0, 1.0)
        return prior, valid


class GeometryBEVBranchV3(GeometryBEVBranchV2):
    """Task-decoupled foundation fusion.

    VGGT corrects the LSS feature used by the regression path.  Qwen features
    are returned separately in CenterHead's shared-channel space and are only
    consumed by the heatmap branch.  This prevents semantic priors from
    perturbing metric box regression while still letting them improve center
    confidence and ranking.
    """

    returns_heatmap_feature = True

    def __init__(
        self,
        heatmap_channels: int = 64,
        enable_geometry: bool = True,
        enable_semantic: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.enable_geometry = bool(enable_geometry)
        self.enable_semantic = bool(enable_semantic)
        gate_hidden_channels = self.gate[0].out_channels
        self.geometry_gate = nn.Sequential(
            nn.Conv2d(self.bev_channels * 2 + 1, gate_hidden_channels, 3, padding=1, bias=False),
            nn.GroupNorm(self._group_count(gate_hidden_channels), gate_hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(gate_hidden_channels, self.bev_channels * 2, 1, bias=True),
        )
        nn.init.zeros_(self.geometry_gate[-1].weight)
        with torch.no_grad():
            gate_bias = self.geometry_gate[-1].bias.view(2, self.bev_channels)
            gate_bias[0].fill_(1.0)
            gate_bias[1].fill_(-1.0)

        self.semantic_head_adapter = nn.Conv2d(
            self.bev_channels, heatmap_channels, kernel_size=1, bias=False
        )
        nn.init.normal_(self.semantic_head_adapter.weight, mean=0.0, std=1e-3)
        self.semantic_head_scale = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

        # V3 does not use V2's joint three-way gate.  Removing it keeps the
        # optimizer and checkpoints honest about which parameters participate.
        del self.gate

    def forward(
        self,
        lss_bev: torch.Tensor,
        img: Optional[torch.Tensor] = None,
        vggt_bev: Optional[torch.Tensor] = None,
        vggt_depth: Optional[torch.Tensor] = None,
        vggt_points: Optional[torch.Tensor] = None,
        vggt_conf: Optional[torch.Tensor] = None,
        vggt_image_shapes: Optional[torch.Tensor] = None,
        qwen_features: Optional[torch.Tensor] = None,
        qwen_image_shapes: Optional[torch.Tensor] = None,
        qwen_vehicle_prior: Optional[torch.Tensor] = None,
        qwen_lss_bev: Optional[torch.Tensor] = None,
        camera_intrinsics: Optional[torch.Tensor] = None,
        camera2lidar: Optional[torch.Tensor] = None,
        lidar_aug_matrix: Optional[torch.Tensor] = None,
        cooperating_agents: Optional[int] = None,
    ):
        if vggt_depth is None:
            if self.require_vggt_cache:
                raise FileNotFoundError("VGGT cache was required but vggt_depth is absent from this batch")
            return lss_bev, None
        if camera_intrinsics is None or camera2lidar is None or lidar_aug_matrix is None:
            raise ValueError("VGGT BEV projection requires camera calibration and lidar augmentation")

        geom_prior, geom_valid = self._build_geometry_bev_v2(
            vggt_depth,
            vggt_conf,
            vggt_image_shapes,
            camera_intrinsics,
            camera2lidar,
            lidar_aug_matrix,
            lss_bev.shape[-2:],
            cooperating_agents,
        )
        geom_prior = geom_prior.detach() if self.detach_inputs else geom_prior
        geom_feature = self.geometry_encoder(
            self._match_channels(geom_prior, self.geometry_channels)
        )

        drop_geometry = (
            not self.enable_geometry
            or (self.training and torch.rand((), device=lss_bev.device) < self.branch_dropout)
        )
        if drop_geometry:
            geom_valid = torch.zeros_like(geom_valid)
        geometry_logits = self.geometry_gate(
            torch.cat([lss_bev, geom_feature, geom_valid], dim=1)
        ).view(lss_bev.shape[0], 2, self.bev_channels, *lss_bev.shape[-2:])
        geometry_logits = torch.stack(
            [
                geometry_logits[:, 0],
                geometry_logits[:, 1].masked_fill(geom_valid <= 0, -1e4),
            ],
            dim=1,
        )
        geometry_weight = torch.softmax(geometry_logits, dim=1)[:, 1]
        fused = lss_bev
        if not drop_geometry:
            fused = fused + (
                self.geometry_residual_scale.to(lss_bev.dtype)
                * geometry_weight
                * geom_feature
            )

        semantic_head_feature = None
        if self.use_qwen and self.enable_semantic:
            if qwen_features is None:
                if self.require_qwen_cache:
                    raise FileNotFoundError("Qwen cache was required but qwen_features is absent from this batch")
            else:
                semantic_prior, semantic_valid = self._build_semantic_bev_v2(
                    qwen_features,
                    vggt_depth,
                    vggt_conf,
                    qwen_image_shapes,
                    camera_intrinsics,
                    camera2lidar,
                    lidar_aug_matrix,
                    lss_bev.shape[-2:],
                    cooperating_agents,
                )
                semantic_prior = semantic_prior.detach() if self.detach_inputs else semantic_prior
                semantic_feature = self.semantic_encoder(
                    self._match_channels(semantic_prior, self.semantic_channels)
                )
                drop_semantic = (
                    self.training
                    and torch.rand((), device=lss_bev.device) < self.branch_dropout
                )
                if not drop_semantic:
                    semantic_head_feature = (
                        self.semantic_head_scale.to(lss_bev.dtype)
                        * self.semantic_head_adapter(semantic_feature)
                        * semantic_valid
                    )
        return fused, semantic_head_feature


class GeometryBEVBranchV4(GeometryBEVBranch):
    """V1 VGGT geometry plus a car-specific Qwen heatmap prior.

    The metric feature path is intentionally identical to V1 with Qwen
    disabled.  A separately supervised Qwen vehicle probability map is
    projected with VGGT depth and calibration, then used only by CenterHead's
    classification heatmap.  It never enters box regression features.
    """

    returns_heatmap_prior = True

    def __init__(
        self,
        vehicle_hidden_channels: int = 32,
        require_vehicle_prior: bool = True,
        **kwargs,
    ) -> None:
        kwargs = dict(kwargs)
        kwargs["use_qwen"] = False
        kwargs["require_qwen_cache"] = False
        super().__init__(**kwargs)
        self.require_vehicle_prior = bool(require_vehicle_prior)
        self.vehicle_prior_adapter = nn.Sequential(
            nn.Conv2d(2, vehicle_hidden_channels, 3, padding=1, bias=False),
            nn.GroupNorm(self._group_count(vehicle_hidden_channels), vehicle_hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(vehicle_hidden_channels, vehicle_hidden_channels, 3, padding=1, bias=False),
            nn.GroupNorm(self._group_count(vehicle_hidden_channels), vehicle_hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(vehicle_hidden_channels, 1, 1, bias=True),
        )
        nn.init.zeros_(self.vehicle_prior_adapter[-1].weight)
        nn.init.constant_(self.vehicle_prior_adapter[-1].bias, -2.19)
        # Zero preserves the exact V1+VGGT prediction when a V1 checkpoint is
        # loaded.  The auxiliary heatmap loss first trains the adapter, after
        # which the detection loss can learn how strongly to use its logits.
        self.vehicle_main_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    @staticmethod
    def _group_count(channels: int) -> int:
        for groups in (8, 4, 2, 1):
            if channels % groups == 0:
                return groups
        return 1

    def forward(
        self,
        lss_bev: torch.Tensor,
        img: Optional[torch.Tensor] = None,
        vggt_bev: Optional[torch.Tensor] = None,
        vggt_depth: Optional[torch.Tensor] = None,
        vggt_points: Optional[torch.Tensor] = None,
        vggt_conf: Optional[torch.Tensor] = None,
        vggt_image_shapes: Optional[torch.Tensor] = None,
        qwen_features: Optional[torch.Tensor] = None,
        qwen_image_shapes: Optional[torch.Tensor] = None,
        qwen_vehicle_prior: Optional[torch.Tensor] = None,
        qwen_lss_bev: Optional[torch.Tensor] = None,
        camera_intrinsics: Optional[torch.Tensor] = None,
        camera2lidar: Optional[torch.Tensor] = None,
        lidar_aug_matrix: Optional[torch.Tensor] = None,
        cooperating_agents: Optional[int] = None,
    ):
        fused = super().forward(
            lss_bev,
            img=img,
            vggt_bev=vggt_bev,
            vggt_depth=vggt_depth,
            vggt_points=vggt_points,
            vggt_conf=vggt_conf,
            vggt_image_shapes=vggt_image_shapes,
            qwen_features=None,
            qwen_image_shapes=None,
            camera_intrinsics=camera_intrinsics,
            camera2lidar=camera2lidar,
            lidar_aug_matrix=lidar_aug_matrix,
            cooperating_agents=cooperating_agents,
        )
        if qwen_vehicle_prior is None:
            if self.require_vehicle_prior:
                raise FileNotFoundError(
                    "Qwen vehicle-prior cache was required but qwen_vehicle_prior is absent"
                )
            return fused, None, None
        if vggt_depth is None:
            raise ValueError("Qwen vehicle-prior projection requires VGGT depth")
        if camera_intrinsics is None or camera2lidar is None or lidar_aug_matrix is None:
            raise ValueError("Qwen vehicle-prior projection requires camera calibration")

        size = qwen_vehicle_prior.shape[-2:]
        xyz, _, weights = self._backproject_depth(
            vggt_depth,
            vggt_conf,
            qwen_image_shapes if qwen_image_shapes is not None else vggt_image_shapes,
            camera_intrinsics,
            camera2lidar,
            lidar_aug_matrix,
            size,
        )
        prior = qwen_vehicle_prior.float().clamp(0.0, 1.0)
        per_camera = self._splat_per_camera(prior, xyz, weights, lss_bev.shape[-2:])
        vehicle_bev = self._reduce_agents(per_camera, cooperating_agents)
        support_per_camera = self._splat_per_camera(
            torch.ones_like(prior), xyz, weights, lss_bev.shape[-2:]
        )
        valid = self._reduce_agents(support_per_camera, cooperating_agents).clamp(0.0, 1.0)
        if self.detach_inputs:
            vehicle_bev = vehicle_bev.detach()
            valid = valid.detach()

        auxiliary_logits = self.vehicle_prior_adapter(torch.cat([vehicle_bev, valid], dim=1))
        residual_logits = (
            self.vehicle_main_scale.to(auxiliary_logits.dtype)
            * auxiliary_logits
            * valid
        )
        heatmap_prior = {
            "residual": residual_logits,
            "auxiliary": auxiliary_logits,
            "valid": valid,
        }
        return fused, None, heatmap_prior


class GeometryBEVBranchV5(GeometryBEVBranch):
    """V1 VGGT geometry plus Qwen semantics projected by learned LSS depth."""

    uses_lss_vehicle_prior = True
    qwen_prior_key = "qwen_vehicle_prior"

    def __init__(
        self,
        vehicle_hidden_channels: int = 32,
        require_vehicle_prior: bool = True,
        **kwargs,
    ) -> None:
        kwargs = dict(kwargs)
        kwargs["use_qwen"] = False
        kwargs["require_qwen_cache"] = False
        super().__init__(**kwargs)
        self.require_vehicle_prior = bool(require_vehicle_prior)
        self.vehicle_prior_adapter = nn.Sequential(
            nn.GroupNorm(self._group_count(self.bev_channels), self.bev_channels),
            nn.Conv2d(self.bev_channels, vehicle_hidden_channels, 3, padding=1, bias=False),
            nn.GroupNorm(self._group_count(vehicle_hidden_channels), vehicle_hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(vehicle_hidden_channels, vehicle_hidden_channels, 3, padding=1, bias=False),
            nn.GroupNorm(self._group_count(vehicle_hidden_channels), vehicle_hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(vehicle_hidden_channels, 1, 1, bias=True),
        )
        nn.init.zeros_(self.vehicle_prior_adapter[-1].weight)
        nn.init.constant_(self.vehicle_prior_adapter[-1].bias, -2.19)
        self.vehicle_main_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    @staticmethod
    def _group_count(channels: int) -> int:
        for groups in (8, 4, 2, 1):
            if channels % groups == 0:
                return groups
        return 1

    def forward(
        self,
        lss_bev: torch.Tensor,
        img: Optional[torch.Tensor] = None,
        vggt_bev: Optional[torch.Tensor] = None,
        vggt_depth: Optional[torch.Tensor] = None,
        vggt_points: Optional[torch.Tensor] = None,
        vggt_conf: Optional[torch.Tensor] = None,
        vggt_image_shapes: Optional[torch.Tensor] = None,
        qwen_features: Optional[torch.Tensor] = None,
        qwen_image_shapes: Optional[torch.Tensor] = None,
        qwen_vehicle_prior: Optional[torch.Tensor] = None,
        qwen_3d_prior: Optional[torch.Tensor] = None,
        qwen_lss_bev: Optional[torch.Tensor] = None,
        camera_intrinsics: Optional[torch.Tensor] = None,
        camera2lidar: Optional[torch.Tensor] = None,
        lidar_aug_matrix: Optional[torch.Tensor] = None,
        cooperating_agents: Optional[int] = None,
    ):
        fused = super().forward(
            lss_bev,
            img=img,
            vggt_bev=vggt_bev,
            vggt_depth=vggt_depth,
            vggt_points=vggt_points,
            vggt_conf=vggt_conf,
            vggt_image_shapes=vggt_image_shapes,
            qwen_features=None,
            qwen_image_shapes=None,
            camera_intrinsics=camera_intrinsics,
            camera2lidar=camera2lidar,
            lidar_aug_matrix=lidar_aug_matrix,
            cooperating_agents=cooperating_agents,
        )
        if qwen_lss_bev is None:
            if self.require_vehicle_prior:
                raise FileNotFoundError("Qwen LSS vehicle BEV was required but is absent")
            return fused, None, None
        if qwen_lss_bev.shape[-2:] != lss_bev.shape[-2:]:
            qwen_lss_bev = F.interpolate(
                qwen_lss_bev, lss_bev.shape[-2:], mode="bilinear", align_corners=False
            )
        qwen_lss_bev = qwen_lss_bev.detach() if self.detach_inputs else qwen_lss_bev
        valid = (qwen_lss_bev.abs().sum(dim=1, keepdim=True) > 0).to(qwen_lss_bev.dtype)
        auxiliary_logits = self.vehicle_prior_adapter(qwen_lss_bev)
        residual_logits = self.vehicle_main_scale.to(auxiliary_logits.dtype) * auxiliary_logits * valid
        return fused, None, {
            "residual": residual_logits,
            "auxiliary": auxiliary_logits,
            "valid": valid,
        }

    @staticmethod
    def compose_image_prior(prior: torch.Tensor) -> torch.Tensor:
        if prior.shape[2] != 1:
            raise ValueError("V5 expects a one-channel Qwen vehicle prior")
        return prior.clamp(0.0, 1.0)


class GeometryBEVBranchV6(GeometryBEVBranchV5):
    """V1 VGGT path with a 3D-center and visibility-aware Qwen residual.

    Channel 0 is the projected 3D-center probability. Channels 1 and 2 are
    visible and occluded probabilities.  The state ratio downweights an
    occluded camera while preserving a small contribution for objects that are
    visible only through context; clear views therefore dominate multi-camera
    LSS aggregation.
    """

    qwen_prior_key = "qwen_3d_prior"

    @staticmethod
    def compose_image_prior(prior: torch.Tensor) -> torch.Tensor:
        if prior.shape[2] != 3:
            raise ValueError("V6 expects [center, visible, occluded] Qwen channels")
        center = prior[:, :, 0:1].clamp(0.0, 1.0)
        visible = prior[:, :, 1:2].clamp(0.0, 1.0)
        occluded = prior[:, :, 2:3].clamp(0.0, 1.0)
        visible_ratio = visible / (visible + occluded + 1e-4)
        reliability = 0.15 + 0.85 * visible_ratio
        return center * reliability


class GeometryBEVBranchV7(GeometryBEVBranchV5):
    """Project Qwen 3D-center evidence directly onto the vehicle-height plane."""

    uses_lss_vehicle_prior = False
    qwen_prior_key = "qwen_3d_hybrid_prior"

    def __init__(
        self,
        vehicle_hidden_channels: int = 32,
        require_vehicle_prior: bool = True,
        center_plane_z: float = 0.75,
        projection_size: Tuple[int, int] = (56, 100),
        **kwargs,
    ) -> None:
        super().__init__(
            vehicle_hidden_channels=vehicle_hidden_channels,
            require_vehicle_prior=require_vehicle_prior,
            **kwargs,
        )
        self.center_plane_z = float(center_plane_z)
        self.projection_size = tuple(projection_size)
        self.vehicle_prior_adapter = nn.Sequential(
            nn.GroupNorm(1, 3),
            nn.Conv2d(3, vehicle_hidden_channels, 3, padding=1, bias=False),
            nn.GroupNorm(self._group_count(vehicle_hidden_channels), vehicle_hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(vehicle_hidden_channels, vehicle_hidden_channels, 3, padding=1, bias=False),
            nn.GroupNorm(self._group_count(vehicle_hidden_channels), vehicle_hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(vehicle_hidden_channels, 1, 1, bias=True),
        )
        nn.init.zeros_(self.vehicle_prior_adapter[-1].weight)
        nn.init.constant_(self.vehicle_prior_adapter[-1].bias, -2.19)
        self.vehicle_main_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def _project_center_prior(
        self,
        prior: torch.Tensor,
        image_shapes: Optional[torch.Tensor],
        camera_intrinsics: torch.Tensor,
        camera2lidar: torch.Tensor,
        lidar_aug_matrix: torch.Tensor,
        bev_size: Tuple[int, int],
        cooperating_agents: Optional[int],
    ) -> torch.Tensor:
        prior = self._resize_maps(prior, self.projection_size).float().clamp(0.0, 1.0)
        if prior.shape[2] != 3:
            raise ValueError("V7 expects [center, visible, occluded] Qwen channels")
        bsz, ncam, _, height, width = prior.shape
        source_hw = self._source_hw(image_shapes, bsz, ncam, prior.device, prior.dtype)
        source_h = source_hw[..., 0].view(bsz, ncam, 1, 1)
        source_w = source_hw[..., 1].view(bsz, ncam, 1, 1)
        yy = (torch.arange(height, device=prior.device, dtype=prior.dtype) + 0.5).view(
            1, 1, height, 1
        )
        xx = (torch.arange(width, device=prior.device, dtype=prior.dtype) + 0.5).view(
            1, 1, 1, width
        )
        uu = xx / float(width) * source_w
        vv = yy / float(height) * source_h
        ones = torch.ones_like(uu + vv)
        pixels = torch.stack([uu.expand_as(ones), vv.expand_as(ones), ones], dim=-1)
        intrins = camera_intrinsics[..., :3, :3].float()
        rays_cv = torch.matmul(
            torch.linalg.inv(intrins).view(bsz, ncam, 1, 1, 3, 3),
            pixels.unsqueeze(-1),
        ).squeeze(-1)
        rays_camera = torch.stack(
            [rays_cv[..., 2], rays_cv[..., 0], -rays_cv[..., 1]], dim=-1
        )
        rotation = camera2lidar[..., :3, :3].float()
        translation = camera2lidar[..., :3, 3].float()
        rays_lidar = torch.matmul(
            rotation.view(bsz, ncam, 1, 1, 3, 3), rays_camera.unsqueeze(-1)
        ).squeeze(-1)
        ray_z = rays_lidar[..., 2]
        distance = (
            self.center_plane_z - translation[..., 2].view(bsz, ncam, 1, 1)
        ) / ray_z.clamp(max=-1e-4)
        valid = (ray_z < -1e-4) & (distance > 0.0) & (distance < self.max_depth * 2.0)
        xyz = rays_lidar * distance.unsqueeze(-1) + translation.view(
            bsz, ncam, 1, 1, 3
        )
        aug_rot = lidar_aug_matrix[..., :3, :3].float()
        aug_trans = lidar_aug_matrix[..., :3, 3].float()
        xyz = torch.matmul(
            aug_rot.view(bsz, 1, 1, 1, 3, 3), xyz.unsqueeze(-1)
        ).squeeze(-1)
        xyz = xyz + aug_trans.view(bsz, 1, 1, 1, 3)
        xyz = xyz.permute(0, 1, 4, 2, 3).contiguous()

        center = prior[:, :, 0:1]
        visible = prior[:, :, 1:2]
        occluded = prior[:, :, 2:3]
        visible_ratio = visible / (visible + occluded + 1e-4)
        reliable_center = center * (0.10 + 0.90 * visible_ratio)
        features = torch.cat([reliable_center, center, visible_ratio * center], dim=2)
        weights = valid.unsqueeze(2).to(prior.dtype)
        per_camera = self._splat_per_camera(features, xyz, weights, bev_size)
        return self._reduce_agents(per_camera, cooperating_agents)

    def forward(
        self,
        lss_bev: torch.Tensor,
        img: Optional[torch.Tensor] = None,
        vggt_bev: Optional[torch.Tensor] = None,
        vggt_depth: Optional[torch.Tensor] = None,
        vggt_points: Optional[torch.Tensor] = None,
        vggt_conf: Optional[torch.Tensor] = None,
        vggt_image_shapes: Optional[torch.Tensor] = None,
        qwen_features: Optional[torch.Tensor] = None,
        qwen_image_shapes: Optional[torch.Tensor] = None,
        qwen_vehicle_prior: Optional[torch.Tensor] = None,
        qwen_lss_bev: Optional[torch.Tensor] = None,
        qwen_3d_prior: Optional[torch.Tensor] = None,
        camera_intrinsics: Optional[torch.Tensor] = None,
        camera2lidar: Optional[torch.Tensor] = None,
        lidar_aug_matrix: Optional[torch.Tensor] = None,
        cooperating_agents: Optional[int] = None,
    ):
        fused = GeometryBEVBranch.forward(
            self,
            lss_bev,
            img=img,
            vggt_bev=vggt_bev,
            vggt_depth=vggt_depth,
            vggt_points=vggt_points,
            vggt_conf=vggt_conf,
            vggt_image_shapes=vggt_image_shapes,
            qwen_features=None,
            qwen_image_shapes=None,
            camera_intrinsics=camera_intrinsics,
            camera2lidar=camera2lidar,
            lidar_aug_matrix=lidar_aug_matrix,
            cooperating_agents=cooperating_agents,
        )
        if qwen_3d_prior is None:
            if self.require_vehicle_prior:
                raise FileNotFoundError("Qwen 3D center prior was required but is absent")
            return fused, None, None
        if camera_intrinsics is None or camera2lidar is None or lidar_aug_matrix is None:
            raise ValueError("V7 ground projection requires camera calibration")
        bev_prior = self._project_center_prior(
            qwen_3d_prior,
            qwen_image_shapes,
            camera_intrinsics,
            camera2lidar,
            lidar_aug_matrix,
            lss_bev.shape[-2:],
            cooperating_agents,
        )
        bev_prior = bev_prior.detach() if self.detach_inputs else bev_prior
        auxiliary_logits = self.vehicle_prior_adapter(bev_prior)
        valid = (bev_prior[:, 0:1] > 1e-4).to(auxiliary_logits.dtype)
        residual_logits = self.vehicle_main_scale.to(auxiliary_logits.dtype) * auxiliary_logits * valid
        return fused, None, {
            "residual": residual_logits,
            "auxiliary": auxiliary_logits,
            "valid": valid,
            # CenterHead's independent recovery head consumes this tensor
            # directly and does not depend on baseline detector proposals.
            "recovery_feature": bev_prior,
            "recovery_evidence": bev_prior[:, 0:1],
        }


class GeometryBEVBranchV8(GeometryBEVBranchV7):
    """Qwen-gated heatmap and center-offset residuals on frozen V1 features."""

    def __init__(self, vehicle_hidden_channels: int = 48, **kwargs) -> None:
        super().__init__(vehicle_hidden_channels=vehicle_hidden_channels, **kwargs)
        adapter_channels = self.bev_channels + 3
        self.vehicle_prior_adapter = nn.Sequential(
            nn.GroupNorm(self._group_count(adapter_channels), adapter_channels),
            nn.Conv2d(
                adapter_channels,
                vehicle_hidden_channels,
                3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(self._group_count(vehicle_hidden_channels), vehicle_hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                vehicle_hidden_channels,
                vehicle_hidden_channels,
                3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(self._group_count(vehicle_hidden_channels), vehicle_hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(vehicle_hidden_channels, 3, 1, bias=True),
        )
        nn.init.zeros_(self.vehicle_prior_adapter[-1].weight)
        with torch.no_grad():
            self.vehicle_prior_adapter[-1].bias.copy_(
                torch.tensor([-2.19, 0.0, 0.0], dtype=torch.float32)
            )
        self.vehicle_main_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.vehicle_reg_scale = nn.Parameter(torch.tensor(0.01, dtype=torch.float32))

    def forward(
        self,
        lss_bev: torch.Tensor,
        img: Optional[torch.Tensor] = None,
        vggt_bev: Optional[torch.Tensor] = None,
        vggt_depth: Optional[torch.Tensor] = None,
        vggt_points: Optional[torch.Tensor] = None,
        vggt_conf: Optional[torch.Tensor] = None,
        vggt_image_shapes: Optional[torch.Tensor] = None,
        qwen_features: Optional[torch.Tensor] = None,
        qwen_image_shapes: Optional[torch.Tensor] = None,
        qwen_vehicle_prior: Optional[torch.Tensor] = None,
        qwen_lss_bev: Optional[torch.Tensor] = None,
        qwen_3d_prior: Optional[torch.Tensor] = None,
        camera_intrinsics: Optional[torch.Tensor] = None,
        camera2lidar: Optional[torch.Tensor] = None,
        lidar_aug_matrix: Optional[torch.Tensor] = None,
        cooperating_agents: Optional[int] = None,
    ):
        fused = GeometryBEVBranch.forward(
            self,
            lss_bev,
            img=img,
            vggt_bev=vggt_bev,
            vggt_depth=vggt_depth,
            vggt_points=vggt_points,
            vggt_conf=vggt_conf,
            vggt_image_shapes=vggt_image_shapes,
            qwen_features=None,
            qwen_image_shapes=None,
            camera_intrinsics=camera_intrinsics,
            camera2lidar=camera2lidar,
            lidar_aug_matrix=lidar_aug_matrix,
            cooperating_agents=cooperating_agents,
        )
        if qwen_3d_prior is None:
            if self.require_vehicle_prior:
                raise FileNotFoundError("Qwen hybrid 3D prior was required but is absent")
            return fused, None, None
        bev_prior = self._project_center_prior(
            qwen_3d_prior,
            qwen_image_shapes,
            camera_intrinsics,
            camera2lidar,
            lidar_aug_matrix,
            lss_bev.shape[-2:],
            cooperating_agents,
        )
        fused_input = fused.detach() if self.detach_inputs else fused
        prior_input = bev_prior.detach() if self.detach_inputs else bev_prior
        qwen_gate = prior_input[:, 0:1].clamp(0.0, 1.0)
        dense_gate = F.max_pool2d(qwen_gate, kernel_size=7, stride=1, padding=3)
        adapter_input = torch.cat([fused_input * dense_gate, prior_input], dim=1)
        auxiliary = self.vehicle_prior_adapter(adapter_input)
        valid = (dense_gate > 1e-4).to(auxiliary.dtype)
        heatmap_logits = auxiliary[:, 0:1]
        heatmap_residual = self.vehicle_main_scale.to(auxiliary.dtype) * heatmap_logits * valid
        reg_residual = (
            self.vehicle_reg_scale.to(auxiliary.dtype)
            * torch.tanh(auxiliary[:, 1:3])
            * valid
        )
        return fused, None, {
            "residual": heatmap_residual,
            "auxiliary": heatmap_logits,
            "valid": valid,
            "reg_residual": reg_residual,
            "recovery_feature": prior_input,
            "recovery_evidence": prior_input[:, 0:1],
        }


class GeometryBEVBranchV9(GeometryBEVBranchV2):
    """VGGDrive-style cross-view geometry injection for BEV detection."""

    def __init__(
        self,
        cvge_channels: int = 64,
        cvge_heads: int = 4,
        cvge_grid_size: Tuple[int, int] = (16, 16),
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if cvge_channels % cvge_heads != 0:
            raise ValueError("cvge_channels must be divisible by cvge_heads")
        self.cvge_grid_size = tuple(cvge_grid_size)
        self.cvge_geometry = self._token_adapter(self.geometry_channels, cvge_channels)
        self.cvge_semantic = self._token_adapter(self.semantic_channels, cvge_channels)
        self.cvge_attention = nn.MultiheadAttention(
            cvge_channels, cvge_heads, dropout=0.0, batch_first=True
        )
        self.cvge_norm = nn.LayerNorm(cvge_channels)
        self.cvge_out = nn.Sequential(
            nn.Conv2d(cvge_channels, self.bev_channels, 1, bias=False),
            nn.GroupNorm(self._group_count(self.bev_channels), self.bev_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(self.bev_channels, self.bev_channels, 1, bias=True),
        )
        self.cvge_gate = nn.Sequential(
            nn.Conv2d(self.bev_channels * 2 + 2, self.bev_channels, 1, bias=True),
            nn.Sigmoid(),
        )
        nn.init.zeros_(self.cvge_out[-1].weight)
        nn.init.zeros_(self.cvge_out[-1].bias)
        self.cvge_residual_scale = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

    def _token_adapter(self, in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.GroupNorm(self._group_count(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(
        self,
        lss_bev: torch.Tensor,
        img: Optional[torch.Tensor] = None,
        vggt_bev: Optional[torch.Tensor] = None,
        vggt_depth: Optional[torch.Tensor] = None,
        vggt_points: Optional[torch.Tensor] = None,
        vggt_conf: Optional[torch.Tensor] = None,
        vggt_image_shapes: Optional[torch.Tensor] = None,
        qwen_features: Optional[torch.Tensor] = None,
        qwen_image_shapes: Optional[torch.Tensor] = None,
        qwen_vehicle_prior: Optional[torch.Tensor] = None,
        qwen_lss_bev: Optional[torch.Tensor] = None,
        camera_intrinsics: Optional[torch.Tensor] = None,
        camera2lidar: Optional[torch.Tensor] = None,
        lidar_aug_matrix: Optional[torch.Tensor] = None,
        cooperating_agents: Optional[int] = None,
    ):
        if vggt_depth is None or qwen_features is None:
            missing = "VGGT" if vggt_depth is None else "Qwen"
            raise FileNotFoundError("V9 CVGE requires {} cached features".format(missing))
        if camera_intrinsics is None or camera2lidar is None or lidar_aug_matrix is None:
            raise ValueError("V9 CVGE requires calibrated camera geometry")
        geom_prior, geom_valid = self._build_geometry_bev_v2(
            vggt_depth, vggt_conf, vggt_image_shapes, camera_intrinsics,
            camera2lidar, lidar_aug_matrix, lss_bev.shape[-2:], cooperating_agents,
        )
        semantic_prior, semantic_valid = self._build_semantic_bev_v2(
            qwen_features, vggt_depth, vggt_conf, qwen_image_shapes,
            camera_intrinsics, camera2lidar, lidar_aug_matrix,
            lss_bev.shape[-2:], cooperating_agents,
        )
        geom_prior = geom_prior.detach() if self.detach_inputs else geom_prior
        semantic_prior = semantic_prior.detach() if self.detach_inputs else semantic_prior
        geom_tokens = self.cvge_geometry(self._match_channels(geom_prior, self.geometry_channels))
        qwen_tokens = self.cvge_semantic(self._match_channels(semantic_prior, self.semantic_channels))
        geom_small = F.adaptive_avg_pool2d(geom_tokens, self.cvge_grid_size)
        qwen_small = F.adaptive_avg_pool2d(qwen_tokens, self.cvge_grid_size)
        query = qwen_small.flatten(2).transpose(1, 2)
        geometry = geom_small.flatten(2).transpose(1, 2)
        attended, _ = self.cvge_attention(query, geometry, geometry, need_weights=False)
        attended = self.cvge_norm(attended + query)
        attended = attended.transpose(1, 2).reshape_as(qwen_small)
        attended = F.interpolate(attended, lss_bev.shape[-2:], mode="bilinear", align_corners=False)
        cvge_feature = self.cvge_out(attended)
        support = (geom_valid * semantic_valid).clamp(0.0, 1.0)
        gate = self.cvge_gate(torch.cat([lss_bev, cvge_feature, geom_valid, semantic_valid], dim=1))
        return lss_bev + self.cvge_residual_scale.to(lss_bev.dtype) * gate * support * cvge_feature


class _CrossViewInjectionLayer(nn.Module):
    """One VGGDrive-style 2D-query/3D-key-value injection layer."""

    def __init__(self, channels: int, heads: int) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(channels)
        self.geometry_norm = nn.LayerNorm(channels)
        self.cross_attention = nn.MultiheadAttention(
            channels, heads, dropout=0.0, batch_first=True
        )
        self.output_norm = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Linear(channels * 4, channels),
        )

    def forward(self, visual: torch.Tensor, geometry: torch.Tensor) -> torch.Tensor:
        attended, _ = self.cross_attention(
            self.query_norm(visual),
            self.geometry_norm(geometry),
            self.geometry_norm(geometry),
            need_weights=False,
        )
        visual = visual + attended
        return visual + self.mlp(self.output_norm(visual))


class GeometryBEVBranchV10(GeometryBEVBranchV2):
    """Geometry-grounded generative object queries for UAV3D.

    Frozen Qwen visual tokens query per-camera VGGT geometry at multiple
    independently-parameterized layers, matching VGGDrive's central CVGE
    operation.  A causal object-query decoder then generates a fixed-length
    sequence of 3D car hypotheses.  The hypotheses supervise centers, metric
    boxes and BEV corners directly and provide a zero-initialized positive
    heatmap residual to the original CenterHead.
    """

    returns_heatmap_prior = True
    generates_object_queries = True

    def __init__(
        self,
        query_channels: int = 128,
        query_heads: int = 8,
        injection_layers: int = 3,
        decoder_layers: int = 3,
        num_object_queries: int = 128,
        per_view_grid: Tuple[int, int] = (6, 10),
        lss_grid: Tuple[int, int] = (16, 16),
        query_sigma_cells: float = 2.0,
        max_center_offset: float = 0.08,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        # V10 consumes the calibrated maps as tokens and intentionally leaves
        # the baseline BEV unchanged; V2's dense encoders are not part of this
        # branch and would otherwise become unused trainable parameters.
        del self.geometry_encoder
        del self.semantic_encoder
        del self.gate
        del self.geometry_residual_scale
        del self.semantic_residual_scale
        if query_channels % query_heads != 0:
            raise ValueError("query_channels must be divisible by query_heads")
        self.query_channels = int(query_channels)
        self.num_object_queries = int(num_object_queries)
        self.per_view_grid = tuple(per_view_grid)
        self.lss_grid = tuple(lss_grid)
        self.query_sigma_cells = float(query_sigma_cells)
        self.max_center_offset = float(max_center_offset)

        self.visual_adapter = nn.Sequential(
            nn.Conv2d(self.semantic_channels, query_channels, 1, bias=False),
            nn.GroupNorm(self._group_count(query_channels), query_channels),
            nn.SiLU(inplace=True),
        )
        self.geometry_adapter = nn.Sequential(
            nn.Conv2d(self.geometry_channels, query_channels, 1, bias=False),
            nn.GroupNorm(self._group_count(query_channels), query_channels),
            nn.SiLU(inplace=True),
        )
        self.lss_adapter = nn.Sequential(
            nn.Conv2d(self.bev_channels, query_channels, 1, bias=False),
            nn.GroupNorm(self._group_count(query_channels), query_channels),
            nn.SiLU(inplace=True),
        )
        self.camera_adapter = nn.Sequential(
            nn.Linear(16, query_channels),
            nn.GELU(),
            nn.Linear(query_channels, query_channels),
        )
        self.seed_fusion = nn.Sequential(
            nn.Conv2d(query_channels * 3 + 2, query_channels, 3, padding=1, bias=False),
            nn.GroupNorm(self._group_count(query_channels), query_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(query_channels, query_channels, 3, padding=1, bias=False),
            nn.GroupNorm(self._group_count(query_channels), query_channels),
            nn.SiLU(inplace=True),
        )
        self.seed_heatmap = nn.Conv2d(query_channels, 1, 1, bias=True)
        self.injection = nn.ModuleList(
            [_CrossViewInjectionLayer(query_channels, query_heads) for _ in range(injection_layers)]
        )

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=query_channels,
            nhead=query_heads,
            dim_feedforward=query_channels * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.query_decoder = nn.TransformerDecoder(decoder_layer, decoder_layers)
        self.object_positions = nn.Embedding(num_object_queries, query_channels)
        self.object_head = nn.Linear(query_channels, 1)
        self.center_head = nn.Linear(query_channels, 2)
        self.z_head = nn.Linear(query_channels, 1)
        self.dimension_head = nn.Linear(query_channels, 3)
        self.yaw_head = nn.Linear(query_channels, 2)
        self.query_main_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.default_car_dimensions = (1.8, 4.2, 1.6)
        nn.init.zeros_(self.object_head.weight)
        nn.init.zeros_(self.object_head.bias)
        nn.init.normal_(self.seed_heatmap.weight, mean=0.0, std=1e-3)
        nn.init.constant_(self.seed_heatmap.bias, -2.19)
        nn.init.zeros_(self.center_head.weight)
        nn.init.zeros_(self.center_head.bias)
        nn.init.zeros_(self.z_head.weight)
        nn.init.zeros_(self.z_head.bias)
        nn.init.zeros_(self.dimension_head.weight)
        nn.init.zeros_(self.dimension_head.bias)
        nn.init.zeros_(self.yaw_head.weight)
        with torch.no_grad():
            self.yaw_head.bias.copy_(torch.tensor([0.0, 1.0]))

    @staticmethod
    def _box_corners(
        centers: torch.Tensor, dimensions: torch.Tensor, yaw: torch.Tensor
    ) -> torch.Tensor:
        signs = centers.new_tensor(
            [[0.5, 0.5], [0.5, -0.5], [-0.5, -0.5], [-0.5, 0.5]]
        )
        local = dimensions[..., None, :2] * signs
        cosine = torch.cos(yaw)[..., None]
        sine = torch.sin(yaw)[..., None]
        corner_x = local[..., 0] * cosine - local[..., 1] * sine
        corner_y = local[..., 0] * sine + local[..., 1] * cosine
        return centers[..., None, :] + torch.stack([corner_x, corner_y], dim=-1)

    def _build_cross_view_tokens(
        self,
        qwen_features: torch.Tensor,
        depth: torch.Tensor,
        confidence: Optional[torch.Tensor],
        image_shapes: Optional[torch.Tensor],
        camera_intrinsics: torch.Tensor,
        camera2lidar: torch.Tensor,
        lidar_aug_matrix: torch.Tensor,
        cooperating_agents: Optional[int],
    ):
        active_cameras = qwen_features.shape[1]
        if cooperating_agents is not None:
            active_cameras = min(
                active_cameras, int(cooperating_agents) * self.num_cams_per_agent
            )
        qwen_features = qwen_features[:, :active_cameras].float()
        depth = depth[:, :active_cameras]
        confidence = None if confidence is None else confidence[:, :active_cameras]
        image_shapes = None if image_shapes is None else image_shapes[:, :active_cameras]
        camera_intrinsics = camera_intrinsics[:, :active_cameras]
        camera2lidar = camera2lidar[:, :active_cameras]

        size = qwen_features.shape[-2:]
        xyz, metric_depth, weights = self._backproject_depth(
            depth,
            confidence,
            image_shapes,
            camera_intrinsics,
            camera2lidar,
            lidar_aug_matrix,
            size,
        )
        x_scale = max(abs(self.xbound[0]), abs(self.xbound[1]))
        y_scale = max(abs(self.ybound[0]), abs(self.ybound[1]))
        z_scale = max(abs(self.zbound[0]), abs(self.zbound[1]))
        geometry = torch.cat(
            [
                (metric_depth / self.max_depth).clamp(0.0, 2.0),
                weights,
                (xyz[:, :, 0:1] / x_scale).clamp(-2.0, 2.0),
                (xyz[:, :, 1:2] / y_scale).clamp(-2.0, 2.0),
                (xyz[:, :, 2:3] / z_scale).clamp(-2.0, 2.0),
                torch.exp(-xyz[:, :, 2:3].abs() / 2.0),
            ],
            dim=2,
        )
        if self.detach_inputs:
            qwen_features = qwen_features.detach()
            geometry = geometry.detach()

        batch_size, camera_count = qwen_features.shape[:2]
        visual = self.visual_adapter(
            F.adaptive_avg_pool2d(
                qwen_features.flatten(0, 1), self.per_view_grid
            )
        )
        geom = self.geometry_adapter(
            F.adaptive_avg_pool2d(geometry.flatten(0, 1), self.per_view_grid)
        )
        token_count = self.per_view_grid[0] * self.per_view_grid[1]
        visual = visual.flatten(2).transpose(1, 2).view(
            batch_size, camera_count, token_count, self.query_channels
        )
        geom = geom.flatten(2).transpose(1, 2).view(
            batch_size, camera_count, token_count, self.query_channels
        )
        camera_token = self.camera_adapter(camera2lidar.float().flatten(-2))
        geom = geom.clone()
        geom[:, :, 0] = geom[:, :, 0] + camera_token
        return visual.flatten(1, 2), geom.flatten(1, 2)

    def _decode_queries(
        self,
        memory: torch.Tensor,
        seed_feature: torch.Tensor,
        seed_logits: torch.Tensor,
    ):
        batch_size = memory.shape[0]
        height, width = seed_logits.shape[-2:]
        flat_logits = seed_logits.flatten(2).squeeze(1)
        seed_scores, seed_indices = flat_logits.topk(
            self.num_object_queries, dim=1, sorted=True
        )
        flat_feature = seed_feature.flatten(2).transpose(1, 2)
        gathered = torch.gather(
            flat_feature,
            1,
            seed_indices[..., None].expand(-1, -1, self.query_channels),
        )
        queries = gathered + self.object_positions.weight.unsqueeze(0)
        # UAV3D's CenterHead heatmap uses the first spatial axis for metric x
        # and the second spatial axis for metric y (see get_targets/_topk).
        # Decoding this as a conventional image (row=y, column=x) swaps every
        # generated center and places otherwise-correct Qwen seeds off target.
        seed_x = torch.div(seed_indices, width, rounding_mode="floor").to(
            seed_feature.dtype
        ).add(0.5) / float(height)
        seed_y = (seed_indices % width).to(seed_feature.dtype).add(0.5) / float(width)
        seed_center = torch.stack([seed_x, seed_y], dim=-1)
        causal_mask = torch.triu(
            torch.ones(
                self.num_object_queries,
                self.num_object_queries,
                dtype=torch.bool,
                device=memory.device,
            ),
            diagonal=1,
        )
        decoded = self.query_decoder(queries, memory, tgt_mask=causal_mask)
        object_logits = seed_scores + self.object_head(decoded).squeeze(-1)
        center_unit = (
            seed_center
            + self.max_center_offset * torch.tanh(self.center_head(decoded))
        ).clamp(0.0, 1.0)
        center_x = self.xbound[0] + center_unit[..., 0] * (self.xbound[1] - self.xbound[0])
        center_y = self.ybound[0] + center_unit[..., 1] * (self.ybound[1] - self.ybound[0])
        centers = torch.stack([center_x, center_y], dim=-1)
        z = self.zbound[0] + self.z_head(decoded).sigmoid().squeeze(-1) * (
            self.zbound[1] - self.zbound[0]
        )
        dimensions = decoded.new_tensor(self.default_car_dimensions) * torch.exp(
            self.dimension_head(decoded).clamp(-2.0, 2.0)
        )
        yaw_vector = F.normalize(self.yaw_head(decoded), dim=-1, eps=1e-6)
        yaw = torch.atan2(yaw_vector[..., 0], yaw_vector[..., 1])
        corners = self._box_corners(centers, dimensions, yaw)
        boxes = torch.cat(
            [
                centers,
                z.unsqueeze(-1),
                dimensions,
                yaw.unsqueeze(-1),
                centers.new_zeros((*centers.shape[:-1], 2)),
            ],
            dim=-1,
        )
        return {
            "object_logits": object_logits,
            "boxes": boxes,
            "corners": corners,
            "center_unit": center_unit,
            "yaw_vector": yaw_vector,
            "seed_indices": seed_indices,
            "seed_scores": seed_scores,
        }

    def _render_query_heatmap(
        self, query: dict, bev_size: Tuple[int, int]
    ) -> torch.Tensor:
        height, width = bev_size
        grid_y = (torch.arange(height, device=query["boxes"].device) + 0.5) / float(height)
        grid_x = (torch.arange(width, device=query["boxes"].device) + 0.5) / float(width)
        yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")
        center = query["center_unit"]
        # Keep the rendered residual in the same x-major BEV layout used by
        # CenterHead: tensor rows are metric x and columns are metric y.
        dx = (yy[None, None] - center[..., 0, None, None]) * float(height)
        dy = (xx[None, None] - center[..., 1, None, None]) * float(width)
        gaussian = torch.exp(
            -0.5 * (dx.square() + dy.square()) / (self.query_sigma_cells ** 2)
        )
        probability = (
            query["object_logits"].sigmoid()[..., None, None] * gaussian
        ).amax(dim=1, keepdim=True)
        return probability.clamp(1e-4, 1.0 - 1e-4)

    def forward(
        self,
        lss_bev: torch.Tensor,
        img: Optional[torch.Tensor] = None,
        vggt_bev: Optional[torch.Tensor] = None,
        vggt_depth: Optional[torch.Tensor] = None,
        vggt_points: Optional[torch.Tensor] = None,
        vggt_conf: Optional[torch.Tensor] = None,
        vggt_image_shapes: Optional[torch.Tensor] = None,
        qwen_features: Optional[torch.Tensor] = None,
        qwen_image_shapes: Optional[torch.Tensor] = None,
        qwen_vehicle_prior: Optional[torch.Tensor] = None,
        qwen_lss_bev: Optional[torch.Tensor] = None,
        camera_intrinsics: Optional[torch.Tensor] = None,
        camera2lidar: Optional[torch.Tensor] = None,
        lidar_aug_matrix: Optional[torch.Tensor] = None,
        cooperating_agents: Optional[int] = None,
    ):
        if vggt_depth is None or qwen_features is None:
            missing = "VGGT" if vggt_depth is None else "Qwen"
            raise FileNotFoundError("V10 generative queries require {} cache".format(missing))
        if camera_intrinsics is None or camera2lidar is None or lidar_aug_matrix is None:
            raise ValueError("V10 generative queries require calibrated camera geometry")

        visual, geometry = self._build_cross_view_tokens(
            qwen_features,
            vggt_depth,
            vggt_conf,
            qwen_image_shapes if qwen_image_shapes is not None else vggt_image_shapes,
            camera_intrinsics,
            camera2lidar,
            lidar_aug_matrix,
            cooperating_agents,
        )
        for layer in self.injection:
            visual = layer(visual, geometry)
        lss_input = lss_bev.detach() if self.detach_inputs else lss_bev
        geom_prior, geom_valid = self._build_geometry_bev_v2(
            vggt_depth,
            vggt_conf,
            vggt_image_shapes,
            camera_intrinsics,
            camera2lidar,
            lidar_aug_matrix,
            lss_bev.shape[-2:],
            cooperating_agents,
        )
        semantic_prior, semantic_valid = self._build_semantic_bev_v2(
            qwen_features,
            vggt_depth,
            vggt_conf,
            qwen_image_shapes,
            camera_intrinsics,
            camera2lidar,
            lidar_aug_matrix,
            lss_bev.shape[-2:],
            cooperating_agents,
        )
        if self.detach_inputs:
            geom_prior = geom_prior.detach()
            semantic_prior = semantic_prior.detach()
        seed_feature = self.seed_fusion(
            torch.cat(
                [
                    self.lss_adapter(lss_input),
                    self.geometry_adapter(
                        self._match_channels(geom_prior, self.geometry_channels)
                    ),
                    self.visual_adapter(
                        self._match_channels(semantic_prior, self.semantic_channels)
                    ),
                    geom_valid,
                    semantic_valid,
                ],
                dim=1,
            )
        )
        seed_logits = self.seed_heatmap(seed_feature)
        lss_tokens = F.adaptive_avg_pool2d(
            self.lss_adapter(lss_input), self.lss_grid
        ).flatten(2).transpose(1, 2)
        seed_tokens = F.adaptive_avg_pool2d(
            seed_feature, self.lss_grid
        ).flatten(2).transpose(1, 2)
        query = self._decode_queries(
            torch.cat([visual, lss_tokens, seed_tokens], dim=1),
            seed_feature,
            seed_logits,
        )
        query_probability = self._render_query_heatmap(query, lss_bev.shape[-2:])
        residual = (
            self.query_main_scale.to(query_probability.dtype)
            * 4.0
            * query_probability
        )
        return lss_bev, None, {
            "residual": residual,
            "auxiliary": seed_logits,
            "valid": torch.ones_like(query_probability),
            "generative_query": query,
        }


class GeometryBEVBranchV11(GeometryBEVBranchV10):
    """VGGDrive-style generative corner refinement for CenterHead proposals.

    V10 generated an independent object set and therefore produced many false
    positives before its confidence became calibrated.  V11 keeps UAV3D's
    converged CenterHead as the proposal generator.  Each proposal queries the
    Qwen/VGGT cross-view memory and autoregressively emits eight coordinate
    deltas (four BEV corners).  A separately supervised quality gate decides
    whether the refined box is safe to use at inference.
    """

    refines_centerhead_proposals = True

    def __init__(
        self,
        proposal_count: int = 128,
        detector_channels: int = 256,
        proposal_nms_kernel: int = 5,
        max_corner_delta: float = 3.0,
        max_vertical_delta: float = 1.0,
        **kwargs,
    ) -> None:
        kwargs.pop("num_object_queries", None)
        super().__init__(num_object_queries=proposal_count, **kwargs)
        self.proposal_count = int(proposal_count)
        self.proposal_nms_kernel = int(proposal_nms_kernel)
        self.max_corner_delta = float(max_corner_delta)
        self.max_vertical_delta = float(max_vertical_delta)
        if self.proposal_nms_kernel % 2 != 1:
            raise ValueError("proposal_nms_kernel must be odd")

        # V11 reuses V10's cross-view injection and Transformer decoder, but
        # predicts residual corners around trusted CenterHead proposals.
        del self.object_head
        del self.center_head
        del self.z_head
        del self.dimension_head
        del self.yaw_head
        del self.query_main_scale
        self.detector_adapter = nn.Sequential(
            nn.Conv2d(detector_channels, self.query_channels, 1, bias=False),
            nn.GroupNorm(
                self._group_count(self.query_channels), self.query_channels
            ),
            nn.SiLU(inplace=True),
        )
        self.proposal_box_adapter = nn.Sequential(
            nn.Linear(11, self.query_channels),
            nn.GELU(),
            nn.Linear(self.query_channels, self.query_channels),
        )
        self.corner_positions = nn.Embedding(8, self.query_channels)
        self.previous_coordinate = nn.Linear(1, self.query_channels)
        self.corner_decoder = nn.GRUCell(self.query_channels, self.query_channels)
        self.corner_delta_head = nn.Linear(self.query_channels, 1)
        self.vertical_head = nn.Linear(self.query_channels, 2)
        self.quality_head = nn.Linear(self.query_channels, 1)
        nn.init.zeros_(self.corner_delta_head.weight)
        nn.init.zeros_(self.corner_delta_head.bias)
        nn.init.zeros_(self.vertical_head.weight)
        nn.init.zeros_(self.vertical_head.bias)
        nn.init.zeros_(self.quality_head.weight)
        nn.init.constant_(self.quality_head.bias, -2.0)

    @staticmethod
    def _gather_map(feature: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        flattened = feature.flatten(2).transpose(1, 2)
        return torch.gather(
            flattened,
            1,
            indices[..., None].expand(-1, -1, flattened.shape[-1]),
        )

    def _build_query_context(
        self,
        lss_bev: torch.Tensor,
        vggt_depth: torch.Tensor,
        vggt_conf: Optional[torch.Tensor],
        vggt_image_shapes: Optional[torch.Tensor],
        qwen_features: torch.Tensor,
        qwen_image_shapes: Optional[torch.Tensor],
        camera_intrinsics: torch.Tensor,
        camera2lidar: torch.Tensor,
        lidar_aug_matrix: torch.Tensor,
        cooperating_agents: Optional[int],
    ):
        visual, geometry = self._build_cross_view_tokens(
            qwen_features,
            vggt_depth,
            vggt_conf,
            qwen_image_shapes if qwen_image_shapes is not None else vggt_image_shapes,
            camera_intrinsics,
            camera2lidar,
            lidar_aug_matrix,
            cooperating_agents,
        )
        for layer in self.injection:
            visual = layer(visual, geometry)

        lss_input = lss_bev.detach() if self.detach_inputs else lss_bev
        geom_prior, geom_valid = self._build_geometry_bev_v2(
            vggt_depth,
            vggt_conf,
            vggt_image_shapes,
            camera_intrinsics,
            camera2lidar,
            lidar_aug_matrix,
            lss_bev.shape[-2:],
            cooperating_agents,
        )
        semantic_prior, semantic_valid = self._build_semantic_bev_v2(
            qwen_features,
            vggt_depth,
            vggt_conf,
            qwen_image_shapes,
            camera_intrinsics,
            camera2lidar,
            lidar_aug_matrix,
            lss_bev.shape[-2:],
            cooperating_agents,
        )
        if self.detach_inputs:
            geom_prior = geom_prior.detach()
            semantic_prior = semantic_prior.detach()
        seed_feature = self.seed_fusion(
            torch.cat(
                [
                    self.lss_adapter(lss_input),
                    self.geometry_adapter(
                        self._match_channels(geom_prior, self.geometry_channels)
                    ),
                    self.visual_adapter(
                        self._match_channels(semantic_prior, self.semantic_channels)
                    ),
                    geom_valid,
                    semantic_valid,
                ],
                dim=1,
            )
        )
        seed_logits = self.seed_heatmap(seed_feature)
        lss_tokens = F.adaptive_avg_pool2d(
            self.lss_adapter(lss_input), self.lss_grid
        ).flatten(2).transpose(1, 2)
        seed_tokens = F.adaptive_avg_pool2d(
            seed_feature, self.lss_grid
        ).flatten(2).transpose(1, 2)
        return {
            "memory": torch.cat([visual, lss_tokens, seed_tokens], dim=1),
            "seed_feature": seed_feature,
            "seed_logits": seed_logits,
        }

    def forward(
        self,
        lss_bev: torch.Tensor,
        vggt_depth: Optional[torch.Tensor] = None,
        vggt_conf: Optional[torch.Tensor] = None,
        vggt_image_shapes: Optional[torch.Tensor] = None,
        qwen_features: Optional[torch.Tensor] = None,
        qwen_image_shapes: Optional[torch.Tensor] = None,
        camera_intrinsics: Optional[torch.Tensor] = None,
        camera2lidar: Optional[torch.Tensor] = None,
        lidar_aug_matrix: Optional[torch.Tensor] = None,
        cooperating_agents: Optional[int] = None,
        **kwargs,
    ):
        if vggt_depth is None or qwen_features is None:
            missing = "VGGT" if vggt_depth is None else "Qwen"
            raise FileNotFoundError(
                "V11 proposal refinement requires {} cache".format(missing)
            )
        if camera_intrinsics is None or camera2lidar is None or lidar_aug_matrix is None:
            raise ValueError("V11 proposal refinement requires calibrated cameras")
        context = self._build_query_context(
            lss_bev,
            vggt_depth,
            vggt_conf,
            vggt_image_shapes,
            qwen_features,
            qwen_image_shapes,
            camera_intrinsics,
            camera2lidar,
            lidar_aug_matrix,
            cooperating_agents,
        )
        seed_logits = context["seed_logits"]
        return lss_bev, None, {
            # The converged detector path is exactly unchanged.  V11 affects
            # final boxes only through quality-gated proposal replacement.
            "residual": torch.zeros_like(seed_logits),
            "auxiliary": seed_logits,
            "valid": torch.ones_like(seed_logits),
            "query_context": context,
        }

    def _decode_centerhead_proposals(self, prediction: dict):
        heatmap = prediction["heatmap"].detach().sigmoid()
        pooled = F.max_pool2d(
            heatmap,
            kernel_size=self.proposal_nms_kernel,
            stride=1,
            padding=self.proposal_nms_kernel // 2,
        )
        local_heatmap = heatmap * (heatmap >= pooled).to(heatmap.dtype)
        batch_size, _, height, width = local_heatmap.shape
        count = min(self.proposal_count, height * width)
        # Regression branches are class-agnostic spatial maps.  Reduce the
        # class heatmaps before top-k so indices always address H x W rather
        # than C x H x W.  The old flatten(1) path only worked for one class
        # and produced out-of-range gather indices on Griffin's three classes.
        spatial_heatmap = local_heatmap.max(dim=1).values
        scores, indices = spatial_heatmap.flatten(1).topk(
            count, dim=1, sorted=True
        )
        row_x = torch.div(indices, width, rounding_mode="floor")
        column_y = indices % width

        reg = self._gather_map(prediction["reg"].detach(), indices)
        z = self._gather_map(prediction["height"].detach(), indices).squeeze(-1)
        dimensions = torch.exp(
            self._gather_map(prediction["dim"].detach(), indices)
        )
        rotation = self._gather_map(prediction["rot"].detach(), indices)
        yaw = torch.atan2(rotation[..., 0], rotation[..., 1])
        velocity_map = prediction.get("vel", None)
        if velocity_map is None:
            velocity = dimensions.new_zeros((*dimensions.shape[:2], 2))
        else:
            velocity = self._gather_map(velocity_map.detach(), indices)

        stride_x = (self.xbound[1] - self.xbound[0]) / float(height)
        stride_y = (self.ybound[1] - self.ybound[0]) / float(width)
        center_x = self.xbound[0] + (
            row_x.to(reg.dtype) + reg[..., 0]
        ) * stride_x
        center_y = self.ybound[0] + (
            column_y.to(reg.dtype) + reg[..., 1]
        ) * stride_y
        boxes = torch.cat(
            [
                torch.stack([center_x, center_y, z], dim=-1),
                dimensions,
                yaw.unsqueeze(-1),
                velocity,
            ],
            dim=-1,
        )
        return boxes, scores, indices

    def _autoregressive_corners(
        self, decoded: torch.Tensor, base_corners: torch.Tensor
    ) -> torch.Tensor:
        batch_size, count, channels = decoded.shape
        state = decoded.reshape(batch_size * count, channels)
        previous = decoded.new_zeros((batch_size * count, 1))
        values = []
        for coordinate_id in range(8):
            token = self.corner_positions.weight[coordinate_id].unsqueeze(0)
            token = token + self.previous_coordinate(previous)
            state = self.corner_decoder(token, state)
            previous = self.max_corner_delta * torch.tanh(
                self.corner_delta_head(state)
            )
            values.append(previous)
        deltas = torch.cat(values, dim=-1).view(batch_size, count, 4, 2)
        return base_corners + deltas

    @staticmethod
    def _corners_to_box_geometry(corners: torch.Tensor):
        center = corners.mean(dim=-2)
        x_axis = 0.5 * (
            corners[..., 0, :] + corners[..., 1, :]
            - corners[..., 2, :] - corners[..., 3, :]
        )
        y_axis = 0.5 * (
            corners[..., 0, :] + corners[..., 3, :]
            - corners[..., 1, :] - corners[..., 2, :]
        )
        dimension_x = x_axis.norm(dim=-1).clamp_min(0.2)
        dimension_y = y_axis.norm(dim=-1).clamp_min(0.2)
        yaw = torch.atan2(x_axis[..., 1], x_axis[..., 0])
        return center, dimension_x, dimension_y, yaw

    def refine_predictions(
        self, predictions, detector_feature: torch.Tensor, heatmap_prior: dict
    ):
        context = heatmap_prior.get("query_context", None)
        if context is None:
            raise RuntimeError("V11 query context is absent")
        prediction = predictions[0][0]
        base_boxes, base_scores, indices = self._decode_centerhead_proposals(
            prediction
        )
        detector_query = self._gather_map(
            self.detector_adapter(detector_feature.detach()), indices
        )
        qwen_query = self._gather_map(context["seed_feature"], indices)
        x_unit = (base_boxes[..., 0] - self.xbound[0]) / (
            self.xbound[1] - self.xbound[0]
        )
        y_unit = (base_boxes[..., 1] - self.ybound[0]) / (
            self.ybound[1] - self.ybound[0]
        )
        descriptor = torch.cat(
            [
                x_unit.unsqueeze(-1),
                y_unit.unsqueeze(-1),
                base_boxes[..., 2:3] / max(abs(self.zbound[0]), abs(self.zbound[1])),
                base_boxes[..., 3:6].clamp_min(1e-3).log(),
                torch.sin(base_boxes[..., 6:7]),
                torch.cos(base_boxes[..., 6:7]),
                base_boxes[..., 7:9],
                base_scores.unsqueeze(-1),
            ],
            dim=-1,
        )
        queries = (
            detector_query
            + qwen_query
            + self.proposal_box_adapter(descriptor)
            + self.object_positions.weight[: base_boxes.shape[1]].unsqueeze(0)
        )
        count = queries.shape[1]
        causal_mask = torch.triu(
            torch.ones(count, count, dtype=torch.bool, device=queries.device),
            diagonal=1,
        )
        decoded = self.query_decoder(
            queries, context["memory"], tgt_mask=causal_mask
        )
        base_corners = self._box_corners(
            base_boxes[..., :2], base_boxes[..., 3:6], base_boxes[..., 6]
        )
        corners = self._autoregressive_corners(decoded, base_corners)
        center, dimension_x, dimension_y, yaw = self._corners_to_box_geometry(
            corners
        )
        vertical = self.vertical_head(decoded)
        z = base_boxes[..., 2] + self.max_vertical_delta * torch.tanh(
            vertical[..., 0]
        )
        dimension_z = base_boxes[..., 5] * torch.exp(
            vertical[..., 1].clamp(-0.5, 0.5)
        )
        refined_boxes = torch.cat(
            [
                center,
                z.unsqueeze(-1),
                torch.stack([dimension_x, dimension_y, dimension_z], dim=-1),
                yaw.unsqueeze(-1),
                base_boxes[..., 7:9],
            ],
            dim=-1,
        )
        quality_logits = self.quality_head(decoded).squeeze(-1)
        prediction["generative_query"] = {
            "proposal_refinement": True,
            "object_logits": quality_logits,
            "quality_logits": quality_logits,
            "boxes": refined_boxes,
            "corners": corners,
            "base_boxes": base_boxes,
            "base_corners": base_corners,
            "base_scores": base_scores,
            "seed_indices": indices,
        }
        return predictions


class GeometryBEVBranchV12(GeometryBEVBranchV11):
    """Proposal-aligned Qwen/VGGT grounding with coordinate-token decoding.

    V11 sampled a globally splatted semantic BEV and decoded continuous corner
    offsets.  That discarded the camera pixel associated with each proposal
    and made the so-called autoregressive decoder independent of discrete
    coordinate targets.  V12 projects every CenterHead proposal into every
    active camera, samples the local frozen foundation maps there, and emits
    four BEV corners as eight causally decoded coordinate tokens.
    """

    uses_teacher_forcing = True
    qwen_prior_key = "qwen_3d_hybrid_prior"

    def __init__(
        self,
        coordinate_bins: int = 81,
        coordinate_decoder_layers: int = 2,
        proposal_match_radius: float = 4.0,
        proposal_min_score: float = 0.05,
        view_prior_strength: float = 0.75,
        center_plane_z: float = 0.75,
        max_grounding_shift: float = 3.0,
        require_local_priors: bool = True,
        physics_attention: Optional[dict] = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if coordinate_bins < 3 or coordinate_bins % 2 != 1:
            raise ValueError("coordinate_bins must be an odd integer >= 3")
        self.coordinate_bins = int(coordinate_bins)
        self.coordinate_bos = self.coordinate_bins
        self.proposal_match_radius = float(proposal_match_radius)
        self.proposal_min_score = float(proposal_min_score)
        self.view_prior_strength = float(view_prior_strength)
        self.center_plane_z = float(center_plane_z)
        self.max_grounding_shift = float(max_grounding_shift)
        self.require_local_priors = bool(require_local_priors)
        self.physics_attention = dict(physics_attention or {})

        # Remove V11's continuous GRU decoder.  The replacement below is a
        # real finite coordinate vocabulary with shifted-target supervision.
        del self.corner_positions
        del self.previous_coordinate
        del self.corner_decoder
        del self.corner_delta_head

        # Qwen features, vehicle probability, three visibility channels, four
        # calibrated depth scalars, the local support peak, and a 2D support
        # centroid.  The last three terms make the grounding directional: a
        # center-only sample can classify a proposal but cannot tell which way
        # its box should move.
        local_channels = self.semantic_channels + 11
        self.local_view_adapter = nn.Sequential(
            nn.LayerNorm(local_channels),
            nn.Linear(local_channels, self.query_channels),
            nn.GELU(),
            nn.Linear(self.query_channels, self.query_channels),
        )
        self.local_view_score = nn.Sequential(
            nn.LayerNorm(local_channels),
            nn.Linear(local_channels, self.query_channels // 2),
            nn.GELU(),
            nn.Linear(self.query_channels // 2, 1),
        )
        self.local_fusion = nn.Sequential(
            nn.LayerNorm(self.query_channels * 2),
            nn.Linear(self.query_channels * 2, self.query_channels),
            nn.GELU(),
        )
        self.grounding_adapter = nn.Sequential(
            nn.Linear(4, self.query_channels),
            nn.GELU(),
            nn.Linear(self.query_channels, self.query_channels),
        )
        self.grounding_gate = nn.Linear(self.query_channels, 1)
        nn.init.zeros_(self.grounding_gate.weight)
        nn.init.zeros_(self.grounding_gate.bias)
        self.register_buffer(
            "local_patch_offsets",
            torch.tensor(
                [
                    [-1.0, -1.0],
                    [0.0, -1.0],
                    [1.0, -1.0],
                    [-1.0, 0.0],
                    [0.0, 0.0],
                    [1.0, 0.0],
                    [-1.0, 1.0],
                    [0.0, 1.0],
                    [1.0, 1.0],
                ],
                dtype=torch.float32,
            ),
        )

        self.coordinate_embedding = nn.Embedding(
            self.coordinate_bins + 1, self.query_channels
        )
        self.coordinate_positions = nn.Embedding(8, self.query_channels)
        coordinate_layer = nn.TransformerDecoderLayer(
            d_model=self.query_channels,
            nhead=8,
            dim_feedforward=self.query_channels * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.coordinate_decoder = nn.TransformerDecoder(
            coordinate_layer, int(coordinate_decoder_layers)
        )
        self.coordinate_head = nn.Linear(
            self.query_channels, self.coordinate_bins
        )
        nn.init.zeros_(self.coordinate_head.weight)
        nn.init.zeros_(self.coordinate_head.bias)

    @staticmethod
    def _sample_camera_maps(
        maps: torch.Tensor, grid: torch.Tensor
    ) -> torch.Tensor:
        """Sample [B,N,C,H,W] maps at [B,N,K,2] normalized pixels."""
        batch_size, camera_count, channels, height, width = maps.shape
        proposal_count = grid.shape[2]
        sampled = F.grid_sample(
            maps.float().reshape(batch_size * camera_count, channels, height, width),
            grid.reshape(batch_size * camera_count, proposal_count, 1, 2),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        sampled = sampled[..., 0].view(
            batch_size, camera_count, channels, proposal_count
        )
        return sampled.permute(0, 3, 1, 2).contiguous()

    @staticmethod
    def _sample_camera_patches(
        maps: torch.Tensor, grid: torch.Tensor
    ) -> torch.Tensor:
        """Sample [B,N,C,H,W] at [B,N,K,P,2] patch coordinates."""
        batch_size, camera_count, channels, height, width = maps.shape
        proposal_count, patch_size = grid.shape[2:4]
        sampled = F.grid_sample(
            maps.float().reshape(batch_size * camera_count, channels, height, width),
            grid.reshape(
                batch_size * camera_count, proposal_count, patch_size, 2
            ),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        sampled = sampled.view(
            batch_size,
            camera_count,
            channels,
            proposal_count,
            patch_size,
        )
        return sampled.permute(0, 3, 1, 4, 2).contiguous()

    def _proposal_camera_grid(
        self,
        centers: torch.Tensor,
        image_shapes: Optional[torch.Tensor],
        camera_intrinsics: torch.Tensor,
        camera2lidar: torch.Tensor,
        lidar_aug_matrix: torch.Tensor,
        camera_count: int,
    ):
        """Project augmented-lidar proposal centers to raw camera pixels."""
        batch_size, proposal_count = centers.shape[:2]
        camera_intrinsics = camera_intrinsics[:, :camera_count].float()
        camera2lidar = camera2lidar[:, :camera_count].float()
        source_hw = self._source_hw(
            image_shapes,
            batch_size,
            camera_count,
            centers.device,
            centers.dtype,
        )

        ones = torch.ones_like(centers[..., :1])
        augmented = torch.cat([centers.float(), ones.float()], dim=-1)
        inverse_aug = torch.linalg.inv(lidar_aug_matrix.float())
        original_lidar = torch.matmul(
            inverse_aug[:, None], augmented[:, :, :, None]
        ).squeeze(-1)
        lidar2camera = torch.linalg.inv(camera2lidar)
        camera_carla = torch.matmul(
            lidar2camera[:, :, None], original_lidar[:, None, :, :, None]
        ).squeeze(-1)[..., :3]

        # UAV3D calibration uses CARLA [forward, right, up], whereas camera
        # intrinsics use OpenCV [right, down, forward].
        camera_cv = torch.stack(
            [
                camera_carla[..., 1],
                -camera_carla[..., 2],
                camera_carla[..., 0],
            ],
            dim=-1,
        )
        pixels_h = torch.matmul(
            camera_intrinsics[:, :, None, :3, :3], camera_cv[..., None]
        ).squeeze(-1)
        camera_depth = camera_cv[..., 2]
        pixels = pixels_h[..., :2] / camera_depth[..., None].clamp_min(1e-4)
        source_h = source_hw[..., 0, None]
        source_w = source_hw[..., 1, None]
        grid_x = 2.0 * pixels[..., 0] / source_w - 1.0
        grid_y = 2.0 * pixels[..., 1] / source_h - 1.0
        grid = torch.stack([grid_x, grid_y], dim=-1)
        valid = (
            (camera_depth > 1e-3)
            & (pixels[..., 0] >= 0.0)
            & (pixels[..., 0] < source_w)
            & (pixels[..., 1] >= 0.0)
            & (pixels[..., 1] < source_h)
        )
        return grid, valid, camera_depth

    def _proposal_local_context(
        self,
        base_boxes: torch.Tensor,
        local_inputs: dict,
        cooperating_agents: Optional[int],
    ):
        qwen_features = local_inputs["qwen_features"]
        vggt_depth = local_inputs["vggt_depth"]
        vggt_conf = local_inputs.get("vggt_conf", None)
        qwen_vehicle = local_inputs.get("qwen_vehicle_prior", None)
        qwen_3d = local_inputs.get("qwen_3d_prior", None)
        if self.require_local_priors and (qwen_vehicle is None or qwen_3d is None):
            missing = "vehicle" if qwen_vehicle is None else "3D visibility"
            raise FileNotFoundError("V12 requires the Qwen {} prior".format(missing))

        camera_count = qwen_features.shape[1]
        if cooperating_agents is not None:
            camera_count = min(
                camera_count,
                int(cooperating_agents) * self.num_cams_per_agent,
            )
        qwen_features = qwen_features[:, :camera_count].float()
        vggt_depth = vggt_depth[:, :camera_count]
        vggt_conf = None if vggt_conf is None else vggt_conf[:, :camera_count]
        qwen_vehicle = (
            None if qwen_vehicle is None else qwen_vehicle[:, :camera_count]
        )
        qwen_3d = None if qwen_3d is None else qwen_3d[:, :camera_count]
        image_shapes = local_inputs.get("qwen_image_shapes", None)
        if image_shapes is not None:
            image_shapes = image_shapes[:, :camera_count]
        camera_intrinsics = local_inputs["camera_intrinsics"][:, :camera_count]
        camera2lidar = local_inputs["camera2lidar"][:, :camera_count]
        lidar_aug_matrix = local_inputs["lidar_aug_matrix"]

        grid, valid, camera_depth = self._proposal_camera_grid(
            base_boxes[..., :3],
            image_shapes,
            camera_intrinsics,
            camera2lidar,
            lidar_aug_matrix,
            camera_count,
        )
        patch_offset = self.local_patch_offsets.to(grid.dtype)
        patch_offset = patch_offset.clone()
        patch_offset[:, 0] *= 2.0 / float(qwen_features.shape[-1])
        patch_offset[:, 1] *= 2.0 / float(qwen_features.shape[-2])
        patch_grid = grid.unsqueeze(-2) + patch_offset.view(1, 1, 1, -1, 2)
        patch_valid = valid.permute(0, 2, 1).unsqueeze(-1) & (
            patch_grid.permute(0, 2, 1, 3, 4).abs() <= 1.0
        ).all(dim=-1)

        semantic = self._sample_camera_patches(qwen_features, patch_grid)
        semantic_channels = semantic.shape[-1]
        if semantic_channels > self.semantic_channels:
            semantic = semantic[..., : self.semantic_channels]
        elif semantic_channels < self.semantic_channels:
            semantic = torch.cat(
                [
                    semantic,
                    semantic.new_zeros(
                        *semantic.shape[:-1],
                        self.semantic_channels - semantic_channels,
                    ),
                ],
                dim=-1,
            )

        zeros = semantic.new_zeros(*semantic.shape[:-1], 1)
        vehicle = (
            zeros
            if qwen_vehicle is None
            else self._sample_camera_patches(
                qwen_vehicle.float(), patch_grid
            )[..., :1]
        )
        visibility = (
            semantic.new_zeros(*semantic.shape[:-1], 3)
            if qwen_3d is None
            else self._sample_camera_patches(qwen_3d.float(), patch_grid)[..., :3]
        )

        _, metric_depth, confidence = self._backproject_depth(
            vggt_depth,
            vggt_conf,
            image_shapes,
            camera_intrinsics,
            camera2lidar,
            lidar_aug_matrix,
            qwen_features.shape[-2:],
        )
        sampled_depth = self._sample_camera_patches(
            metric_depth, patch_grid
        )[..., :1]
        sampled_conf = self._sample_camera_patches(
            confidence, patch_grid
        )[..., :1]
        expected_depth = (
            camera_depth.permute(0, 2, 1)
            .unsqueeze(-1)
            .unsqueeze(-1)
            .expand_as(sampled_depth)
        )
        depth_residual = (sampled_depth - expected_depth).abs()
        depth_scalars = torch.cat(
            [
                (sampled_depth / self.max_depth).clamp(0.0, 2.0),
                (expected_depth / self.max_depth).clamp(0.0, 2.0),
                (depth_residual / 10.0).clamp(0.0, 2.0),
                sampled_conf.clamp(0.0, 1.0),
            ],
            dim=-1,
        )
        visible_ratio = visibility[..., 1] / (
            visibility[..., 1] + visibility[..., 2] + 1e-4
        )
        prior_support = (
            0.6 * vehicle[..., 0]
            + 0.4 * visibility[..., 0] * (0.1 + 0.9 * visible_ratio)
        )
        depth_agreement = torch.exp(-depth_residual[..., 0] / 5.0)
        patch_weight = (
            (0.05 + prior_support)
            * (0.25 + sampled_conf[..., 0])
            * (0.25 + depth_agreement)
            * patch_valid.to(prior_support.dtype)
        )
        patch_weight = patch_weight / patch_weight.sum(
            dim=-1, keepdim=True
        ).clamp_min(1e-6)
        semantic = (semantic * patch_weight[..., None]).sum(dim=-2)
        vehicle = (vehicle * patch_weight[..., None]).sum(dim=-2)
        visibility = (visibility * patch_weight[..., None]).sum(dim=-2)
        depth_scalars = (depth_scalars * patch_weight[..., None]).sum(dim=-2)
        support_peak = prior_support.amax(dim=-1, keepdim=True)
        normalized_offsets = self.local_patch_offsets.to(patch_weight.dtype)
        support_centroid = torch.matmul(
            patch_weight, normalized_offsets
        )
        local = torch.cat(
            [
                semantic,
                vehicle,
                visibility,
                depth_scalars,
                support_peak,
                support_centroid,
            ],
            dim=-1,
        )
        if self.detach_inputs:
            local = local.detach()

        view_logits = self.local_view_score(local).squeeze(-1)
        aggregated_support = (
            0.6 * vehicle[..., 0]
            + 0.4 * visibility[..., 0]
            * (
                0.1
                + 0.9
                * visibility[..., 1]
                / (visibility[..., 1] + visibility[..., 2] + 1e-4)
            )
        )
        aggregated_depth_agreement = torch.exp(
            -depth_scalars[..., 2] * 2.0
        )
        view_logits = view_logits + self.view_prior_strength * (
            aggregated_support + aggregated_depth_agreement
        )
        if self.physics_attention.get("enabled", False):
            # Explicit physical reliability prior for cross-view attention.
            # The learned scorer still chooses the useful appearance token,
            # while geometrically contradictory and low-confidence views are
            # continuously down-weighted rather than hard rejected.
            expected_metric = depth_scalars[..., 1] * self.max_depth
            residual_metric = depth_scalars[..., 2] * 10.0
            relative_error = residual_metric / expected_metric.clamp_min(1.0)
            visible_probability = visibility[..., 1] / (
                visibility[..., 1] + visibility[..., 2] + 1e-4
            )
            depth_match = torch.exp(
                -relative_error
                / float(self.physics_attention.get("relative_temperature", 0.08))
            )
            visibility_score = 0.5 * (
                visible_probability.clamp(0.0, 1.0) + depth_match
            )
            confidence_score = depth_scalars[..., 3].clamp(1e-4, 1.0)
            physical_bias = (
                -float(self.physics_attention.get("geometry_weight", 1.0))
                * relative_error.clamp(max=2.0)
                + float(self.physics_attention.get("visibility_weight", 0.35))
                * visibility_score.clamp_min(1e-4).log()
                + float(self.physics_attention.get("confidence_weight", 0.20))
                * confidence_score.log()
            )
            view_logits = view_logits + physical_bias
        proposal_valid = valid.permute(0, 2, 1)
        view_logits = view_logits.masked_fill(~proposal_valid, -1e4)
        view_weights = torch.softmax(view_logits, dim=-1)
        view_weights = view_weights * proposal_valid.to(view_weights.dtype)
        view_weights = view_weights / view_weights.sum(dim=-1, keepdim=True).clamp_min(
            1e-6
        )
        local_tokens = self.local_view_adapter(local)
        aggregated = (local_tokens * view_weights[..., None]).sum(dim=2)
        valid_count = proposal_valid.float().sum(dim=-1)

        # Convert the Qwen patch centroid from normalized image coordinates to
        # a metric lidar point on the expected vehicle-center plane.  This is
        # the missing bridge between 2D grounding and a useful 3D correction.
        patch_grid_by_proposal = patch_grid.permute(0, 2, 1, 3, 4)
        grounded_grid = (
            patch_grid_by_proposal * patch_weight[..., None]
        ).sum(dim=-2)
        source_hw = self._source_hw(
            image_shapes,
            base_boxes.shape[0],
            camera_count,
            base_boxes.device,
            base_boxes.dtype,
        )
        source_h = source_hw[..., 0].unsqueeze(1)
        source_w = source_hw[..., 1].unsqueeze(1)
        pixel_u = 0.5 * (grounded_grid[..., 0] + 1.0) * source_w
        pixel_v = 0.5 * (grounded_grid[..., 1] + 1.0) * source_h
        pixels = torch.stack(
            [pixel_u, pixel_v, torch.ones_like(pixel_u)], dim=-1
        ).permute(0, 2, 1, 3)
        intrinsics = camera_intrinsics[..., :3, :3].float()
        rays_cv = torch.matmul(
            torch.linalg.inv(intrinsics)[:, :, None], pixels[..., None]
        ).squeeze(-1)
        rays_camera = torch.stack(
            [rays_cv[..., 2], rays_cv[..., 0], -rays_cv[..., 1]], dim=-1
        )
        rotation = camera2lidar[..., :3, :3].float()
        translation = camera2lidar[..., :3, 3].float()
        rays_lidar = torch.matmul(
            rotation[:, :, None], rays_camera[..., None]
        ).squeeze(-1)
        ray_z = rays_lidar[..., 2]
        distance = (
            self.center_plane_z - translation[..., 2].unsqueeze(-1)
        ) / ray_z.clamp(max=-1e-4)
        ground_valid = (
            (ray_z < -1e-4)
            & (distance > 0.0)
            & (distance < self.max_depth * 2.0)
        )
        grounded_xyz = rays_lidar * distance[..., None] + translation[:, :, None]
        aug_rotation = lidar_aug_matrix[..., :3, :3].float()
        aug_translation = lidar_aug_matrix[..., :3, 3].float()
        grounded_xyz = torch.matmul(
            aug_rotation[:, None, None], grounded_xyz[..., None]
        ).squeeze(-1) + aug_translation[:, None, None]
        grounded_xyz = grounded_xyz.permute(0, 2, 1, 3)
        ground_valid = ground_valid.permute(0, 2, 1) & proposal_valid
        grounding_weights = view_weights * ground_valid.to(view_weights.dtype)
        grounding_weights = grounding_weights / grounding_weights.sum(
            dim=-1, keepdim=True
        ).clamp_min(1e-6)
        grounded_center = (
            grounded_xyz[..., :2] * grounding_weights[..., None]
        ).sum(dim=2)
        has_grounding = ground_valid.any(dim=-1)
        grounded_center = torch.where(
            has_grounding[..., None], grounded_center, base_boxes[..., :2]
        )
        grounding_offset = grounded_center - base_boxes[..., :2]
        grounding_norm = grounding_offset.norm(dim=-1, keepdim=True)
        grounding_offset = grounding_offset * (
            self.max_grounding_shift
            / grounding_norm.clamp_min(self.max_grounding_shift)
        )
        grounding_descriptor = torch.cat(
            [
                grounding_offset / max(self.max_grounding_shift, 1e-3),
                aggregated_support.mean(dim=-1, keepdim=True),
                ground_valid.float().mean(dim=-1, keepdim=True),
            ],
            dim=-1,
        )
        return (
            aggregated + self.grounding_adapter(grounding_descriptor),
            valid_count,
            view_weights,
            grounding_offset,
            has_grounding,
        )

    def _coordinate_targets(
        self,
        base_boxes: torch.Tensor,
        base_corners: torch.Tensor,
        base_scores: torch.Tensor,
        gt_bboxes_3d,
        gt_labels_3d,
    ):
        batch_size, proposal_count = base_scores.shape
        target_ids = torch.zeros(
            batch_size,
            proposal_count,
            8,
            dtype=torch.long,
            device=base_scores.device,
        )
        target_mask = torch.zeros(
            batch_size,
            proposal_count,
            dtype=torch.bool,
            device=base_scores.device,
        )
        for sample_id in range(batch_size):
            car_mask = gt_labels_3d[sample_id] == 0
            centers = gt_bboxes_3d[sample_id].gravity_center[car_mask]
            raw = gt_bboxes_3d[sample_id].tensor[car_mask]
            if raw.numel() == 0:
                continue
            target_boxes = torch.cat([centers, raw[:, 3:7]], dim=1).to(
                device=base_boxes.device, dtype=base_boxes.dtype
            )
            target_corners = self._box_corners(
                target_boxes[:, :2], target_boxes[:, 3:6], target_boxes[:, 6]
            )
            distances = torch.cdist(
                base_boxes[sample_id, :, :2], target_boxes[:, :2]
            )
            nearest_distance, nearest_target = distances.min(dim=1)
            deltas = (
                target_corners[nearest_target]
                - base_corners[sample_id].detach()
            ).flatten(1)
            positive = (
                (nearest_distance <= self.proposal_match_radius)
                & (base_scores[sample_id] >= self.proposal_min_score)
                & (deltas.abs().amax(dim=-1) <= self.max_corner_delta)
            )
            normalized = (deltas + self.max_corner_delta) / (
                2.0 * self.max_corner_delta
            )
            ids = torch.round(normalized * (self.coordinate_bins - 1)).long()
            target_ids[sample_id] = ids.clamp(0, self.coordinate_bins - 1)
            target_mask[sample_id] = positive
        return target_ids, target_mask

    def _decode_coordinate_tokens(
        self,
        context: torch.Tensor,
        target_ids: Optional[torch.Tensor] = None,
        target_mask: Optional[torch.Tensor] = None,
    ):
        batch_size, proposal_count, channels = context.shape
        flat_context = context.reshape(batch_size * proposal_count, 1, channels)
        positions = self.coordinate_positions.weight.unsqueeze(0)
        causal_mask = torch.triu(
            torch.ones(8, 8, dtype=torch.bool, device=context.device), diagonal=1
        )

        if target_ids is not None and self.training:
            flat_targets = target_ids.reshape(batch_size * proposal_count, 8)
            flat_mask = target_mask.reshape(batch_size * proposal_count, 1)
            inputs = torch.full_like(flat_targets, self.coordinate_bos)
            inputs[:, 1:] = torch.where(
                flat_mask,
                flat_targets[:, :-1],
                torch.full_like(flat_targets[:, :-1], self.coordinate_bos),
            )
            hidden = self.coordinate_decoder(
                self.coordinate_embedding(inputs) + positions,
                flat_context,
                tgt_mask=causal_mask,
            )
            logits = self.coordinate_head(hidden)
        else:
            generated = torch.full(
                (batch_size * proposal_count, 1),
                self.coordinate_bos,
                dtype=torch.long,
                device=context.device,
            )
            steps = []
            hidden = None
            for coordinate_id in range(8):
                token_input = self.coordinate_embedding(generated) + positions[
                    :, : generated.shape[1]
                ]
                hidden = self.coordinate_decoder(
                    token_input, flat_context, tgt_mask=causal_mask[: generated.shape[1], : generated.shape[1]]
                )
                step_logits = self.coordinate_head(hidden[:, -1:])
                steps.append(step_logits)
                if coordinate_id < 7:
                    generated = torch.cat(
                        [generated, step_logits.argmax(dim=-1)], dim=1
                    )
            logits = torch.cat(steps, dim=1)

        probabilities = torch.softmax(logits, dim=-1)
        values = torch.linspace(
            -self.max_corner_delta,
            self.max_corner_delta,
            self.coordinate_bins,
            device=context.device,
            dtype=probabilities.dtype,
        )
        deltas = torch.matmul(probabilities, values)
        return (
            logits.view(batch_size, proposal_count, 8, self.coordinate_bins),
            deltas.view(batch_size, proposal_count, 4, 2),
            hidden.view(batch_size, proposal_count, -1, channels),
        )

    def forward(
        self,
        lss_bev: torch.Tensor,
        vggt_depth: Optional[torch.Tensor] = None,
        vggt_conf: Optional[torch.Tensor] = None,
        vggt_image_shapes: Optional[torch.Tensor] = None,
        qwen_features: Optional[torch.Tensor] = None,
        qwen_image_shapes: Optional[torch.Tensor] = None,
        qwen_vehicle_prior: Optional[torch.Tensor] = None,
        qwen_3d_prior: Optional[torch.Tensor] = None,
        camera_intrinsics: Optional[torch.Tensor] = None,
        camera2lidar: Optional[torch.Tensor] = None,
        lidar_aug_matrix: Optional[torch.Tensor] = None,
        cooperating_agents: Optional[int] = None,
        **kwargs,
    ):
        output = super().forward(
            lss_bev,
            vggt_depth=vggt_depth,
            vggt_conf=vggt_conf,
            vggt_image_shapes=vggt_image_shapes,
            qwen_features=qwen_features,
            qwen_image_shapes=qwen_image_shapes,
            camera_intrinsics=camera_intrinsics,
            camera2lidar=camera2lidar,
            lidar_aug_matrix=lidar_aug_matrix,
            cooperating_agents=cooperating_agents,
        )
        output[2]["query_context"]["local_inputs"] = {
            "qwen_features": qwen_features,
            "qwen_vehicle_prior": qwen_vehicle_prior,
            "qwen_3d_prior": qwen_3d_prior,
            "qwen_image_shapes": qwen_image_shapes,
            "vggt_depth": vggt_depth,
            "vggt_conf": vggt_conf,
            "camera_intrinsics": camera_intrinsics,
            "camera2lidar": camera2lidar,
            "lidar_aug_matrix": lidar_aug_matrix,
        }
        output[2]["query_context"]["cooperating_agents"] = cooperating_agents
        return output

    def refine_predictions(
        self,
        predictions,
        detector_feature: torch.Tensor,
        heatmap_prior: dict,
        gt_bboxes_3d=None,
        gt_labels_3d=None,
    ):
        context = heatmap_prior.get("query_context", None)
        if context is None:
            raise RuntimeError("V12 query context is absent")
        prediction = predictions[0][0]
        base_boxes, base_scores, indices = self._decode_centerhead_proposals(
            prediction
        )
        detector_query = self._gather_map(
            self.detector_adapter(detector_feature.detach()), indices
        )
        (
            local_query,
            valid_view_count,
            view_weights,
            grounding_offset,
            grounding_valid,
        ) = self._proposal_local_context(
            base_boxes,
            context["local_inputs"],
            context.get("cooperating_agents", None),
        )
        x_unit = (base_boxes[..., 0] - self.xbound[0]) / (
            self.xbound[1] - self.xbound[0]
        )
        y_unit = (base_boxes[..., 1] - self.ybound[0]) / (
            self.ybound[1] - self.ybound[0]
        )
        descriptor = torch.cat(
            [
                x_unit.unsqueeze(-1),
                y_unit.unsqueeze(-1),
                base_boxes[..., 2:3]
                / max(abs(self.zbound[0]), abs(self.zbound[1])),
                base_boxes[..., 3:6].clamp_min(1e-3).log(),
                torch.sin(base_boxes[..., 6:7]),
                torch.cos(base_boxes[..., 6:7]),
                base_boxes[..., 7:9],
                base_scores.unsqueeze(-1),
            ],
            dim=-1,
        )
        proposal_query = (
            detector_query
            + self.proposal_box_adapter(descriptor)
            + self.object_positions.weight[: base_boxes.shape[1]].unsqueeze(0)
        )
        proposal_query = proposal_query + self.local_fusion(
            torch.cat([proposal_query, local_query], dim=-1)
        )
        # Proposals are an unordered set, so V11's causal mask across objects
        # is removed.  Causality belongs only to the eight coordinates below.
        decoded = self.query_decoder(proposal_query, context["memory"])
        base_corners = self._box_corners(
            base_boxes[..., :2], base_boxes[..., 3:6], base_boxes[..., 6]
        )
        grounding_scale = torch.tanh(self.grounding_gate(decoded))
        grounding_shift = grounding_scale * grounding_offset
        token_base_corners = base_corners + grounding_shift.unsqueeze(-2)

        target_ids = target_mask = None
        if self.training and gt_bboxes_3d is not None and gt_labels_3d is not None:
            target_ids, target_mask = self._coordinate_targets(
                base_boxes,
                token_base_corners,
                base_scores,
                gt_bboxes_3d,
                gt_labels_3d,
            )
        coordinate_logits, corner_deltas, coordinate_hidden = (
            self._decode_coordinate_tokens(decoded, target_ids, target_mask)
        )
        corners = token_base_corners + corner_deltas
        center, dimension_x, dimension_y, yaw = self._corners_to_box_geometry(
            corners
        )
        refinement_context = decoded + coordinate_hidden.mean(dim=2)
        vertical = self.vertical_head(refinement_context)
        z = base_boxes[..., 2] + self.max_vertical_delta * torch.tanh(
            vertical[..., 0]
        )
        dimension_z = base_boxes[..., 5] * torch.exp(
            vertical[..., 1].clamp(-0.5, 0.5)
        )
        refined_boxes = torch.cat(
            [
                center,
                z.unsqueeze(-1),
                torch.stack([dimension_x, dimension_y, dimension_z], dim=-1),
                yaw.unsqueeze(-1),
                base_boxes[..., 7:9],
            ],
            dim=-1,
        )
        quality_logits = self.quality_head(refinement_context).squeeze(-1)
        prediction["generative_query"] = {
            "proposal_refinement": True,
            "object_logits": quality_logits,
            "quality_logits": quality_logits,
            "boxes": refined_boxes,
            "corners": corners,
            "base_boxes": base_boxes,
            "base_corners": base_corners,
            "base_scores": base_scores,
            "seed_indices": indices,
            "coordinate_logits": coordinate_logits,
            "coordinate_targets": target_ids,
            "coordinate_mask": target_mask,
            "valid_view_count": valid_view_count,
            "view_weights": view_weights,
            "grounding_offset": grounding_offset,
            "grounding_scale": grounding_scale.squeeze(-1),
            "grounding_valid": grounding_valid,
        }
        return predictions


class GeometryBEVBranchV13(GeometryBEVBranchV12):
    """Metric-aligned generative center refinement.

    UAV3D detection AP is computed from center distance.  Generating all four
    BEV corners therefore spends most of the small mini-split supervision on
    dimensions and yaw, while independent corner errors can move an otherwise
    good center.  V13 keeps the CenterHead box geometry and autoregressively
    generates only the x/y center residual after calibrated Qwen grounding.
    """

    center_only_refinement = True
    # The 28x50 map gives materially better metric ray-plane localization than
    # the coarse probe.  Its raw pixel AP is lower, so it is consumed as learned
    # evidence rather than being emitted directly as detections.
    qwen_prior_key = "qwen_3d_hybrid_prior"

    def __init__(
        self,
        projection_size: Tuple[int, int] = (56, 100),
        orientation_refinement: bool = False,
        orientation_max_axis_delta: float = 0.35,
        orientation_flip_threshold: float = 0.75,
        orientation_apply_axis_delta: bool = False,
        orientation_endpoint_context: bool = False,
        orientation_endpoint_ratio: float = 0.35,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.projection_size = tuple(projection_size)
        self.orientation_refinement = bool(orientation_refinement)
        self.orientation_max_axis_delta = float(orientation_max_axis_delta)
        self.orientation_flip_threshold = float(orientation_flip_threshold)
        self.orientation_apply_axis_delta = bool(orientation_apply_axis_delta)
        self.orientation_endpoint_context = bool(orientation_endpoint_context)
        self.orientation_endpoint_ratio = float(orientation_endpoint_ratio)
        if not 0.5 <= self.orientation_flip_threshold < 1.0:
            raise ValueError("orientation_flip_threshold must be in [0.5, 1.0)")
        if self.orientation_max_axis_delta < 0.0:
            raise ValueError("orientation_max_axis_delta must be non-negative")
        if not 0.0 < self.orientation_endpoint_ratio <= 0.5:
            raise ValueError("orientation_endpoint_ratio must be in (0, 0.5]")

        if self.orientation_refinement:
            # The decoded proposal token already contains CenterHead box
            # geometry, local multi-view Qwen semantics, and VGGT depth.  The
            # residual head deliberately predicts axis error and the discrete
            # pi flip separately: aerial cars are close to 180-degree
            # symmetric, while mAOE evaluates directed yaw.
            self.orientation_adapter = nn.Sequential(
                nn.LayerNorm(self.query_channels),
                nn.Linear(self.query_channels, self.query_channels),
                nn.GELU(),
                nn.Linear(self.query_channels, self.query_channels),
                nn.GELU(),
            )
            self.orientation_axis_head = nn.Linear(self.query_channels, 1)
            self.orientation_flip_head = nn.Linear(self.query_channels, 1)

            if self.orientation_endpoint_context:
                # The original local context pools a symmetric patch around
                # each center.  That is useful for localization but destroys
                # the ordered front/rear signal required to resolve a pi yaw
                # ambiguity.  Preserve the order here and let each calibrated
                # camera vote from Qwen appearance plus VGGT geometry.
                endpoint_channels = self.semantic_channels * 3 + 12
                self.orientation_endpoint_view = nn.Sequential(
                    nn.LayerNorm(endpoint_channels),
                    nn.Linear(endpoint_channels, self.query_channels),
                    nn.GELU(),
                    nn.Linear(self.query_channels, self.query_channels),
                    nn.GELU(),
                )
                self.orientation_endpoint_score = nn.Sequential(
                    nn.LayerNorm(endpoint_channels),
                    nn.Linear(endpoint_channels, self.query_channels // 2),
                    nn.GELU(),
                    nn.Linear(self.query_channels // 2, 1),
                )

            # A loaded detector must initially reproduce its old predictions.
            # Stage-two supervision then learns only bounded yaw corrections.
            nn.init.zeros_(self.orientation_axis_head.weight)
            nn.init.zeros_(self.orientation_axis_head.bias)
            nn.init.zeros_(self.orientation_flip_head.weight)
            nn.init.constant_(self.orientation_flip_head.bias, -2.5)
        del self.coordinate_positions
        del self.coordinate_decoder
        del self.coordinate_head

        self.center_token_count = 2
        self.coordinate_positions = nn.Embedding(
            self.center_token_count, self.query_channels
        )
        coordinate_layer = nn.TransformerDecoderLayer(
            d_model=self.query_channels,
            nhead=8,
            dim_feedforward=self.query_channels * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.coordinate_decoder = nn.TransformerDecoder(
            coordinate_layer, 2
        )
        self.coordinate_head = nn.Linear(
            self.query_channels, self.coordinate_bins
        )
        nn.init.zeros_(self.coordinate_head.weight)
        nn.init.zeros_(self.coordinate_head.bias)
        nn.init.constant_(self.grounding_gate.bias, -4.0)

    def orientation_parameters(self):
        """Yield only parameters introduced for directed-yaw refinement."""
        if not self.orientation_refinement:
            return
        for module in (
            self.orientation_adapter,
            self.orientation_axis_head,
            self.orientation_flip_head,
        ):
            yield from module.parameters()
        if self.orientation_endpoint_context:
            yield from self.orientation_endpoint_view.parameters()
            yield from self.orientation_endpoint_score.parameters()

    @staticmethod
    def _fit_semantic_channels(
        feature: torch.Tensor, channels: int
    ) -> torch.Tensor:
        if feature.shape[-1] > channels:
            return feature[..., :channels]
        if feature.shape[-1] < channels:
            return torch.cat(
                [
                    feature,
                    feature.new_zeros(
                        *feature.shape[:-1], channels - feature.shape[-1]
                    ),
                ],
                dim=-1,
            )
        return feature

    def _orientation_endpoint_features(
        self,
        base_boxes: torch.Tensor,
        local_inputs: dict,
        cooperating_agents: Optional[int],
        center_view_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Aggregate ordered front/rear evidence for each CenterHead proposal."""
        qwen_features = local_inputs["qwen_features"]
        vggt_depth = local_inputs["vggt_depth"]
        vggt_conf = local_inputs.get("vggt_conf", None)
        qwen_vehicle = local_inputs.get("qwen_vehicle_prior", None)
        qwen_3d = local_inputs.get("qwen_3d_prior", None)
        if qwen_features is None or vggt_depth is None:
            raise FileNotFoundError(
                "orientation endpoint context requires Qwen and VGGT caches"
            )

        camera_count = qwen_features.shape[1]
        if cooperating_agents is not None:
            camera_count = min(
                camera_count,
                int(cooperating_agents) * self.num_cams_per_agent,
            )
        qwen_features = qwen_features[:, :camera_count].float()
        vggt_depth = vggt_depth[:, :camera_count]
        vggt_conf = None if vggt_conf is None else vggt_conf[:, :camera_count]
        qwen_vehicle = (
            None if qwen_vehicle is None else qwen_vehicle[:, :camera_count].float()
        )
        qwen_3d = None if qwen_3d is None else qwen_3d[:, :camera_count].float()
        image_shapes = local_inputs.get("qwen_image_shapes", None)
        if image_shapes is not None:
            image_shapes = image_shapes[:, :camera_count]
        camera_intrinsics = local_inputs["camera_intrinsics"][:, :camera_count]
        camera2lidar = local_inputs["camera2lidar"][:, :camera_count]
        lidar_aug_matrix = local_inputs["lidar_aug_matrix"]

        # In UAV3D's internal LiDAR box convention the physical vehicle
        # heading is -[sin(yaw), cos(yaw)] and dimension 1 is its length.
        yaw = base_boxes[..., 6]
        heading = torch.stack([-torch.sin(yaw), -torch.cos(yaw)], dim=-1)
        offset = (
            base_boxes[..., 4:5].clamp_min(0.5)
            * self.orientation_endpoint_ratio
            * heading
        )
        front = base_boxes[..., :3].clone()
        rear = base_boxes[..., :3].clone()
        front[..., :2] += offset
        rear[..., :2] -= offset

        front_grid, front_valid, front_expected_depth = self._proposal_camera_grid(
            front,
            image_shapes,
            camera_intrinsics,
            camera2lidar,
            lidar_aug_matrix,
            camera_count,
        )
        rear_grid, rear_valid, rear_expected_depth = self._proposal_camera_grid(
            rear,
            image_shapes,
            camera_intrinsics,
            camera2lidar,
            lidar_aug_matrix,
            camera_count,
        )
        endpoint_valid = (front_valid & rear_valid).permute(0, 2, 1)

        front_semantic = self._sample_camera_maps(qwen_features, front_grid)
        rear_semantic = self._sample_camera_maps(qwen_features, rear_grid)
        front_semantic = self._fit_semantic_channels(
            front_semantic, self.semantic_channels
        )
        rear_semantic = self._fit_semantic_channels(
            rear_semantic, self.semantic_channels
        )

        def sample_optional(maps, grid, channels):
            if maps is None:
                shape = (*grid.shape[:1], grid.shape[2], grid.shape[1], channels)
                return qwen_features.new_zeros(shape)
            return self._sample_camera_maps(maps, grid)[..., :channels]

        front_vehicle = sample_optional(qwen_vehicle, front_grid, 1)
        rear_vehicle = sample_optional(qwen_vehicle, rear_grid, 1)
        front_visibility = sample_optional(qwen_3d, front_grid, 3)
        rear_visibility = sample_optional(qwen_3d, rear_grid, 3)

        _, metric_depth, depth_confidence = self._backproject_depth(
            vggt_depth,
            vggt_conf,
            image_shapes,
            camera_intrinsics,
            camera2lidar,
            lidar_aug_matrix,
            qwen_features.shape[-2:],
        )
        front_depth = self._sample_camera_maps(metric_depth, front_grid)[..., :1]
        rear_depth = self._sample_camera_maps(metric_depth, rear_grid)[..., :1]
        front_conf = self._sample_camera_maps(depth_confidence, front_grid)[..., :1]
        rear_conf = self._sample_camera_maps(depth_confidence, rear_grid)[..., :1]
        expected_front = front_expected_depth.permute(0, 2, 1).unsqueeze(-1)
        expected_rear = rear_expected_depth.permute(0, 2, 1).unsqueeze(-1)
        depth_scale = max(float(self.max_depth), 1.0)

        endpoint = torch.cat(
            [
                front_semantic,
                rear_semantic,
                front_semantic - rear_semantic,
                front_vehicle,
                rear_vehicle,
                front_visibility,
                rear_visibility,
                ((front_depth - expected_front) / depth_scale).clamp(-1.0, 1.0),
                ((rear_depth - expected_rear) / depth_scale).clamp(-1.0, 1.0),
                front_conf.clamp(0.0, 1.0),
                rear_conf.clamp(0.0, 1.0),
            ],
            dim=-1,
        )
        if self.detach_inputs:
            endpoint = endpoint.detach()

        view_logits = self.orientation_endpoint_score(endpoint).squeeze(-1)
        # Reuse the calibrated center-view reliability as a prior while
        # allowing the ordered endpoint evidence to choose a different view.
        center_prior = center_view_weights[:, :, :camera_count].clamp_min(1e-6)
        view_logits = view_logits + center_prior.log()
        view_logits = view_logits.masked_fill(~endpoint_valid, -1e4)
        weights = torch.softmax(view_logits, dim=-1)
        weights = weights * endpoint_valid.to(weights.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        encoded = self.orientation_endpoint_view(endpoint)
        return (encoded * weights.unsqueeze(-1)).sum(dim=2)

    @staticmethod
    def _scatter_orientation_corrections(
        prediction: dict,
        indices: torch.Tensor,
        axis_delta: torch.Tensor,
        flip_logits: torch.Tensor,
        flip_threshold: float,
        apply_axis_delta: bool,
    ) -> None:
        """Apply safe proposal yaw corrections to the dense CenterHead map.

        Center NMS and all non-yaw box channels remain untouched.  Only a
        high-confidence front/back decision may negate the original yaw
        vector, which is exactly a pi rotation.
        """
        rotation = prediction["rot"]
        batch_size, _, height, width = rotation.shape
        flat_rotation = rotation.permute(0, 2, 3, 1).reshape(
            batch_size, height * width, 2
        ).clone()
        selected_rotation = torch.gather(
            flat_rotation,
            1,
            indices.unsqueeze(-1).expand(-1, -1, 2),
        )
        base_yaw = torch.atan2(
            selected_rotation[..., 0], selected_rotation[..., 1]
        )
        if apply_axis_delta:
            base_yaw = base_yaw + axis_delta
        flip = flip_logits.sigmoid() >= float(flip_threshold)
        refined_yaw = base_yaw + flip.to(base_yaw.dtype) * torch.pi
        refined_rotation = torch.stack(
            [torch.sin(refined_yaw), torch.cos(refined_yaw)], dim=-1
        )
        flat_rotation.scatter_(
            1, indices.unsqueeze(-1).expand(-1, -1, 2), refined_rotation
        )
        prediction["rot"] = flat_rotation.reshape(
            batch_size, height, width, 2
        ).permute(0, 3, 1, 2).contiguous()

    def forward(
        self,
        lss_bev: torch.Tensor,
        vggt_depth: Optional[torch.Tensor] = None,
        vggt_conf: Optional[torch.Tensor] = None,
        vggt_image_shapes: Optional[torch.Tensor] = None,
        qwen_features: Optional[torch.Tensor] = None,
        qwen_image_shapes: Optional[torch.Tensor] = None,
        qwen_vehicle_prior: Optional[torch.Tensor] = None,
        qwen_3d_prior: Optional[torch.Tensor] = None,
        camera_intrinsics: Optional[torch.Tensor] = None,
        camera2lidar: Optional[torch.Tensor] = None,
        lidar_aug_matrix: Optional[torch.Tensor] = None,
        cooperating_agents: Optional[int] = None,
        **kwargs,
    ):
        output = super().forward(
            lss_bev,
            vggt_depth=vggt_depth,
            vggt_conf=vggt_conf,
            vggt_image_shapes=vggt_image_shapes,
            qwen_features=qwen_features,
            qwen_image_shapes=qwen_image_shapes,
            qwen_vehicle_prior=qwen_vehicle_prior,
            qwen_3d_prior=qwen_3d_prior,
            camera_intrinsics=camera_intrinsics,
            camera2lidar=camera2lidar,
            lidar_aug_matrix=lidar_aug_matrix,
            cooperating_agents=cooperating_agents,
            **kwargs,
        )
        if qwen_3d_prior is None:
            raise FileNotFoundError("V13 recovery requires the Qwen 3D prior")
        center_bev = GeometryBEVBranchV7._project_center_prior(
            self,
            qwen_3d_prior,
            qwen_image_shapes,
            camera_intrinsics,
            camera2lidar,
            lidar_aug_matrix,
            lss_bev.shape[-2:],
            cooperating_agents,
        )
        if self.detach_inputs:
            center_bev = center_bev.detach()
        context = output[2]["query_context"]
        # The independent recovery detector receives both explicit Qwen
        # grounding and the original image encoder's calibrated BEV context.
        output[2]["recovery_feature"] = torch.cat(
            [center_bev, context["seed_feature"]], dim=1
        )
        output[2]["recovery_evidence"] = center_bev[:, 0:1]
        return output

    def _center_coordinate_targets(
        self,
        base_boxes: torch.Tensor,
        grounded_centers: torch.Tensor,
        base_scores: torch.Tensor,
        gt_bboxes_3d,
        gt_labels_3d,
    ):
        batch_size, proposal_count = base_scores.shape
        target_ids = torch.zeros(
            batch_size,
            proposal_count,
            self.center_token_count,
            dtype=torch.long,
            device=base_scores.device,
        )
        target_mask = torch.zeros(
            batch_size,
            proposal_count,
            dtype=torch.bool,
            device=base_scores.device,
        )
        for sample_id in range(batch_size):
            car_mask = gt_labels_3d[sample_id] == 0
            target_centers = gt_bboxes_3d[sample_id].gravity_center[car_mask, :2]
            if target_centers.numel() == 0:
                continue
            target_centers = target_centers.to(
                device=base_boxes.device, dtype=base_boxes.dtype
            )
            distances = torch.cdist(
                base_boxes[sample_id, :, :2], target_centers
            )
            nearest_distance, nearest_target = distances.min(dim=1)
            residual = (
                target_centers[nearest_target]
                - grounded_centers[sample_id].detach()
            )
            positive = (
                (nearest_distance <= self.proposal_match_radius)
                & (base_scores[sample_id] >= self.proposal_min_score)
                & (residual.abs().amax(dim=-1) <= self.max_corner_delta)
            )
            normalized = (residual + self.max_corner_delta) / (
                2.0 * self.max_corner_delta
            )
            ids = torch.round(normalized * (self.coordinate_bins - 1)).long()
            target_ids[sample_id] = ids.clamp(0, self.coordinate_bins - 1)
            target_mask[sample_id] = positive
        return target_ids, target_mask

    def _decode_center_tokens(
        self,
        context: torch.Tensor,
        target_ids: Optional[torch.Tensor] = None,
        target_mask: Optional[torch.Tensor] = None,
    ):
        batch_size, proposal_count, channels = context.shape
        flat_context = context.reshape(batch_size * proposal_count, 1, channels)
        positions = self.coordinate_positions.weight.unsqueeze(0)
        causal_mask = torch.triu(
            torch.ones(
                self.center_token_count,
                self.center_token_count,
                dtype=torch.bool,
                device=context.device,
            ),
            diagonal=1,
        )

        if target_ids is not None and self.training:
            flat_targets = target_ids.reshape(
                batch_size * proposal_count, self.center_token_count
            )
            flat_mask = target_mask.reshape(batch_size * proposal_count, 1)
            inputs = torch.full_like(flat_targets, self.coordinate_bos)
            inputs[:, 1:] = torch.where(
                flat_mask,
                flat_targets[:, :-1],
                torch.full_like(flat_targets[:, :-1], self.coordinate_bos),
            )
            hidden = self.coordinate_decoder(
                self.coordinate_embedding(inputs) + positions,
                flat_context,
                tgt_mask=causal_mask,
            )
            logits = self.coordinate_head(hidden)
        else:
            generated = torch.full(
                (batch_size * proposal_count, 1),
                self.coordinate_bos,
                dtype=torch.long,
                device=context.device,
            )
            steps = []
            hidden_steps = []
            for coordinate_id in range(self.center_token_count):
                token_input = (
                    self.coordinate_embedding(generated)
                    + positions[:, : generated.shape[1]]
                )
                hidden = self.coordinate_decoder(
                    token_input,
                    flat_context,
                    tgt_mask=causal_mask[
                        : generated.shape[1], : generated.shape[1]
                    ],
                )
                step_hidden = hidden[:, -1:]
                step_logits = self.coordinate_head(step_hidden)
                hidden_steps.append(step_hidden)
                steps.append(step_logits)
                if coordinate_id + 1 < self.center_token_count:
                    generated = torch.cat(
                        [generated, step_logits.argmax(dim=-1)], dim=1
                    )
            logits = torch.cat(steps, dim=1)
            hidden = torch.cat(hidden_steps, dim=1)

        probabilities = torch.softmax(logits, dim=-1)
        token_confidence = probabilities.amax(dim=-1)
        values = torch.linspace(
            -self.max_corner_delta,
            self.max_corner_delta,
            self.coordinate_bins,
            device=context.device,
            dtype=probabilities.dtype,
        )
        residual = torch.matmul(probabilities, values)
        return (
            logits.view(
                batch_size,
                proposal_count,
                self.center_token_count,
                self.coordinate_bins,
            ),
            residual.view(batch_size, proposal_count, self.center_token_count),
            token_confidence.view(
                batch_size, proposal_count, self.center_token_count
            ),
            hidden.view(
                batch_size,
                proposal_count,
                self.center_token_count,
                channels,
            ),
        )

    def refine_predictions(
        self,
        predictions,
        detector_feature: torch.Tensor,
        heatmap_prior: dict,
        gt_bboxes_3d=None,
        gt_labels_3d=None,
    ):
        context = heatmap_prior.get("query_context", None)
        if context is None:
            raise RuntimeError("V13 query context is absent")
        prediction = predictions[0][0]
        base_boxes, base_scores, indices = self._decode_centerhead_proposals(
            prediction
        )
        detector_query = self._gather_map(
            self.detector_adapter(detector_feature.detach()), indices
        )
        (
            local_query,
            valid_view_count,
            view_weights,
            grounding_offset,
            grounding_valid,
        ) = self._proposal_local_context(
            base_boxes,
            context["local_inputs"],
            context.get("cooperating_agents", None),
        )
        x_unit = (base_boxes[..., 0] - self.xbound[0]) / (
            self.xbound[1] - self.xbound[0]
        )
        y_unit = (base_boxes[..., 1] - self.ybound[0]) / (
            self.ybound[1] - self.ybound[0]
        )
        descriptor = torch.cat(
            [
                x_unit.unsqueeze(-1),
                y_unit.unsqueeze(-1),
                base_boxes[..., 2:3]
                / max(abs(self.zbound[0]), abs(self.zbound[1])),
                base_boxes[..., 3:6].clamp_min(1e-3).log(),
                torch.sin(base_boxes[..., 6:7]),
                torch.cos(base_boxes[..., 6:7]),
                base_boxes[..., 7:9],
                base_scores.unsqueeze(-1),
            ],
            dim=-1,
        )
        proposal_query = (
            detector_query
            + self.proposal_box_adapter(descriptor)
            + self.object_positions.weight[: base_boxes.shape[1]].unsqueeze(0)
        )
        proposal_query = proposal_query + self.local_fusion(
            torch.cat([proposal_query, local_query], dim=-1)
        )
        decoded = self.query_decoder(proposal_query, context["memory"])

        orientation = None
        if self.orientation_refinement:
            orientation_input = decoded
            if self.orientation_endpoint_context:
                endpoint_feature = self._orientation_endpoint_features(
                    base_boxes,
                    context["local_inputs"],
                    context.get("cooperating_agents", None),
                    view_weights,
                )
                orientation_input = orientation_input + endpoint_feature
            orientation_feature = self.orientation_adapter(orientation_input)
            axis_delta = self.orientation_max_axis_delta * torch.tanh(
                self.orientation_axis_head(orientation_feature).squeeze(-1)
            )
            flip_logits = self.orientation_flip_head(
                orientation_feature
            ).squeeze(-1)
            orientation = {
                "axis_delta": axis_delta,
                "flip_logits": flip_logits,
                "flip_threshold": self.orientation_flip_threshold,
                "apply_axis_delta": self.orientation_apply_axis_delta,
            }
            if not self.training:
                self._scatter_orientation_corrections(
                    prediction,
                    indices,
                    axis_delta,
                    flip_logits,
                    self.orientation_flip_threshold,
                    self.orientation_apply_axis_delta,
                )

        # The supervised scalar keeps the Qwen ray-intersection candidate
        # bounded and interpretable.  The token decoder learns only the metric
        # residual that calibrated grounding cannot explain.
        grounding_scale = torch.sigmoid(self.grounding_gate(decoded))
        grounded_centers = (
            base_boxes[..., :2] + grounding_scale * grounding_offset
        )
        target_ids = target_mask = None
        if self.training and gt_bboxes_3d is not None and gt_labels_3d is not None:
            target_ids, target_mask = self._center_coordinate_targets(
                base_boxes,
                grounded_centers,
                base_scores,
                gt_bboxes_3d,
                gt_labels_3d,
            )
        (
            coordinate_logits,
            center_residual,
            coordinate_confidence,
            coordinate_hidden,
        ) = (
            self._decode_center_tokens(decoded, target_ids, target_mask)
        )
        refined_boxes = base_boxes.clone()
        refined_boxes[..., :2] = grounded_centers + center_residual
        corners = self._box_corners(
            refined_boxes[..., :2],
            refined_boxes[..., 3:6],
            refined_boxes[..., 6],
        )
        refinement_context = decoded + coordinate_hidden.mean(dim=2)
        quality_logits = self.quality_head(refinement_context).squeeze(-1)
        prediction["generative_query"] = {
            "proposal_refinement": True,
            "center_only_refinement": True,
            "object_logits": quality_logits,
            "quality_logits": quality_logits,
            "boxes": refined_boxes,
            "corners": corners,
            "base_boxes": base_boxes,
            "base_corners": self._box_corners(
                base_boxes[..., :2], base_boxes[..., 3:6], base_boxes[..., 6]
            ),
            "base_scores": base_scores,
            "seed_indices": indices,
            "coordinate_logits": coordinate_logits,
            "coordinate_targets": target_ids,
            "coordinate_mask": target_mask,
            "coordinate_confidence": coordinate_confidence,
            "valid_view_count": valid_view_count,
            "view_weights": view_weights,
            "grounding_offset": grounding_offset,
            "grounding_scale": grounding_scale.squeeze(-1),
            "grounding_valid": grounding_valid,
        }
        if orientation is not None:
            prediction["generative_query"]["orientation_refinement"] = orientation
        return predictions


class GeometryBEVBranchV14(GeometryBEVBranchV13):
    """Depth-grounded Qwen recovery without detector-feature shortcuts.

    V13 concatenated the Qwen plane projection with CenterHead's 128-channel
    seed feature.  The recovery head could therefore learn another copy of the
    frozen detector while largely ignoring Qwen and VGGT.  V14 exposes only
    foundation-model geometry: the calibrated vehicle-height projection, a
    VGGT-depth surface projection, and their agreement.  The independent
    recovery head must consequently learn from Qwen localization and VGGT
    geometry instead of reproducing the baseline feature map.
    """

    def _project_depth_grounded_center_prior(
        self,
        prior: torch.Tensor,
        depth: torch.Tensor,
        confidence: Optional[torch.Tensor],
        depth_image_shapes: Optional[torch.Tensor],
        camera_intrinsics: torch.Tensor,
        camera2lidar: torch.Tensor,
        lidar_aug_matrix: torch.Tensor,
        bev_size: Tuple[int, int],
        cooperating_agents: Optional[int],
    ) -> torch.Tensor:
        prior = self._resize_maps(prior, self.projection_size).float().clamp(0.0, 1.0)
        if prior.shape[2] != 3:
            raise ValueError("V14 expects [center, visible, occluded] Qwen channels")
        xyz, _, depth_weight = self._backproject_depth(
            depth,
            confidence,
            depth_image_shapes,
            camera_intrinsics,
            camera2lidar,
            lidar_aug_matrix,
            self.projection_size,
        )
        center = prior[:, :, 0:1]
        visible = prior[:, :, 1:2]
        occluded = prior[:, :, 2:3]
        visible_ratio = visible / (visible + occluded + 1e-4)
        reliable_center = center * (0.10 + 0.90 * visible_ratio)
        features = torch.cat(
            [reliable_center, center, center * visible_ratio, depth_weight], dim=2
        )
        # A small background floor retains local depth context around a Qwen
        # peak while preventing unrelated image regions from dominating the
        # confidence-weighted BEV average.
        splat_weight = depth_weight * (0.05 + 0.95 * center)
        per_camera = self._splat_per_camera(
            features, xyz, splat_weight, bev_size
        )
        return self._reduce_depth_views(per_camera, cooperating_agents)

    def _reduce_depth_views(
        self,
        per_camera: torch.Tensor,
        cooperating_agents: Optional[int],
    ) -> torch.Tensor:
        """Reduce depth-grounded views; subclasses may add reliability."""
        return self._reduce_agents(per_camera, cooperating_agents)

    def forward(
        self,
        lss_bev: torch.Tensor,
        vggt_depth: Optional[torch.Tensor] = None,
        vggt_conf: Optional[torch.Tensor] = None,
        vggt_image_shapes: Optional[torch.Tensor] = None,
        qwen_3d_prior: Optional[torch.Tensor] = None,
        camera_intrinsics: Optional[torch.Tensor] = None,
        camera2lidar: Optional[torch.Tensor] = None,
        lidar_aug_matrix: Optional[torch.Tensor] = None,
        cooperating_agents: Optional[int] = None,
        **kwargs,
    ):
        output = super().forward(
            lss_bev,
            vggt_depth=vggt_depth,
            vggt_conf=vggt_conf,
            vggt_image_shapes=vggt_image_shapes,
            qwen_3d_prior=qwen_3d_prior,
            camera_intrinsics=camera_intrinsics,
            camera2lidar=camera2lidar,
            lidar_aug_matrix=lidar_aug_matrix,
            cooperating_agents=cooperating_agents,
            **kwargs,
        )
        if vggt_depth is None:
            raise FileNotFoundError("V14 recovery requires cached VGGT depth")
        if qwen_3d_prior is None:
            raise FileNotFoundError("V14 recovery requires the Qwen 3D prior")
        if camera_intrinsics is None or camera2lidar is None or lidar_aug_matrix is None:
            raise ValueError("V14 depth grounding requires camera calibration")

        plane_bev = output[2]["recovery_feature"][:, :3]
        depth_bev = self._project_depth_grounded_center_prior(
            qwen_3d_prior,
            vggt_depth,
            vggt_conf,
            vggt_image_shapes,
            camera_intrinsics,
            camera2lidar,
            lidar_aug_matrix,
            lss_bev.shape[-2:],
            cooperating_agents,
        )
        if self.detach_inputs:
            plane_bev = plane_bev.detach()
            depth_bev = depth_bev.detach()
        agreement = torch.sqrt(
            (plane_bev[:, 0:1] * depth_bev[:, 0:1]).clamp_min(0.0)
        )
        disagreement = (plane_bev[:, 0:1] - depth_bev[:, 0:1]).abs()
        output[2]["recovery_feature"] = torch.cat(
            [plane_bev, depth_bev, agreement, disagreement], dim=1
        )
        output[2]["recovery_evidence"] = torch.maximum(
            agreement, 0.5 * (plane_bev[:, 0:1] + depth_bev[:, 0:1])
        ).clamp(0.0, 1.0)
        return output


class GeometryBEVBranchV15Physics(GeometryBEVBranchV14):
    """Physics-aware Qwen/VGGT recovery with detector context preserved.

    V14 proved that the frozen branches expose complementary geometry, but it
    removed the LSS seed feature and made the small recovery detector relearn
    appearance from sparse priors.  This version keeps the original detector
    context, augments it with plane/depth agreement, and exports metric depth
    plus calibration for box-surface verification in CenterHead.
    """

    def __init__(self, augment_recovery_feature: bool = True, **kwargs) -> None:
        super().__init__(**kwargs)
        self.augment_recovery_feature = bool(augment_recovery_feature)

    def _reduce_depth_views(
        self,
        per_camera: torch.Tensor,
        cooperating_agents: Optional[int],
    ) -> torch.Tensor:
        """Reliability-attend calibrated VGGT/Qwen views in world BEV.

        V14 averaged all cameras, including views with no support at a BEV
        cell.  Here each active camera contributes according to its Qwen
        center/visibility support and VGGT confidence.  Unsupported views are
        masked rather than diluting a valid observation; missing evidence
        still maps to zero and therefore cannot hallucinate a candidate.
        """
        if not self.physics_attention.get("enabled", False):
            return super()._reduce_depth_views(per_camera, cooperating_agents)

        camera_count = per_camera.shape[1]
        if camera_count >= self.num_cams_per_agent:
            agent_count = camera_count // self.num_cams_per_agent
            if cooperating_agents is not None:
                agent_count = min(int(cooperating_agents), agent_count)
            camera_count = agent_count * self.num_cams_per_agent
        selected = per_camera[:, :camera_count]
        support = selected.abs().sum(dim=2, keepdim=True) > 0.0
        center = selected[:, :, 1:2].clamp(0.0, 1.0)
        visible_center = selected[:, :, 2:3].clamp(0.0, 1.0)
        visibility = torch.where(
            center > 1e-4,
            (visible_center / center.clamp_min(1e-4)).clamp(0.0, 1.0),
            torch.zeros_like(center),
        )
        confidence = selected[:, :, 3:4].clamp(0.0, 1.0)
        reliable_center = selected[:, :, 0:1].clamp(0.0, 1.0)
        cfg = self.physics_attention
        logits = (
            float(cfg.get("geometry_weight", 0.50))
            * (0.05 + reliable_center).log()
            + float(cfg.get("visibility_weight", 0.15))
            * (0.05 + visibility).log()
            + float(cfg.get("confidence_weight", 0.10))
            * (0.05 + confidence).log()
        )
        temperature = max(float(cfg.get("view_temperature", 0.5)), 1e-3)
        logits = (logits / temperature).masked_fill(~support, -1e4)
        weights = torch.softmax(logits, dim=1) * support.to(logits.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return (selected * weights).sum(dim=1)

    def forward(
        self,
        lss_bev: torch.Tensor,
        vggt_depth: Optional[torch.Tensor] = None,
        vggt_conf: Optional[torch.Tensor] = None,
        vggt_image_shapes: Optional[torch.Tensor] = None,
        qwen_features: Optional[torch.Tensor] = None,
        qwen_image_shapes: Optional[torch.Tensor] = None,
        qwen_vehicle_prior: Optional[torch.Tensor] = None,
        qwen_3d_prior: Optional[torch.Tensor] = None,
        camera_intrinsics: Optional[torch.Tensor] = None,
        camera2lidar: Optional[torch.Tensor] = None,
        lidar_aug_matrix: Optional[torch.Tensor] = None,
        cooperating_agents: Optional[int] = None,
        **kwargs,
    ):
        # Call V13 directly: V14 deliberately drops the LSS seed feature,
        # whereas the new recovery branch needs both detector appearance and
        # explicit foundation geometry.
        output = GeometryBEVBranchV13.forward(
            self,
            lss_bev,
            vggt_depth=vggt_depth,
            vggt_conf=vggt_conf,
            vggt_image_shapes=vggt_image_shapes,
            qwen_features=qwen_features,
            qwen_image_shapes=qwen_image_shapes,
            qwen_vehicle_prior=qwen_vehicle_prior,
            qwen_3d_prior=qwen_3d_prior,
            camera_intrinsics=camera_intrinsics,
            camera2lidar=camera2lidar,
            lidar_aug_matrix=lidar_aug_matrix,
            cooperating_agents=cooperating_agents,
            **kwargs,
        )
        if vggt_depth is None:
            raise FileNotFoundError("physics recovery requires cached VGGT depth")
        if qwen_3d_prior is None:
            raise FileNotFoundError("physics recovery requires the Qwen 3D prior")
        if camera_intrinsics is None or camera2lidar is None or lidar_aug_matrix is None:
            raise ValueError("physics recovery requires camera calibration")

        recovery_context = output[2]["query_context"]
        v13_feature = output[2]["recovery_feature"]
        plane_bev = v13_feature[:, :3]
        seed_feature = recovery_context["seed_feature"]
        depth_bev = self._project_depth_grounded_center_prior(
            qwen_3d_prior,
            vggt_depth,
            vggt_conf,
            vggt_image_shapes,
            camera_intrinsics,
            camera2lidar,
            lidar_aug_matrix,
            lss_bev.shape[-2:],
            cooperating_agents,
        )
        if self.detach_inputs:
            plane_bev = plane_bev.detach()
            depth_bev = depth_bev.detach()
            seed_feature = seed_feature.detach()
        agreement = torch.sqrt(
            (plane_bev[:, 0:1] * depth_bev[:, 0:1]).clamp_min(0.0)
        )
        disagreement = (plane_bev[:, 0:1] - depth_bev[:, 0:1]).abs()
        if self.augment_recovery_feature:
            output[2]["recovery_feature"] = torch.cat(
                [
                    plane_bev,
                    seed_feature,
                    depth_bev,
                    agreement,
                    disagreement,
                ],
                dim=1,
            )
        else:
            # Compatibility mode permits inference-time verifier ablations on
            # an existing V13/V15 checkpoint without changing head weights.
            output[2]["recovery_feature"] = v13_feature
        output[2]["recovery_evidence"] = torch.maximum(
            agreement, 0.5 * (plane_bev[:, 0:1] + depth_bev[:, 0:1])
        ).clamp(0.0, 1.0)

        camera_count = min(
            vggt_depth.shape[1],
            qwen_3d_prior.shape[1],
            camera_intrinsics.shape[1],
            camera2lidar.shape[1],
        )
        if cooperating_agents is not None:
            camera_count = min(
                camera_count,
                int(cooperating_agents) * self.num_cams_per_agent,
            )
        selected_shapes = (
            qwen_image_shapes
            if qwen_image_shapes is not None
            else vggt_image_shapes
        )
        selected_shapes = self._source_hw(
            selected_shapes,
            lss_bev.shape[0],
            vggt_depth.shape[1],
            lss_bev.device,
            lss_bev.dtype,
        )[:, :camera_count]
        _, metric_depth, depth_confidence = self._backproject_depth(
            vggt_depth[:, :camera_count],
            None if vggt_conf is None else vggt_conf[:, :camera_count],
            selected_shapes,
            camera_intrinsics[:, :camera_count],
            camera2lidar[:, :camera_count],
            lidar_aug_matrix,
            vggt_depth.shape[-2:],
        )
        output[2]["physics_context"] = {
            "metric_depth": metric_depth.detach(),
            "depth_confidence": depth_confidence.detach(),
            "qwen_3d_prior": self._resize_maps(
                qwen_3d_prior[:, :camera_count], metric_depth.shape[-2:]
            ).detach(),
            "image_shapes": selected_shapes.detach(),
            "camera_intrinsics": camera_intrinsics[:, :camera_count].detach(),
            "camera2lidar": camera2lidar[:, :camera_count].detach(),
            "lidar_aug_matrix": lidar_aug_matrix.detach(),
        }
        return output
