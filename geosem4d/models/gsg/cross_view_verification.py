import torch
import torch.nn.functional as F
from torch import nn


class CrossViewDepthConsistencyVerifier(nn.Module):
    """Score recovered boxes with calibrated multi-view center depth.

    A small center patch is used deliberately: a complete projected 3D box
    mixes vehicle surfaces, road, and background in low-resolution VGGT maps.
    Closer observations are treated as possible occluders and down-weighted;
    farther observations remain physical contradictions of occupied space.
    The module is parameter free and consumes only frozen cache tensors.
    """

    def __init__(
        self,
        center_patch_radius=1,
        min_valid_pixels=2,
        depth_error_threshold=0.20,
        confidence_threshold=0.10,
        depth_temperature=0.30,
        semantic_threshold=0.10,
        semantic_floor=0.10,
        visibility_delta=0.75,
        visibility_temperature=1.0,
        beta_depth=1.0,
        beta_support=0.5,
        beta_semantic=0.5,
        min_confidence=0.05,
        **unused,
    ):
        super().__init__()
        self.center_patch_radius = int(center_patch_radius)
        self.min_valid_pixels = int(min_valid_pixels)
        self.depth_error_threshold = float(depth_error_threshold)
        self.confidence_threshold = float(confidence_threshold)
        self.depth_temperature = float(depth_temperature)
        self.semantic_threshold = float(semantic_threshold)
        self.semantic_floor = float(semantic_floor)
        self.visibility_delta = float(visibility_delta)
        self.visibility_temperature = float(visibility_temperature)
        self.beta_depth = float(beta_depth)
        self.beta_support = float(beta_support)
        self.beta_semantic = float(beta_semantic)
        self.min_confidence = float(min_confidence)

        radius = self.center_patch_radius
        self.patch_offsets = torch.tensor(
            [
                [float(x), float(y)]
                for y in range(-radius, radius + 1)
                for x in range(-radius, radius + 1)
            ],
            dtype=torch.float32,
        )

    @staticmethod
    def _sample_maps(maps, grid):
        """Sample [N,C,H,W] maps on [N,M,P,2] normalized coordinates."""
        sampled = F.grid_sample(
            maps.float(),
            grid.float(),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        return sampled.permute(2, 0, 3, 1).contiguous()

    @staticmethod
    def _weighted_median(values, weights):
        sorted_values, order = values.sort(dim=-1)
        sorted_weights = torch.gather(weights, -1, order)
        cumulative = sorted_weights.cumsum(dim=-1)
        midpoint = 0.5 * sorted_weights.sum(dim=-1, keepdim=True)
        median_index = (cumulative >= midpoint).to(torch.int64).argmax(dim=-1)
        return torch.gather(
            sorted_values, -1, median_index.unsqueeze(-1)
        ).squeeze(-1)

    @staticmethod
    def _empty_result(boxes):
        empty = boxes.new_zeros((boxes.shape[0],))
        return {
            "score": empty,
            "depth_score": empty,
            "support_score": empty,
            "relative_depth_error": empty,
            "surface_support": empty,
            "occlusion_compatibility": empty,
            "free_space_conflict": empty,
            "valid_views": empty,
        }

    @torch.no_grad()
    def forward(self, boxes, context, sample_index=0):
        if boxes.shape[0] == 0:
            return self._empty_result(boxes)
        if context is None:
            result = self._empty_result(boxes)
            result["score"] = torch.full_like(result["score"], 0.5)
            return result

        metric_depth = context["metric_depth"][sample_index].float()
        depth_confidence = context["depth_confidence"][sample_index].float()
        camera_intrinsics = context["camera_intrinsics"][sample_index].float()
        camera2lidar = context["camera2lidar"][sample_index].float()
        lidar_aug_matrix = context["lidar_aug_matrix"][sample_index].float()
        image_shapes = context["image_shapes"][sample_index].float()
        qwen_prior = context.get("qwen_3d_prior", None)
        if qwen_prior is not None:
            qwen_prior = qwen_prior[sample_index].float().clamp(0.0, 1.0)

        camera_count = min(
            metric_depth.shape[0],
            depth_confidence.shape[0],
            camera_intrinsics.shape[0],
            camera2lidar.shape[0],
            image_shapes.shape[0],
        )
        if qwen_prior is not None:
            camera_count = min(camera_count, qwen_prior.shape[0])
        if camera_count == 0:
            result = self._empty_result(boxes)
            result["score"] = torch.full_like(result["score"], 0.5)
            return result

        metric_depth = metric_depth[:camera_count]
        depth_confidence = depth_confidence[:camera_count].clamp(0.0, 1.0)
        camera_intrinsics = camera_intrinsics[:camera_count, :3, :3]
        camera2lidar = camera2lidar[:camera_count]
        image_shapes = image_shapes[:camera_count]
        if qwen_prior is not None:
            qwen_prior = qwen_prior[:camera_count]

        centers = torch.cat(
            [boxes[:, :3].float(), torch.ones_like(boxes[:, :1])], dim=-1
        )
        original_lidar = torch.einsum(
            "ij,mj->mi", torch.linalg.inv(lidar_aug_matrix), centers
        )
        camera_carla = torch.einsum(
            "nij,mj->nmi", torch.linalg.inv(camera2lidar), original_lidar
        )[..., :3]
        camera_cv = torch.stack(
            [
                camera_carla[..., 1],
                -camera_carla[..., 2],
                camera_carla[..., 0],
            ],
            dim=-1,
        )
        pixels_h = torch.einsum(
            "nij,nmj->nmi", camera_intrinsics, camera_cv
        )
        expected_depth = camera_cv[..., 2]
        pixels = pixels_h[..., :2] / expected_depth[..., None].clamp_min(1e-4)
        source_h = image_shapes[:, 0, None]
        source_w = image_shapes[:, 1, None]
        center_grid = torch.stack(
            [
                2.0 * pixels[..., 0] / source_w - 1.0,
                2.0 * pixels[..., 1] / source_h - 1.0,
            ],
            dim=-1,
        )
        center_valid = (
            (expected_depth > 1e-3)
            & (center_grid[..., 0].abs() <= 1.0)
            & (center_grid[..., 1].abs() <= 1.0)
        )

        height, width = metric_depth.shape[-2:]
        offsets = self.patch_offsets.to(center_grid)
        offsets = offsets.clone()
        offsets[:, 0] *= 2.0 / float(width)
        offsets[:, 1] *= 2.0 / float(height)
        patch_grid = center_grid.unsqueeze(-2) + offsets.view(1, 1, -1, 2)
        patch_inside = (patch_grid.abs() <= 1.0).all(dim=-1)

        observed_patch = self._sample_maps(metric_depth, patch_grid)[..., 0]
        confidence_patch = self._sample_maps(
            depth_confidence, patch_grid
        )[..., 0].clamp(0.0, 1.0)
        patch_valid = (
            patch_inside.permute(1, 0, 2)
            & (observed_patch > 1e-3)
            & (confidence_patch >= self.min_confidence)
        )
        patch_weights = confidence_patch * patch_valid.to(confidence_patch.dtype)
        observed_depth = self._weighted_median(observed_patch, patch_weights)
        view_confidence = patch_weights.sum(dim=-1) / patch_valid.sum(
            dim=-1
        ).clamp_min(1)

        expected_depth = expected_depth.permute(1, 0)
        view_valid = (
            center_valid.permute(1, 0)
            & (patch_valid.sum(dim=-1) >= self.min_valid_pixels)
        )
        residual = observed_depth - expected_depth
        relative_error = residual.abs() / expected_depth.clamp_min(1.0)
        geometric_visibility = torch.sigmoid(
            (residual + self.visibility_delta) / self.visibility_temperature
        )

        if qwen_prior is None:
            vlm_visibility = torch.full_like(relative_error, 0.5)
            semantic_support = torch.full_like(relative_error, 0.5)
        else:
            qwen_patch = self._sample_maps(qwen_prior, patch_grid)
            qwen_weight = patch_valid.to(qwen_patch.dtype)
            qwen_mean = (qwen_patch * qwen_weight[..., None]).sum(dim=-2) / (
                qwen_weight.sum(dim=-1, keepdim=True).clamp_min(1.0)
            )
            denominator = qwen_mean[..., 1] + qwen_mean[..., 2]
            vlm_visibility = torch.where(
                denominator > 1e-4,
                qwen_mean[..., 1] / denominator.clamp_min(1e-4),
                torch.full_like(denominator, 0.5),
            )
            semantic_support = qwen_mean[..., 0]

        # Positive residual means the observed surface is behind the proposed
        # center: the proposal occupies measured free space and is physically
        # contradictory.  A negative residual can simply be an occluder, so it
        # must not receive the same penalty as an absolute depth error.
        view_weight = view_confidence * view_valid.to(view_confidence.dtype)
        weight_sum = view_weight.sum(dim=-1)
        free_space_error = residual.clamp_min(0.0) / expected_depth.clamp_min(1.0)
        mean_free_space_error = (view_weight * free_space_error).sum(dim=-1) / (
            weight_sum.clamp_min(1e-4)
        )
        depth_score = torch.exp(
            -mean_free_space_error / max(self.depth_temperature, 1e-4)
        )

        supported = (
            (relative_error < self.depth_error_threshold)
            & (view_confidence > self.confidence_threshold)
            & (semantic_support > self.semantic_threshold)
            & view_valid
        )
        valid_count = view_valid.sum(dim=-1)
        # A matching surface is positive evidence.  A nearer surface is only
        # compatible occlusion and contributes at most neutral support.  A
        # farther surface contributes no support and is already penalized by
        # ``depth_score`` above.  VLM visibility softly resolves ambiguous
        # near-surface observations without creating a hard semantic gate.
        occlusion_probability = (1.0 - geometric_visibility) * (
            0.5 + 0.5 * (1.0 - vlm_visibility)
        )
        per_view_support = torch.maximum(
            supported.to(view_confidence.dtype),
            0.5 * occlusion_probability,
        )
        support_score = (view_weight * per_view_support).sum(dim=-1) / (
            weight_sum.clamp_min(1e-4)
        )
        masked_semantic = semantic_support.masked_fill(~view_valid, -1.0)
        semantic_topk = min(3, masked_semantic.shape[-1])
        selected_semantic = torch.topk(
            masked_semantic, semantic_topk, dim=-1
        ).values
        selected_valid = selected_semantic >= 0.0
        semantic_score = selected_semantic.clamp_min(0.0).sum(dim=-1) / (
            selected_valid.sum(dim=-1).clamp_min(1)
        )
        semantic_factor = self.semantic_floor + (
            1.0 - self.semantic_floor
        ) * semantic_score.clamp(0.0, 1.0)
        score = (
            depth_score.pow(self.beta_depth)
            * support_score.clamp_min(1e-4).pow(self.beta_support)
            * semantic_factor.pow(self.beta_semantic)
        )
        score = torch.where(
            valid_count > 0, score, torch.full_like(score, 0.5)
        )

        occlusion = torch.where(
            view_valid,
            (1.0 - geometric_visibility) * view_confidence,
            torch.zeros_like(view_confidence),
        ).sum(dim=-1) / valid_count.clamp_min(1)
        free_space = torch.where(
            view_valid,
            residual.clamp_min(0.0) / expected_depth.clamp_min(1.0),
            torch.zeros_like(relative_error),
        ).sum(dim=-1) / valid_count.clamp_min(1)
        return {
            "score": score.clamp(0.0, 1.0),
            "depth_score": depth_score.clamp(0.0, 1.0),
            "support_score": support_score.clamp(0.0, 1.0),
            "relative_depth_error": (
                (view_weight * relative_error).sum(dim=-1)
                / weight_sum.clamp_min(1e-4)
            ),
            "surface_support": semantic_score,
            "occlusion_compatibility": occlusion,
            "free_space_conflict": free_space,
            "valid_views": valid_count.to(score.dtype),
        }


# Keep the first development name import-compatible with saved configs.
SurfaceDepthConsistencyVerifier = CrossViewDepthConsistencyVerifier
