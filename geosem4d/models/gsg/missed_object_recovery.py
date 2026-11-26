"""Independent semantic-grounded miss-recovery head and metric quality output."""
import copy

from torch import nn

class QwenRecoveryHead(nn.Module):
    """Independent CenterPoint head for Qwen-grounded candidate recovery."""

    def __init__(
        self,
        feature_channels,
        hidden_channels,
        heads,
        num_cls,
        predict_quality=False,
        physics_feature_channels=0,
    ):
        super().__init__()
        self.feature_channels = int(feature_channels)
        self.physics_feature_channels = int(physics_feature_channels)
        groups = 8 if hidden_channels % 8 == 0 else 1
        self.adapter = nn.Sequential(
            nn.Conv2d(
                self.feature_channels,
                hidden_channels,
                3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(groups, hidden_channels),
            nn.SiLU(inplace=True),
        )
        self.physics_adapter = None
        if self.physics_feature_channels > 0:
            self.physics_adapter = nn.Conv2d(
                self.physics_feature_channels,
                hidden_channels,
                3,
                padding=1,
                bias=False,
            )
            nn.init.zeros_(self.physics_adapter.weight)
        recovery_heads = copy.deepcopy(heads)
        recovery_heads.update(heatmap=(num_cls, 2))
        if predict_quality:
            recovery_heads.update(quality=(1, 2))
        # Load the registry at construction time, after defining this head.
        from mmdet3d.models import builder

        self.head = builder.build_head(
            dict(
                type="SeparateHead",
                in_channels=hidden_channels,
                heads=recovery_heads,
                head_conv=hidden_channels,
                final_kernel=3,
                init_bias=-2.19,
            )
        )
        nn.init.constant_(self.head.heatmap[-1].bias, -2.19)
        if predict_quality:
            nn.init.constant_(self.head.quality[-1].bias, -2.19)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        # Legacy V19 configs appended physical channels directly to V15's
        # [Qwen plane, LSS seed] tensor. Keep those checkpoints loadable; the
        # current model uses a separate zero-initialized residual adapter.
        key = prefix + "adapter.0.weight"
        source = state_dict.get(key, None)
        target = self.adapter[0].weight
        if (
            source is not None
            and source.ndim == target.ndim
            and source.shape[0] == target.shape[0]
            and source.shape[2:] == target.shape[2:]
            and source.shape[1] < target.shape[1]
        ):
            expanded = target.detach().new_zeros(target.shape)
            expanded[:, : source.shape[1]] = source.to(expanded)
            state_dict[key] = expanded
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def init_weights(self):
        # Propagate the CenterPoint heatmap prior for this plain nn.Module.
        self.head.init_weights()
        nn.init.constant_(self.head.heatmap[-1].bias, -2.19)
        if hasattr(self.head, "quality"):
            nn.init.constant_(self.head.quality[-1].bias, -2.19)

    def forward(self, feature):
        expected_channels = self.feature_channels + self.physics_feature_channels
        if feature.shape[1] != expected_channels:
            raise ValueError(
                "recovery feature has {} channels, expected {} base + {} physics".format(
                    feature.shape[1],
                    self.feature_channels,
                    self.physics_feature_channels,
                )
            )
        adapted = self.adapter(feature[:, : self.feature_channels])
        if self.physics_adapter is not None:
            adapted = adapted + self.physics_adapter(
                feature[:, self.feature_channels :]
            )
        return self.head(adapted)
