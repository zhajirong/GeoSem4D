"""Hierarchical detector configuration."""

def load_config(path):
    from mmcv import Config
    from torchpack.utils.config import configs
    from mmdet3d.utils import recursive_eval

    configs.load(str(path), recursive=True)
    return Config(recursive_eval(configs), filename=str(path))
