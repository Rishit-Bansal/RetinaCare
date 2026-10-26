"""Shared preprocessing, identical in training and serving (CLAUDE.md B4, docs/INTERFACES.md section 2).

Public API::

    from ropnet.preprocess import load_image, preprocess_image, PreprocessResult, fov_mask
    from ropnet.preprocess import augment   # albumentations pipelines (imports torch; not loaded here)
    from ropnet.preprocess import cache     # data/processed/ cache builder

Only light dependencies (numpy, OpenCV) are imported here so serving and multiprocessing workers stay fast.
"""
from ropnet.preprocess.fov import fov_mask, load_preprocess_config
from ropnet.preprocess.pipeline import (
    PreprocessResult,
    bbox_from_mask,
    clahe_lab,
    crop_to_fov,
    green_clahe,
    illumination_correct,
    load_image,
    pad_to_square,
    preprocess_image,
    resize,
    to_rgb_uint8,
    unwarp_image,
    unwarp_length,
    unwarp_points,
    warp_image,
    warp_mask,
    warp_points,
)

__all__ = [
    "PreprocessResult",
    "bbox_from_mask",
    "clahe_lab",
    "crop_to_fov",
    "fov_mask",
    "green_clahe",
    "illumination_correct",
    "load_image",
    "load_preprocess_config",
    "pad_to_square",
    "preprocess_image",
    "resize",
    "to_rgb_uint8",
    "unwarp_image",
    "unwarp_length",
    "unwarp_points",
    "warp_image",
    "warp_mask",
    "warp_points",
]
