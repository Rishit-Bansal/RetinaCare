"""Training / evaluation augmentation (CLAUDE.md B4.6) with albumentations 2.x, plus tensor conversion.

Images in, images out: the pipelines operate on preprocessed uint8 images (``PreprocessResult.image``) and do
not normalise; :func:`to_tensor` converts to an ImageNet-normalised ``float32 CxHxW`` tensor.

* ``severity_train_aug(size)`` / ``severity_eval_aug(size)`` -> ``albumentations.Compose``;
  call as ``aug(image=img)["image"]``.
* ``seg_train_aug(size, crop=None)`` / ``seg_eval_aug(size)`` -> :class:`SegAug`; call as
  ``aug(image=rgb, green=g, mask=m, ignore=ig, fov=f)`` (all but ``image`` optional). Geometric transforms are
  applied identically to every input (linear interpolation for image / green, nearest for masks); photometric
  transforms only touch the RGB image. ``crop`` enables random ``crop x crop`` patches for patch training.

Strength comes from ``configs/preprocess.yaml`` (``augment.severity`` / ``augment.seg``).
"""
from __future__ import annotations

from typing import Any

import albumentations as A
import cv2
import numpy as np
import torch

from ropnet.preprocess.fov import load_preprocess_config

__all__ = [
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "SegAug",
    "normalize_image",
    "seg_eval_aug",
    "seg_train_aug",
    "severity_eval_aug",
    "severity_train_aug",
    "to_tensor",
]

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

_DEFAULT_STRENGTH: dict[str, Any] = {
    "hflip_p": 0.5, "vflip_p": 0.5, "affine_p": 0.8, "rotate_deg": 25, "scale": [0.85, 1.15], "translate": 0.05,
    "brightness": 0.2, "contrast": 0.2, "brightness_contrast_p": 0.5, "gamma": [80, 120], "gamma_p": 0.3,
    "hue_shift": 5, "sat_shift": 10, "val_shift": 0, "hue_p": 0.3, "rgb_shift": 10, "rgb_shift_p": 0.3,
    "blur_limit": [3, 5], "blur_p": 0.15, "jpeg_quality": [50, 100], "jpeg_p": 0.3,
}


def _strength(kind: str, overrides: dict[str, Any] | None) -> dict[str, Any]:
    cfg = load_preprocess_config().get("augment", {}) or {}
    s = {**_DEFAULT_STRENGTH, **(cfg.get(kind) or {})}
    if overrides:
        s.update(overrides)
    return s


def _geometric(s: dict[str, Any]) -> list[A.BasicTransform]:
    return [
        A.HorizontalFlip(p=float(s["hflip_p"])),
        A.VerticalFlip(p=float(s["vflip_p"])),
        A.Affine(scale=tuple(float(v) for v in s["scale"]),
                 translate_percent=(-float(s["translate"]), float(s["translate"])),
                 rotate=(-float(s["rotate_deg"]), float(s["rotate_deg"])),
                 interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST,
                 border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0, p=float(s["affine_p"])),
    ]


def _photometric(s: dict[str, Any]) -> list[A.BasicTransform]:
    bl = [int(v) for v in s["blur_limit"]]
    bl = [v if v % 2 == 1 else v + 1 for v in bl]
    return [
        A.RandomBrightnessContrast(brightness_limit=float(s["brightness"]), contrast_limit=float(s["contrast"]),
                                   p=float(s["brightness_contrast_p"])),
        A.RandomGamma(gamma_limit=tuple(float(v) for v in s["gamma"]), p=float(s["gamma_p"])),
        A.HueSaturationValue(hue_shift_limit=float(s["hue_shift"]), sat_shift_limit=float(s["sat_shift"]),
                             val_shift_limit=float(s["val_shift"]), p=float(s["hue_p"])),
        A.RGBShift(r_shift_limit=float(s["rgb_shift"]), g_shift_limit=float(s["rgb_shift"]),
                   b_shift_limit=float(s["rgb_shift"]), p=float(s["rgb_shift_p"])),  # camera-style colour jitter
        A.GaussianBlur(blur_limit=(bl[0], max(bl)), p=float(s["blur_p"])),
        A.ImageCompression(quality_range=tuple(int(v) for v in s["jpeg_quality"]), p=float(s["jpeg_p"])),
    ]


def severity_train_aug(size: int, seed: int | None = None, overrides: dict[str, Any] | None = None) -> A.Compose:
    """Severity training augmentation: flips, rotation +-25 deg, scale 0.85-1.15, brightness / contrast / gamma,
    slight hue, RGB shift, blur, JPEG; output resized to ``size x size``."""
    s = _strength("severity", overrides)
    return A.Compose([A.Resize(size, size, interpolation=cv2.INTER_AREA), *_geometric(s), *_photometric(s)],
                     seed=seed)


def severity_eval_aug(size: int, seed: int | None = None) -> A.Compose:
    """Evaluation: only guarantees the ``size x size`` output (no-op for images already at ``size``)."""
    return A.Compose([A.Resize(size, size, interpolation=cv2.INTER_AREA)], seed=seed)


class SegAug:
    """Joint augmentation for segmentation samples (see module docstring).

    The RGB image and the green channel are stacked into one 4-channel array for the geometric part, so they
    receive exactly the same warp with linear interpolation; masks (``mask``, ``ignore``, ``fov``) use nearest
    neighbour. The photometric part is then applied to the RGB channels only.
    """

    _MASK_KEYS = ("mask", "ignore", "fov")

    def __init__(self, size: int, train: bool, crop: int | None = None, seed: int | None = None,
                 overrides: dict[str, Any] | None = None) -> None:
        self.size = int(size)
        self.train = bool(train)
        self.crop = int(crop) if crop else None
        s = _strength("seg", overrides)
        targets = {k: "mask" for k in self._MASK_KEYS}
        geo: list[A.BasicTransform] = [A.Resize(self.size, self.size, interpolation=cv2.INTER_AREA,
                                                mask_interpolation=cv2.INTER_NEAREST)]
        if self.train:
            geo += _geometric(s)
            if self.crop and self.crop < self.size:
                geo.append(A.RandomCrop(self.crop, self.crop, p=1.0))
        self.geometric = A.Compose(geo, additional_targets=targets, seed=seed)
        self.photometric = A.Compose(_photometric(s), seed=None if seed is None else seed + 1) if self.train else None

    def set_random_seed(self, seed: int | None) -> None:
        """Re-seed both stages (called once per DataLoader worker by the datasets)."""
        self.geometric.set_random_seed(seed)
        if self.photometric is not None:
            self.photometric.set_random_seed(None if seed is None else seed + 1)

    def __call__(self, image: np.ndarray, green: np.ndarray | None = None, mask: np.ndarray | None = None,
                 ignore: np.ndarray | None = None, fov: np.ndarray | None = None) -> dict[str, np.ndarray | None]:
        """Augment one sample; returns a dict with the same keys (absent inputs come back as ``None``).

        Masks may be bool or uint8; they are returned as uint8 (bool masks as 0/1).
        """
        stacked = image if green is None else np.concatenate([image, green[..., None]], axis=2)
        inputs: dict[str, Any] = {"image": np.ascontiguousarray(stacked)}
        h, w = image.shape[:2]
        for k, v in (("mask", mask), ("ignore", ignore), ("fov", fov)):
            inputs[k] = (np.zeros((h, w), np.uint8) if v is None
                         else np.ascontiguousarray(v.astype(np.uint8) if v.dtype == np.bool_ else v))
        out = self.geometric(**inputs)
        img = out["image"]
        rgb, g = (img, None) if green is None else (np.ascontiguousarray(img[..., :3]), img[..., 3])
        if self.photometric is not None:
            rgb = self.photometric(image=rgb)["image"]
        return {
            "image": rgb,
            "green": g,
            "mask": out["mask"] if mask is not None else None,
            "ignore": out["ignore"] if ignore is not None else None,
            "fov": out["fov"] if fov is not None else None,
        }


def seg_train_aug(size: int, crop: int | None = None, seed: int | None = None,
                  overrides: dict[str, Any] | None = None) -> SegAug:
    """Segmentation training augmentation (geometric on everything, photometric on RGB only, optional crop)."""
    return SegAug(size, train=True, crop=crop, seed=seed, overrides=overrides)


def seg_eval_aug(size: int, seed: int | None = None) -> SegAug:
    """Segmentation evaluation: resize only."""
    return SegAug(size, train=False, seed=seed)


def normalize_image(img: np.ndarray) -> np.ndarray:
    """uint8 ``HxWx3`` RGB -> ImageNet-normalised float32 ``3xHxW`` numpy array (serving / ONNX input)."""
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"normalize_image expects HxWx3, got {img.shape}")
    x = img.astype(np.float32) / 255.0
    x = (x - np.asarray(IMAGENET_MEAN, np.float32)) / np.asarray(IMAGENET_STD, np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def to_tensor(img_uint8: np.ndarray) -> torch.Tensor:
    """uint8 ``HxWx3`` RGB -> ImageNet-normalised ``torch.float32`` ``3xHxW`` tensor."""
    return torch.from_numpy(normalize_image(img_uint8))
