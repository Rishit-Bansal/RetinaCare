"""Tests for ropnet.preprocess.augment (CLAUDE.md B4.6)."""
from __future__ import annotations

import albumentations as A
import numpy as np
import pytest
import torch

from ropnet.preprocess.augment import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    normalize_image,
    seg_eval_aug,
    seg_train_aug,
    severity_eval_aug,
    severity_train_aug,
    to_tensor,
)


def _img(size: int = 96, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (size, size, 3)).astype(np.uint8)


def _find(compose: A.Compose, cls: type) -> A.BasicTransform:
    for t in compose.transforms:
        if isinstance(t, cls):
            return t
    raise AssertionError(f"{cls.__name__} not in pipeline")


def test_severity_train_shapes_and_seed_reproducibility():
    img = _img(120)
    a = severity_train_aug(96, seed=7)(image=img)["image"]
    b = severity_train_aug(96, seed=7)(image=img)["image"]
    assert a.shape == (96, 96, 3) and a.dtype == np.uint8
    np.testing.assert_array_equal(a, b)
    outs = [severity_train_aug(96, seed=s)(image=img)["image"] for s in range(4)]
    assert any(not np.array_equal(outs[0], o) for o in outs[1:])  # augmentation actually changes the image


def test_severity_strength_from_config():
    aug = severity_train_aug(64)
    aff = _find(aug, A.Affine)
    # configs/preprocess.yaml: rotation +-25 deg, scale 0.85-1.15 (CLAUDE.md B4.6)
    assert tuple(aff.rotate) == (-25.0, 25.0)
    sc = aff.scale
    sc = sc["x"] if isinstance(sc, dict) else sc
    assert tuple(sc) == pytest.approx((0.85, 1.15))
    for cls in (A.HorizontalFlip, A.VerticalFlip, A.RandomBrightnessContrast, A.RandomGamma, A.HueSaturationValue,
                A.RGBShift, A.GaussianBlur, A.ImageCompression):
        _find(aug, cls)


def test_severity_eval_is_resize_only():
    img = _img(64)
    np.testing.assert_array_equal(severity_eval_aug(64)(image=img)["image"], img)
    assert severity_eval_aug(32)(image=img)["image"].shape == (32, 32, 3)


def test_seg_geometry_is_shared_between_image_green_and_mask():
    size = 96
    yy, xx = np.mgrid[:size, :size]
    mask = ((xx > 20) & (xx < 50) & (yy > 10) & (yy < 80)).astype(np.uint8)
    rgb = np.repeat((mask * 200)[..., None], 3, axis=2).astype(np.uint8)
    green = (mask * 255).astype(np.uint8)
    fov = np.ones((size, size), np.uint8)
    aug = seg_train_aug(size, seed=3, overrides={"affine_p": 1.0, "brightness_contrast_p": 0, "gamma_p": 0,
                                                 "hue_p": 0, "rgb_shift_p": 0, "blur_p": 0, "jpeg_p": 0})
    for _ in range(5):
        out = aug(image=rgb, green=green, mask=mask, fov=fov)
        m = out["mask"] > 0
        assert set(np.unique(out["mask"])) <= {0, 1}  # nearest neighbour keeps masks binary
        g = out["green"] > 127
        r = out["image"][..., 0] > 100
        iou_g = (m & g).sum() / max((m | g).sum(), 1)
        iou_r = (m & r).sum() / max((m | r).sum(), 1)
        assert iou_g > 0.9 and iou_r > 0.9
        assert out["ignore"] is None


def test_seg_photometric_only_touches_rgb():
    img = _img(64)
    green = img[..., 1].copy()
    no_geo = {"hflip_p": 0, "vflip_p": 0, "affine_p": 0, "brightness_contrast_p": 1.0, "brightness": 0.3,
              "contrast": 0.3}
    out = seg_train_aug(64, seed=1, overrides=no_geo)(image=img, green=green)
    np.testing.assert_array_equal(out["green"], green)  # green channel untouched by photometric transforms
    assert not np.array_equal(out["image"], img)


def test_seg_crop_and_eval():
    img = _img(128)
    mask = (img[..., 0] > 128).astype(np.uint8)
    out = seg_train_aug(128, crop=64, seed=0)(image=img, green=img[..., 1], mask=mask, ignore=mask, fov=mask)
    for k in ("image", "green", "mask", "ignore", "fov"):
        assert out[k].shape[:2] == (64, 64), k
    ev = seg_eval_aug(128)(image=img, green=img[..., 1], mask=mask)
    np.testing.assert_array_equal(ev["image"], img)
    np.testing.assert_array_equal(ev["mask"], mask)


def test_seg_aug_reseed():
    img = _img(64)
    a = seg_train_aug(64, seed=0)
    b = seg_train_aug(64, seed=99)
    b.set_random_seed(0)
    np.testing.assert_array_equal(a(image=img)["image"], b(image=img)["image"])


def test_to_tensor_hand_values():
    img = np.zeros((2, 3, 3), np.uint8)
    img[0, 0] = (255, 255, 255)
    t = to_tensor(img)
    assert t.dtype == torch.float32 and tuple(t.shape) == (3, 2, 3)
    # hand: white -> (1 - mean) / std = (0.515/0.229, 0.544/0.224, 0.594/0.225) = (2.2489, 2.4286, 2.6400)
    np.testing.assert_allclose(t[:, 0, 0].numpy(), [2.2489083, 2.4285714, 2.64], rtol=1e-5)
    # black -> -mean / std = (-2.1179, -2.0357, -1.8044)
    np.testing.assert_allclose(t[:, 1, 1].numpy(), [-2.1179039, -2.0357143, -1.8044444], rtol=1e-5)
    assert IMAGENET_MEAN == (0.485, 0.456, 0.406) and IMAGENET_STD == (0.229, 0.224, 0.225)
    np.testing.assert_allclose(normalize_image(img), t.numpy())
    with pytest.raises(ValueError):
        normalize_image(img[..., 0])
