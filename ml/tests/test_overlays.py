"""Hand-checked tests for ropnet.explain.overlays (synthetic images only)."""
from __future__ import annotations

import base64

import numpy as np
import pytest

from ropnet.explain.overlays import (
    RIDGE_RGB,
    VESSEL_RGB,
    b64,
    cam_overlay,
    cam_overlay_png,
    decode_png,
    disc_marker,
    encode_png,
    mask_overlay,
    normalise_cam,
    ridge_overlay_png,
    vessel_overlay_png,
)


def _image(h: int = 60, w: int = 80) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def test_png_round_trip_preserves_rgb_order():
    img = np.zeros((10, 20, 3), np.uint8)
    img[..., 0] = 200  # pure red in RGB
    out = decode_png(encode_png(img))
    assert out.shape == (10, 20, 3)
    assert np.array_equal(out, img)  # PNG is lossless and the channel order is kept


def test_vessel_overlay_changes_only_pixels_above_threshold():
    img = _image()
    prob = np.zeros((60, 80), np.float32)
    prob[20:30, 10:50] = 0.9
    prob[40, 40] = 0.5  # exactly the threshold -> "> 0.5" is false -> unchanged
    out = decode_png(vessel_overlay_png(img, prob))
    assert out.shape == img.shape
    changed = np.any(out != img, axis=2)
    assert not changed[prob <= 0.5].any()
    # every selected pixel moves towards teal (none equals teal already in this random image)
    assert changed[prob > 0.5].mean() > 0.95


def test_vessel_overlay_blend_value_hand_checked():
    # pixel (100, 50, 0), teal (45, 212, 191), alpha 0.55:
    #   R = 100*0.45 + 45*0.55  = 45.0 + 24.75  = 69.75  -> 70
    #   G =  50*0.45 + 212*0.55 = 22.5 + 116.6  = 139.1  -> 139
    #   B =   0*0.45 + 191*0.55 =  0.0 + 105.05 = 105.05 -> 105
    assert VESSEL_RGB == (45, 212, 191)
    img = np.zeros((4, 4, 3), np.uint8)
    img[...] = (100, 50, 0)
    prob = np.zeros((4, 4))
    prob[1, 2] = 1.0
    out = decode_png(vessel_overlay_png(img, prob))
    assert tuple(out[1, 2]) == (70, 139, 105)
    assert tuple(out[0, 0]) == (100, 50, 0)


def test_ridge_overlay_is_amber_hand_checked():
    # black pixel, amber (245, 158, 11), alpha 0.55:
    #   (245*0.55, 158*0.55, 11*0.55) = (134.75, 86.9, 6.05) -> (135, 87, 6)
    assert RIDGE_RGB == (245, 158, 11)
    img = np.zeros((5, 5, 3), np.uint8)
    prob = np.zeros((5, 5))
    prob[2, 2] = 0.8
    out = decode_png(ridge_overlay_png(img, prob))
    assert tuple(out[2, 2]) == (135, 87, 6)
    assert np.count_nonzero(out.any(axis=2)) == 1


def test_overlay_resizes_prob_and_accepts_gray_float_and_batched_inputs():
    img = _image(64, 64)
    prob = np.zeros((1, 1, 32, 32), np.float32)  # ONNX-shaped, half resolution
    prob[..., 8:24, 8:24] = 1.0
    out = decode_png(vessel_overlay_png(img, prob))
    assert out.shape == (64, 64, 3)
    assert np.array_equal(out[:10, :10], img[:10, :10])  # far from the blob: unchanged
    gray = np.full((16, 16), 0.5, np.float32)  # float gray in [0, 1] -> 128
    out2 = decode_png(ridge_overlay_png(gray, np.zeros((16, 16))))
    assert out2.shape == (16, 16, 3) and int(out2[0, 0, 0]) == 128
    with pytest.raises(ValueError):
        mask_overlay(np.zeros((4, 4, 2), np.uint8), np.zeros((4, 4)), VESSEL_RGB)


def test_cam_overlay_size_threshold_and_colormap_order():
    img = np.zeros((40, 40, 3), np.uint8)
    cam = np.zeros((4, 4), np.float32)  # low-resolution map, like the 14x14 ONNX output
    cam[3, 3] = 2.0  # un-normalised; bottom-right corner is the hottest
    out, norm = cam_overlay(img, cam)
    assert out.shape == (40, 40, 3) and norm.shape == (40, 40)
    assert norm.min() == 0.0 and norm.max() == pytest.approx(1.0)
    # only pixels with normalised CAM > 0.15 change
    changed = np.any(out != img, axis=2)
    assert not changed[norm <= 0.15].any()
    assert changed[norm > 0.5].all()
    # inferno's hot end is pale yellow (RGB 252, 255, 164): on black with alpha 0.6*1.0 the
    # hottest pixel is about (151, 153, 98) -> red/green dominate blue (checks RGB vs BGR)
    r, g, b = (int(v) for v in out[39, 39])
    assert r > b and g > b
    png = decode_png(cam_overlay_png(img, cam))
    assert png.shape == (40, 40, 3)
    assert np.array_equal(png, out)


def test_cam_overlay_constant_or_empty_cam_leaves_image_unchanged():
    img = _image(20, 30)
    for cam in (np.zeros((5, 5)), np.full((5, 5), 3.0), np.full((5, 5), np.nan)):
        out = decode_png(cam_overlay_png(img, cam))
        assert np.array_equal(out, img)


def test_normalise_cam_hand_checked():
    # [1, 3, 5] -> (x - 1) / (5 - 1) = [0, 0.5, 1]
    assert normalise_cam(np.array([1.0, 3.0, 5.0])).tolist() == [0.0, 0.5, 1.0]
    assert normalise_cam(np.array([2.0, 2.0])).tolist() == [0.0, 0.0]


def test_disc_marker_draws_disc_and_roi_ring():
    img = np.zeros((200, 200, 3), np.uint8)
    disc = {"x": 100.0, "y": 100.0, "diameter_px": 20.0, "found": True}
    out = disc_marker(img, disc, radius_factor=2.5, thickness=1)
    assert out.shape == img.shape
    assert not out[100, 100].any()  # centre untouched
    # disc circle at radius 10 and ROI ring at radius 2.5 * 20 = 50 px
    assert out[100, 110].any() and out[100, 150].any()
    assert not out[100, 130].any()  # between the circles
    dashed = disc_marker(img, {**disc, "found": False}, radius_factor=2.5, thickness=1)
    assert 0 < np.count_nonzero(dashed.any(axis=2)) < np.count_nonzero(out.any(axis=2))
    # zero diameter: nothing drawn
    assert not disc_marker(img, {**disc, "diameter_px": 0.0}).any()
    # the input image is never modified in place
    assert not img.any()


def test_vessel_overlay_with_disc_marker():
    img = np.zeros((200, 200, 3), np.uint8)
    disc = {"x": 100.0, "y": 100.0, "diameter_px": 20.0, "found": True}
    out = decode_png(vessel_overlay_png(img, np.zeros((200, 200)), disc=disc))
    assert out[100, 150].any()  # ROI ring drawn
    assert not out[0, 0].any()


def test_b64_round_trip():
    png = vessel_overlay_png(_image(), np.zeros((60, 80)))
    s = b64(png)
    assert isinstance(s, str) and not s.startswith("data:")
    assert base64.b64decode(s) == png
    assert decode_png(base64.b64decode(s)).shape == (60, 80, 3)


def test_overlay_config_matches_defaults():
    import inspect

    import yaml

    from ropnet.config import CONFIGS
    from ropnet.explain.overlays import OVERLAY_DEFAULTS, overlay_params

    with open(CONFIGS / "explain.yaml", encoding="utf-8") as fh:
        section = yaml.safe_load(fh)["overlays"]
    assert section == OVERLAY_DEFAULTS
    assert overlay_params() == OVERLAY_DEFAULTS
    # keyword defaults of the PNG functions equal the configured values
    v = inspect.signature(vessel_overlay_png).parameters
    assert v["threshold"].default == OVERLAY_DEFAULTS["vessel_threshold"]
    assert v["alpha"].default == OVERLAY_DEFAULTS["alpha"]
    r = inspect.signature(ridge_overlay_png).parameters
    assert r["threshold"].default == OVERLAY_DEFAULTS["ridge_threshold"]
    c = inspect.signature(cam_overlay_png).parameters
    assert c["threshold"].default == OVERLAY_DEFAULTS["cam_threshold"]
    assert c["alpha"].default == OVERLAY_DEFAULTS["cam_alpha"]
    assert c["colormap"].default == OVERLAY_DEFAULTS["colormap"]
