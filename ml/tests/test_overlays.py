"""Hand-checked tests for ropnet.explain.overlays (synthetic images only)."""
from __future__ import annotations

import base64

import cv2
import numpy as np
import pytest

from ropnet.explain.overlays import (
    NO_RIDGE_LABEL,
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


def test_ridge_overlay_is_magenta_with_outline_hand_checked():
    # black pixel, magenta (255, 61, 200), alpha 0.55:
    #   (255*0.55, 61*0.55, 200*0.55) = (140.25, 33.55, 110.0) -> (140, 34, 110)
    assert RIDGE_RGB == (255, 61, 200)
    img = np.zeros((21, 21, 3), np.uint8)
    prob = np.zeros((21, 21))
    prob[5:16, 5:16] = 0.8
    out = decode_png(ridge_overlay_png(img, prob))
    assert tuple(out[10, 10]) == (140, 34, 110)  # interior: the plain blend
    assert tuple(out[0, 0]) == (0, 0, 0)  # far outside: unchanged
    # the white outline runs along the region's edge
    edge = out[5, 5:16]
    assert (edge.max(axis=1) >= 200).any()


def test_ridge_overlay_without_ridge_shows_a_banner():
    img = np.full((120, 300, 3), 90, np.uint8)
    out = decode_png(ridge_overlay_png(img, np.zeros((120, 300))))
    assert np.array_equal(out[:60], img[:60])  # the photo itself is untouched
    bottom = out[100:]
    assert (bottom == 255).all(axis=2).any()  # white text on the banner
    assert int(bottom.min()) < 90  # darkened strip
    plain = decode_png(ridge_overlay_png(img, np.zeros((120, 300)), empty_label=None))
    assert np.array_equal(plain, img)
    assert NO_RIDGE_LABEL == "No ridge found by the ridge model"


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
    # only pixels with normalised CAM > 0.4 are coloured (the black photo dimmed stays black elsewhere)
    changed = np.any(out != img, axis=2)
    assert not changed[norm <= 0.4].any()
    assert changed[norm > 0.6].all()
    # the hottest point uses the red end of "jet" (checks RGB vs BGR); weak areas are never painted dark
    y, x = np.unravel_index(int(np.argmax(norm)), norm.shape)
    r, g, b = (int(v) for v in out[y, x])
    assert r > g and r > b
    png = decode_png(cam_overlay_png(img, cam))
    assert np.array_equal(png, out)


def test_cam_overlay_is_smooth_and_stays_inside_the_retina():
    img = np.full((60, 60, 3), 100, np.uint8)
    cam = np.zeros((6, 6), np.float32)
    cam[0, 0] = 5.0  # hot corner outside the retina
    cam[3, 3] = 3.0  # hot spot inside
    fov = np.zeros((60, 60), np.uint8)
    cv2.circle(fov, (30, 30), 24, 1, -1)
    out, norm = cam_overlay(img, cam, fov=fov)
    assert not norm[fov == 0].any()  # nothing outside the field of view
    assert np.all(out[fov == 0] == 80)  # only dimmed (100 x 0.8) there, never coloured
    # smooth: neighbouring values differ little (no blocky steps from the 6x6 grid)
    assert float(np.abs(np.diff(norm, axis=1)).max()) < 0.2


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
