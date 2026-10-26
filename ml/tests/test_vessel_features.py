"""Hand-checked tests for ropnet.explain.vessel_features (CLAUDE.md B5.4, B0.8).

All inputs are small synthetic masks drawn inside the tests; nothing reads data/raw.
"""
from __future__ import annotations

import json
import math

import cv2
import numpy as np
import pytest
import yaml

from ropnet.config import CONFIGS
from ropnet.explain.vessel_features import (
    DEFAULTS,
    FEATURE_KEYS,
    binarise,
    disc_from_prob,
    load_params,
    posterior_pole_roi,
    radius_sensitivity,
    vessel_features,
)

H = W = 400
# A tiny disc in the corner and a huge radius factor make the ROI "the whole image except the
# 13 pixels within 2 px of (2, 2)", so the shapes below are measured completely.
CORNER_DISC = {"x": 2.0, "y": 2.0, "diameter_px": 4.0, "found": True}
WHOLE = 300.0  # radius = 300 x 4 = 1200 px > image diagonal


def feats(mask: np.ndarray, **kw) -> dict:
    return vessel_features(None, mask, CORNER_DISC, radius_factor=WHOLE, **kw)


def assert_nan_free(f: dict) -> None:
    assert set(f) == set(FEATURE_KEYS)
    for k, v in f.items():
        if isinstance(v, float):
            assert math.isfinite(v), (k, v)


# ---------------------------------------------------------------------------------------------
# binarise / ROI
# ---------------------------------------------------------------------------------------------
def test_binarise_accepts_prob_uint8_bool_and_batched():
    prob = np.array([[0.2, 0.6], [0.5, 0.9]], dtype=np.float32)
    # "> 0.5": only 0.6 and 0.9 are vessels
    assert binarise(prob).tolist() == [[False, True], [False, True]]
    u8 = np.array([[0, 255], [100, 200]], dtype=np.uint8)  # /255 -> 0, 1, 0.39, 0.78
    assert binarise(u8).tolist() == [[False, True], [False, True]]
    u01 = np.array([[0, 1], [1, 0]], dtype=np.uint8)  # max 1 -> not rescaled
    assert binarise(u01).tolist() == [[False, True], [True, False]]
    assert binarise(prob[None, None]).shape == (2, 2)  # ONNX [1,1,H,W]
    nan = np.array([[np.nan, 0.7]])
    assert binarise(nan).tolist() == [[False, True]]


def test_roi_annulus_pixel_count_hand_checked():
    # disc centre (10,10), diameter 4 -> inner radius 2; radius_factor 2 -> outer radius 8.
    # Lattice points with x^2+y^2 <= 64: sum_{x=-8..8} (2*floor(sqrt(64-x^2))+1)
    #   = 17 + 2*(15+15+15+13+13+11+7+1) = 197.
    # Points with x^2+y^2 <= 4 (the disc, excluded): 1 + 4 + 4 + 4 = 13.  ROI = 197 - 13 = 184.
    disc = {"x": 10.0, "y": 10.0, "diameter_px": 4.0, "found": True}
    roi = posterior_pole_roi((21, 21), disc, radius_factor=2.0)
    assert int(roi.sum()) == 184
    assert not roi[10, 10]  # disc centre
    assert not roi[10, 12]  # distance 2 = disc radius -> disc, excluded
    assert roi[10, 13]  # distance 3
    assert roi[10, 18]  # distance 8 = outer radius -> included
    assert not roi[10, 19]  # distance 9 -> outside


def test_roi_excludes_disc_and_outside_fov():
    disc = {"x": 10.0, "y": 10.0, "diameter_px": 4.0, "found": True}
    fov = np.zeros((21, 21), bool)
    fov[:, 10:] = True  # right half (cols 10..20) only
    roi = posterior_pole_roi((21, 21, 3), disc, radius_factor=2.0, fov=fov)
    assert not roi[10, 5]  # inside the annulus but outside the FOV
    assert roi[10, 15]
    assert not roi[10, 10]  # disc
    # ROI never contains a disc pixel nor an outside-FOV pixel
    yy, xx = np.mgrid[:21, :21]
    in_disc = (xx - 10) ** 2 + (yy - 10) ** 2 <= 4
    assert not (roi & in_disc).any()
    assert not (roi & ~fov).any()


def test_zero_diameter_disc_gives_empty_roi_and_zero_features():
    disc = {"x": 50.0, "y": 50.0, "diameter_px": 0.0, "found": False}
    mask = np.ones((100, 100), np.float32)
    f = vessel_features(None, mask, disc)
    assert f["roi_px"] == 0 and f["branches"] == 0 and f["density"] == 0.0
    assert f["disc_found"] is False
    assert_nan_free(f)


# ---------------------------------------------------------------------------------------------
# density
# ---------------------------------------------------------------------------------------------
def test_density_of_known_rectangle_in_known_roi():
    # FOV = rows 0..39 x cols 0..49 = 40*50 = 2000 px; the disc (radius 2 around (90,90)) and the
    # outer circle (radius 400) do not cut it, so ROI = FOV = 2000 px.
    # Vessel rectangle rows 10..19 x cols 10..29 = 10*20 = 200 px -> density = 200/2000 = 0.1.
    # A second rectangle outside the FOV must not count.
    fov = np.zeros((100, 100), bool)
    fov[:40, :50] = True
    mask = np.zeros((100, 100), np.uint8)
    mask[10:20, 10:30] = 1
    mask[60:80, 60:80] = 1  # outside the FOV
    disc = {"x": 90.0, "y": 90.0, "diameter_px": 4.0, "found": True}
    f = vessel_features(np.zeros((100, 100, 3), np.uint8), mask, disc, radius_factor=100, fov=fov)
    assert f["roi_px"] == 2000
    assert f["density"] == pytest.approx(0.1, abs=1e-12)


# ---------------------------------------------------------------------------------------------
# tortuosity and width
# ---------------------------------------------------------------------------------------------
def test_straight_horizontal_line_width5():
    # rows 198..202 (5 px) x cols 50..349. Centre-line EDT = 3 (nearest background row 197/203),
    # width = 2*EDT - 1 = 5. A straight line: path = chord -> tortuosity 1.
    mask = np.zeros((H, W), np.uint8)
    mask[198:203, 50:350] = 1
    for mode in ("smoothed", "branch_distance"):
        f = feats(mask, path_length=mode)
        assert f["tortuosity_top10"] == pytest.approx(1.0, abs=0.01)
        assert f["tortuosity_median"] == pytest.approx(1.0, abs=0.01)
        assert f["width_top20_px"] == pytest.approx(5.0, abs=1e-9)
        assert f["branches"] == 1
        # density = 5*300 / (400*400 - 13 disc pixels) = 1500 / 159987
        assert f["density"] == pytest.approx(1500 / 159987, rel=1e-9)
        assert_nan_free(f)


def test_oblique_line_chain_code_bias_and_smoothed_length():
    # A straight 1-px line at 22.5 deg. 8-connected chain length per unit chord:
    #   cos(22.5) + (sqrt2 - 1) * sin(22.5) = 0.92388 + 0.41421 * 0.38268 = 1.08239
    # so skan's branch_distance gives tortuosity ~1.082; the smoothed length gives ~1.000.
    a = math.radians(22.5)
    p0 = (int(round(200 - 150 * math.cos(a))), int(round(200 - 150 * math.sin(a))))
    p1 = (int(round(200 + 150 * math.cos(a))), int(round(200 + 150 * math.sin(a))))
    mask = np.zeros((H, W), np.uint8)
    cv2.line(mask, p0, p1, 1, 1)
    assert feats(mask, path_length="branch_distance")["tortuosity_top10"] == pytest.approx(1.0824, abs=0.01)
    assert feats(mask)["tortuosity_top10"] == pytest.approx(1.0, abs=0.005)


def test_semicircle_tortuosity_is_pi_over_2():
    # Semicircle of radius R: arc = pi*R, chord = 2R -> tortuosity = pi/2 = 1.5708.
    mask = np.zeros((H, W), np.uint8)
    cv2.ellipse(mask, (200, 200), (120, 120), 0, 0, 180, 1, 1)
    f = feats(mask)
    assert f["branches"] == 1
    assert f["tortuosity_top10"] == pytest.approx(math.pi / 2, rel=0.01)
    assert f["tortuosity_median"] == pytest.approx(math.pi / 2, rel=0.01)
    # Raw chain-code length: mean over directions of cos t + (sqrt2-1) sin t on [0, pi/4]
    #   = (4/pi) * [sqrt2/2 - (sqrt2-1)*sqrt2/2 + (sqrt2-1)] = (4/pi) * 0.82843 = 1.0548,
    # so the expected raw value is about 1.5708 * 1.0548 = 1.657.
    raw = feats(mask, path_length="branch_distance")["tortuosity_top10"]
    assert raw == pytest.approx(math.pi / 2 * 1.0548, rel=0.02)


def test_sinusoid_tortuosity_matches_numerical_arc_length():
    # y = 200 + A sin(2 pi (x - 50) / L), x in [50, 350]: expected tortuosity = arc / chord with the
    # arc length integrated numerically on a fine grid (about 1.6186 for A=30, L=100).
    amp, period, x0, x1 = 30.0, 100.0, 50.0, 350.0
    xx = np.linspace(x0, x1, 200_001)
    yy = 200 + amp * np.sin(2 * np.pi * (xx - x0) / period)
    expected = np.sum(np.hypot(np.diff(xx), np.diff(yy))) / math.hypot(xx[-1] - xx[0], yy[-1] - yy[0])
    assert expected == pytest.approx(1.6186, abs=1e-3)
    xs = np.arange(x0, x1 + 1, 0.25)
    ys = 200 + amp * np.sin(2 * np.pi * (xs - x0) / period)
    mask = np.zeros((H, W), np.uint8)
    cv2.polylines(mask, [np.round(np.stack([xs, ys], 1)).astype(np.int32)], False, 1, 1)
    f = feats(mask)
    assert f["branches"] == 1
    assert f["tortuosity_top10"] == pytest.approx(expected, rel=0.015)


def test_y_shape_has_three_branches():
    # Three arms of 100, ~128 and ~128 px from a common junction -> skan: 3 junction-endpoint
    # branches (any tiny junction-junction pieces are < 20 px and ignored).
    mask = np.zeros((H, W), np.uint8)
    for end in [(200, 100), (120, 300), (280, 300)]:
        cv2.line(mask, (200, 200), end, 1, 1)
    f = feats(mask)
    assert f["branches"] == 3
    assert f["tortuosity_top10"] == pytest.approx(1.0, abs=0.05)  # straight arms
    assert_nan_free(f)


def test_top_k_and_median_aggregation():
    # Two straight lines (tortuosity 1) and one semicircle (pi/2), all disjoint:
    #   top-10 mean = (1 + 1 + pi/2) / 3 = 1.1903, median = 1.0, top-1 = pi/2.
    mask = np.zeros((H, W), np.uint8)
    mask[40, 30:370] = 1
    mask[360, 30:370] = 1
    cv2.ellipse(mask, (200, 150), (100, 100), 0, 0, 180, 1, 1)
    f = feats(mask)
    assert f["branches"] == 3
    assert f["tortuosity_top10"] == pytest.approx((2 + math.pi / 2) / 3, rel=0.01)
    assert f["tortuosity_median"] == pytest.approx(1.0, abs=0.005)
    assert feats(mask, top_k=1)["tortuosity_top10"] == pytest.approx(math.pi / 2, rel=0.01)


def test_width_top20_takes_widest_fifth():
    # Two disjoint horizontal vessels of equal length: 3 px wide and 7 px wide.
    # Skeleton samples: ~half have width 3 (EDT 2 -> 2*2-1), ~half width 7 (EDT 4 -> 2*4-1).
    # The widest 20 % are all from the 7 px vessel -> width_top20 = 7.
    mask = np.zeros((H, W), np.uint8)
    mask[99:102, 50:350] = 1
    mask[297:304, 50:350] = 1
    f = feats(mask)
    assert f["width_top20_px"] == pytest.approx(7.0, abs=1e-9)
    assert f["branches"] == 2


def test_short_fragments_are_not_branches():
    # A 15 px segment: path length 14 <= min_branch_px (20) -> no branch, no tortuosity.
    mask = np.zeros((H, W), np.uint8)
    mask[200, 100:115] = 1
    f = feats(mask)
    assert f["branches"] == 0
    assert f["tortuosity_top10"] == 0.0 and f["tortuosity_median"] == 0.0
    assert f["width_top20_px"] == pytest.approx(1.0)  # 1-px vessel: EDT 1 -> 2*1-1 = 1
    assert f["density"] > 0


def test_empty_mask_returns_zeros_without_exception():
    f = feats(np.zeros((H, W), np.float32))
    assert f == {
        "tortuosity_top10": 0.0,
        "tortuosity_median": 0.0,
        "width_top20_px": 0.0,
        "density": 0.0,
        "branches": 0,
        "roi_px": H * W - 13,
        "disc_found": True,
    }
    json.dumps(f)  # JSON-serialisable (served by the ML service)


def test_random_probability_map_is_nan_free_and_typed():
    rng = np.random.default_rng(42)
    prob = rng.random((128, 128)).astype(np.float32)
    prob[::7, ::5] = np.nan
    disc = {"x": 64.0, "y": 64.0, "diameter_px": 12.0, "found": True}
    f = vessel_features(None, prob[None, None], disc)
    assert_nan_free(f)
    assert isinstance(f["branches"], int) and isinstance(f["roi_px"], int)
    assert isinstance(f["disc_found"], bool)
    for k in ("tortuosity_top10", "tortuosity_median", "width_top20_px", "density"):
        assert isinstance(f[k], float)


def test_size_mismatch_and_bad_args_raise():
    with pytest.raises(ValueError):
        vessel_features(np.zeros((10, 10, 3)), np.zeros((12, 12)), CORNER_DISC)
    with pytest.raises(ValueError):
        vessel_features(None, np.zeros((12, 12)), {"x": 1.0})
    with pytest.raises(ValueError):
        vessel_features(None, np.zeros((12, 12)), CORNER_DISC, path_length="bogus")


def test_vessels_inside_disc_are_excluded():
    # A filled disc region: everything within the disc is outside the ROI -> density 0.
    disc = {"x": 50.0, "y": 50.0, "diameter_px": 20.0, "found": True}
    mask = np.zeros((100, 100), np.uint8)
    cv2.circle(mask, (50, 50), 9, 1, -1)  # radius 9 < disc radius 10
    f = vessel_features(None, mask, disc)
    assert f["density"] == 0.0 and f["branches"] == 0


# ---------------------------------------------------------------------------------------------
# radius sensitivity
# ---------------------------------------------------------------------------------------------
def test_radius_sensitivity_keys_and_monotone_roi():
    disc = {"x": 200.0, "y": 200.0, "diameter_px": 40.0, "found": True}
    mask = np.zeros((H, W), np.uint8)
    mask[250:253, 100:300] = 1
    res = radius_sensitivity(None, mask, disc)
    assert list(res) == [2.0, 2.5, 3.0]
    rois = [res[k]["roi_px"] for k in res]
    assert rois[0] < rois[1] < rois[2]
    # outer radius 2.0*40 = 80 px: annulus area ~ pi*(80^2 - 20^2) = 18850 px (+-1 %)
    assert rois[0] == pytest.approx(math.pi * (80**2 - 20**2), rel=0.01)
    for f in res.values():
        assert_nan_free(f)
    json.dumps(res)


# ---------------------------------------------------------------------------------------------
# disc from probability
# ---------------------------------------------------------------------------------------------
def test_disc_from_prob_largest_component():
    # Filled digital disc of radius 10 at (x=30, y=40): area = N(10) = 317 lattice points
    # (Gauss circle count), equivalent diameter sqrt(4*317/pi) = 20.09; centroid exact by symmetry.
    prob = np.zeros((100, 100), np.float32)
    cv2.circle(prob, (30, 40), 10, 0.9, -1)
    cv2.circle(prob, (80, 80), 3, 0.9, -1)  # smaller blob, ignored
    d = disc_from_prob(prob)
    assert d["found"] is True
    assert d["x"] == pytest.approx(30.0, abs=1e-9) and d["y"] == pytest.approx(40.0, abs=1e-9)
    area = int((cv2.circle(np.zeros((100, 100), np.uint8), (30, 40), 10, 1, -1) > 0).sum())
    assert d["diameter_px"] == pytest.approx(math.sqrt(4 * area / math.pi), rel=1e-9)
    assert d["diameter_px"] == pytest.approx(20.0, abs=0.5)


def test_disc_from_prob_fallback_with_and_without_fov():
    prob = np.zeros((100, 100), np.float32)
    # no FOV: image centre ((100-1)/2, (100-1)/2) = (49.5, 49.5), diameter 0.12 * 100 = 12
    d = disc_from_prob(prob)
    assert d == {"x": 49.5, "y": 49.5, "diameter_px": pytest.approx(12.0), "found": False}
    # FOV circle radius 40 at (50,50): bbox cols/rows 10..90 -> width 81, centre (50,50);
    # diameter = 0.12 * 81 = 9.72
    fov = cv2.circle(np.zeros((100, 100), np.uint8), (50, 50), 40, 1, -1).astype(bool)
    d = disc_from_prob(prob, fov)
    assert d["found"] is False
    assert (d["x"], d["y"]) == (50.0, 50.0)
    assert d["diameter_px"] == pytest.approx(9.72)
    # a disc blob outside the FOV is ignored
    prob[2:8, 2:8] = 1.0
    assert disc_from_prob(prob, fov)["found"] is False
    # a tiny blob below min_area_px falls back as well
    prob2 = np.zeros((100, 100), np.float32)
    prob2[50, 50] = 1.0
    assert disc_from_prob(prob2)["found"] is False


def test_disc_feeds_vessel_features_end_to_end():
    prob = np.zeros((200, 200), np.float32)
    cv2.circle(prob, (100, 100), 10, 1.0, -1)
    disc = disc_from_prob(prob[None, None])
    vessels = np.zeros((200, 200), np.uint8)
    cv2.line(vessels, (100, 100), (190, 100), 1, 3)  # starts inside the disc
    f = vessel_features(np.zeros((200, 200, 3), np.uint8), vessels, disc)
    assert f["disc_found"] is True
    assert f["branches"] == 1
    # straight vessel; the skeleton end where the 3-px line is cut by the circular disc boundary
    # bends by a pixel, hence the slightly looser tolerance
    assert f["tortuosity_top10"] == pytest.approx(1.0, abs=0.03)


# ---------------------------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------------------------
def test_config_matches_defaults():
    with open(CONFIGS / "explain.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    for key, value in DEFAULTS.items():
        assert cfg[key] == value, key
    params = load_params()
    assert params["radius_factor"] == 2.5 and params["min_branch_px"] == 20
    assert params["top_k"] == 10 and params["width_top_frac"] == 0.2 and params["threshold"] == 0.5
