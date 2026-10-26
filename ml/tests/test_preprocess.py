"""Tests for ropnet.preprocess.fov / pipeline (CLAUDE.md B4, docs/INTERFACES.md section 2)."""
from __future__ import annotations

import time

import cv2
import numpy as np
import pytest
import yaml

from ropnet.config import CONFIGS
from ropnet.preprocess import (
    PreprocessResult,
    clahe_lab,
    crop_to_fov,
    fov_mask,
    green_clahe,
    illumination_correct,
    load_image,
    pad_to_square,
    preprocess_image,
    unwarp_image,
    unwarp_length,
    unwarp_points,
    warp_mask,
    warp_points,
)
from ropnet.preprocess.fov import DEFAULT_PREPROCESS_CONFIG, background_level, red_threshold


def _disc(h: int, w: int, cx: float, cy: float, r: float) -> np.ndarray:
    yy, xx = np.mgrid[:h, :w]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


# ----------------------------------------------------------------------------------------------- loading
class TestLoadImage:
    def test_unicode_path_and_bytes(self, tmp_path, make_fundus, write_img):
        img = make_fundus(60, 80)
        p = write_img(tmp_path / "ünïcødé dir 测试" / "image é.png", img)
        a = load_image(p)
        b = load_image(str(p))
        c = load_image(p.read_bytes())
        for x in (a, b, c):
            assert x.dtype == np.uint8 and x.shape == (60, 80, 3)
            np.testing.assert_array_equal(x, img)  # PNG is lossless and channel order is RGB

    def test_grayscale_rgba_and_16bit(self, tmp_path):
        gray = np.tile(np.arange(0, 250, 10, dtype=np.uint8), (5, 1))
        cv2.imencode(".png", gray)[1].tofile(str(tmp_path / "g.png"))
        g = load_image(tmp_path / "g.png")
        assert g.shape == (5, 25, 3)
        np.testing.assert_array_equal(g[..., 0], gray)
        np.testing.assert_array_equal(g[..., 1], gray)

        rgba = np.zeros((4, 4, 4), np.uint8)
        rgba[..., 0], rgba[..., 3] = 200, 255  # red in RGB order
        bgra = rgba[..., [2, 1, 0, 3]]
        cv2.imencode(".png", bgra)[1].tofile(str(tmp_path / "a.png"))
        a = load_image(tmp_path / "a.png")
        assert a.shape == (4, 4, 3)
        assert (a[..., 0] == 200).all() and (a[..., 1:] == 0).all()

        # 16-bit: 65535 -> 255, 0 -> 0, 32768 -> round(32768 / 257) = 128 (hand: 65535 / 255 = 257)
        g16 = np.array([[0, 32768, 65535]], dtype=np.uint16)
        cv2.imencode(".png", g16)[1].tofile(str(tmp_path / "w.png"))
        w = load_image(tmp_path / "w.png")
        assert w.dtype == np.uint8
        np.testing.assert_array_equal(w[0, :, 0], [0, 128, 255])

    def test_gif_and_tif_fallbacks(self, tmp_path):
        from PIL import Image

        arr = np.zeros((10, 12, 3), np.uint8)
        arr[2:5, 3:7] = (255, 255, 255)
        Image.fromarray(arr[..., 0]).save(tmp_path / "mask.gif")
        g = load_image(tmp_path / "mask.gif")
        assert g.shape == (10, 12, 3) and g[3, 4, 0] == 255 and g[0, 0, 0] == 0
        Image.fromarray(arr).save(tmp_path / "x.tif")
        t = load_image(tmp_path / "x.tif")
        np.testing.assert_array_equal(t, arr)

    def test_errors(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_image(tmp_path / "missing.png")
        with pytest.raises(ValueError):
            load_image(b"definitely not an image")
        with pytest.raises(TypeError):
            load_image(12345)  # type: ignore[arg-type]


# ----------------------------------------------------------------------------------------------- FOV
class TestFovMask:
    def test_circle_found(self, make_fundus):
        img = make_fundus(480, 640, radius_frac=0.45)
        m, found = fov_mask(img)
        assert found and m.dtype == bool and m.shape == (480, 640)
        truth = img.max(axis=2) > 0
        assert _iou(m, truth) > 0.97

    def test_black_image_not_found(self):
        m, found = fov_mask(np.zeros((100, 120, 3), np.uint8))
        assert not found and m.all()

    def test_small_component_not_found(self):
        img = np.zeros((200, 200, 3), np.uint8)
        img[_disc(200, 200, 100, 100, 30)] = 180  # pi * 30^2 / 200^2 = 7% < 10%
        m, found = fov_mask(img)
        assert not found and m.all()

    def test_text_overlay_excluded(self, make_fundus):
        img = make_fundus(480, 640, radius_frac=0.42, text=True)
        m, found = fov_mask(img)
        assert found
        assert not m[455:475, 5:200].any()  # the date stamp at the bottom-left is not FOV

    def test_full_frame_image(self):
        rng = np.random.default_rng(1)
        img = np.clip(rng.normal(120, 20, size=(120, 160, 3)), 0, 255).astype(np.uint8)
        m, found = fov_mask(img)
        assert found and m.mean() > 0.97

    @pytest.mark.parametrize("dark_value", [3, 20])
    def test_dark_region_inside_circle_stays_in_fov(self, dark_value):
        """Dim Phoenix ICON images: a large very dark retinal region (a crescent touching the rim) must not be cut
        out of the FOV. Without the hysteresis / convex-hull steps the mask loses ~25% of the disc."""
        h = w = 600
        cx = cy = 300.0
        r = 260.0
        disc = _disc(h, w, cx, cy, r)
        dark = _disc(h, w, cx + r / 2, cy, r / 2) & disc  # radius r/2 disc touching the rim at (cx + r, cy)
        img = np.zeros((h, w, 3), np.uint8)
        img[disc] = (200, 90, 40)
        img[dark] = (dark_value, dark_value // 2, dark_value // 3)
        m, found = fov_mask(img)
        assert found
        assert (m & disc).sum() / disc.sum() > 0.98
        assert m[int(cy), int(cx + r / 2)]  # centre of the dark region is inside the FOV
        assert (m & ~disc).sum() / disc.sum() < 0.02
        legacy, _ = fov_mask(img, {"convex_hull": False, "hysteresis": False})
        assert (legacy & disc).sum() / disc.sum() < 0.8  # documents the failure mode the fix addresses

    def test_hole_inside_fov_filled(self):
        img = np.zeros((300, 300, 3), np.uint8)
        img[_disc(300, 300, 150, 150, 120)] = 160
        img[_disc(300, 300, 150, 150, 40)] = 0  # a black hole in the middle (e.g. dark optic disc artefact)
        m, found = fov_mask(img)
        assert found and m[150, 150]

    def test_threshold_helpers(self):
        # hand: two-level image 0 / 200 -> Otsu = 0 (any t in [0, 200) separates; OpenCV returns 0),
        # scale 0.5 -> 0, clipped to the floor 10
        red = np.zeros((10, 10), np.uint8)
        red[:, 5:] = 200
        assert red_threshold(red, 0.5, 10, 45) == 10.0
        # corners: three dark corners (median 2) and one bright corner -> min of the corner medians = 2
        img = np.full((100, 100), 2, np.uint8)
        img[:10, :10] = 250
        assert background_level(img, 0.06) == 2.0

    def test_config_file_matches_defaults(self):
        with open(CONFIGS / "preprocess.yaml", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        for k, v in DEFAULT_PREPROCESS_CONFIG["fov"].items():
            assert cfg["fov"][k] == pytest.approx(v), k
        ill = cfg["pipeline"]["illumination"]
        assert ill["alpha"] == 2.0 and ill["sigma_frac"] == pytest.approx(1 / 30, abs=1e-6)
        assert cfg["pipeline"]["clahe"] == {"clip": 2.0, "tiles": 8}


# ----------------------------------------------------------------------------------------------- geometry
class TestGeometry:
    def test_crop_and_pad_hand_values(self):
        img = np.zeros((10, 12, 3), np.uint8)
        fov = np.zeros((10, 12), bool)
        fov[2:6, 3:9] = True  # 4 rows x 6 cols
        crop, fov_c, bbox = crop_to_fov(img, fov)
        assert bbox == (3, 2, 9, 6) and crop.shape == (4, 6, 3) and fov_c.all()
        sq, pad = pad_to_square(crop)
        assert sq.shape == (6, 6, 3) and pad == (1, 1, 0, 0)  # (6 - 4) = 2 rows -> 1 top, 1 bottom
        tall = np.zeros((7, 4), bool)
        sq2, pad2 = pad_to_square(tall)
        assert sq2.shape == (7, 7) and sq2.dtype == bool and pad2 == (0, 0, 1, 2)  # 3 cols -> 1 left, 2 right

    def test_warp_points_hand_values(self):
        # original 100 x 200 (h x w), FOV bbox x 50..150, square crop (no pad), output 200 -> scale 2
        meta = {"orig_shape": (100, 200), "bbox": (50, 0, 150, 100), "pad": (0, 0, 0, 0), "scale": 2.0,
                "size": 200, "crop_side": 100}
        # hand: x' = (x - 50 + 0 + 0.5) * 2 - 0.5 ; (50, 0) -> (0.5, 0.5) ; (149, 99) -> (198.5, 198.5)
        out = warp_points(np.array([[50.0, 0.0], [149.0, 99.0]]), meta)
        np.testing.assert_allclose(out, [[0.5, 0.5], [198.5, 198.5]])
        np.testing.assert_allclose(unwarp_points(out, meta), [[50.0, 0.0], [149.0, 99.0]])
        assert unwarp_length(20.0, meta) == 10.0


# ----------------------------------------------------------------------------------------------- photometry
class TestPhotometry:
    def test_illumination_constant_is_128(self):
        img = np.full((64, 64, 3), 77, np.uint8)
        fov = _disc(64, 64, 32, 32, 28)
        out = illumination_correct(img, fov, alpha=2.0, sigma=8)
        # constant inside the FOV: normalised masked blur == 77 everywhere (also at the rim) -> 2*77 - 2*77 + 128
        assert (out[fov] == 128).all()
        assert (out[~fov] == 0).all()

    def test_illumination_hand_values(self):
        img = np.zeros((64, 64, 3), np.uint8)
        img[:, :32] = 100
        img[:, 32:] = 120
        out = illumination_correct(img, None, alpha=2.0, sigma=5000)
        # sigma >> image: blur ~ global mean 110 -> left 2*100 - 2*110 + 128 = 108, right 2*120 - 2*110 + 128 = 148
        assert abs(int(out[10, 5, 0]) - 108) <= 1
        assert abs(int(out[10, 60, 0]) - 148) <= 1

    def test_illumination_defaults_from_config(self):
        img = np.random.default_rng(0).integers(0, 255, (60, 60, 3)).astype(np.uint8)
        a = illumination_correct(img)
        b = illumination_correct(img, alpha=2.0, sigma=60 / 30)
        np.testing.assert_array_equal(a, b)

    def test_clahe_and_green(self):
        img = np.full((64, 64, 3), 90, np.uint8)
        out = clahe_lab(img)
        assert out.shape == img.shape and out.dtype == np.uint8
        assert len(np.unique(out)) == 1  # flat stays flat; gray stays gray (only L is equalised)
        rng = np.random.default_rng(0)
        low = np.clip(100 + rng.normal(0, 3, (64, 64)), 0, 255).astype(np.uint8)
        low3 = np.repeat(low[..., None], 3, axis=2)
        enh = clahe_lab(low3)
        assert enh[..., 0].std() > low.std()  # contrast is increased
        assert np.abs(enh[..., 0].astype(int) - enh[..., 2].astype(int)).max() <= 2  # hue untouched
        fov = _disc(64, 64, 32, 32, 20)
        g = green_clahe(img, fov)
        assert g.shape == (64, 64) and g.dtype == np.uint8 and (g[~fov] == 0).all()


# ----------------------------------------------------------------------------------------------- pipeline
class TestPreprocessImage:
    def test_outputs(self, make_fundus):
        img = make_fundus(480, 640)
        res = preprocess_image(img, size=448, vessel=False)
        assert isinstance(res, PreprocessResult)
        assert res.image.shape == (448, 448, 3) and res.image.dtype == np.uint8
        assert res.raw_resized.shape == (448, 448, 3) and res.raw_resized.dtype == np.uint8
        assert res.fov.shape == (448, 448) and res.fov.dtype == bool
        assert res.green is None
        assert (res.image[~res.fov] == 0).all() and (res.raw_resized[~res.fov] == 0).all()
        for key in ("orig_shape", "bbox", "pad", "scale", "fov_found"):
            assert key in res.meta
        assert res.meta["orig_shape"] == (480, 640) and res.meta["fov_found"] is True
        x0, y0, x1, y1 = res.meta["bbox"]
        side = max(x1 - x0, y1 - y0)
        assert res.meta["scale"] == pytest.approx(448 / side)
        assert res.fov.mean() > 0.7  # cropped to the circle

    def test_vessel_green_and_determinism(self, make_fundus):
        img = make_fundus(300, 400, seed=3)
        a = preprocess_image(img, 256, vessel=True)
        b = preprocess_image(img.copy(), 256, vessel=True)
        assert a.green is not None and a.green.shape == (256, 256) and (a.green[~a.fov] == 0).all()
        np.testing.assert_array_equal(a.image, b.image)
        np.testing.assert_array_equal(a.green, b.green)
        np.testing.assert_array_equal(a.fov, b.fov)

    def test_accepts_path_and_bytes(self, tmp_path, make_fundus, write_img):
        img = make_fundus(200, 260)
        p = write_img(tmp_path / "f.png", img)
        a = preprocess_image(img, 128)
        b = preprocess_image(str(p), 128)
        c = preprocess_image(p.read_bytes(), 128)
        np.testing.assert_array_equal(a.image, b.image)
        np.testing.assert_array_equal(a.image, c.image)

    def test_fast_enough(self, make_fundus):
        img = make_fundus(480, 640, text=True)
        for _ in range(2):
            preprocess_image(img, 448, vessel=True)
        times = []
        for _ in range(5):
            t = time.perf_counter()
            preprocess_image(img, 448, vessel=True)
            times.append(time.perf_counter() - t)
        assert float(np.median(times)) < 0.1  # < 100 ms for 640x480 at 448

    def test_warp_mask_matches_image_geometry(self, make_fundus):
        img = make_fundus(480, 640)
        res = preprocess_image(img, 320)
        # a 5x5 square annotation at (x=400, y=200) in the original image
        mask = np.zeros((480, 640), np.uint8)
        mask[198:203, 398:403] = 255
        wm = warp_mask(mask, res.meta, 320)
        assert wm.dtype == np.uint8 and set(np.unique(wm)) <= {0, 255}
        ys, xs = np.nonzero(wm)
        centre = warp_points(np.array([400.0, 200.0]), res.meta)
        assert abs(xs.mean() - centre[0]) < 1.0 and abs(ys.mean() - centre[1]) < 1.0
        wb = warp_mask(mask > 0, res.meta, 320)
        assert wb.dtype == bool and (wb == (wm > 0)).all()
        # the detected FOV warped with the same geometry equals the output FOV
        fov, _ = fov_mask(img)
        assert _iou(warp_mask(fov, res.meta, 320), res.fov) > 0.99

    def test_unwarp_roundtrip(self, make_fundus):
        img = make_fundus(480, 640)
        res = preprocess_image(img, 448)
        pts = np.array([[320.0, 240.0], [150.5, 99.25], [500.0, 400.0]])
        np.testing.assert_allclose(unwarp_points(warp_points(pts, res.meta), res.meta), pts, atol=1e-9)
        back = unwarp_image(res.fov, res.meta)
        assert back.shape == (480, 640) and back.dtype == bool
        fov, _ = fov_mask(img)
        assert _iou(back, fov) > 0.98
