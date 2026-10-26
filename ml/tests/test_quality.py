"""Tests for ropnet.safety.quality, ropnet.safety.degrade and the optional ropnet.safety.quality_cnn (synthetic data)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from ropnet.config import load_config
from ropnet.safety import NOT_TUNED, SAFETY_CONFIG_PATH
from ropnet.safety import degrade as D
from ropnet.safety.quality import (
    DEFAULT_SCORE_PARAMS,
    DEFAULT_THRESHOLDS,
    QUALITY_LABELS,
    REASON_TEXT,
    is_provisional,
    load_thresholds,
    quality_check,
    quality_check_scores,
    quality_scores,
    validate_thresholds,
)


def stripes_image(h: int = 512, w: int = 512) -> np.ndarray:
    """Full-frame "retina": red 200, blue 40, green alternating 100 / 140 by column."""
    img = np.zeros((h, w, 3), np.uint8)
    img[..., 0] = 200
    img[:, ::2, 1] = 100
    img[:, 1::2, 1] = 140
    img[..., 2] = 40
    return img


# ----------------------------------------------------------------------------------------------- scores
def test_scores_hand_checked_stripes():
    # 512 x 512 bright image -> FOV = whole image (fraction 1.0), longest side already 512 -> no resize.
    # 4-neighbour Laplacian of the green column stripes: vertical second difference 0; horizontal at a "100"
    # pixel 140 + 140 - 2*100 = +80, at a "140" pixel 100 + 100 - 280 = -80 (reflect-101 border keeps the
    # pattern). Equal counts of +80 / -80 -> mean 0, variance = 80^2 = 6400.
    # brightness_v = mean(max channel) = 200 (red); no channel > 250 -> glare 0.
    s = quality_scores(stripes_image())
    assert s["fov_found"] is True
    assert s["fov_fraction"] == pytest.approx(1.0)
    assert s["blur"] == pytest.approx(6400.0)
    assert s["brightness_v"] == pytest.approx(200.0)
    assert s["glare"] == 0.0 and s["glare_white"] == 0.0
    assert s["brightness"] == s["brightness_l"]


def test_glare_fraction_hand_checked():
    # 64 x 64 block with red = 255 in a 512 x 512 FOV: any-channel glare = 4096 / 262144 = 0.015625;
    # green / blue stay <= 250 so white glare = 0. Making the block white gives white glare 0.015625 too.
    img = stripes_image()
    img[:64, :64, 0] = 255
    s = quality_scores(img)
    assert s["glare_any"] == pytest.approx(4096 / 262144)
    assert s["glare_white"] == 0.0
    img[:64, :64] = 255
    s = quality_scores(img, glare_mode="white")
    assert s["glare"] == pytest.approx(4096 / 262144)
    assert s["glare_any"] == pytest.approx(4096 / 262144)


def test_blur_is_camera_size_independent(make_fundus):
    small = quality_scores(make_fundus(480, 640, seed=1))["blur"]
    large = quality_scores(make_fundus(1200, 1600, seed=1))["blur"]
    assert abs(small - large) / small < 0.15


def test_invalid_modes_raise(make_fundus):
    with pytest.raises(ValueError):
        quality_scores(make_fundus(), glare_mode="bogus")
    with pytest.raises(ValueError):
        quality_scores(make_fundus(), brightness_mode="bogus")
    with pytest.raises(ValueError):
        quality_scores(np.zeros((0, 0, 3), np.uint8))


# ----------------------------------------------------------------------------------------------- check
def test_clean_fundus_passes(make_fundus):
    for seed in range(3):
        res = quality_check(make_fundus(seed=seed))
        assert res["ok"] is True, res
        assert res["reasons"] == [] and res["codes"] == []
        assert set(res["scores"]) == {"blur", "brightness", "glare"}
        assert res["fov"]["found"] is True


def test_strong_blur_flagged(make_fundus):
    img, label = D.apply_degradation(make_fundus(), "gaussian_blur", -1)
    assert label == "blurry"
    res = quality_check(img)
    assert res["ok"] is False
    assert "blurry" in res["codes"]
    assert REASON_TEXT["blurry"] in res["reasons"]
    assert "blurry" in res["reasons"][0].lower()


def test_dark_flagged_and_blur_not_double_reported(make_fundus):
    img, label = D.apply_degradation(make_fundus(), "under_exposure", -1)
    assert label == "dark"
    res = quality_check(img)
    assert res["ok"] is False
    assert res["codes"] == ["dark"]
    assert "too dark" in res["reasons"][0]


def test_glare_flagged(make_fundus):
    img = D.add_glare(make_fundus(), n_blobs=8, radius_frac=0.14, rng=0)
    res = quality_check(img)
    assert res["ok"] is False
    assert "glare" in res["codes"]
    assert any("glare" in r.lower() for r in res["reasons"])


def test_no_fundus_flagged():
    res = quality_check(np.zeros((300, 400, 3), np.uint8))
    assert res["ok"] is False
    assert res["codes"][0] == "no_fundus"
    assert "Retina not found" in res["reasons"][0]
    assert res["fov"]["found"] is False and res["fov"]["fraction"] == 0.0


def test_partial_fov_flagged(make_fundus):
    img, label = D.apply_degradation(make_fundus(), "partial_fov", -1, rng=0)
    assert label == "no_fundus"
    assert "no_fundus" in quality_check(img)["codes"]


def test_check_scores_rules_and_order():
    th = {"blur_min": 10, "brightness_min": 50, "brightness_max": 200, "glare_max": 0.1, "fov_fraction_min": 0.2}
    base = {"blur": 20.0, "brightness": 100.0, "glare": 0.0, "fov_found": True, "fov_fraction": 0.5}
    assert quality_check_scores(base, th)["ok"] is True
    assert quality_check_scores({**base, "blur": 9.9}, th)["codes"] == ["blurry"]
    assert quality_check_scores({**base, "blur": 10.0}, th)["ok"] is True  # strict "<" at the threshold
    assert quality_check_scores({**base, "brightness": 210.0}, th)["codes"] == ["bright"]
    assert quality_check_scores({**base, "glare": 0.2, "blur": 1.0}, th)["codes"] == ["blurry", "glare"]
    assert quality_check_scores({**base, "fov_fraction": 0.1}, th)["codes"] == ["no_fundus"]
    assert quality_check_scores({**base, "fov_found": False, "brightness": 5.0}, th)["codes"] == ["no_fundus", "dark"]


def test_thresholds_files(tmp_path):
    d = load_thresholds(tmp_path / "missing.json")
    assert d == DEFAULT_THRESHOLDS and d["tuned_on"] == NOT_TUNED and is_provisional(d)
    p = tmp_path / "quality.json"
    p.write_text(json.dumps({"blur_min": 33.0, "tuned_on": "marks.csv (100 images)", "method": "rules"}),
                 encoding="utf-8")
    t = load_thresholds(p)
    assert t["blur_min"] == 33.0 and t["glare_max"] == DEFAULT_THRESHOLDS["glare_max"]
    assert not is_provisional(t)
    with pytest.raises(ValueError):
        validate_thresholds({"brightness_min": 200, "brightness_max": 100})
    with pytest.raises(ValueError):
        validate_thresholds({"blur_min": "abc"})


def test_config_matches_defaults():
    cfg = load_config(SAFETY_CONFIG_PATH)
    assert cfg["quality"]["thresholds"] == DEFAULT_THRESHOLDS
    assert cfg["quality"]["scoring"] == DEFAULT_SCORE_PARAMS


# ----------------------------------------------------------------------------------------------- degradations
def test_degradation_primitives_hand_checked():
    flat = np.full((64, 64, 3), 200, np.uint8)
    # exposure: 255 * 0.5 * (200 / 255) = 100
    assert np.all(D.adjust_exposure(flat, 0.5) == 100)
    # blur kernels sum to 1, so a constant image stays constant
    for out in (D.gaussian_blur(flat, 3.0), D.motion_blur(flat, 9, 30.0), D.defocus_blur(flat, 4)):
        assert np.abs(out.astype(int) - 200).max() <= 1
    assert np.array_equal(D.gaussian_blur(flat, 0.0), flat)
    pf = D.partial_fov(flat, 0.25, "left")  # 16 of 64 columns kept
    assert np.all(pf[:, :16] == 200) and np.all(pf[:, 16:] == 0)
    g = D.add_glare(np.full((128, 128, 3), 100, np.uint8), n_blobs=1, radius_frac=0.1, rng=0)
    assert (g.min(axis=2) == 255).any()  # saturated white core


def test_degradation_registry(make_fundus):
    img = make_fundus(240, 320)
    suite = D.degradation_suite(img, seed=0)
    assert len(suite) == sum(len(d.levels) for d in D.DEGRADATIONS.values())
    for item in suite:
        assert item["image"].shape == img.shape and item["image"].dtype == np.uint8
        assert item["label"] in QUALITY_LABELS
    for kind in D.TEXTURE_KINDS:
        t = D.random_texture(50, 70, kind, rng=1)
        assert t.shape == (50, 70, 3) and t.dtype == np.uint8
    with pytest.raises(KeyError):
        D.apply_degradation(img, "nope")
    out, lab = D.random_degradation(img, rng=3, p_good=1.0)
    assert lab == "good" and out.shape == img.shape


# ----------------------------------------------------------------------------------------------- optional CNN
def test_quality_cnn_forward_predict_and_onnx(make_fundus, tmp_path):
    torch = pytest.importorskip("torch")
    from ropnet.safety.quality_cnn import (
        OnnxQualityCNN,
        QualityCNN,
        export_onnx,
        load_quality_cnn,
        predict,
        prepare_input,
        save_quality_cnn,
    )

    # normalisation: pixel 128 -> (128 / 255 - 0.5) / 0.25 = 0.0078431
    x = prepare_input(np.full((10, 20, 3), 128, np.uint8), size=32)
    assert x.shape == (3, 32, 32) and x.dtype == np.float32
    assert x[:, 16, 16] == pytest.approx([(128 / 255 - 0.5) / 0.25] * 3, abs=1e-6)
    assert x[:, 0, 16] == pytest.approx([-2.0] * 3)  # letterbox padding is black: (0 - 0.5) / 0.25

    torch.manual_seed(0)
    model = QualityCNN(width=8).eval()
    assert sum(p.numel() for p in model.parameters()) < 100_000
    logits = model(torch.from_numpy(np.stack([prepare_input(make_fundus(), 64)] * 2)))
    assert tuple(logits.shape) == (2, len(QUALITY_LABELS))
    preds = predict(model, [make_fundus(), np.zeros((50, 50, 3), np.uint8)], size=64, device="cpu")
    assert len(preds) == 2
    for p in preds:
        assert p["label"] in QUALITY_LABELS and p["ok"] == (p["label"] == "good")
        assert sum(p["probs"].values()) == pytest.approx(1.0, abs=1e-5)

    save_quality_cnn(model, tmp_path / "q.pt", {"size": 64})
    m2, meta = load_quality_cnn(tmp_path / "q.pt")
    assert meta["size"] == 64
    p2 = predict(m2, [make_fundus()], size=64, device="cpu")[0]
    assert p2["probs"] == pytest.approx(preds[0]["probs"], abs=1e-6)

    export_onnx(model, tmp_path / "q.onnx", size=64)
    runner = OnnxQualityCNN(tmp_path / "q.onnx")
    p3 = runner.predict([make_fundus()])[0]
    assert p3["label"] == preds[0]["label"]
    assert p3["probs"] == pytest.approx(preds[0]["probs"], abs=1e-4)


def test_quality_cnn_training_smoke(make_fundus):
    pytest.importorskip("torch")
    from ropnet.safety.quality_cnn import train_quality_cnn

    goods = [make_fundus(120, 160, seed=s) for s in range(4)]
    model, hist = train_quality_cnn(goods, cfg={"size": 48, "width": 4, "epochs": 1, "steps_per_epoch": 2,
                                                "batch": 4}, device="cpu")
    assert len(hist["train_loss"]) == 1 and 0.0 <= hist["val_accuracy"][0] <= 1.0
    assert hist["n_train_sources"] == 3 and hist["n_val_sources"] == 1


def test_compare_with_rules_hand_checked():
    pytest.importorskip("torch")
    from ropnet.safety.quality_cnn import compare_with_rules

    labels = ["good", "good", "good", "blurry", "dark", "glare"]
    # rules fail [0,0,1,1,0,0] -> tp 1, fn 2, tn 2, fp 1 -> sens 1/3, spec 2/3, balanced accuracy 0.5
    # cnn   fail [0,0,0,1,1,0] -> tp 2, fn 1, tn 3, fp 0 -> sens 2/3, spec 1,   balanced accuracy 5/6
    rule_ok = [True, True, False, False, True, True]
    cnn_ok = [True, True, True, False, False, True]
    r = compare_with_rules(labels, rule_ok, cnn_ok)
    assert r["rules"]["balanced_accuracy"] == pytest.approx(0.5)
    assert r["cnn"]["balanced_accuracy"] == pytest.approx(5 / 6)
    assert r["better"] == "cnn" and r["n"] == 6
    assert compare_with_rules(labels, rule_ok, cnn_ok, min_gain=0.4)["better"] == "rules"  # 5/6 <= 0.5 + 0.4
    assert compare_with_rules(labels, rule_ok, rule_ok)["better"] == "rules"  # ties keep the rules
