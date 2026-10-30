"""ML service in real mode with tiny fixture ONNX models (exact INTERFACES section 3/4 names and shapes).

Covers: health, temperature calibration (hand-checked), OOD flag -> NOT_SURE, quality failure -> RETAKE, bleeding
probe on/off, per-component stub fallback (missing / corrupt / wrong-interface / hash-mismatch files), disc rescaling,
thread safety and warm-up.
"""
from __future__ import annotations

import base64
import math
import shutil
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fixtures_serve import (
    FIXTURE_SIZES,
    FIXTURE_VERSION,
    build_release,
    dark_png,
    fundus_png,
    serve_cfg,
)
from ropnet.explain.overlays import decode_png
from ropnet.serve import stub
from ropnet.serve.app import create_app
from ropnet.serve.inference import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    TIMING_KEYS,
    Analyzer,
    clean_json,
    rescale_disc,
    select_providers,
    severity_from_logits,
)
from ropnet.serve.schemas import AnalyzeResponse, HealthResponse


def _analyzer(release_dir, **kw) -> Analyzer:
    return Analyzer(cfg=serve_cfg(release_dir), **kw)


@pytest.fixture(scope="module")
def full_release(tmp_path_factory: pytest.TempPathFactory):
    return build_release(tmp_path_factory.mktemp("release_full"))


@pytest.fixture(scope="module")
def analyzer(full_release) -> Analyzer:
    return _analyzer(full_release)


def _no_timing(r: dict) -> dict:
    return {k: v for k, v in r.items() if k != "timing_ms"}


# ----------------------------------------------------------------------------------------------- hand-checked maths
def test_severity_from_logits_zero_logits() -> None:
    # logits (0, 0), T = 1: a = b = sigmoid(0) = 0.5
    # p_normal = 1 - a = 0.5, p_preplus = a (1 - b) = 0.25, p_plus = a b = 0.25
    # VSI = 1 + 4 (0.25 + 2 * 0.25) = 1 + 4 * 0.75 = 4.0
    s = severity_from_logits(np.array([0.0, 0.0]), None)
    assert s["probs"] == pytest.approx({"normal": 0.5, "preplus": 0.25, "plus": 0.25})
    assert s["vsi"] == pytest.approx(4.0)
    assert s["label"] == "normal" and s["confidence"] == pytest.approx(0.5) and s["calibrated"] is False


def test_temperature_scaling_hand_checked() -> None:
    # logits (2, -1), T = 2 -> z = (1, -0.5); a = sigmoid(1) = 0.7310586, b = sigmoid(-0.5) = 0.3775407
    # p = (1 - a, a (1 - b), a b) = (0.2689414, 0.7310586 * 0.6224593, 0.7310586 * 0.3775407)
    #   = (0.2689414, 0.4550542, 0.2760043);  VSI = 1 + 4 (0.4550542 + 2 * 0.2760043) = 5.0282517
    s = severity_from_logits(np.array([2.0, -1.0]), 2.0)
    assert [s["probs"][k] for k in ("normal", "preplus", "plus")] == pytest.approx(
        [0.2689414, 0.4550542, 0.2760043], abs=1e-6)
    assert s["vsi"] == pytest.approx(5.0282517, abs=1e-6)
    assert s["label"] == "preplus" and s["confidence"] == pytest.approx(0.4550542, abs=1e-6)
    assert s["calibrated"] is True


def test_rescale_disc_hand_checked() -> None:
    # 96 px disc/ridge image -> 128 px seg image: s = 128 / 96 = 4/3
    # x' = (47.5 + 0.5) * 4/3 - 0.5 = 63.5 ; y' = (23.5 + 0.5) * 4/3 - 0.5 = 31.5 ; d' = 12 * 4/3 = 16
    d = rescale_disc({"x": 47.5, "y": 23.5, "diameter_px": 12.0, "found": True}, 96, 128)
    assert d == pytest.approx({"x": 63.5, "y": 31.5, "diameter_px": 16.0, "found": True})
    # identity when sizes match
    assert rescale_disc({"x": 3.0, "y": 4.0, "diameter_px": 5.0}, 64, 64)["x"] == pytest.approx(3.0)


def test_clean_json_removes_nan_and_numpy_types() -> None:
    out = clean_json({"a": np.float32(1.5), "b": float("nan"), "c": [np.int64(3), np.inf], "d": np.bool_(True)})
    assert out == {"a": 1.5, "b": None, "c": [3, None], "d": True}
    assert type(out["a"]) is float and type(out["c"][0]) is int and type(out["d"]) is bool


def test_imagenet_constants_match_training() -> None:
    from ropnet.preprocess import augment

    assert np.allclose(IMAGENET_MEAN, augment.IMAGENET_MEAN) and np.allclose(IMAGENET_STD, augment.IMAGENET_STD)


def test_select_providers_cpu() -> None:
    # (device="auto"/"cuda" is exercised by the GPU latency measurement in docs/ML_SERVICE.md, not in unit tests:
    # it preloads CUDA DLLs, which pytest's faulthandler reports as noisy first-chance exceptions on Windows.)
    assert select_providers("cpu") == ["CPUExecutionProvider"]
    assert select_providers("CPU") == ["CPUExecutionProvider"]


# ----------------------------------------------------------------------------------------------- real pipeline
def test_health_reports_real_mode(full_release) -> None:
    with TestClient(create_app(cfg=serve_cfg(full_release))) as c:
        body = c.get("/health").json()
    HealthResponse.model_validate(body)
    assert body["mode"] == "real" and body["model_version"] == FIXTURE_VERSION
    assert body["components"] == {k: True for k in ("severity", "vessel", "disc", "ridge", "ood", "bleeding")}
    assert "CPUExecutionProvider" in body["providers"]
    assert body["stub_components"] == [] and body["problems"] == []
    assert body["calibrated"] is True and body["sizes"] == FIXTURE_SIZES


def test_real_analysis_applies_calibration(analyzer: Analyzer) -> None:
    r = analyzer.analyze(fundus_png())
    AnalyzeResponse.model_validate(r)
    assert r["model_version"] == FIXTURE_VERSION and r["stub_components"] == []
    sev = r["severity"]
    # fixture plus logits are the constant (2, -1); calibration.json T = 2 -> hand values above
    assert sev["calibrated"] is True and sev["temperature"] == 2.0
    assert [sev["probs"][k] for k in ("normal", "preplus", "plus")] == pytest.approx(
        [0.2689414, 0.4550542, 0.2760043], abs=1e-5)
    assert sev["vsi"] == pytest.approx(5.0282517, abs=1e-4)
    # policy fixture: max p = 0.455 >= tau_conf 0.4; p_plus 0.276 < 0.5, VSI 5.03 < 7; p1 + p2 = 0.731 >= 0.5
    assert r["decision"] == {"code": "REFER_REVIEW",
                             "reasons": ["Pre-plus or plus signs — specialist review advised"]}
    assert r["ood"]["flag"] is False and isinstance(r["ood"]["distance"], float)
    assert r["bleeding"]["available"] is True and 0.0 <= r["bleeding"]["prob"] <= 1.0
    assert 0.0 <= r["rop_prob"] <= 1.0
    # ROP-signs reading for the app: the release t_rop (policy fixture 0.999) and the flag the rule uses
    assert sev["rop_threshold"] == 0.999 and sev["rop_prob"] < 0.999 and sev["rop_flag"] is False
    assert sum(sev["stage_probs"].values()) == pytest.approx(1.0, abs=1e-5)
    assert set(r["timing_ms"]) == set(TIMING_KEYS) and all(v >= 0 for v in r["timing_ms"].values())


def test_without_calibration_file_probs_are_uncalibrated(tmp_path) -> None:
    rel = build_release(tmp_path / "rel", temperature=None)
    r = _analyzer(rel).analyze(fundus_png())
    # T = 1: a = sigmoid(2) = 0.8807971, b = sigmoid(-1) = 0.2689414
    # p = (0.1192029, 0.8807971 * 0.7310586, 0.8807971 * 0.2689414) = (0.1192029, 0.6439142, 0.2368829)
    # VSI = 1 + 4 (0.6439142 + 2 * 0.2368829) = 1 + 4 * 1.1176800 = 5.4707200
    sev = r["severity"]
    assert sev["calibrated"] is False and sev["temperature"] is None
    assert [sev["probs"][k] for k in ("normal", "preplus", "plus")] == pytest.approx(
        [0.1192029, 0.6439142, 0.2368829], abs=1e-5)
    assert sev["vsi"] == pytest.approx(5.4707200, abs=1e-4)
    assert r["stub_components"] == ["calibration"]


def test_ood_flag_gives_not_sure(tmp_path) -> None:
    rel = build_release(tmp_path / "rel", ood="flag")
    r = _analyzer(rel).analyze(fundus_png())
    assert r["ood"]["flag"] is True and r["ood"]["threshold"] == 0.0 and r["ood"]["distance"] > 0.0
    assert r["decision"] == {"code": "NOT_SURE", "reasons": ["Unusual image — please refer"]}


def test_quality_failure_beats_ood_flag(tmp_path) -> None:
    rel = build_release(tmp_path / "rel", ood="flag")
    r = _analyzer(rel).analyze(dark_png())
    assert r["quality"]["ok"] is False
    assert r["decision"]["code"] == "RETAKE" and r["decision"]["reasons"] == r["quality"]["reasons"]


def test_low_confidence_gives_not_sure(full_release) -> None:
    a = _analyzer(full_release)
    a.policy_th = {**a.policy_th, "tau_conf": 0.5}  # calibrated max prob is 0.455 < 0.5
    assert a.analyze(fundus_png())["decision"] == {"code": "NOT_SURE",
                                                   "reasons": ["Model not confident — please refer"]}


def test_bleeding_unavailable_file(tmp_path) -> None:
    rel = build_release(tmp_path / "rel", bleeding="unavailable")
    a = _analyzer(rel)
    r = a.analyze(fundus_png())
    assert r["bleeding"]["available"] is False and r["bleeding"]["prob"] is None
    assert "folded into the OOD flag" in r["bleeding"]["reason"]
    assert "bleeding" not in r["stub_components"]  # a documented decision, not a stub
    assert a.components["bleeding"] is False


def test_missing_vessel_model_is_stubbed_individually(tmp_path) -> None:
    rel = build_release(tmp_path / "rel", vessel=False)
    a = _analyzer(rel)
    r = a.analyze(fundus_png())
    assert r["model_version"] == FIXTURE_VERSION and a.mode == "real"
    assert r["stub_components"] == ["vessel"] and a.components["vessel"] is False
    assert not r["decision"]["reasons"] or r["decision"]["reasons"][0] != stub.DEMO_REASON


def test_missing_severity_model_means_stub_version(tmp_path) -> None:
    rel = build_release(tmp_path / "rel", severity=False)
    a = _analyzer(rel)
    r = a.analyze(fundus_png())
    assert r["model_version"] == "STUB" and a.mode == "stub"
    assert r["decision"]["reasons"][0] == stub.DEMO_REASON
    assert {"severity", "calibration", "ood", "bleeding"} <= set(r["stub_components"])
    assert "vessel" not in r["stub_components"] and r["severity"]["calibrated"] is False
    assert a.components == {"severity": False, "vessel": True, "disc": True, "ridge": True, "ood": False,
                            "bleeding": False}


def test_corrupt_onnx_falls_back_to_stub(tmp_path) -> None:
    rel = build_release(tmp_path / "rel", release_json=False)
    (rel / "ridge.onnx").write_bytes(b"this is not an onnx model")
    a = _analyzer(rel)
    assert a.components["ridge"] is False and any("ridge.onnx" in p for p in a.problems)
    r = a.analyze(fundus_png())
    assert "ridge" in r["stub_components"] and r["model_version"] == "severity-unversioned"


def test_wrong_interface_is_rejected(tmp_path) -> None:
    rel = build_release(tmp_path / "rel", release_json=False)
    shutil.copyfile(rel / "disc.onnx", rel / "vessel.onnx")  # 3 input channels, vessel needs 4
    a = _analyzer(rel)
    assert a.components["vessel"] is False
    assert any("expected 4 input channels" in p for p in a.problems)


def test_hash_mismatch_is_rejected(tmp_path) -> None:
    rel = build_release(tmp_path / "rel")
    (rel / "policy.json").write_text('{"tau_conf": 0.1}', encoding="utf-8")  # changed after release.json
    a = _analyzer(rel)
    assert any("policy.json: SHA-256" in p for p in a.problems)
    assert "policy_thresholds" in a.stub_components and a.policy_th["tau_conf"] == 0.5  # provisional default


def test_invalid_calibration_is_ignored(tmp_path) -> None:
    rel = build_release(tmp_path / "rel", release_json=False)
    (rel / "calibration.json").write_text('{"temperature": -1}', encoding="utf-8")
    a = _analyzer(rel)
    assert a.temperature is None and "calibration" in a.stub_components


def test_evidence_geometry(analyzer: Analyzer) -> None:
    r = analyzer.analyze(fundus_png())
    ev = r["evidence"]
    size = FIXTURE_SIZES["seg_size"]
    assert ev["overlay_size"] == size
    for key in ("vessels_png", "ridge_png", "gradcam_png"):
        img = decode_png(base64.b64decode(ev["overlays"][key]))
        assert img.shape == (size, size, 3)
    assert 0.0 <= ev["disc"]["x"] < size and 0.0 <= ev["disc"]["y"] < size and ev["disc"]["diameter_px"] > 0
    vf = ev["vessel_features"]
    assert all(math.isfinite(vf[k]) for k in ("tortuosity_top10", "tortuosity_median", "width_top20_px", "density"))
    assert isinstance(vf["branches"], int) and vf["branches"] >= 0


def test_real_mode_is_deterministic_and_thread_safe(analyzer: Analyzer) -> None:
    imgs = [fundus_png(seed=s) for s in (0, 1, 0, 1, 2, 2)]
    sequential = [_no_timing(analyzer.analyze(b)) for b in imgs]
    with ThreadPoolExecutor(max_workers=4) as pool:
        parallel = [_no_timing(r) for r in pool.map(analyzer.analyze, imgs)]
    assert parallel == sequential
    assert sequential[0] == sequential[2] and sequential[0] != sequential[1]


def test_warmup_runs_every_stage(full_release) -> None:
    a = _analyzer(full_release, warmup=True)
    assert a.warmup_error is None and a.warmup_ms is not None and a.warmup_ms > 0


def test_rop_signs_rule_refers_for_review(full_release) -> None:
    """The service passes its ROP-signs probability to the policy: with the plus rules out of the way, a low t_rop
    turns the decision into REFER_REVIEW with the ROP reason; the probability is also kept in severity."""
    from ropnet.safety.policy import REASONS

    a = _analyzer(full_release)
    a.policy_th = {**a.policy_th, "t_review": 0.99, "t_rop": 0.0}
    r = a.analyze(fundus_png())
    assert 0.0 <= r["severity"]["rop_prob"] <= 1.0 and r["severity"]["rop_prob"] == r["rop_prob"]
    assert r["decision"] == {"code": "REFER_REVIEW", "reasons": [REASONS["rop"]]}
    assert r["severity"]["rop_threshold"] == 0.0 and r["severity"]["rop_flag"] is True
    a.policy_th = {**a.policy_th, "t_rop": 0.999}
    r = a.analyze(fundus_png())
    assert r["decision"]["code"] == "NO_REFERRAL"
    assert r["severity"]["rop_threshold"] == 0.999 and r["severity"]["rop_flag"] is False


def test_rop_signs_fields_are_null_when_the_rule_is_off(full_release) -> None:
    """A t_rop above 1 switches the ROP-signs rule off (tuning.ROP_RULE_OFF): no threshold, no flag."""
    a = _analyzer(full_release)
    a.policy_th = {**a.policy_th, "t_rop": 2.0}
    sev = a.analyze(fundus_png())["severity"]
    assert sev["rop_prob"] is not None and sev["rop_threshold"] is None and sev["rop_flag"] is None
