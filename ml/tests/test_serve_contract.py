"""Response contract of POST /v1/analyze against CLAUDE.md B8, in stub mode and real mode (fixture ONNX models).

The template below is the B8 JSON copied from CLAUDE.md. Every key must be present in every response, with the
same JSON type (numbers are numbers, never NaN; ``null`` only where a value is truly unavailable). Extra top-level
keys are limited to the ones docs/INTERFACES.md section 6 allows.
"""
from __future__ import annotations

import base64
import json
import math
from typing import Any

import pytest
from fastapi.testclient import TestClient

from fixtures_serve import build_release, dark_png, fundus_jpg, fundus_png, serve_cfg
from ropnet.config import DISCLAIMER
from ropnet.serve.app import create_app
from ropnet.serve.schemas import AnalyzeResponse, HealthResponse

# CLAUDE.md B8 response (verbatim structure).
B8_TEMPLATE: dict[str, Any] = {
    "model_version": "severity-effb3-YYYY.MM.DD",
    "quality": {"ok": True, "reasons": [], "scores": {"blur": 0, "brightness": 0, "glare": 0}},
    "ood": {"flag": False, "distance": 0, "threshold": 0},
    "severity": {"vsi": 0, "probs": {"normal": 0, "preplus": 0, "plus": 0}, "label": "", "confidence": 0,
                 "calibrated": True},
    "bleeding": {"prob": 0, "available": True},
    "decision": {"code": "NO_REFERRAL", "reasons": []},
    "evidence": {"vessel_features": {"tortuosity_top10": 0, "tortuosity_median": 0, "width_top20_px": 0,
                                     "density": 0, "branches": 0},
                 "overlays": {"vessels_png": "base64", "ridge_png": "base64", "gradcam_png": "base64"},
                 "disc": {"x": 0, "y": 0, "diameter_px": 0}},
    "disclaimer": "Screening support only. Not a diagnosis.",
}
ALLOWED_TOP_LEVEL_EXTRAS = {"rop_prob", "timing_ms", "stub_components"}
#: Paths that may be null when the component is unavailable (no OOD detector / no bleeding probe).
NULLABLE = {"ood.distance", "ood.threshold", "bleeding.prob"}
DECISION_CODES = {"RETAKE", "NOT_SURE", "REFER_URGENT", "REFER_REVIEW", "NO_REFERRAL"}


def check_against_template(template: Any, value: Any, path: str = "") -> None:
    """Recursive key / JSON-type check of ``value`` against the B8 ``template``."""
    if isinstance(template, dict):
        assert isinstance(value, dict), f"{path}: expected object, got {type(value).__name__}"
        for key, sub in template.items():
            p = f"{path}.{key}" if path else key
            assert key in value, f"missing key {p}"
            check_against_template(sub, value[key], p)
    elif isinstance(template, bool):
        assert isinstance(value, bool), f"{path}: expected bool, got {value!r}"
    elif isinstance(template, (int, float)):
        if value is None:
            assert path in NULLABLE, f"{path}: null not allowed"
            return
        assert isinstance(value, (int, float)) and not isinstance(value, bool), f"{path}: expected number"
        assert math.isfinite(value), f"{path}: non-finite number"
    elif isinstance(template, str):
        assert isinstance(value, str), f"{path}: expected string, got {value!r}"
    elif isinstance(template, list):
        assert isinstance(value, list), f"{path}: expected list"
        assert all(isinstance(v, str) for v in value), f"{path}: reasons must be strings"


def _reject_constant(name: str) -> None:
    raise AssertionError(f"non-JSON constant {name} in response")


@pytest.fixture(scope="module", params=["stub", "real"])
def client(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory):
    rel = tmp_path_factory.mktemp(f"release_{request.param}")
    if request.param == "real":
        build_release(rel)
    with TestClient(create_app(cfg=serve_cfg(rel))) as c:
        c.mode = request.param  # type: ignore[attr-defined]
        yield c


@pytest.mark.parametrize("image,ctype", [(fundus_png, "image/png"), (fundus_jpg, "image/jpeg"),
                                         (dark_png, "image/png")])
def test_analyze_matches_b8_contract(client: TestClient, image, ctype: str) -> None:
    r = client.post("/v1/analyze", files={"image": ("eye", image(), ctype)})
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("application/json")
    body = json.loads(r.text, parse_constant=_reject_constant)  # NaN / Infinity would raise here

    check_against_template(B8_TEMPLATE, body)
    AnalyzeResponse.model_validate(body)
    assert set(body) - set(B8_TEMPLATE) <= ALLOWED_TOP_LEVEL_EXTRAS
    assert body["disclaimer"] == DISCLAIMER

    sev = body["severity"]
    p = [sev["probs"][k] for k in ("normal", "preplus", "plus")]
    assert all(0.0 <= v <= 1.0 for v in p) and sum(p) == pytest.approx(1.0, abs=1e-6)
    assert sev["vsi"] == pytest.approx(1 + 4 * (p[1] + 2 * p[2]), abs=1e-9)
    assert 1.0 <= sev["vsi"] <= 9.0
    assert sev["confidence"] == pytest.approx(max(p))
    assert sev["label"] == ("normal", "preplus", "plus")[p.index(max(p))]
    # ROP-signs reading (docs/INTERFACES.md section 6): the flag is the probability against the release t_rop
    assert {"rop_prob", "rop_threshold", "rop_flag"} <= set(sev)
    if sev["rop_threshold"] is None:
        assert sev["rop_flag"] is None
    else:
        assert sev["rop_flag"] is (sev["rop_prob"] >= sev["rop_threshold"])
    assert body["decision"]["code"] in DECISION_CODES and body["decision"]["reasons"]
    for key in ("vessels_png", "ridge_png", "gradcam_png"):
        assert base64.b64decode(body["evidence"]["overlays"][key], validate=True).startswith(b"\x89PNG")

    if client.mode == "stub":  # type: ignore[attr-defined]
        assert body["model_version"] == "STUB" and sev["calibrated"] is False
        assert body["decision"]["reasons"][0] == "Demo mode — not trained"
        assert "severity" in body["stub_components"]
    else:
        assert body["model_version"] != "STUB" and sev["calibrated"] is True
        assert body["stub_components"] == []
        assert body["ood"]["distance"] is not None and body["bleeding"]["prob"] is not None


def test_health_contract(client: TestClient) -> None:
    body = client.get("/health").json()
    HealthResponse.model_validate(body)
    assert body["mode"] == client.mode  # type: ignore[attr-defined]
    assert set(body["components"]) == {"severity", "vessel", "disc", "ridge", "ood", "bleeding"}
    assert body["disclaimer"] == DISCLAIMER


def test_error_responses_carry_disclaimer(client: TestClient) -> None:
    r = client.post("/v1/analyze", files={"image": ("a.txt", b"hi", "text/plain")})
    assert r.status_code == 415
    assert r.json()["disclaimer"] == DISCLAIMER and set(r.json()["error"]) == {"code", "message"}
