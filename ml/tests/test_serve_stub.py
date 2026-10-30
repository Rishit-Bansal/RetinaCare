"""ML service in stub mode (no release bundle): labelling, determinism, uploads, model card, CORS.

Synthetic images only (fixtures_serve); no dataset or trained model is used.
"""
from __future__ import annotations

import base64
import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from fixtures_serve import dark_png, fundus_jpg, fundus_png, serve_cfg
from ropnet.config import DISCLAIMER
from ropnet.serve import stub
from ropnet.serve.app import create_app
from ropnet.serve.schemas import AnalyzeResponse, ErrorResponse, HealthResponse, ModelCardFallback

ALL_STUB = {"severity", "vessel", "disc", "ridge", "calibration", "ood", "bleeding", "quality_thresholds",
            "policy_thresholds"}


@pytest.fixture(scope="module")
def stub_dir(tmp_path_factory: pytest.TempPathFactory):
    return tmp_path_factory.mktemp("empty_release")


@pytest.fixture(scope="module")
def client(stub_dir):
    with TestClient(create_app(cfg=serve_cfg(stub_dir))) as c:
        yield c


def _post(client: TestClient, data: bytes, ctype: str = "image/png", name: str = "eye.png", **fields: str):
    return client.post("/v1/analyze", files={"image": (name, data, ctype)}, data=fields)


def _strip_timing(r: dict) -> dict:
    return {k: v for k, v in r.items() if k != "timing_ms"}


# ----------------------------------------------------------------------------------------------- health / card
def test_health_reports_stub_mode(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    HealthResponse.model_validate(body)
    assert body["status"] == "ok" and body["mode"] == "stub" and body["model_version"] == "STUB"
    assert body["components"] == {k: False for k in ("severity", "vessel", "disc", "ridge", "ood", "bleeding")}
    assert body["providers"] == []
    assert body["disclaimer"] == DISCLAIMER
    assert "X-Request-ID" in r.headers


def test_model_card_fallback_when_missing(client: TestClient) -> None:
    r = client.get("/model-card")
    assert r.status_code == 200
    body = r.json()
    ModelCardFallback.model_validate(body)
    assert body["trained"] is False and body["message"] == "not trained yet"
    assert body["disclaimer"] == DISCLAIMER


def test_model_card_served_when_present(tmp_path) -> None:
    card = tmp_path / "model_card.json"
    card.write_text(json.dumps({"trained": True, "model_version": "severity-x", "metrics": {"source": "eval"}}),
                    encoding="utf-8")
    with TestClient(create_app(cfg=serve_cfg(tmp_path, model_card=card))) as c:
        body = c.get("/model-card").json()
    assert body["trained"] is True and body["model_version"] == "severity-x"
    assert body["metrics"] == {"source": "eval"} and body["disclaimer"] == DISCLAIMER


def test_model_card_unreadable_falls_back(tmp_path) -> None:
    card = tmp_path / "model_card.json"
    card.write_text("{not json", encoding="utf-8")
    with TestClient(create_app(cfg=serve_cfg(tmp_path, model_card=card))) as c:
        body = c.get("/model-card").json()
    assert body["trained"] is False and body["message"] == "not trained yet" and "error" in body


# ----------------------------------------------------------------------------------------------- analyze (stub)
def test_analyze_stub_is_clearly_labelled(client: TestClient) -> None:
    r = _post(client, fundus_png())
    assert r.status_code == 200, r.text
    body = r.json()
    AnalyzeResponse.model_validate(body)
    assert body["model_version"] == "STUB"
    assert body["severity"]["calibrated"] is False
    # no release policy is applied to a stub ROP head: the app shows the ROP-signs reading as unknown
    assert body["severity"]["rop_threshold"] is None and body["severity"]["rop_flag"] is None
    assert body["decision"]["reasons"][0] == stub.DEMO_REASON == "Demo mode — not trained"
    assert set(body["stub_components"]) == ALL_STUB
    assert body["ood"] == {"flag": False, "distance": None, "threshold": None}
    assert body["bleeding"]["available"] is False and body["bleeding"]["prob"] is None
    assert body["disclaimer"] == DISCLAIMER
    # quality check and classical vessel measurements still run for real
    assert body["quality"]["ok"] is True
    assert body["evidence"]["vessel_features"]["density"] > 0.0


def test_stub_is_deterministic_per_image(client: TestClient) -> None:
    a = _post(client, fundus_png(seed=3)).json()
    b = _post(client, fundus_png(seed=3)).json()
    c = _post(client, fundus_png(seed=4)).json()
    assert _strip_timing(a) == _strip_timing(b)
    assert a["severity"]["probs"] != c["severity"]["probs"]


def test_stub_accepts_jpeg_and_optional_fields(client: TestClient) -> None:
    r = _post(client, fundus_jpg(), "image/jpeg", "eye.jpg", ga_weeks="31.5", bw_grams="1450", pma_weeks="36",
              camera="retcam3")
    assert r.status_code == 200, r.text
    AnalyzeResponse.model_validate(r.json())


def test_quality_failure_gives_retake(client: TestClient) -> None:
    body = _post(client, dark_png()).json()
    assert body["quality"]["ok"] is False and body["quality"]["reasons"]
    assert body["decision"]["code"] == "RETAKE"
    assert body["decision"]["reasons"][0] == stub.DEMO_REASON
    assert body["decision"]["reasons"][1:] == body["quality"]["reasons"]


# ----------------------------------------------------------------------------------------------- bad uploads
def _error(r, status: int, code: str) -> None:
    assert r.status_code == status, r.text
    body = r.json()
    ErrorResponse.model_validate(body)
    assert body["error"]["code"] == code and body["disclaimer"] == DISCLAIMER


def test_missing_image_is_400(client: TestClient) -> None:
    _error(client.post("/v1/analyze", data={"ga_weeks": "30"}), 400, "missing_image")


def test_wrong_content_type_is_415(client: TestClient) -> None:
    _error(_post(client, b"hello", "text/plain", "a.txt"), 415, "unsupported_media_type")


def test_content_not_an_image_is_415(client: TestClient) -> None:
    _error(_post(client, b"GIF89a" + b"\x00" * 100, "image/png"), 415, "unsupported_media_type")


def test_corrupt_png_is_400(client: TestClient) -> None:
    _error(_post(client, b"\x89PNG\r\n\x1a\n" + b"\x00" * 200), 400, "invalid_image")


def test_tiny_image_is_400(client: TestClient) -> None:
    ok, buf = cv2.imencode(".png", np.zeros((8, 8, 3), np.uint8))
    assert ok
    _error(_post(client, buf.tobytes()), 400, "invalid_image")


def test_empty_upload_is_400(client: TestClient) -> None:
    _error(_post(client, b""), 400, "empty_image")


def test_upload_over_10_mb_is_413(client: TestClient) -> None:
    big = b"\x89PNG\r\n\x1a\n" + b"\x00" * (10 * 1024 * 1024)  # 10 MB + 8 bytes
    _error(_post(client, big), 413, "payload_too_large")


@pytest.mark.parametrize("field,value", [("ga_weeks", "abc"), ("bw_grams", "99999"), ("pma_weeks", "nan"),
                                         ("camera", "x" * 65)])
def test_invalid_form_fields_are_400(client: TestClient, field: str, value: str) -> None:
    _error(_post(client, fundus_png(), **{field: value}), 400, "invalid_field")


def test_unknown_route_is_json_404(client: TestClient) -> None:
    _error(client.get("/nope"), 404, "not_found")


def test_cors_allows_local_dev_origin(client: TestClient) -> None:
    r = client.options("/v1/analyze", headers={"Origin": "http://localhost:5173",
                                               "Access-Control-Request-Method": "POST"})
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"
    r2 = client.options("/v1/analyze", headers={"Origin": "https://evil.example.com",
                                                "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in r2.headers


# ----------------------------------------------------------------------------------------------- stub helpers
def test_image_seed_is_sha256_based() -> None:
    import hashlib

    data = b"abc"
    # SHA-256("abc") starts with ba7816bf8f01cfea -> first 8 bytes as a big-endian integer
    assert hashlib.sha256(data).hexdigest().startswith("ba7816bf8f01cfea")
    assert stub.image_seed(data) == 0xBA7816BF8F01CFEA
    assert stub.image_seed(data) != stub.image_seed(b"abd")


def test_stub_probs_are_consistent() -> None:
    for seed in range(20):
        sp = stub.stub_probs(seed)
        p = sp["probs"]
        assert p.shape == (3,) and np.all(p >= 0) and abs(p.sum() - 1.0) < 1e-12
        assert sp["vsi"] == pytest.approx(1 + 4 * (p[1] + 2 * p[2]))
        assert 0.0 <= sp["rop_prob"] <= 1.0 and abs(sp["stage_probs"].sum() - 1.0) < 1e-9
    assert np.array_equal(stub.stub_probs(7)["probs"], stub.stub_probs(7)["probs"])


def test_frangi_vessel_map_finds_dark_line() -> None:
    # 96x96 flat grey (160) with a 3-px dark (60) horizontal line on rows 47-49; FOV = everything.
    g = np.full((96, 96), 160, np.uint8)
    g[47:50, 10:86] = 60
    fov = np.ones_like(g, dtype=bool)
    m = stub.frangi_vessel_map(g, fov, sigmas=(1, 2), quantile=0.90, min_component_px=10)
    assert set(np.unique(m)) <= {0.0, 1.0} and m.sum() > 0
    rows = np.nonzero(m)[0]
    # nearly every detected pixel lies within 3 px of the line
    assert np.mean(np.abs(rows - 48) <= 3) > 0.9
    assert stub.frangi_vessel_map(g, np.zeros_like(fov)).sum() == 0


def test_stamp_label_only_touches_top_banner() -> None:
    img = np.full((200, 300, 3), 200, np.uint8)
    out = stub.stamp_label(img, stub.DEMO_LABEL)
    assert out.shape == img.shape and not np.array_equal(out[:10], img[:10])
    assert np.array_equal(out[100:], img[100:])


def test_stub_overlays_are_png(client: TestClient) -> None:
    body = _post(client, fundus_png()).json()
    for key in ("vessels_png", "ridge_png", "gradcam_png"):
        raw = base64.b64decode(body["evidence"]["overlays"][key])
        assert raw.startswith(b"\x89PNG\r\n\x1a\n")
