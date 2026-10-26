"""FastAPI ML service (CLAUDE.md B8; docs/INTERFACES.md section 6). Port 8000.

Run::

    .venv/Scripts/python.exe -m uvicorn ropnet.serve.app:app --port 8000

Endpoints:

* ``GET /health`` -> ``{"status": "ok", "mode": "real"|"stub", "model_version", "providers", "components", ...}``
* ``GET /model-card`` -> ``models/model_card.json`` or ``{"trained": false, "message": "not trained yet"}``
* ``POST /v1/analyze`` (multipart: ``image`` jpg/png <= 10 MB, optional ``ga_weeks``, ``bw_grams``, ``pma_weeks``,
  ``camera``) -> the CLAUDE.md B8 response. Errors: ``{"error": {"code", "message"}, "disclaimer"}`` with
  400 (bad / missing image or field), 413 (too large), 415 (not jpg/png), 503 (service not ready), 500.

Every response body carries ``"disclaimer": "Screening support only. Not a diagnosis."``.
"""
from __future__ import annotations

import json
import logging
import math
import sys
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from ropnet.config import DISCLAIMER
from ropnet.serve.artifacts import load_model_card, load_serve_config, resolve_model_card_path

__all__ = ["app", "create_app", "FIELD_RANGES"]

log = logging.getLogger("ropnet.serve")

#: Plausible ranges for the optional clinical form fields (values outside -> 400).
FIELD_RANGES: dict[str, tuple[float, float]] = {
    "ga_weeks": (20.0, 45.0),
    "bw_grams": (200.0, 6000.0),
    "pma_weeks": (20.0, 80.0),
}
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_JPEG_MAGIC = b"\xff\xd8\xff"
_LOCALHOST_REGEX = r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$"


# ----------------------------------------------------------------------------------------------- logging
class JsonFormatter(logging.Formatter):
    """One JSON object per log line (structured logging; never logs image content)."""

    def format(self, record: logging.LogRecord) -> str:
        out: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        extra = getattr(record, "fields", None)
        if isinstance(extra, dict):
            out.update(extra)
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out, default=str)


def _configure_logging(level: str) -> None:
    if any(getattr(h, "_ropnet", False) for h in log.handlers):
        log.setLevel(level.upper())
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    handler._ropnet = True  # type: ignore[attr-defined]
    log.addHandler(handler)
    log.setLevel(level.upper())
    log.propagate = False


# ----------------------------------------------------------------------------------------------- errors
class ApiError(Exception):
    """Error returned as ``{"error": {"code", "message"}, "disclaimer"}``."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status,
                        content={"error": {"code": code, "message": message}, "disclaimer": DISCLAIMER})


def _parse_number(name: str, raw: str | None) -> float | None:
    if raw is None or str(raw).strip() == "":
        return None
    try:
        val = float(str(raw).strip())
    except ValueError:
        raise ApiError(400, "invalid_field", f"{name} must be a number") from None
    lo, hi = FIELD_RANGES[name]
    if not math.isfinite(val) or not lo <= val <= hi:
        raise ApiError(400, "invalid_field", f"{name} must be between {lo:g} and {hi:g}")
    return val


def _sniff_type(head: bytes) -> str | None:
    if head.startswith(_PNG_MAGIC):
        return "image/png"
    if head.startswith(_JPEG_MAGIC):
        return "image/jpeg"
    return None


# ----------------------------------------------------------------------------------------------- app factory
def create_app(analyzer: Any | None = None, release_dir: str | Path | None = None, device: str | None = None,
               cfg: dict[str, Any] | None = None) -> FastAPI:
    """Build the FastAPI app. The :class:`~ropnet.serve.inference.Analyzer` is created (and warmed up) at start-up
    unless one is passed in. Configuration is read when the app is created (environment overrides apply)."""
    config = cfg if cfg is not None else load_serve_config()
    _configure_logging(str(config.get("log_level", "INFO")))
    max_bytes = int(float(config.get("max_upload_mb", 10)) * 1024 * 1024)
    allowed = {str(t).lower() for t in config.get("allowed_content_types", ["image/jpeg", "image/png"])}
    card_path = resolve_model_card_path(None, config)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if app.state.analyzer is None:
            from ropnet.serve.inference import Analyzer

            t0 = time.perf_counter()
            app.state.analyzer = await run_in_threadpool(Analyzer, release_dir, device, config)
            log.info("ML service ready", extra={"fields": {
                "mode": app.state.analyzer.mode, "model_version": app.state.analyzer.model_version,
                "providers": app.state.analyzer.providers, "startup_ms": round((time.perf_counter() - t0) * 1e3)}})
        yield

    app = FastAPI(title="ROP screening ML service", version="1.0.0", lifespan=lifespan,
                  description=f"Vessel-guided ROP severity scoring. {DISCLAIMER}")
    app.state.analyzer = analyzer
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(config.get("cors_origins") or []),
        allow_origin_regex=_LOCALHOST_REGEX,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def access_log(request: Request, call_next: Any) -> Any:
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:  # noqa: BLE001
            log.exception("unhandled error", extra={"fields": {"request_id": rid, "path": request.url.path}})
            response = _error(500, "internal_error", "internal error while processing the request")
        response.headers["X-Request-ID"] = rid
        log.info("request", extra={"fields": {
            "request_id": rid, "method": request.method, "path": request.url.path, "status": response.status_code,
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 1)}})
        return response

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
        return _error(exc.status, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(x) for x in first.get("loc", []) if x != "body")
        return _error(400, "invalid_request", f"{loc}: {first.get('msg', 'invalid request')}" if loc
                      else "invalid request")

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        return _error(exc.status_code, code, str(exc.detail))

    def _analyzer() -> Any:
        a = app.state.analyzer
        if a is None:
            raise ApiError(503, "not_ready", "ML service is starting, try again shortly")
        return a

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return _analyzer().health()

    @app.get("/model-card")
    async def model_card() -> dict[str, Any]:
        return load_model_card(card_path)

    @app.post("/v1/analyze")
    async def analyze(
        image: UploadFile | None = File(None),
        ga_weeks: str | None = Form(None),
        bw_grams: str | None = Form(None),
        pma_weeks: str | None = Form(None),
        camera: str | None = Form(None),
    ) -> JSONResponse:
        if image is None:
            raise ApiError(400, "missing_image", "multipart field 'image' (jpg or png) is required")
        ctype = (image.content_type or "").split(";")[0].strip().lower()
        if ctype not in allowed:
            raise ApiError(415, "unsupported_media_type",
                           f"content type {ctype or 'unknown'!r} is not supported; upload a JPEG or PNG image")
        data = await image.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise ApiError(413, "payload_too_large",
                           f"image is larger than {max_bytes // (1024 * 1024)} MB")
        if not data:
            raise ApiError(400, "empty_image", "the uploaded image is empty")
        if _sniff_type(data[:16]) is None:
            raise ApiError(415, "unsupported_media_type", "file content is not a JPEG or PNG image")
        ga = _parse_number("ga_weeks", ga_weeks)
        bw = _parse_number("bw_grams", bw_grams)
        pma = _parse_number("pma_weeks", pma_weeks)
        cam = (camera or "").strip() or None
        if cam is not None and len(cam) > 64:
            raise ApiError(400, "invalid_field", "camera must be at most 64 characters")

        from ropnet.serve.inference import ImageDecodeError

        analyzer = _analyzer()
        try:
            result = await run_in_threadpool(analyzer.analyze, data, ga, bw, pma, cam)
        except ImageDecodeError as exc:
            raise ApiError(400, "invalid_image", str(exc)) from None
        log.info("analysis", extra={"fields": {
            "model_version": result["model_version"], "decision": result["decision"]["code"],
            "quality_ok": result["quality"]["ok"], "ood_flag": result["ood"]["flag"],
            "bytes": len(data), "total_ms": result.get("timing_ms", {}).get("total")}})
        return JSONResponse(content=result)

    return app


app = create_app()
