"""Release-bundle discovery and validation for the ML service (CLAUDE.md B8; docs/INTERFACES.md section 6).

The release bundle lives in ``models/release/`` (override with ``ROP_RELEASE_DIR``)::

    release.json      {"model_version", "severity_size", "seg_size", "disc_ridge_size", "files": {...}, "created"}
    severity.onnx vessel.onnx disc.onnx ridge.onnx
    calibration.json quality.json ood.json bleeding.json policy.json

and the model card in ``models/model_card.json`` (override with ``ROP_MODEL_CARD``). Every file is optional:
a missing (or unreadable / corrupted) component runs in stub mode individually and is reported in
:attr:`ReleaseBundle.stub_components`. If ``severity.onnx`` is missing the model version is ``"STUB"``.

This module only reads files (JSON parsing, SHA-256 checks); ONNX sessions are created by
:mod:`ropnet.serve.inference`, which may mark further components as stub when a model's inputs / outputs do
not match the contract.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ropnet.config import CONFIGS, DISCLAIMER, ROOT, load_config

__all__ = [
    "BLEEDING_UNAVAILABLE_REASON",
    "COMPONENT_FILES",
    "DEFAULT_SERVE_CONFIG",
    "MODEL_COMPONENTS",
    "NOT_TRAINED_CARD",
    "ReleaseBundle",
    "STUB_VERSION",
    "load_model_card",
    "load_release",
    "load_serve_config",
    "resolve_model_card_path",
    "resolve_release_dir",
]

log = logging.getLogger("ropnet.serve")

#: ``model_version`` whenever ``severity.onnx`` is not available.
STUB_VERSION = "STUB"

#: File name of every release component.
COMPONENT_FILES: dict[str, str] = {
    "severity": "severity.onnx",
    "vessel": "vessel.onnx",
    "disc": "disc.onnx",
    "ridge": "ridge.onnx",
    "calibration": "calibration.json",
    "quality": "quality.json",
    "ood": "ood.json",
    "bleeding": "bleeding.json",
    "policy": "policy.json",
}

#: ONNX model components.
MODEL_COMPONENTS: tuple[str, ...] = ("severity", "vessel", "disc", "ridge")

#: Names used in ``stub_components`` for JSON components whose file is missing (defaults are then used).
STUB_NAMES: dict[str, str] = {
    "severity": "severity",
    "vessel": "vessel",
    "disc": "disc",
    "ridge": "ridge",
    "calibration": "calibration",
    "quality": "quality_thresholds",
    "ood": "ood",
    "bleeding": "bleeding",
    "policy": "policy_thresholds",
}

BLEEDING_UNAVAILABLE_REASON = "bleeding probe not trained yet"

NOT_TRAINED_CARD: dict[str, Any] = {"trained": False, "message": "not trained yet"}

DEFAULT_SERVE_CONFIG: dict[str, Any] = {
    "seed": 42,
    "release_dir": "models/release",
    "model_card": "models/model_card.json",
    "device": "auto",
    "max_concurrency": 2,
    "intra_op_threads": 0,
    "max_upload_mb": 10,
    "allowed_content_types": ["image/jpeg", "image/jpg", "image/pjpeg", "image/png"],
    "default_sizes": {"severity_size": 448, "seg_size": 640, "disc_ridge_size": 512},
    "features_max_side": 768,
    "stub": {"frangi_sigmas": [1, 2, 3, 4], "frangi_quantile": 0.90, "min_component_px": 30, "label_overlays": True},
    "warmup": True,
    "cors_origins": ["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:4000",
                     "http://127.0.0.1:4000"],
    "log_level": "INFO",
}

_SIZE_KEYS = ("severity_size", "seg_size", "disc_ridge_size")
_HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")


# ----------------------------------------------------------------------------------------------- configuration
def _deep_merge(base: dict[str, Any], upd: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _env_bool(value: str) -> bool:
    return value.strip().lower() not in ("0", "false", "no", "off", "")


def load_serve_config(path: str | Path | None = None, env: bool = True) -> dict[str, Any]:
    """``configs/serve.yaml`` merged over :data:`DEFAULT_SERVE_CONFIG`, then environment overrides.

    Environment variables: ``ROP_RELEASE_DIR``, ``ROP_MODEL_CARD``, ``ROP_DEVICE``, ``ROP_MAX_UPLOAD_MB``,
    ``ROP_CORS_ORIGINS`` (comma-separated), ``ROP_WARMUP`` (0/1), ``ROP_LOG_LEVEL``.
    """
    p = Path(path) if path is not None else CONFIGS / "serve.yaml"
    cfg = copy.deepcopy(DEFAULT_SERVE_CONFIG)
    if p.exists():
        cfg = _deep_merge(cfg, load_config(p))
    if env:
        e = os.environ
        if e.get("ROP_RELEASE_DIR"):
            cfg["release_dir"] = e["ROP_RELEASE_DIR"]
        if e.get("ROP_MODEL_CARD"):
            cfg["model_card"] = e["ROP_MODEL_CARD"]
        if e.get("ROP_DEVICE"):
            cfg["device"] = e["ROP_DEVICE"].strip().lower()
        if e.get("ROP_MAX_UPLOAD_MB"):
            cfg["max_upload_mb"] = float(e["ROP_MAX_UPLOAD_MB"])
        if e.get("ROP_CORS_ORIGINS"):
            cfg["cors_origins"] = [o.strip() for o in e["ROP_CORS_ORIGINS"].split(",") if o.strip()]
        if e.get("ROP_WARMUP") is not None and e.get("ROP_WARMUP") != "":
            cfg["warmup"] = _env_bool(e["ROP_WARMUP"])
        if e.get("ROP_LOG_LEVEL"):
            cfg["log_level"] = e["ROP_LOG_LEVEL"]
    if str(cfg["device"]).lower() not in ("auto", "cpu", "cuda", "gpu"):
        raise ValueError(f"serve config: device must be auto|cpu|cuda, got {cfg['device']!r}")
    return cfg


def _resolve(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (ROOT / path)


def resolve_release_dir(release_dir: str | Path | None = None, cfg: dict[str, Any] | None = None) -> Path:
    """Explicit argument > ``ROP_RELEASE_DIR`` > ``configs/serve.yaml`` > ``models/release``."""
    if release_dir is not None:
        return _resolve(release_dir)
    cfg = cfg if cfg is not None else load_serve_config()
    return _resolve(cfg.get("release_dir") or "models/release")


def resolve_model_card_path(path: str | Path | None = None, cfg: dict[str, Any] | None = None) -> Path:
    """Explicit argument > ``ROP_MODEL_CARD`` > ``configs/serve.yaml`` > ``models/model_card.json``."""
    if path is not None:
        return _resolve(path)
    cfg = cfg if cfg is not None else load_serve_config()
    return _resolve(cfg.get("model_card") or "models/model_card.json")


# ----------------------------------------------------------------------------------------------- model card
def load_model_card(path: str | Path | None = None) -> dict[str, Any]:
    """Contents of ``models/model_card.json`` -- the only source of numbers shown in the app.

    Missing file -> ``{"trained": false, "message": "not trained yet"}``. An unreadable file gives the same
    fallback plus an ``error`` field. The disclaimer is always added.
    """
    p = resolve_model_card_path(path)
    if not p.is_file():
        return {**NOT_TRAINED_CARD, "disclaimer": DISCLAIMER}
    try:
        with open(p, encoding="utf-8") as fh:
            card = json.load(fh)
        if not isinstance(card, dict):
            raise ValueError("model card must be a JSON object")
    except (OSError, ValueError) as exc:
        log.warning("model card %s could not be read: %s", p, exc)
        return {**NOT_TRAINED_CARD, "error": "model_card.json could not be read", "disclaimer": DISCLAIMER}
    card = dict(card)
    card.setdefault("disclaimer", DISCLAIMER)
    return card


# ----------------------------------------------------------------------------------------------- release bundle
@dataclass
class ReleaseBundle:
    """Validated view of the release directory.

    Attributes:
        release_dir: directory that was scanned.
        release: parsed ``release.json`` (``{}`` when missing).
        sizes: ``{"severity_size", "seg_size", "disc_ridge_size"}`` (release.json, else config defaults).
        paths: component -> path of every component file that exists and passed the checks.
        calibration / quality / ood / bleeding / policy: parsed JSON (``None`` when missing or invalid).
        problems: human-readable validation problems (also logged).
    """

    release_dir: Path
    release: dict[str, Any] = field(default_factory=dict)
    sizes: dict[str, int] = field(default_factory=dict)
    paths: dict[str, Path] = field(default_factory=dict)
    calibration: dict[str, Any] | None = None
    quality: dict[str, Any] | None = None
    ood: dict[str, Any] | None = None
    bleeding: dict[str, Any] | None = None
    policy: dict[str, Any] | None = None
    problems: list[str] = field(default_factory=list)

    def has(self, component: str) -> bool:
        """True when the component file exists, parsed and passed the checks."""
        return component in self.paths

    @property
    def temperature(self) -> float | None:
        """Calibration temperature, or ``None`` when ``calibration.json`` is missing / invalid."""
        if self.calibration is None:
            return None
        return float(self.calibration["temperature"])

    @property
    def model_version(self) -> str:
        """``release.json: model_version`` when ``severity.onnx`` exists, else ``"STUB"``."""
        if not self.has("severity"):
            return STUB_VERSION
        v = str(self.release.get("model_version") or "").strip()
        return v or "severity-unversioned"

    @property
    def stub_components(self) -> list[str]:
        """Components not loaded from the release (stub or provisional defaults are used instead)."""
        return [STUB_NAMES[c] for c in COMPONENT_FILES if not self.has(c)]

    def summary(self) -> dict[str, Any]:
        """JSON-able description (logged at start-up)."""
        return {
            "release_dir": str(self.release_dir),
            "model_version": self.model_version,
            "sizes": dict(self.sizes),
            "present": sorted(self.paths),
            "stub_components": self.stub_components,
            "problems": list(self.problems),
        }


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _expected_sha(files: Any, name: str, component: str) -> str | None:
    """SHA-256 recorded in ``release.json: files`` for a file (by file name or component), if any."""
    if not isinstance(files, dict):
        return None
    entry = files.get(name, files.get(component))
    if isinstance(entry, str) and _HEX64.match(entry):
        return entry.lower()
    if isinstance(entry, dict):
        sha = entry.get("sha256")
        if isinstance(sha, str) and _HEX64.match(sha):
            return sha.lower()
    return None


def _read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _finite_positive(v: Any) -> bool:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f) and f > 0


def _validate_json_component(component: str, data: Any) -> str | None:
    """Return a problem string, or ``None`` when ``data`` is acceptable for ``component``."""
    if not isinstance(data, dict):
        return "expected a JSON object"
    if component == "calibration":
        if not _finite_positive(data.get("temperature")):
            return f"temperature must be a finite number > 0, got {data.get('temperature')!r}"
    elif component == "ood":
        if "means" not in data or "precision" not in data:
            return "missing 'means' / 'precision'"
        if data.get("threshold") is None:
            return "detector is not calibrated (threshold is null)"
    elif component == "bleeding":
        if "available" not in data:
            return "missing 'available'"
    return None


def load_release(release_dir: str | Path | None = None, cfg: dict[str, Any] | None = None) -> ReleaseBundle:
    """Scan and validate the release bundle; never raises for missing or broken files (they become stubs).

    Checks: files exist and are non-empty; SHA-256 matches ``release.json: files`` when a hash is recorded;
    JSON components parse and contain their required keys (``calibration.temperature`` finite > 0, ``ood``
    calibrated, ``bleeding.available`` present). Quality / policy thresholds are validated by
    :mod:`ropnet.safety` when they are loaded.
    """
    cfg = cfg if cfg is not None else load_serve_config()
    rdir = resolve_release_dir(release_dir, cfg)
    bundle = ReleaseBundle(release_dir=rdir)

    rel_path = rdir / "release.json"
    if rel_path.is_file():
        try:
            data = _read_json(rel_path)
            if not isinstance(data, dict):
                raise ValueError("expected a JSON object")
            bundle.release = data
        except (OSError, ValueError) as exc:
            bundle.problems.append(f"release.json unreadable: {exc}")

    defaults = dict(cfg.get("default_sizes") or {})
    for key in _SIZE_KEYS:
        val = bundle.release.get(key, defaults.get(key, DEFAULT_SERVE_CONFIG["default_sizes"][key]))
        try:
            ival = int(val)
            if ival < 32:
                raise ValueError
        except (TypeError, ValueError):
            bundle.problems.append(f"release.json: {key}={val!r} is not a valid size; using the default")
            ival = int(defaults.get(key, DEFAULT_SERVE_CONFIG["default_sizes"][key]))
        bundle.sizes[key] = ival

    files = bundle.release.get("files")
    for component, name in COMPONENT_FILES.items():
        path = rdir / name
        if not path.is_file():
            continue
        if path.stat().st_size == 0:
            bundle.problems.append(f"{name} is empty")
            continue
        expected = _expected_sha(files, name, component)
        if expected is not None and _sha256(path) != expected:
            bundle.problems.append(f"{name}: SHA-256 does not match release.json")
            continue
        if name.endswith(".json"):
            try:
                data = _read_json(path)
            except (OSError, ValueError) as exc:
                bundle.problems.append(f"{name} unreadable: {exc}")
                continue
            problem = _validate_json_component(component, data)
            if problem is not None:
                bundle.problems.append(f"{name}: {problem}")
                continue
            setattr(bundle, component, data)
        bundle.paths[component] = path

    for p in bundle.problems:
        log.warning("release bundle: %s", p)
    return bundle
