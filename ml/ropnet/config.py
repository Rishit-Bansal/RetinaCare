"""Shared configuration helpers: repo paths, YAML configs with inheritance, seeds, run metadata.

Every training / evaluation script goes through `load_config` and `set_seed` so runs are
config-driven and reproducible (CLAUDE.md B0.6).
"""
from __future__ import annotations

import copy
import json
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

DISCLAIMER = "Screening support only. Not a diagnosis."

ROOT = Path(os.environ.get("ROP_ROOT", Path(__file__).resolve().parents[2]))
CONFIGS = ROOT / "configs"
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
MODELS = ROOT / "models"
RUNS = MODELS / "runs"
RELEASE = MODELS / "release"
REPORTS = ROOT / "reports"
MANIFEST_PATH = INTERIM / "manifest.parquet"

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def _deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    """Load a YAML config. A top-level `_base_: other.yaml` key (relative path) is merged first."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        # relative paths are tried against the repo root first ("configs/x.yaml"), then configs/ ("x.yaml")
        path = ROOT / path if (ROOT / path).exists() else CONFIGS / path
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    base = cfg.pop("_base_", None)
    if base:
        cfg = _deep_update(load_config(path.parent / base), cfg)
    if overrides:
        cfg = _deep_update(cfg, overrides)
    return cfg


def gpu_profile() -> dict:
    """Return configs/gpu_profile.yaml (written by scripts/check_gpu.py) or a CPU-safe default."""
    p = CONFIGS / "gpu_profile.yaml"
    if p.exists():
        with open(p, encoding="utf-8") as fh:
            return yaml.safe_load(fh)
    return {
        "profile": "small",
        "device": "cpu",
        "severity": {"size": 384, "batch": 4, "accum": 6, "grad_ckpt": True},
        "unet": {"size": 512, "batch": 2, "accum": 4},
        "simclr": {"size": 224, "batch": 32},
    }


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = not deterministic
        torch.backends.cudnn.deterministic = deterministic
    except ImportError:  # pragma: no cover
        pass


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:  # noqa: BLE001
        return "nogit"


def save_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=_json_default)


def load_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def save_run_metadata(run_dir: str | Path, cfg: dict, metrics: dict | None = None,
                      model_card: dict | None = None) -> None:
    """Every run saves its config, metrics and model card (CLAUDE.md B0.6)."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    if metrics is not None:
        save_json(run_dir / "metrics.json", metrics)
    card = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "git": git_hash(), "config": cfg,
            "disclaimer": DISCLAIMER}
    if model_card:
        card.update(model_card)
    save_json(run_dir / "model_card.json", card)
