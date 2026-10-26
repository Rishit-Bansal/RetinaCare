"""Helpers shared by the dataset adapters.

Each adapter module exposes ``build(raw_dir: Path) -> pandas.DataFrame`` returning rows in the
manifest schema of docs/INTERFACES.md §1 (without the experiment ``split`` column) and
``FINDINGS: list[str]`` lines that scripts/inspect_datasets.py copies into data/DATASETS_FOUND.md.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from ropnet.config import ROOT, load_config

log = logging.getLogger("ropnet.adapters")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".ppm", ".gif"}


def md5_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def rel(path: Path) -> str:
    """Repo-relative POSIX path (the manifest never stores absolute paths)."""
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def label_map(dataset: str) -> dict:
    return load_config(ROOT / "configs" / "label_maps" / f"{dataset}.yaml")


def soft_from_votes(votes: list[int]) -> list[float] | None:
    """Grader shares [p0, p1, p2] from a list of plus grades in {0,1,2}; None if no votes."""
    if not votes:
        return None
    counts = np.bincount(np.asarray(votes, dtype=int), minlength=3)[:3].astype(float)
    return (counts / counts.sum()).round(6).tolist()


def one_hot(label: int) -> list[float] | None:
    if label is None or label < 0:
        return None
    v = [0.0, 0.0, 0.0]
    v[int(label)] = 1.0
    return v


def row(**kw: Any) -> dict:
    """A manifest row with schema defaults; keyword arguments override."""
    base = {
        "image_id": "", "path": "", "dataset": "", "domain": "baby", "subset": "",
        "patient_id": "", "eye": "unknown", "camera": "unknown",
        "plus_label": -1, "plus_soft": None, "n_graders": 0,
        "rop_label": -1, "stage_label": -1, "bleeding_label": -1,
        "ga_weeks": np.nan, "bw_grams": np.nan, "pma_weeks": np.nan,
        "has_vessel_mask": False, "has_disc_mask": False, "has_ridge_mask": False,
        "vessel_mask_path": "", "disc_mask_path": "", "ridge_mask_path": "", "fov_mask_path": "",
        "md5": "", "extra": "{}",
    }
    extra = kw.pop("extra", None)
    base.update(kw)
    if extra is not None:
        base["extra"] = json.dumps(extra, sort_keys=True, default=str)
    if base["plus_soft"] is None and base["plus_label"] >= 0:
        base["plus_soft"] = one_hot(base["plus_label"])
        base["n_graders"] = max(base["n_graders"], 1)
    return base


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
