"""Shared synthetic-data helpers for the ml tests (no real dataset is ever read by the tests)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import pandas as pd
import pytest


def synthetic_fundus(h: int = 480, w: int = 640, radius_frac: float = 0.45, seed: int = 0,
                     base: tuple[int, int, int] = (190, 90, 40), vessels: bool = True,
                     text: bool = False) -> np.ndarray:
    """RGB uint8 image: black background, bright circular "retina" with smooth shading and dark vessel lines."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    cy, cx = h / 2.0, w / 2.0
    r = radius_frac * min(h, w) * 1.05
    yy, xx = np.mgrid[:h, :w]
    disc = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
    shade = 1.0 - 0.35 * np.sqrt(((xx - cx) ** 2 + (yy - cy) ** 2)) / max(r, 1.0)
    for c in range(3):
        ch = np.clip(base[c] * shade + rng.normal(0, 3, size=(h, w)), 0, 255)
        img[..., c] = np.where(disc, ch, 0).astype(np.uint8)
    if vessels:
        for k in range(8):
            ang = 2 * np.pi * k / 8 + rng.uniform(-0.2, 0.2)
            x1, y1 = int(cx + 0.9 * r * np.cos(ang)), int(cy + 0.9 * r * np.sin(ang))
            cv2.line(img, (int(cx), int(cy)), (x1, y1), (110, 30, 20), thickness=max(2, int(r / 60)))
        img[~disc] = 0
    if text:
        cv2.putText(img, "2024-01-01 12:00 ID 0042", (5, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2)
    return img


def write_image(path: Path, rgb: np.ndarray) -> Path:
    """Write an RGB (or gray) uint8 image with OpenCV (unicode-safe via imencode + tofile)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    a = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if rgb.ndim == 3 else rgb
    ok, buf = cv2.imencode(path.suffix or ".png", a)
    assert ok
    buf.tofile(str(path))
    return path


def manifest_row(**kw: Any) -> dict[str, Any]:
    """A manifest row (docs/INTERFACES.md section 1) with defaults; keyword arguments override."""
    base: dict[str, Any] = {
        "image_id": "", "path": "", "dataset": "farfum", "domain": "baby", "subset": "",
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
    if isinstance(extra, dict):
        base["extra"] = json.dumps(extra, sort_keys=True)
    elif extra is not None:
        base["extra"] = extra
    if base["plus_soft"] is None and base["plus_label"] >= 0:
        v = [0.0, 0.0, 0.0]
        v[int(base["plus_label"])] = 1.0
        base["plus_soft"] = v
        base["n_graders"] = max(int(base["n_graders"]), 1)
    if not base["md5"] and base["image_id"]:
        base["md5"] = hashlib.md5(base["image_id"].encode()).hexdigest()
    return base


def synthetic_manifest(seed: int = 0) -> pd.DataFrame:
    """A small but realistic multi-dataset manifest (no files behind the paths)."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    # FARFUM-RoP: 30 babies x 3 images, 1-3 graders, soft labels + majority vote in extra
    for b in range(30):
        worst = [0, 1, 2][b % 3]
        for k in range(3):
            consensus = int(min(worst, rng.integers(0, 3)))
            votes = [int(np.clip(consensus + rng.integers(-1, 2), 0, 2)) for _ in range(int(rng.integers(1, 4)))]
            counts = np.bincount(votes, minlength=3)[:3].astype(float)
            top = [c for c in range(3) if counts[c] == counts.max()]
            majority = top[0] if len(top) == 1 else consensus
            rows.append(manifest_row(
                image_id=f"farfum/p{b:02d}/{k}.jpg", path=f"data/raw/farfum/p{b:02d}/{k}.jpg", dataset="farfum",
                patient_id=f"farfum/p{b:02d}", camera="retcam_shuttle", plus_label=consensus,
                plus_soft=(counts / counts.sum()).tolist(), n_graders=len(votes),
                rop_label=1 if consensus > 0 else -1,
                extra={"votes": votes, "majority_vote": majority, "consensus": consensus}))
    # Czech: 40 babies x 2 images, plus 0/2 only (3 plus babies), stage, three cameras
    cams = ["retcam3", "phoenix_icon", "retcam_envision"]
    for b in range(40):
        plus = 2 if b < 3 else 0
        stage = int(b % 4) if b >= 3 else 3
        for k in range(2):
            rows.append(manifest_row(
                image_id=f"czech/{b:03d}/{k}.jpg", path=f"data/raw/czech/{b:03d}_{k}.jpg", dataset="czech",
                patient_id=f"czech/{b:03d}", camera=cams[b % 3], plus_label=plus, rop_label=int(stage > 0),
                stage_label=stage, bleeding_label=int(b % 7 == 0)))
    # HVDROPDB: 24 pseudo-patients, ROP vs normal, RetCam / Neo, a few with vessel masks
    for b in range(24):
        cam = "retcam" if b % 2 == 0 else "neo"
        rows.append(manifest_row(
            image_id=f"hvdropdb/cls/{b:02d}.png", path=f"data/raw/hvdropdb/{b:02d}.png", dataset="hvdropdb",
            subset="cls", patient_id=f"hvdropdb/g{b:02d}", camera=cam, rop_label=int(b % 3 == 0)))
    for b in range(10):
        cam = "retcam" if b % 2 == 0 else "neo"
        rows.append(manifest_row(
            image_id=f"hvdropdb/vessel_seg/{b:02d}.png", path=f"data/raw/hvdropdb/v{b:02d}.png",
            dataset="hvdropdb", subset="vessel_seg", patient_id=f"hvdropdb/v{b:02d}", camera=cam,
            has_vessel_mask=True, vessel_mask_path=f"data/raw/hvdropdb/v{b:02d}_mask.png"))
    # SZEH: 30 babies, stage 0-3 / laser scars (rop 1, stage -1)
    for b in range(30):
        stage = [0, 1, 2, 3, -1][b % 5]
        rows.append(manifest_row(
            image_id=f"szeh/{b:03d}.jpg", path=f"data/raw/szeh/{b:03d}.jpg", dataset="szeh",
            patient_id=f"szeh/{b:03d}", rop_label=1 if stage != 0 else 0, stage_label=stage))
    # Adult vessel sets (labels always -1)
    for b in range(6):
        rows.append(manifest_row(
            image_id=f"drive/{b:02d}.tif", path=f"data/raw/adult/drive/{b:02d}.tif", dataset="drive",
            domain="adult", patient_id=f"drive/{b:02d}", has_vessel_mask=True,
            vessel_mask_path=f"data/raw/adult/drive/{b:02d}_mask.gif"))
    return pd.DataFrame(rows)


@pytest.fixture
def make_fundus() -> Callable[..., np.ndarray]:
    return synthetic_fundus


@pytest.fixture
def manifest_df() -> pd.DataFrame:
    return synthetic_manifest()


@pytest.fixture
def make_row() -> Callable[..., dict[str, Any]]:
    return manifest_row


@pytest.fixture
def write_img() -> Callable[[Path, np.ndarray], Path]:
    return write_image
