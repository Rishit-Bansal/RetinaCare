"""Field-of-view (FOV) mask detection (CLAUDE.md B4.1).

The retina occupies a (roughly circular) bright region of a fundus photograph; the rest is black, sometimes with
text overlays (RetCam date/time stamps, patient codes). The mask is found by

1. downscaling to `work_max_side` (speed) and median-blurring the red channel,
2. a "high" threshold ``clip(otsu_scale * Otsu(red), red_floor, red_ceiling)`` -- Otsu adapts to dark infant
   RetCam images, the floor keeps JPEG noise out, the ceiling stops Otsu from splitting a full-frame retina,
3. a "low" threshold just above the background level (darkest corner median + ``low_margin``) and hysteresis:
   low-threshold pixels connected to the high-threshold region are kept, so dark retina (e.g. dim Phoenix ICON
   periphery) that is still brighter than the black surround stays inside the FOV,
4. morphological opening (removes text strokes and specks) and closing (bridges dark vessels along the rim),
5. keeping the largest connected component, filling it with its **convex hull** (the camera aperture is convex,
   so a very dark retinal region -- even one touching the rim -- cannot cut a crescent out of the FOV) and
   filling any remaining holes,
6. resizing the mask back to the input size (nearest neighbour).

If the component covers less than `min_fraction` (10%) of the image the FOV is "not found": the function returns
the whole image as mask with ``found=False`` so downstream code still works (the quality check reports it).

This module also hosts :func:`load_preprocess_config`, shared by the whole ``ropnet.preprocess`` package.
"""
from __future__ import annotations

import copy
from functools import lru_cache
from typing import Any

import cv2
import numpy as np

from ropnet.config import CONFIGS

__all__ = ["DEFAULT_PREPROCESS_CONFIG", "load_preprocess_config", "fov_mask", "red_threshold", "background_level"]

#: Built-in defaults; ``configs/preprocess.yaml`` overrides them (and is tested to agree with them).
DEFAULT_PREPROCESS_CONFIG: dict[str, Any] = {
    "seed": 42,
    "sizes": {"severity": 512, "seg": 768, "disc_ridge": 512},
    "fov": {
        "work_max_side": 512,
        "median_ksize": 5,
        "otsu_scale": 0.5,
        "red_floor": 10,
        "red_ceiling": 45,
        "open_frac": 0.01,
        "close_frac": 0.03,
        "min_fraction": 0.10,
        "hysteresis": True,
        "low_margin": 6,
        "low_floor": 4,
        "corner_frac": 0.06,
        "convex_hull": True,
    },
    "pipeline": {
        "pad_value": 0,
        "illumination": {"alpha": 2.0, "sigma_frac": 1.0 / 30.0},
        "clahe": {"clip": 2.0, "tiles": 8},
        "green_clahe": {"clip": 2.0, "tiles": 8},
    },
    "augment": {},
    "cache": {"root": "data/processed", "png_compression": 3},
}


def _deep_update(base: dict[str, Any], upd: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


@lru_cache(maxsize=1)
def _load_yaml_config() -> dict[str, Any]:
    path = CONFIGS / "preprocess.yaml"
    if not path.exists():
        return DEFAULT_PREPROCESS_CONFIG
    import yaml

    with open(path, encoding="utf-8") as fh:
        user = yaml.safe_load(fh) or {}
    return _deep_update(DEFAULT_PREPROCESS_CONFIG, user)


def load_preprocess_config(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the preprocessing config (``configs/preprocess.yaml`` merged over the built-in defaults).

    The YAML file is read once per process. ``overrides`` (nested dict) is merged on top of a copy.
    """
    cfg = _load_yaml_config()
    return _deep_update(cfg, overrides) if overrides else _deep_update(cfg, {})


def _odd(k: float, minimum: int = 3) -> int:
    k = max(int(round(k)), minimum)
    return k if k % 2 == 1 else k + 1


def red_threshold(red: np.ndarray, otsu_scale: float, floor: float, ceiling: float) -> float:
    """Threshold used on the (blurred) red channel: ``clip(otsu_scale * Otsu(red), floor, ceiling)``."""
    otsu, _ = cv2.threshold(red, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(np.clip(otsu_scale * float(otsu), floor, ceiling))


def background_level(red: np.ndarray, corner_frac: float = 0.06) -> float:
    """Background brightness estimate: the smallest median of the four ``corner_frac``-sized corner patches.

    Corners of a circular-aperture fundus photo are outside the FOV; taking the minimum ignores a corner that
    carries a text overlay. For full-frame images the value is high and the hysteresis step becomes a no-op.
    """
    h, w = red.shape[:2]
    ch, cw = max(1, int(round(h * corner_frac))), max(1, int(round(w * corner_frac)))
    patches = (red[:ch, :cw], red[:ch, w - cw:], red[h - ch:, :cw], red[h - ch:, w - cw:])
    return float(min(np.median(p) for p in patches))


def _hysteresis(work: np.ndarray, high: float, low: float) -> np.ndarray:
    """uint8 0/1 mask: pixels ``> low`` whose 8-connected component contains a pixel ``> high``."""
    strong = work > high
    if low >= high:
        return strong.astype(np.uint8)
    weak = (work > low).astype(np.uint8)
    n, labels = cv2.connectedComponents(weak, connectivity=8)
    if n <= 1:
        return strong.astype(np.uint8)
    keep = np.zeros(n, dtype=bool)
    keep[np.unique(labels[strong])] = True
    keep[0] = False
    return keep[labels].astype(np.uint8)


def _convex_fill(mask: np.ndarray) -> np.ndarray:
    """Fill a binary uint8 (0/1) mask with the convex hull of its foreground."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask
    hull = cv2.convexHull(np.concatenate(contours, axis=0))
    out = mask.copy()
    cv2.fillPoly(out, [hull], 1)
    return out


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill holes of a binary uint8 (0/1) mask: background components not touching the border become foreground."""
    inv = (mask == 0).astype(np.uint8)
    n, labels = cv2.connectedComponents(inv, connectivity=4)
    if n <= 1:
        return mask
    border = np.unique(np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]))
    keep_bg = np.zeros(n, dtype=bool)
    keep_bg[border] = True
    keep_bg[0] = True  # label 0 is the foreground of `inv`, i.e. our mask itself
    holes = ~keep_bg[labels]
    out = mask.copy()
    out[holes] = 1
    return out


def fov_mask(rgb: np.ndarray, cfg: dict[str, Any] | None = None) -> tuple[np.ndarray, bool]:
    """Detect the retinal field of view.

    Args:
        rgb: ``HxWx3`` uint8 RGB image (a grayscale ``HxW`` image is accepted and used as the "red" channel).
        cfg: optional ``fov`` config section (defaults from ``configs/preprocess.yaml``).

    Returns:
        ``(mask, found)`` -- ``mask`` is a bool ``HxW`` array; ``found`` is False (and the mask is the whole image)
        when the largest bright component covers less than ``min_fraction`` of the image.
    """
    if rgb.ndim not in (2, 3) or rgb.size == 0:
        raise ValueError(f"fov_mask expects an HxW or HxWx3 image, got shape {rgb.shape}")
    base = _load_yaml_config()["fov"]  # cached, read-only
    c = base if cfg is None else {**base, **cfg}
    h, w = rgb.shape[:2]
    red = rgb if rgb.ndim == 2 else rgb[..., 0]
    if red.dtype != np.uint8:
        red = np.clip(red, 0, 255).astype(np.uint8)

    scale = min(1.0, float(c["work_max_side"]) / max(h, w))
    if scale < 1.0:
        work = cv2.resize(red, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        work = np.ascontiguousarray(red)
    wh, ww = work.shape
    mk = int(c["median_ksize"])
    if mk >= 3 and min(wh, ww) >= mk:
        work = cv2.medianBlur(work, _odd(mk))

    t = red_threshold(work, float(c["otsu_scale"]), float(c["red_floor"]), float(c["red_ceiling"]))
    if c.get("hysteresis", True):
        low = float(np.clip(background_level(work, float(c.get("corner_frac", 0.06))) + float(c.get("low_margin", 6)),
                            float(c.get("low_floor", 4)), t))
        binary = _hysteresis(work, t, low)
    else:
        binary = (work > t).astype(np.uint8)

    side = min(wh, ww)
    k_open = _odd(float(c["open_frac"]) * side)
    k_close = _odd(float(c["close_frac"]) * side)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        return np.ones((h, w), dtype=bool), False
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = 1 + int(np.argmax(areas))
    if areas[best - 1] < float(c["min_fraction"]) * wh * ww:
        return np.ones((h, w), dtype=bool), False
    comp = (labels == best).astype(np.uint8)
    if c.get("convex_hull", True):
        comp = _convex_fill(comp)
    comp = _fill_holes(comp)

    if scale < 1.0:
        comp = cv2.resize(comp, (w, h), interpolation=cv2.INTER_NEAREST)
    mask = comp.astype(bool)
    if mask.sum() < float(c["min_fraction"]) * h * w:  # pragma: no cover - guarded above, kept for resize rounding
        return np.ones((h, w), dtype=bool), False
    return mask, True
