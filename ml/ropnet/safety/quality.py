"""Rule-based image-quality check (CLAUDE.md B5.6 "Quality check"; docs/INTERFACES.md section 5).

Scores (all computed inside the retinal field of view, FOV, found by :func:`ropnet.preprocess.fov.fov_mask`):

- ``blur``: variance of the 4-neighbour Laplacian (kernel ``[[0,1,0],[1,-4,1],[0,1,0]]``) of the **green** channel.
  The FOV bounding box is first resized so its longest side is ``work_size`` (512) px, so the value does not depend
  on the camera's pixel count, and the FOV mask is eroded by ``erode_frac`` x ``work_size`` px so the bright
  retina / black surround edge does not dominate the variance. Low value = blurry.
- ``brightness``: mean lightness inside the FOV on a 0-255 scale. Mode ``"l"`` (default) = CIELAB L (OpenCV 8-bit
  scaling, ``L * 255 / 100``); mode ``"v"`` = HSV value (max channel). Both are always returned as
  ``brightness_l`` / ``brightness_v``.
- ``glare``: fraction of FOV pixels with **any** channel > 250 (contract definition, mode ``"any"``). Mode
  ``"white"`` counts only pixels with **all** channels > 250 (white specular reflections); infant RetCam photos often
  saturate the red channel on normal retina, which the ``"any"`` definition also counts. Both are always returned as
  ``glare_any`` / ``glare_white``; ``quality.json`` selects the mode used for ``glare``.
- ``fov_found`` / ``fov_fraction``: whether a retina was found and the share of the photo it covers (0 if not
  found).

:data:`DEFAULT_THRESHOLDS` are **provisional** (``tuned_on: "defaults — not tuned"``) until
``scripts/tune_quality.py`` tunes them on hand-marked images and writes ``models/release/quality.json``.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np

from ropnet.config import RELEASE
from ropnet.preprocess.fov import fov_mask

__all__ = [
    "BRIGHTNESS_MODES",
    "DEFAULT_SCORE_PARAMS",
    "DEFAULT_THRESHOLDS",
    "BLUR_MODES",
    "GLARE_MODES",
    "QUALITY_LABELS",
    "REASON_ORDER",
    "REASON_TEXT",
    "THRESHOLD_KEYS",
    "is_provisional",
    "load_thresholds",
    "quality_check",
    "quality_check_scores",
    "quality_scores",
    "validate_thresholds",
]

#: Hand-marking labels (``quality_marks.csv``) and CNN classes. ``good`` = gradable photo.
QUALITY_LABELS: tuple[str, ...] = ("good", "blurry", "dark", "bright", "glare", "no_fundus")

#: Human-readable reasons shown to the health worker, keyed by failure code.
REASON_TEXT: dict[str, str] = {
    "no_fundus": "Retina not found in the photo — centre the camera on the pupil and retake",
    "dark": "Photo is too dark — increase the light or exposure and retake",
    "bright": "Photo is too bright (over-exposed) — reduce the light or exposure and retake",
    "blurry": "Photo is blurry — hold the camera steady and refocus",
    "glare": "Strong glare/reflection — adjust the camera angle or coupling gel and retake",
}

#: Order in which failure codes are reported (the first one is the "primary" reason).
REASON_ORDER: tuple[str, ...] = ("no_fundus", "dark", "bright", "blurry", "glare")

THRESHOLD_KEYS: tuple[str, ...] = ("blur_min", "brightness_min", "brightness_max", "glare_max", "fov_fraction_min")
BLUR_MODES: tuple[str, ...] = ("raw", "normalized")
GLARE_MODES: tuple[str, ...] = ("any", "white")
BRIGHTNESS_MODES: tuple[str, ...] = ("l", "v")

#: Scoring parameters (configs/safety.yaml ``quality.scoring``).
DEFAULT_SCORE_PARAMS: dict[str, Any] = {"work_size": 512, "erode_frac": 0.03, "glare_level": 250}

#: PROVISIONAL thresholds -- replaced by ``models/release/quality.json`` once tuned on hand-marked images.
DEFAULT_THRESHOLDS: dict[str, Any] = {
    "blur_min": 20.0,
    "brightness_min": 40.0,
    "brightness_max": 225.0,
    "glare_max": 0.25,
    "fov_fraction_min": 0.20,
    "glare_mode": "any",
    "brightness_mode": "l",
    "blur_mode": "raw",
    "method": "rules",
    "tuned_on": "defaults — not tuned",
}


# ----------------------------------------------------------------------------------------------- scoring
def _as_rgb_uint8(rgb: np.ndarray) -> np.ndarray:
    a = np.asarray(rgb)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)
    if a.ndim != 3 or a.shape[2] < 3 or a.size == 0:
        raise ValueError(f"quality_scores expects an HxWx3 RGB image, got shape {a.shape}")
    a = a[..., :3]
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(a)


def _odd(k: float, minimum: int = 3) -> int:
    k = max(minimum, int(round(k)))
    return k if k % 2 == 1 else k + 1


def _resize_longest(img: np.ndarray, mask: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    s = float(size) / max(h, w)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
    img_r = cv2.resize(img, (nw, nh), interpolation=interp)
    mask_r = cv2.resize(mask.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST).astype(bool)
    return img_r, mask_r


def quality_scores(rgb: np.ndarray, *, glare_mode: str = "any", brightness_mode: str = "l",
                   params: Mapping[str, Any] | None = None, blur_mode: str = "raw") -> dict[str, Any]:
    """Compute the quality scores of an RGB photo.

    Args:
        rgb: ``HxWx3`` uint8 RGB image (any camera size).
        glare_mode: ``"any"`` (contract: any channel > 250) or ``"white"`` (all channels > 250) for ``glare``.
        brightness_mode: ``"l"`` (CIELAB L, 0-255) or ``"v"`` (HSV value) for ``brightness``.
        params: overrides of :data:`DEFAULT_SCORE_PARAMS`.
        blur_mode: ``"raw"`` (contract: Laplacian variance of the green channel) or ``"normalized"`` (the same
            variance divided by the squared mean green level x 1e4, so darker cameras are not mistaken for blur).

    Returns:
        ``{"blur", "brightness", "glare", "fov_found", "fov_fraction", "brightness_l", "brightness_v",
        "glare_any", "glare_white"}`` -- floats except ``fov_found`` (bool). When no FOV is found the whole photo
        is scored and ``fov_fraction`` is 0.
    """
    if glare_mode not in GLARE_MODES:
        raise ValueError(f"glare_mode must be one of {GLARE_MODES}, got {glare_mode!r}")
    if blur_mode not in BLUR_MODES:
        raise ValueError(f"blur_mode must be one of {BLUR_MODES}, got {blur_mode!r}")
    if brightness_mode not in BRIGHTNESS_MODES:
        raise ValueError(f"brightness_mode must be one of {BRIGHTNESS_MODES}, got {brightness_mode!r}")
    p = {**DEFAULT_SCORE_PARAMS, **(dict(params) if params else {})}
    img = _as_rgb_uint8(rgb)
    fov, found = fov_mask(img)
    fov_fraction = float(fov.mean()) if found else 0.0

    if found:
        ys, xs = np.nonzero(fov)
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
        crop, cmask = img[y0:y1, x0:x1], fov[y0:y1, x0:x1]
    else:
        crop, cmask = img, np.ones(img.shape[:2], dtype=bool)
    work_size = int(p["work_size"])
    crop, cmask = _resize_longest(crop, cmask, work_size)
    if not cmask.any():  # pragma: no cover - degenerate resize of a tiny mask
        cmask = np.ones(cmask.shape, dtype=bool)

    # blur: Laplacian variance of the green channel inside the eroded FOV
    k = _odd(float(p["erode_frac"]) * work_size)
    inner = cv2.erode(cmask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
    if inner.sum() < 64:
        inner = cmask
    green = crop[..., 1].astype(np.float64)
    lap = cv2.Laplacian(green, cv2.CV_64F, ksize=1)
    blur_raw = float(lap[inner].var())
    blur_normalized = blur_raw / (float(green[inner].mean()) ** 2 + 1e-6) * 1e4
    blur = blur_raw if blur_mode == "raw" else blur_normalized

    # brightness inside the (non-eroded) FOV
    lab_l = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB)[..., 0]
    brightness_l = float(lab_l[cmask].mean())
    brightness_v = float(crop.max(axis=2)[cmask].mean())

    # glare inside the FOV
    level = int(p["glare_level"])
    glare_any = float((crop.max(axis=2) > level)[cmask].mean())
    glare_white = float((crop.min(axis=2) > level)[cmask].mean())

    return {
        "blur": blur,
        "brightness": brightness_l if brightness_mode == "l" else brightness_v,
        "glare": glare_any if glare_mode == "any" else glare_white,
        "fov_found": bool(found),
        "fov_fraction": fov_fraction,
        "brightness_l": brightness_l,
        "brightness_v": brightness_v,
        "glare_any": glare_any,
        "glare_white": glare_white,
        "blur_raw": blur_raw,
        "blur_normalized": blur_normalized,
    }


# ----------------------------------------------------------------------------------------------- checking
def validate_thresholds(th: Mapping[str, Any]) -> dict[str, Any]:
    """Merge ``th`` over :data:`DEFAULT_THRESHOLDS` and check types / ranges; returns the merged dict."""
    out = copy.deepcopy(DEFAULT_THRESHOLDS)
    out.update({k: v for k, v in dict(th).items() if v is not None})
    for key in THRESHOLD_KEYS:
        try:
            out[key] = float(out[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"quality threshold {key!r} must be a number, got {out[key]!r}") from exc
        if not math.isfinite(out[key]):
            raise ValueError(f"quality threshold {key!r} must be finite, got {out[key]!r}")
    if out["brightness_min"] > out["brightness_max"]:
        raise ValueError("brightness_min must be <= brightness_max")
    if out["glare_mode"] not in GLARE_MODES:
        raise ValueError(f"glare_mode must be one of {GLARE_MODES}")
    if out["brightness_mode"] not in BRIGHTNESS_MODES:
        raise ValueError(f"brightness_mode must be one of {BRIGHTNESS_MODES}")
    if out.get("blur_mode", "raw") not in BLUR_MODES:
        raise ValueError(f"blur_mode must be one of {BLUR_MODES}")
    out["tuned_on"] = str(out.get("tuned_on", ""))
    return out


def quality_check_scores(scores: Mapping[str, Any], thresholds: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Apply the quality rules to precomputed :func:`quality_scores`.

    Rules (failure codes in :data:`REASON_ORDER`):

    - no FOV found or ``fov_fraction < fov_fraction_min`` -> ``no_fundus`` (preceded by ``dark`` when the whole photo
      is darker than ``brightness_min``; the other checks are skipped because they need a retina);
    - ``brightness < brightness_min`` -> ``dark``; ``brightness > brightness_max`` -> ``bright``;
    - ``blur < blur_min`` -> ``blurry`` (not reported together with ``dark``: a dark photo always has little
      detail, and "too dark" is the actionable fix);
    - ``glare > glare_max`` -> ``glare``.

    Returns:
        ``{"ok", "reasons", "codes", "scores": {"blur", "brightness", "glare"}, "fov": {"found", "fraction"}}``.
    """
    th = validate_thresholds(thresholds or {})
    blur = float(scores["blur"])
    brightness = float(scores["brightness"])
    glare = float(scores["glare"])
    found = bool(scores.get("fov_found", True))
    fraction = float(scores.get("fov_fraction", 1.0 if found else 0.0))

    codes: list[str] = []
    if not found or fraction < th["fov_fraction_min"]:
        if brightness < th["brightness_min"]:
            codes.append("dark")
        codes.append("no_fundus")
    else:
        if brightness < th["brightness_min"]:
            codes.append("dark")
        if brightness > th["brightness_max"]:
            codes.append("bright")
        if blur < th["blur_min"] and "dark" not in codes:
            codes.append("blurry")
        if glare > th["glare_max"]:
            codes.append("glare")
    codes = sorted(codes, key=REASON_ORDER.index)
    return {
        "ok": not codes,
        "reasons": [REASON_TEXT[c] for c in codes],
        "codes": codes,
        "scores": {"blur": blur, "brightness": brightness, "glare": glare},
        "fov": {"found": found, "fraction": fraction},
    }


def quality_check(rgb: np.ndarray, thresholds: Mapping[str, Any] | None = None,
                  params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Score a photo and apply the quality rules (docs/INTERFACES.md section 5).

    Args:
        rgb: ``HxWx3`` uint8 RGB photo as uploaded.
        thresholds: ``quality.json`` contents (:func:`load_thresholds`); defaults are provisional.
        params: optional scoring overrides (:data:`DEFAULT_SCORE_PARAMS`).

    Returns:
        ``{"ok": bool, "reasons": [str], "codes": [str], "scores": {"blur", "brightness", "glare"},
        "fov": {"found", "fraction"}}``.
    """
    th = validate_thresholds(thresholds or {})
    s = quality_scores(rgb, glare_mode=th["glare_mode"], brightness_mode=th["brightness_mode"], params=params,
                       blur_mode=th.get("blur_mode", "raw"))
    return quality_check_scores(s, th)


# ----------------------------------------------------------------------------------------------- files
def load_thresholds(path: str | Path | None = None) -> dict[str, Any]:
    """Read ``quality.json`` (default ``models/release/quality.json``).

    Missing keys fall back to :data:`DEFAULT_THRESHOLDS`; a missing file returns the provisional defaults
    (``tuned_on == "defaults — not tuned"``).
    """
    p = Path(path) if path is not None else RELEASE / "quality.json"
    if not p.exists():
        return copy.deepcopy(DEFAULT_THRESHOLDS)
    with open(p, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{p}: expected a JSON object")
    return validate_thresholds(data)


def is_provisional(thresholds: Mapping[str, Any]) -> bool:
    """True when the thresholds were never tuned on data (``tuned_on`` is empty or the defaults marker)."""
    t = str(thresholds.get("tuned_on", "")).strip().lower()
    return (not t) or t.startswith("defaults")
