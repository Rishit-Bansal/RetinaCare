"""PNG overlays for the app and the PDF report (CLAUDE.md B5.3, B5.4, B8; docs/INTERFACES.md section 4).

* :func:`vessel_overlay_png` -- semi-transparent teal vessels on the image (optionally with the
  disc circle and the posterior-pole ROI ring);
* :func:`ridge_overlay_png` -- magenta ridge map with a white outline (stage evidence); when no pixel passes the
  threshold the image gets a "No ridge found" banner, so an unchanged photo is never ambiguous;
* :func:`cam_overlay_png` -- CAM heat map (secondary evidence): smoothed, limited to the retina (FOV), only the
  strongest areas coloured (cyan -> yellow -> red, fading at the edges) on a slightly dimmed photo;
* :func:`disc_marker` -- draws the disc circle and the ROI ring on an RGB array;
* :func:`b64` -- base64 text for the JSON response (``evidence.overlays.*_png``).

All inputs and outputs are **RGB** (the PNG bytes decode to the same RGB colours in a browser);
OpenCV's BGR order is handled internally. Overlays are visual aids, not measurements: the numbers
shown to users come from :mod:`ropnet.explain.vessel_features` and the model, always together with
the disclaimer "Screening support only. Not a diagnosis.".
"""
from __future__ import annotations

import base64
from collections.abc import Mapping
from typing import Any

import cv2
import numpy as np

__all__ = [
    "VESSEL_RGB",
    "RIDGE_RGB",
    "RIDGE_OUTLINE_RGB",
    "NO_RIDGE_LABEL",
    "banner",
    "DISC_RGB",
    "ROI_RGB",
    "OVERLAY_DEFAULTS",
    "overlay_params",
    "vessel_overlay_png",
    "ridge_overlay_png",
    "cam_overlay_png",
    "cam_overlay",
    "normalise_cam",
    "mask_overlay",
    "disc_marker",
    "encode_png",
    "decode_png",
    "b64",
]

#: Teal (the app's dark-theme primary, #2DD4BF).
VESSEL_RGB: tuple[int, int, int] = (45, 212, 191)
#: Magenta (#FF3DC8): stands out on the orange-red and green-tinted retinas of the different cameras.
RIDGE_RGB: tuple[int, int, int] = (255, 61, 200)
#: Outline drawn around the ridge region (white).
RIDGE_OUTLINE_RGB: tuple[int, int, int] = (255, 255, 255)
#: Banner text when the ridge model finds nothing.
NO_RIDGE_LABEL = "No ridge found by the ridge model"
#: Disc circle (white) and ROI ring (light teal).
DISC_RGB: tuple[int, int, int] = (255, 255, 255)
ROI_RGB: tuple[int, int, int] = (153, 246, 228)

#: Defaults of the ``overlays:`` section of ``configs/explain.yaml`` (a unit test keeps them equal);
#: they are also the keyword defaults of the functions below.
OVERLAY_DEFAULTS: dict[str, Any] = {
    "vessel_threshold": 0.5,
    "ridge_threshold": 0.5,
    "alpha": 0.55,
    "cam_threshold": 0.4,
    "cam_alpha": 0.6,
    "colormap": "jet",
}


def overlay_params(path: str | None = None) -> dict[str, Any]:
    """``overlays:`` section of ``configs/explain.yaml`` merged over :data:`OVERLAY_DEFAULTS`."""
    from pathlib import Path

    from ropnet.config import CONFIGS, load_config

    params = dict(OVERLAY_DEFAULTS)
    cfg_path = Path(path) if path is not None else CONFIGS / "explain.yaml"
    if cfg_path.exists():
        section = load_config(cfg_path).get("overlays") or {}
        params.update({k: v for k, v in section.items() if k in OVERLAY_DEFAULTS})
    return params


_COLORMAPS = {
    "inferno": cv2.COLORMAP_INFERNO,
    "magma": cv2.COLORMAP_MAGMA,
    "viridis": cv2.COLORMAP_VIRIDIS,
    "plasma": cv2.COLORMAP_PLASMA,
    "cividis": cv2.COLORMAP_CIVIDIS,
    "turbo": cv2.COLORMAP_TURBO,
    "jet": cv2.COLORMAP_JET,
}

#: The heat map uses only the upper part of the colormap (cyan -> yellow -> red for "jet"), so weak areas are never
#: painted in the dark low end that hides the retina.
CAM_COLOR_START = 0.35
#: Brightness of the photo under the heat map (the colours stand out without hiding the vessels).
CAM_BASE_DIM = 0.8


# --------------------------------------------------------------------------------------------
# array helpers
# --------------------------------------------------------------------------------------------
def _as_rgb_uint8(rgb: np.ndarray) -> np.ndarray:
    """Return a contiguous HxWx3 uint8 RGB copy (accepts gray, RGBA, float in [0,1] or [0,255])."""
    a = np.asarray(rgb)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)
    if a.ndim != 3 or a.shape[2] not in (3, 4):
        raise ValueError(f"rgb must be HxW, HxWx3 or HxWx4, got shape {a.shape}")
    a = a[..., :3]
    if a.dtype != np.uint8:
        a = a.astype(np.float32)
        if a.size and float(np.nanmax(a)) <= 1.0:
            a = a * 255.0
        a = np.clip(np.nan_to_num(a), 0, 255).round().astype(np.uint8)
    # always a fresh array: callers draw on the result and must never mutate the input image
    return np.array(a, dtype=np.uint8, order="C", copy=True)


def _as_map(m: np.ndarray, hw: tuple[int, int], name: str) -> np.ndarray:
    """Squeeze to 2-D float32, replace NaN by 0 and resize (bilinear) to ``hw`` if needed."""
    a = np.asarray(m, dtype=np.float32)
    while a.ndim > 2 and a.shape[0] == 1:
        a = a[0]
    if a.ndim == 3 and a.shape[-1] == 1:
        a = a[..., 0]
    if a.ndim != 2:
        raise ValueError(f"{name} must be a 2-D map, got shape {np.asarray(m).shape}")
    a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    if a.shape != hw:
        a = cv2.resize(a, (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR)
    return a


def encode_png(rgb: np.ndarray) -> bytes:
    """Encode an RGB uint8 array as PNG bytes (BGR conversion handled here)."""
    img = _as_rgb_uint8(rgb)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    if not ok:  # pragma: no cover - cv2 only fails on invalid arrays
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()


def decode_png(png_bytes: bytes) -> np.ndarray:
    """Decode PNG bytes to an RGB uint8 array (inverse of :func:`encode_png`)."""
    arr = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise ValueError("not a decodable image")
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


def b64(png_bytes: bytes) -> str:
    """Base64 (ASCII, no ``data:`` prefix) of PNG bytes for the JSON response."""
    return base64.b64encode(png_bytes).decode("ascii")


# --------------------------------------------------------------------------------------------
# overlays
# --------------------------------------------------------------------------------------------
def mask_overlay(
    rgb: np.ndarray,
    prob: np.ndarray,
    color: tuple[int, int, int],
    threshold: float = 0.5,
    alpha: float = 0.55,
) -> np.ndarray:
    """Blend ``color`` with opacity ``alpha`` onto ``rgb`` where ``prob > threshold``.

    Pixels with ``prob <= threshold`` are returned unchanged. ``prob`` is resized to the image if
    needed. Returns an RGB uint8 array.
    """
    img = _as_rgb_uint8(rgb)
    p = _as_map(prob, img.shape[:2], "prob")
    sel = p > float(threshold)
    out = img.copy()
    if sel.any():
        col = np.asarray(color, dtype=np.float32)
        blended = img[sel].astype(np.float32) * (1.0 - alpha) + col * alpha
        out[sel] = np.clip(blended.round(), 0, 255).astype(np.uint8)
    return out


def disc_marker(
    rgb: np.ndarray,
    disc: Mapping[str, Any],
    radius_factor: float = 2.5,
    thickness: int | None = None,
    disc_color: tuple[int, int, int] = DISC_RGB,
    roi_color: tuple[int, int, int] = ROI_RGB,
) -> np.ndarray:
    """Draw the disc circle (diameter ``disc["diameter_px"]``) and the ROI ring
    (radius ``radius_factor x diameter``) on a copy of ``rgb``.

    When ``disc["found"]`` is false (fallback position) both circles are drawn dashed so the user
    can see that the disc was not identified. Returns an RGB uint8 array.
    """
    img = _as_rgb_uint8(rgb)
    x, y, d = float(disc["x"]), float(disc["y"]), float(disc["diameter_px"])
    if not np.isfinite([x, y, d]).all() or d <= 0:
        return img
    t = int(thickness) if thickness else max(1, round(min(img.shape[:2]) / 300))
    found = bool(disc.get("found", True))
    centre = (int(round(x)), int(round(y)))
    for radius, color in ((d / 2.0, disc_color), (radius_factor * d, roi_color)):
        r = max(1, int(round(radius)))
        if found:
            cv2.circle(img, centre, r, color, t, lineType=cv2.LINE_AA)
        else:
            n_dash = max(12, int(2 * np.pi * r / 12))
            for k in range(0, n_dash, 2):
                a0 = 360.0 * k / n_dash
                a1 = 360.0 * (k + 1) / n_dash
                cv2.ellipse(img, centre, (r, r), 0, a0, a1, color, t, lineType=cv2.LINE_AA)
    return img


def vessel_overlay_png(
    rgb: np.ndarray,
    prob: np.ndarray,
    threshold: float = 0.5,
    alpha: float = 0.55,
    disc: Mapping[str, Any] | None = None,
    radius_factor: float = 2.5,
) -> bytes:
    """PNG with semi-transparent teal vessels (``prob > threshold``) on ``rgb``.

    If ``disc`` is given, the disc circle and the posterior-pole ROI ring are drawn as well.
    """
    out = mask_overlay(rgb, prob, VESSEL_RGB, threshold=threshold, alpha=alpha)
    if disc is not None:
        out = disc_marker(out, disc, radius_factor=radius_factor)
    return encode_png(out)


def banner(rgb: np.ndarray, text: str) -> np.ndarray:
    """Copy of ``rgb`` with ``text`` in white on a darkened strip along the bottom edge."""
    img = _as_rgb_uint8(rgb)
    h, w = img.shape[:2]
    scale = max(0.3, w / 900.0)
    thick = max(1, int(round(scale * 2)))
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    if tw > w - 8:  # shrink to fit narrow images
        scale *= (w - 8) / max(tw, 1)
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    bar = min(h, th + base + 10)
    img[h - bar:] = (img[h - bar:].astype(np.float32) * 0.25).astype(np.uint8)
    cv2.putText(img, text, (max(4, (w - tw) // 2), h - base - 5), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255),
                thick, cv2.LINE_AA)
    return img


def ridge_overlay_png(
    rgb: np.ndarray, prob: np.ndarray, threshold: float = 0.5, alpha: float = 0.55, empty_label: str | None = NO_RIDGE_LABEL
) -> bytes:
    """PNG with the semi-transparent magenta ridge map (``prob > threshold``) and a white outline on ``rgb``.

    When no pixel passes the threshold the photo is returned with ``empty_label`` on a bottom banner (``None``: no
    banner), so the user can tell "nothing found" from "overlay not shown".
    """
    img = _as_rgb_uint8(rgb)
    sel = _as_map(prob, img.shape[:2], "prob") > float(threshold)
    if not sel.any():
        return encode_png(banner(img, empty_label) if empty_label else img)
    out = mask_overlay(img, prob, RIDGE_RGB, threshold=threshold, alpha=alpha)
    t = max(1, round(min(img.shape[:2]) / 320))
    contours, _ = cv2.findContours(sel.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, RIDGE_OUTLINE_RGB, t + 1, lineType=cv2.LINE_AA)
    cv2.drawContours(out, contours, -1, RIDGE_RGB, max(1, t - 1), lineType=cv2.LINE_AA)
    return encode_png(out)


def normalise_cam(cam: np.ndarray) -> np.ndarray:
    """Min-max normalise a CAM to [0, 1]; a constant (or empty) map becomes all zeros."""
    c = np.nan_to_num(np.asarray(cam, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = (float(c.min()), float(c.max())) if c.size else (0.0, 0.0)
    if hi - lo <= 1e-12:
        return np.zeros_like(c)
    return (c - lo) / (hi - lo)


def _smooth_cam(cam: np.ndarray, hw: tuple[int, int], fov: np.ndarray | None) -> np.ndarray:
    """Coarse CAM (e.g. 14x14) -> smooth map at the image size: bicubic upsampling plus a Gaussian blur (no blocky
    crosses), negatives clipped, and zero outside the retina (``fov``) so no colour lands on the black border."""
    a = np.asarray(cam, dtype=np.float32)
    while a.ndim > 2 and a.shape[0] == 1:
        a = a[0]
    if a.ndim == 3 and a.shape[-1] == 1:
        a = a[..., 0]
    if a.ndim != 2:
        raise ValueError(f"cam must be a 2-D map, got shape {np.asarray(cam).shape}")
    a = np.clip(np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
    if a.shape != hw:
        a = cv2.resize(a, (hw[1], hw[0]), interpolation=cv2.INTER_CUBIC)
        a = np.clip(a, 0.0, None)
        sigma = max(1.0, min(hw) / 40.0)
        a = cv2.GaussianBlur(a, (0, 0), sigma)
    if fov is not None:
        a = a * (_as_map(fov, hw, "fov") > 0.5)
    return a


def cam_overlay(
    rgb: np.ndarray,
    cam: np.ndarray,
    threshold: float = 0.4,
    alpha: float = 0.6,
    colormap: str = "jet",
    fov: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Heat-map overlay as an array; returns ``(overlay_rgb, cam_norm)``.

    ``cam`` (any resolution, e.g. the 14x14 ONNX ``cam`` output) is smoothed to the image size (:func:`_smooth_cam`),
    limited to ``fov`` when given, and min-max normalised to [0, 1]. Only areas above ``threshold`` are coloured, using
    the upper part of ``colormap`` and an opacity that grows from 0 at the threshold to ``alpha`` at the maximum, on the
    photo dimmed to :data:`CAM_BASE_DIM`. A flat (or empty) map leaves the image unchanged.
    """
    img = _as_rgb_uint8(rgb)
    if colormap not in _COLORMAPS:
        raise ValueError(f"colormap must be one of {sorted(_COLORMAPS)}, got {colormap!r}")
    smooth = _smooth_cam(cam, img.shape[:2], fov)
    lo, hi = (float(smooth.min()), float(smooth.max())) if smooth.size else (0.0, 0.0)
    if hi - lo <= 1e-4 * max(abs(hi), 1e-6):  # flat map (rounding noise from the resize is not "attention")
        return img, np.zeros_like(smooth)
    c = normalise_cam(smooth)
    thr = float(threshold)
    v = np.clip((c - thr) / max(1e-6, 1.0 - thr), 0.0, 1.0)  # 0 at the threshold, 1 at the hottest point
    lut_in = ((CAM_COLOR_START + (1.0 - CAM_COLOR_START) * v) * 255.0).round().astype(np.uint8)
    heat = cv2.cvtColor(cv2.applyColorMap(lut_in, _COLORMAPS[colormap]), cv2.COLOR_BGR2RGB).astype(np.float32)
    a = np.where(c > thr, float(alpha) * np.power(v, 0.7), 0.0)[..., None]
    base = img.astype(np.float32) * CAM_BASE_DIM
    out = base * (1.0 - a) + heat * a
    return np.clip(out.round(), 0, 255).astype(np.uint8), c


def cam_overlay_png(
    rgb: np.ndarray,
    cam: np.ndarray,
    threshold: float = 0.4,
    alpha: float = 0.6,
    colormap: str = "jet",
    fov: np.ndarray | None = None,
) -> bytes:
    """PNG of the CAM heat map on ``rgb`` (see :func:`cam_overlay`)."""
    out, _ = cam_overlay(rgb, cam, threshold=threshold, alpha=alpha, colormap=colormap, fov=fov)
    return encode_png(out)
