"""Shared image preprocessing (CLAUDE.md B4, docs/INTERFACES.md section 2).

The exact same code runs in training (via the cache in ``ropnet.preprocess.cache`` or on the fly in the datasets)
and in serving (``ropnet.serve``). It is deterministic: no randomness, fixed OpenCV operations.

Pipeline (``preprocess_image``)::

    load_image -> fov_mask -> crop_to_fov -> pad_to_square -> resize(size)          == raw_resized (outside FOV = 0)
               -> illumination_correct (FOV-masked large Gaussian blur subtracted) -> clahe_lab (L, clip 2.0)
               -> outside FOV = 0                                                  == image
    vessel=True: green_clahe(raw_resized green channel)                            == green

Geometry is recorded in ``meta`` so masks (``warp_mask``) and coordinates (``warp_points`` / ``unwarp_points``)
can be mapped between the original image and the ``size x size`` output.
Coordinates use the pixel-centre convention of ``cv2.resize``: original pixel centre ``x`` (in the padded square)
maps to ``(x + 0.5) * scale - 0.5`` in the output.
"""
from __future__ import annotations

import io
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union

import cv2
import numpy as np

from ropnet.preprocess.fov import _load_yaml_config as _cfg  # cached, read-only view
from ropnet.preprocess.fov import fov_mask, load_preprocess_config

__all__ = [
    "ImageSource",
    "PreprocessResult",
    "load_image",
    "to_rgb_uint8",
    "bbox_from_mask",
    "crop_to_fov",
    "pad_to_square",
    "resize",
    "illumination_correct",
    "clahe_lab",
    "green_clahe",
    "preprocess_image",
    "warp_image",
    "warp_mask",
    "unwarp_image",
    "warp_points",
    "unwarp_points",
    "unwarp_length",
]

ImageSource = Union[str, os.PathLike, bytes, bytearray, memoryview, np.ndarray]

_PIL_ONLY_SUFFIXES = {".gif"}


@dataclass
class PreprocessResult:
    """Output of :func:`preprocess_image` (field names fixed by docs/INTERFACES.md section 2)."""

    image: np.ndarray                 # uint8 S x S x 3, illumination-corrected + CLAHE(L), outside FOV = 0
    green: np.ndarray | None          # uint8 S x S CLAHE'd green channel (vessel=True only)
    fov: np.ndarray                   # bool S x S FOV mask in output coordinates
    meta: dict[str, Any] = field(default_factory=dict)
    raw_resized: np.ndarray | None = None  # uint8 S x S x 3 cropped/padded/resized, no illumination/CLAHE


# ----------------------------------------------------------------------------------------------- loading
def _scale_depth(arr: np.ndarray) -> np.ndarray:
    """Convert any numeric image array to uint8 (16-bit and 10/12/14-bit data are scaled by their bit depth)."""
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype == np.bool_:
        return arr.astype(np.uint8) * 255
    if np.issubdtype(arr.dtype, np.floating):
        a = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if a.size and float(a.max()) <= 1.0:
            a = a * 255.0
        return np.clip(np.rint(a), 0, 255).astype(np.uint8)
    if np.issubdtype(arr.dtype, np.integer):
        a = arr.astype(np.int64)
        a = np.clip(a, 0, None)
        mx = int(a.max()) if a.size else 0
        if mx <= 255:
            return a.astype(np.uint8)
        bits = min(max(int(np.ceil(np.log2(mx + 1))), 8), 16)
        div = (2 ** bits - 1) / 255.0
        return np.clip(np.rint(a / div), 0, 255).astype(np.uint8)
    raise ValueError(f"unsupported image dtype {arr.dtype}")


def to_rgb_uint8(arr: np.ndarray, bgr: bool = False) -> np.ndarray:
    """Return a contiguous ``HxWx3`` uint8 RGB copy of ``arr`` (gray / RGBA / BGR(A) / 16-bit / float input).

    Args:
        arr: image array; channel order is RGB unless ``bgr`` (OpenCV decode output).
        bgr: interpret 3/4-channel input as BGR(A).
    """
    a = np.asarray(arr)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    if a.ndim not in (2, 3) or a.size == 0:
        raise ValueError(f"not an image: shape {a.shape}")
    a = _scale_depth(a)
    if a.ndim == 2:
        return np.ascontiguousarray(np.repeat(a[..., None], 3, axis=2))
    c = a.shape[2]
    if c == 2:  # gray + alpha
        return np.ascontiguousarray(np.repeat(a[..., :1], 3, axis=2))
    if c >= 4:
        a = a[..., :3]
    elif c != 3:  # pragma: no cover - guarded by the cases above
        raise ValueError(f"unsupported channel count {c}")
    if bgr:
        a = a[..., ::-1]
    return np.ascontiguousarray(a)


def _decode_pil(data: bytes) -> np.ndarray:
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(data)) as im:
        try:
            im.seek(0)  # first frame of GIF / multi-page TIFF
        except EOFError:  # pragma: no cover
            pass
        try:
            im = ImageOps.exif_transpose(im)
        except Exception:  # noqa: BLE001 - malformed EXIF must not block decoding
            pass
        if im.mode in ("I;16", "I;16B", "I;16L", "I;16N", "I", "F"):
            return to_rgb_uint8(np.array(im))
        return to_rgb_uint8(np.array(im.convert("RGB")))


def load_image(src: ImageSource) -> np.ndarray:
    """Load an image as RGB uint8 ``HxWx3``.

    Accepts a path (``str`` / ``Path``, unicode-safe: read with ``np.fromfile`` and decoded in memory), raw encoded
    bytes (``bytes`` / ``bytearray`` / ``memoryview``, e.g. an upload) or an already decoded array (assumed RGB).
    Grayscale, RGBA, 16-bit and float images are converted; GIF / unusual TIFF fall back to Pillow.

    Raises:
        FileNotFoundError: path does not exist.
        ValueError: the data cannot be decoded as an image.
    """
    if isinstance(src, np.ndarray):
        return to_rgb_uint8(src)
    suffix = ""
    if isinstance(src, (bytes, bytearray, memoryview)):
        data = np.frombuffer(bytes(src), dtype=np.uint8)
    elif isinstance(src, (str, os.PathLike)):
        path = Path(src)
        if not path.is_file():
            raise FileNotFoundError(f"image not found: {path}")
        suffix = path.suffix.lower()
        data = np.fromfile(str(path), dtype=np.uint8)
    else:
        raise TypeError(f"load_image: unsupported source type {type(src).__name__}")
    if data.size == 0:
        raise ValueError("load_image: empty image data")

    img = None
    if suffix not in _PIL_ONLY_SUFFIXES:
        try:
            img = cv2.imdecode(data, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR)
        except cv2.error:
            img = None
    if img is not None:
        return to_rgb_uint8(img, bgr=True)
    try:
        return _decode_pil(data.tobytes())
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"load_image: could not decode image ({exc})") from exc


# ----------------------------------------------------------------------------------------------- geometry
def bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Tight bounding box ``(x0, y0, x1, y1)`` (x1/y1 exclusive) of a bool mask; the whole image if it is empty."""
    h, w = mask.shape[:2]
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return 0, 0, w, h
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def crop_to_fov(img: np.ndarray, fov: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """Crop ``img`` and ``fov`` to the FOV bounding box. Returns ``(img_crop, fov_crop, bbox)``."""
    x0, y0, x1, y1 = bbox_from_mask(fov)
    return img[y0:y1, x0:x1], fov[y0:y1, x0:x1], (x0, y0, x1, y1)


def _square_pad(h: int, w: int) -> tuple[int, int, int, int]:
    if h >= w:
        d = h - w
        return 0, 0, d // 2, d - d // 2
    d = w - h
    return d // 2, d - d // 2, 0, 0


def pad_to_square(img: np.ndarray, value: int | float = 0) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Centre-pad to a square. Returns ``(padded, (top, bottom, left, right))``."""
    h, w = img.shape[:2]
    top, bottom, left, right = _square_pad(h, w)
    if top == bottom == left == right == 0:
        return img, (0, 0, 0, 0)
    if img.dtype == np.bool_:
        out = cv2.copyMakeBorder(img.astype(np.uint8), top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)
        return out.astype(bool), (top, bottom, left, right)
    out = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT,
                             value=(value,) * (img.shape[2] if img.ndim == 3 else 1))
    return out, (top, bottom, left, right)


def resize(img: np.ndarray, size: int, interpolation: int | None = None) -> np.ndarray:
    """Resize a square image to ``size x size`` (INTER_AREA when shrinking, INTER_LINEAR when enlarging).

    Bool masks are resized with nearest neighbour and stay bool.
    """
    if img.dtype == np.bool_:
        return cv2.resize(img.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST).astype(bool)
    if img.shape[0] == size and img.shape[1] == size and interpolation is None:
        return img
    if interpolation is None:
        interpolation = cv2.INTER_AREA if max(img.shape[:2]) > size else cv2.INTER_LINEAR
    return cv2.resize(img, (size, size), interpolation=interpolation)


# ----------------------------------------------------------------------------------------------- photometry
def illumination_correct(img: np.ndarray, fov: np.ndarray | None = None, alpha: float | None = None,
                         sigma: float | None = None, sigma_frac: float | None = None,
                         outside: int = 0) -> np.ndarray:
    """Subtract a large FOV-masked Gaussian blur (local background), CLAUDE.md B4.4.

    ``out = clip(alpha * img - alpha * blur + 128, 0, 255)`` where ``blur = G(img * fov) / G(fov)`` is a normalised
    (masked) convolution, so pixels near the FOV rim are not darkened by the black surround.

    Args:
        img: ``HxWx3`` (or ``HxW``) uint8 image.
        fov: bool mask (default: whole image).
        alpha: contrast gain (default ``configs/preprocess.yaml`` -> 2.0).
        sigma: Gaussian sigma in pixels; default ``max(H, W) * sigma_frac`` (sigma_frac default 1/30).
        outside: value written outside the FOV.
    """
    ill = _cfg()["pipeline"]["illumination"]
    alpha = float(ill["alpha"]) if alpha is None else float(alpha)
    if sigma is None:
        sigma_frac = float(ill["sigma_frac"]) if sigma_frac is None else float(sigma_frac)
        sigma = max(img.shape[:2]) * sigma_frac
    sigma = max(float(sigma), 0.5)
    m = np.ones(img.shape[:2], dtype=bool) if fov is None else fov.astype(bool)
    mf = m.astype(np.float32)
    x = img.astype(np.float32)
    xm = x * (mf[..., None] if x.ndim == 3 else mf)
    num = cv2.GaussianBlur(xm, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    den = cv2.GaussianBlur(mf, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    den = np.maximum(den, 1e-6)
    blur = num / (den[..., None] if x.ndim == 3 else den)
    out = np.clip(np.rint(alpha * x - alpha * blur + 128.0), 0, 255).astype(np.uint8)
    out[~m] = outside
    return out


def clahe_lab(img: np.ndarray, clip: float | None = None, tiles: int | None = None) -> np.ndarray:
    """CLAHE on the L channel of LAB (default clip 2.0, 8x8 tiles); returns RGB uint8."""
    c = _cfg()["pipeline"]["clahe"]
    clip = float(c["clip"]) if clip is None else float(clip)
    tiles = int(c["tiles"]) if tiles is None else int(tiles)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles))
    lab[..., 0] = clahe.apply(np.ascontiguousarray(lab[..., 0]))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def green_clahe(img: np.ndarray, fov: np.ndarray | None = None, clip: float | None = None,
                tiles: int | None = None) -> np.ndarray:
    """CLAHE'd green channel (uint8 ``HxW``) of an RGB image (or of a single-channel image); 0 outside ``fov``."""
    c = _cfg()["pipeline"]["green_clahe"]
    clip = float(c["clip"]) if clip is None else float(clip)
    tiles = int(c["tiles"]) if tiles is None else int(tiles)
    g = img[..., 1] if img.ndim == 3 else img
    g = np.ascontiguousarray(g.astype(np.uint8))
    out = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(g)
    if fov is not None:
        out[~fov.astype(bool)] = 0
    return out


# ----------------------------------------------------------------------------------------------- pipeline
def preprocess_image(img: ImageSource, size: int = 448, vessel: bool = False,
                     cfg: dict[str, Any] | None = None) -> PreprocessResult:
    """Run the full preprocessing pipeline (docs/INTERFACES.md section 2).

    Args:
        img: RGB uint8 image (anything accepted by :func:`load_image` also works).
        size: output side length.
        vessel: also compute the CLAHE'd green channel for the vessel model.
        cfg: optional overrides of the ``configs/preprocess.yaml`` structure (``{"fov": ..., "pipeline": ...}``).

    Returns:
        :class:`PreprocessResult`; ``meta`` holds ``orig_shape (h, w)``, ``bbox (x0, y0, x1, y1)``,
        ``pad (top, bottom, left, right)``, ``scale`` (output px per padded-crop px), ``fov_found``,
        ``fov_fraction`` (FOV area / original image area), ``size`` and ``crop_side``.
    """
    if not isinstance(img, np.ndarray) or img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
        img = load_image(img)
    size = int(size)
    if size < 8:
        raise ValueError(f"size must be >= 8, got {size}")
    conf = load_preprocess_config(cfg) if cfg else _cfg()
    pcfg = conf["pipeline"]
    h, w = img.shape[:2]

    fov, found = fov_mask(img, conf["fov"])
    fov_fraction = float(fov.mean()) if found else 1.0
    crop, fov_c, bbox = crop_to_fov(img, fov)
    sq, pad = pad_to_square(crop, value=int(pcfg.get("pad_value", 0)))
    fov_sq, _ = pad_to_square(fov_c)
    side = sq.shape[0]
    raw = resize(sq, size)
    fov_out = resize(fov_sq, size)
    raw = raw.copy() if raw is sq else raw
    raw[~fov_out] = 0

    ill = pcfg["illumination"]
    corrected = illumination_correct(raw, fov_out, alpha=float(ill["alpha"]),
                                     sigma=size * float(ill["sigma_frac"]), outside=128)
    cl = pcfg["clahe"]
    enhanced = clahe_lab(corrected, clip=float(cl["clip"]), tiles=int(cl["tiles"]))
    enhanced[~fov_out] = 0

    green = None
    if vessel:
        gc = pcfg["green_clahe"]
        green = green_clahe(raw, fov_out, clip=float(gc["clip"]), tiles=int(gc["tiles"]))

    meta = {
        "orig_shape": (int(h), int(w)),
        "bbox": tuple(int(v) for v in bbox),
        "pad": tuple(int(v) for v in pad),
        "scale": float(size) / float(side),
        "fov_found": bool(found),
        "fov_fraction": fov_fraction,
        "size": size,
        "crop_side": int(side),
    }
    return PreprocessResult(image=enhanced, green=green, fov=fov_out, meta=meta, raw_resized=raw)


# ----------------------------------------------------------------------------------------------- mapping helpers
def _meta_geometry(meta: dict[str, Any]) -> tuple[tuple[int, int], tuple[int, int, int, int],
                                                   tuple[int, int, int, int], float]:
    oh, ow = (int(v) for v in meta["orig_shape"][:2])
    x0, y0, x1, y1 = (int(v) for v in meta["bbox"])
    top, bottom, left, right = (int(v) for v in meta["pad"])
    return (oh, ow), (x0, y0, x1, y1), (top, bottom, left, right), float(meta["scale"])


def warp_image(arr: np.ndarray, meta: dict[str, Any], size: int | None = None,
               interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
    """Apply the crop / pad / resize recorded in ``meta`` to any array aligned with the original image.

    If ``arr`` does not have the original shape it is first resized to it (nearest neighbour).
    """
    (oh, ow), (x0, y0, x1, y1), (top, bottom, left, right), _ = _meta_geometry(meta)
    size = int(meta.get("size", 0) if size is None else size)
    if size <= 0:
        raise ValueError("warp_image: size not given and not in meta")
    a = arr.astype(np.uint8) if arr.dtype == np.bool_ else arr
    if a.shape[:2] != (oh, ow):
        a = cv2.resize(a, (ow, oh), interpolation=cv2.INTER_NEAREST)
    a = a[y0:y1, x0:x1]
    if top or bottom or left or right:
        a = cv2.copyMakeBorder(a, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)
    out = cv2.resize(a, (size, size), interpolation=interpolation)
    return out.astype(bool) if arr.dtype == np.bool_ else out


def _binarize(mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask)
    if m.ndim == 3:
        m = m.max(axis=2)
    if m.dtype == np.bool_:
        return m
    thr = 127 if (m.size and float(m.max()) > 1) else 0
    return m > thr


def warp_mask(mask: np.ndarray, meta: dict[str, Any], size: int | None = None) -> np.ndarray:
    """Warp an annotation mask with the same geometry as the image (nearest neighbour).

    Multi-channel masks are reduced with ``max``; non-bool masks are binarised (``> 127`` for 0..255 masks,
    ``> 0`` for 0/1 masks). Returns bool if ``mask`` is bool, else uint8 0/255.
    """
    b = _binarize(mask)
    out = warp_image(b.astype(np.uint8), meta, size, interpolation=cv2.INTER_NEAREST) > 0
    return out if np.asarray(mask).dtype == np.bool_ else out.astype(np.uint8) * 255


def unwarp_image(arr: np.ndarray, meta: dict[str, Any], interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
    """Map an output-space array (``size x size [x C]``, e.g. a vessel probability map) back onto the original
    image geometry; pixels outside the FOV bounding box are 0."""
    (oh, ow), (x0, y0, x1, y1), (top, bottom, left, right), _ = _meta_geometry(meta)
    side = int(meta.get("crop_side", max(y1 - y0, x1 - x0)))
    a = arr.astype(np.uint8) if arr.dtype == np.bool_ else arr
    sq = cv2.resize(a, (side, side), interpolation=interpolation)
    crop = sq[top:side - bottom, left:side - right]
    out = np.zeros((oh, ow) + crop.shape[2:], dtype=crop.dtype)
    out[y0:y1, x0:x1] = crop
    return out.astype(bool) if arr.dtype == np.bool_ else out


def warp_points(points: np.ndarray, meta: dict[str, Any]) -> np.ndarray:
    """Map ``(x, y)`` points from original-image pixel coordinates to output coordinates (``[..., 2]`` array)."""
    _, (x0, y0, _, _), (top, _, left, _), s = _meta_geometry(meta)
    p = np.asarray(points, dtype=np.float64)
    out = np.empty_like(p)
    out[..., 0] = (p[..., 0] - x0 + left + 0.5) * s - 0.5
    out[..., 1] = (p[..., 1] - y0 + top + 0.5) * s - 0.5
    return out


def unwarp_points(points: np.ndarray, meta: dict[str, Any]) -> np.ndarray:
    """Inverse of :func:`warp_points`: output ``(x, y)`` coordinates back to original-image coordinates."""
    _, (x0, y0, _, _), (top, _, left, _), s = _meta_geometry(meta)
    p = np.asarray(points, dtype=np.float64)
    out = np.empty_like(p)
    out[..., 0] = (p[..., 0] + 0.5) / s - 0.5 - left + x0
    out[..., 1] = (p[..., 1] + 0.5) / s - 0.5 - top + y0
    return out


def unwarp_length(length: float | np.ndarray, meta: dict[str, Any]) -> float | np.ndarray:
    """Convert a length in output pixels (e.g. disc diameter) to original-image pixels."""
    return np.asarray(length, dtype=np.float64) / float(meta["scale"]) if isinstance(length, np.ndarray) \
        else float(length) / float(meta["scale"])
