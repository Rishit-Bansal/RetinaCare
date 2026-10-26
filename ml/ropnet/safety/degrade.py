"""Synthetic image degradations (CLAUDE.md B5.6: "an optional small CNN on synthetic degradations").

Used by the unit tests (the quality rules must flag strongly degraded photos and pass clean ones) and to train the
optional quality CNN (:mod:`ropnet.safety.quality_cnn`). Strength parameters are defined for photos whose longest
side is about 512 px (:data:`REFERENCE_SIZE`); :func:`apply_degradation` rescales pixel-sized strengths (blur
sigma, kernel length, radius) to the actual image size so a 1600 px and a 640 px photo degrade alike.

Every degradation has a quality label from :data:`ropnet.safety.quality.QUALITY_LABELS`:

=================  =========  ==========================================================
name               label      strength levels (at 512 px)
=================  =========  ==========================================================
gaussian_blur      blurry     sigma 2.5, 5, 9 px
motion_blur        blurry     kernel length 11, 21, 35 px (random angle)
defocus_blur       blurry     disk radius 4, 8, 14 px
under_exposure     dark       gain 0.30, 0.18, 0.10
over_exposure      bright     gain 1.9, 2.6, 3.5
glare              glare      1, 2, 4 saturated blobs (radius 9 % of the image side)
partial_fov        no_fundus  only 25 %, 15 %, 8 % of the photo width kept (rest black)
non_fundus         no_fundus  random texture kinds (noise, stripes, checker, blobs, gradient)
noise              good       Gaussian noise sigma 4, 8 (nuisance only: still gradable)
=================  =========  ==========================================================
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import cv2
import numpy as np

__all__ = [
    "DEGRADATIONS",
    "REFERENCE_SIZE",
    "TEXTURE_KINDS",
    "Degradation",
    "add_glare",
    "add_noise",
    "adjust_exposure",
    "apply_degradation",
    "defocus_blur",
    "degradation_suite",
    "gaussian_blur",
    "motion_blur",
    "partial_fov",
    "random_degradation",
    "random_texture",
]

REFERENCE_SIZE = 512
TEXTURE_KINDS: tuple[str, ...] = ("noise", "stripes", "checker", "blobs", "gradient")


def _rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


def _u8(a: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------------------------- primitives
def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur with standard deviation ``sigma`` px (kernel size chosen by OpenCV, ~6 sigma)."""
    if sigma <= 0:
        return img.copy()
    return cv2.GaussianBlur(img, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma), borderType=cv2.BORDER_REFLECT)


def motion_blur(img: np.ndarray, length: float, angle_deg: float = 0.0) -> np.ndarray:
    """Linear motion blur: average along a line of ``length`` px at ``angle_deg`` (camera shake)."""
    n = max(1, int(round(length)))
    if n <= 1:
        return img.copy()
    k = np.zeros((n, n), np.float32)
    k[n // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D(((n - 1) / 2.0, (n - 1) / 2.0), float(angle_deg), 1.0)
    k = cv2.warpAffine(k, rot, (n, n), flags=cv2.INTER_LINEAR)
    k /= max(float(k.sum()), 1e-8)
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT)


def defocus_blur(img: np.ndarray, radius: float) -> np.ndarray:
    """Defocus blur: convolution with a uniform disk of ``radius`` px (out-of-focus lens)."""
    r = max(0, int(round(radius)))
    if r == 0:
        return img.copy()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)).astype(np.float32)
    k /= float(k.sum())
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT)


def adjust_exposure(img: np.ndarray, gain: float, gamma: float = 1.0) -> np.ndarray:
    """``out = 255 * gain * (img / 255) ** gamma`` (clipped). ``gain < 1`` under-exposes, ``> 1`` over-exposes."""
    x = img.astype(np.float32) / 255.0
    return _u8(255.0 * float(gain) * np.power(x, float(gamma)))


def add_noise(img: np.ndarray, sigma: float, rng: np.random.Generator | int | None = None) -> np.ndarray:
    """Additive Gaussian noise with standard deviation ``sigma`` grey levels."""
    g = _rng(rng)
    return _u8(img.astype(np.float32) + g.normal(0.0, float(sigma), size=img.shape).astype(np.float32))


def _bright_region(img: np.ndarray) -> np.ndarray:
    gray = img.max(axis=2) if img.ndim == 3 else img
    m = gray > 20
    return m if m.mean() > 0.05 else np.ones(gray.shape, dtype=bool)


def add_glare(img: np.ndarray, n_blobs: int = 1, radius_frac: float = 0.09, intensity: float = 1.0,
              rng: np.random.Generator | int | None = None) -> np.ndarray:
    """Add ``n_blobs`` white reflection blobs inside the bright (retina) region.

    Each blob is ``alpha = intensity * clip(1.6 * exp(-d^2 / (2 s^2)), 0, 1)`` with ``s = radius_frac * min(H, W)``
    blended towards white, so its core is saturated (all channels 255) and its rim fades out.
    """
    g = _rng(rng)
    h, w = img.shape[:2]
    region = _bright_region(img)
    ys, xs = np.nonzero(region)
    s = max(1.0, float(radius_frac) * min(h, w))
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    alpha = np.zeros((h, w), np.float32)
    for _ in range(int(n_blobs)):
        i = int(g.integers(0, len(ys)))
        cy, cx = float(ys[i]), float(xs[i])
        a = np.clip(1.6 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * s * s)), 0.0, 1.0)
        alpha = np.maximum(alpha, a)
    alpha *= float(np.clip(intensity, 0.0, 1.0))
    a3 = alpha[..., None] if img.ndim == 3 else alpha
    return _u8(img.astype(np.float32) * (1.0 - a3) + 255.0 * a3)


def partial_fov(img: np.ndarray, keep_frac: float, side: str = "left") -> np.ndarray:
    """Keep only ``keep_frac`` of the photo width (or height) on ``side``; the rest is black (missed pupil)."""
    h, w = img.shape[:2]
    out = np.zeros_like(img)
    if side in ("left", "right"):
        k = max(1, int(round(w * float(keep_frac))))
        sl = (slice(None), slice(0, k)) if side == "left" else (slice(None), slice(w - k, w))
    elif side in ("top", "bottom"):
        k = max(1, int(round(h * float(keep_frac))))
        sl = (slice(0, k), slice(None)) if side == "top" else (slice(h - k, h), slice(None))
    else:
        raise ValueError(f"side must be left/right/top/bottom, got {side!r}")
    out[sl] = img[sl]
    return out


def random_texture(h: int, w: int, kind: str = "noise", rng: np.random.Generator | int | None = None) -> np.ndarray:
    """A non-fundus RGB uint8 image of size ``h x w`` (for OOD / quality tests).

    Kinds: ``noise`` (uniform RGB noise), ``stripes`` (coloured sine stripes), ``checker`` (checkerboard),
    ``blobs`` (smoothed colour noise), ``gradient`` (smooth colour ramp, like a wall or a hand).
    """
    g = _rng(rng)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    if kind == "noise":
        return g.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    if kind == "stripes":
        period = float(g.uniform(8, 40))
        ang = float(g.uniform(0, np.pi))
        t = np.sin(2 * np.pi * (xx * np.cos(ang) + yy * np.sin(ang)) / period)
        cols = g.uniform(0, 255, size=(2, 3))
        a = (t[..., None] + 1) / 2
        return _u8(cols[0] * a + cols[1] * (1 - a))
    if kind == "checker":
        cell = int(g.integers(8, 48))
        c = (((yy // cell) + (xx // cell)) % 2).astype(np.float32)[..., None]
        cols = g.uniform(0, 255, size=(2, 3))
        return _u8(cols[0] * c + cols[1] * (1 - c))
    if kind == "blobs":
        small = g.uniform(0, 255, size=(max(2, h // 32), max(2, w // 32), 3)).astype(np.float32)
        return _u8(cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC))
    if kind == "gradient":
        c0, c1 = g.uniform(0, 255, size=(2, 3))
        t = (xx / max(w - 1, 1) * 0.6 + yy / max(h - 1, 1) * 0.4)[..., None]
        return _u8(c0 * (1 - t) + c1 * t)
    raise ValueError(f"unknown texture kind {kind!r}; choose from {TEXTURE_KINDS}")


# ----------------------------------------------------------------------------------------------- registry
@dataclass(frozen=True)
class Degradation:
    """A named degradation: ``fn(img, strength, rng) -> img`` with per-level strengths and a quality label."""

    name: str
    label: str
    levels: tuple[float, ...]
    fn: Callable[[np.ndarray, float, np.random.Generator], np.ndarray]
    pixel_scaled: bool = False  # strength is a pixel length defined at REFERENCE_SIZE


def _motion(img: np.ndarray, s: float, g: np.random.Generator) -> np.ndarray:
    return motion_blur(img, s, float(g.uniform(0, 180)))


def _glare(img: np.ndarray, s: float, g: np.random.Generator) -> np.ndarray:
    return add_glare(img, n_blobs=int(s), radius_frac=0.09, intensity=1.0, rng=g)


def _partial(img: np.ndarray, s: float, g: np.random.Generator) -> np.ndarray:
    return partial_fov(img, s, side=str(g.choice(["left", "right", "top", "bottom"])))


def _texture(img: np.ndarray, s: float, g: np.random.Generator) -> np.ndarray:
    kind = TEXTURE_KINDS[int(s) % len(TEXTURE_KINDS)]
    return random_texture(img.shape[0], img.shape[1], kind, g)


DEGRADATIONS: dict[str, Degradation] = {
    d.name: d
    for d in (
        Degradation("gaussian_blur", "blurry", (2.5, 5.0, 9.0), lambda im, s, g: gaussian_blur(im, s), True),
        Degradation("motion_blur", "blurry", (11.0, 21.0, 35.0), _motion, True),
        Degradation("defocus_blur", "blurry", (4.0, 8.0, 14.0), lambda im, s, g: defocus_blur(im, s), True),
        Degradation("under_exposure", "dark", (0.30, 0.18, 0.10), lambda im, s, g: adjust_exposure(im, s)),
        Degradation("over_exposure", "bright", (1.9, 2.6, 3.5), lambda im, s, g: adjust_exposure(im, s)),
        Degradation("glare", "glare", (1.0, 2.0, 4.0), _glare),
        Degradation("partial_fov", "no_fundus", (0.25, 0.15, 0.08), _partial),
        Degradation("non_fundus", "no_fundus", tuple(float(i) for i in range(len(TEXTURE_KINDS))), _texture),
        Degradation("noise", "good", (4.0, 8.0), lambda im, s, g: add_noise(im, s, g)),
    )
}


def apply_degradation(img: np.ndarray, name: str, level: int = -1,
                      rng: np.random.Generator | int | None = None) -> tuple[np.ndarray, str]:
    """Apply degradation ``name`` at level index ``level`` (``-1`` = strongest).

    Returns ``(degraded_uint8_image, quality_label)``. Pixel strengths are scaled by ``max(H, W) / 512``.
    """
    if name not in DEGRADATIONS:
        raise KeyError(f"unknown degradation {name!r}; choose from {sorted(DEGRADATIONS)}")
    d = DEGRADATIONS[name]
    s = float(d.levels[level])
    if d.pixel_scaled:
        s *= max(img.shape[:2]) / float(REFERENCE_SIZE)
    out = d.fn(np.ascontiguousarray(img), s, _rng(rng))
    return out.astype(np.uint8), d.label


def degradation_suite(img: np.ndarray, seed: int = 42,
                      names: tuple[str, ...] | None = None) -> list[dict[str, Any]]:
    """Every degradation at every level: ``[{"name", "level", "strength", "label", "image"}]`` (seeded)."""
    g = np.random.default_rng(seed)
    out: list[dict[str, Any]] = []
    for name in names or tuple(DEGRADATIONS):
        d = DEGRADATIONS[name]
        for li, s in enumerate(d.levels):
            im, lab = apply_degradation(img, name, li, g)
            out.append({"name": name, "level": li, "strength": s, "label": lab, "image": im})
    return out


def random_degradation(img: np.ndarray, rng: np.random.Generator | int | None = None,
                       p_good: float = 0.4) -> tuple[np.ndarray, str]:
    """Training sampler: with probability ``p_good`` a mildly perturbed (still gradable) photo labelled ``good``,
    otherwise a random degradation at a random level with its label."""
    g = _rng(rng)
    if g.random() < p_good:
        out = img
        if g.random() < 0.5:
            out = adjust_exposure(out, float(g.uniform(0.8, 1.2)))
        if g.random() < 0.5:
            out, _ = apply_degradation(out, "noise", int(g.integers(0, 2)), g)
        if g.random() < 0.5:
            out = np.ascontiguousarray(out[:, ::-1])
        return out, "good"
    names = [n for n, d in DEGRADATIONS.items() if d.label != "good"]
    name = names[int(g.integers(0, len(names)))]
    level = int(g.integers(0, len(DEGRADATIONS[name].levels)))
    return apply_degradation(img, name, level, g)
