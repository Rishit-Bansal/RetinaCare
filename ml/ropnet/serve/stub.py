"""Deterministic stub outputs for components missing from the release (CLAUDE.md B8, docs/INTERFACES.md section 6).

Rules:

* Stub numbers are seeded by the SHA-256 of the uploaded image bytes, so the same photo always gives the same
  stub output (useful for demos and tests) -- and they are **never presented as real**: the response has
  ``model_version == "STUB"`` when the severity model is missing, ``severity.calibrated == false``, the decision
  reasons start with :data:`DEMO_REASON` ("Demo mode — not trained"), the component is listed in
  ``stub_components`` and stub overlays are stamped "DEMO MODE - NOT TRAINED".
* Classical parts may still run for real in stub mode: the quality check (rules) and a Frangi-filter vessel map
  (labelled "CLASSICAL FILTER - NO MODEL") from which the vessel measurements are computed.
"""
from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from ropnet.losses.corn_soft import np_corn_probs, np_corn_probs_k, np_sigmoid, np_vsi

__all__ = [
    "CLASSICAL_LABEL",
    "DEMO_LABEL",
    "DEMO_REASON",
    "PLUS_CLASSES",
    "STAGE_CLASSES",
    "frangi_vessel_map",
    "image_seed",
    "stamp_label",
    "stub_cam",
    "stub_severity_logits",
]

#: Reason added to every decision while the severity model is a stub (B8: "Demo mode — not trained" banner).
DEMO_REASON = "Demo mode — not trained"
#: Text stamped on overlays produced without a trained model.
DEMO_LABEL = "DEMO MODE - NOT TRAINED"
CLASSICAL_LABEL = "CLASSICAL FILTER - NO MODEL"

PLUS_CLASSES: tuple[str, str, str] = ("normal", "preplus", "plus")
#: Stage classes of the CORN stage head (0 none, 1, 2, 3 = stage 3 or worse).
STAGE_CLASSES: tuple[str, str, str, str] = ("none", "stage1", "stage2", "stage3")


def image_seed(image_bytes: bytes) -> int:
    """64-bit seed from the SHA-256 of the raw upload bytes (identical bytes -> identical stub output)."""
    return int.from_bytes(hashlib.sha256(bytes(image_bytes)).digest()[:8], "big")


def stub_severity_logits(seed: int) -> dict[str, np.ndarray]:
    """Deterministic stub "model outputs": ``plus_logits [2]``, ``rop_logit [1]``, ``stage_logits [3]``.

    Logits ~ N(0, 1.5^2) from ``numpy.random.default_rng(seed)``, so the derived probabilities cover the whole
    range of the contract (all three classes occur) while being reproducible.
    """
    rng = np.random.default_rng(seed)
    return {
        "plus_logits": rng.normal(0.0, 1.5, size=2),
        "rop_logit": rng.normal(0.0, 1.5, size=1),
        "stage_logits": rng.normal(0.0, 1.5, size=3),
    }


def stub_probs(seed: int) -> dict[str, Any]:
    """Convenience: stub plus probabilities ``[3]``, VSI, ROP probability and stage probabilities ``[4]``."""
    lg = stub_severity_logits(seed)
    probs = np_corn_probs(lg["plus_logits"], 1.0)
    return {
        "probs": probs,
        "vsi": float(np_vsi(probs)),
        "rop_prob": float(np_sigmoid(lg["rop_logit"])[0]),
        "stage_probs": np_corn_probs_k(lg["stage_logits"], 1.0),
    }


def stub_cam(seed: int, size: int = 14) -> np.ndarray:
    """Smooth deterministic ``size x size`` non-negative map standing in for the severity CAM (stub only)."""
    rng = np.random.default_rng(seed ^ 0x5EED)
    coarse = rng.random((4, 4)).astype(np.float32)
    cam = cv2.resize(coarse, (size, size), interpolation=cv2.INTER_CUBIC)
    return np.clip(cam, 0.0, None)


def frangi_vessel_map(green: np.ndarray, fov: np.ndarray, sigmas: Sequence[float] = (1, 2, 3, 4),
                      quantile: float = 0.90, min_component_px: int = 30) -> np.ndarray:
    """Classical vessel map (stub for ``vessel.onnx``): Frangi vesselness of the CLAHE'd green channel.

    Vessels are dark ridges (``black_ridges=True``). Pixels whose vesselness is above the ``quantile`` of the
    FOV vesselness (and above 5 % of its 99.5th percentile) are vessels; 8-connected components smaller than
    ``min_component_px`` are removed.

    Args:
        green: ``HxW`` uint8 CLAHE'd green channel (``PreprocessResult.green``).
        fov: ``HxW`` bool field-of-view mask.

    Returns:
        ``HxW`` float32 map in {0, 1} (same role as the ``prob`` output of ``vessel.onnx``).
    """
    from skimage.filters import frangi

    g = np.asarray(green, dtype=np.float32) / 255.0
    f = np.asarray(fov, dtype=bool)
    if g.shape != f.shape:
        raise ValueError(f"green {g.shape} and fov {f.shape} differ")
    if not f.any():
        return np.zeros(g.shape, np.float32)
    # Shrink the FOV a little: the dark rim outside the retina is a strong false "ridge".
    k = max(3, int(round(0.02 * max(g.shape))) | 1)
    inner = cv2.erode(f.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
    if not inner.any():
        inner = f
    v = frangi(g, sigmas=list(sigmas), black_ridges=True).astype(np.float32)
    v[~inner] = 0.0
    vals = v[inner]
    if not np.any(vals > 0):
        return np.zeros(g.shape, np.float32)
    # Threshold: the FOV quantile, but never below 5 % of the robust maximum (99.5th percentile) so that the
    # near-zero filter tails of a clean image are not counted as vessels.
    thr = max(float(np.quantile(vals, float(quantile))), 0.05 * float(np.quantile(vals, 0.995)))
    mask = (v > thr) & inner
    if min_component_px > 1 and mask.any():
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        keep = np.zeros(n, dtype=bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= int(min_component_px)
        mask = keep[labels]
    return mask.astype(np.float32)


def stamp_label(rgb: np.ndarray, text: str) -> np.ndarray:
    """Return a copy of ``rgb`` with ``text`` on a dark banner along the top edge (marks non-model overlays)."""
    img = np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8).copy())
    h, w = img.shape[:2]
    scale = max(0.3, w / 900.0)
    thick = max(1, int(round(scale * 2)))
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    if tw > w - 8:  # shrink to fit narrow images
        scale *= (w - 8) / max(tw, 1)
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    bar = th + base + 8
    img[:bar] = (img[:bar].astype(np.float32) * 0.25).astype(np.uint8)
    cv2.putText(img, text, (4, bar - base - 4), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick,
                cv2.LINE_AA)
    return img
