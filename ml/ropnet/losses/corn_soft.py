"""Soft-label CORN ordinal loss, probabilities and the Vascular Severity Index (CLAUDE.md B5.1).

Plus status has three ordered classes (0 normal, 1 pre-plus, 2 plus). The plus head outputs two CORN logits:

* task 0: "worse than normal?"        ``a = sigmoid(logit0) = P(y > 0)``
* task 1: "if worse, is it plus?"     ``b = sigmoid(logit1) = P(y > 1 | y > 0)``

so ``P = (1 - a, a(1 - b), ab)``, ``expected_rank = a + ab = p1 + 2 p2`` (0..2) and
``VSI = 1 + 4 * expected_rank`` (1..9, continuous). The VSI is our own index, similar in idea to i-ROP's 1-9
score, not the same score.

With the five doctors' shares ``(p0, p1, p2)`` the soft loss is::

    t0 = 1 - p0;  t1 = p2 / (p1 + p2 + 1e-8);  w1 = p1 + p2
    loss = mean BCE(logit0, t0) + sum(w1 * BCE(logit1, t1)) / (sum(w1) + 1e-8)

With one-hot targets this is exactly the CORN loss (Shi et al. 2021) in its per-task-mean form, see
:func:`corn_loss`. Numpy twins (:func:`np_corn_probs`, :func:`np_vsi`) are used by the ONNX serving path.
"""
from __future__ import annotations

from typing import TypeVar

import numpy as np
import torch
import torch.nn.functional as F

__all__ = [
    "corn_soft_loss",
    "corn_probs",
    "corn_probs_k",
    "corn_loss",
    "corn_predict",
    "expected_rank",
    "vsi_from_probs",
    "vsi_from_logits",
    "np_corn_probs",
    "np_corn_probs_k",
    "np_vsi",
    "np_sigmoid",
]

ArrayT = TypeVar("ArrayT", torch.Tensor, np.ndarray)
_EPS = 1e-8


def _apply_mask(mask: torch.Tensor | None, *tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    if mask is None:
        return tensors
    m = mask.to(device=tensors[0].device).bool().reshape(-1)
    return tuple(t[m] for t in tensors)


def corn_soft_loss(logits: torch.Tensor, soft: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Soft-label CORN loss for the 3-class plus head (exactly CLAUDE.md B5.1).

    Args:
        logits: ``[B, 2]`` CORN logits.
        soft: ``[B, 3]`` target shares ``(p0, p1, p2)`` summing to 1 (one-hot for hard labels).
        mask: optional ``[B]`` bool, True = row has a plus label (rows with missing labels are excluded).

    Returns:
        Scalar loss (0 with a valid graph if no row is valid).
    """
    if logits.ndim != 2 or logits.shape[1] != 2:
        raise ValueError(f"corn_soft_loss expects logits [B,2], got {tuple(logits.shape)}")
    if soft.shape != (logits.shape[0], 3):
        raise ValueError(f"corn_soft_loss expects soft [B,3], got {tuple(soft.shape)}")
    logits, soft = _apply_mask(mask, logits.float(), soft.to(logits.device).float())
    if logits.shape[0] == 0:
        return logits.sum() * 0.0
    p0, p1, p2 = soft[:, 0], soft[:, 1], soft[:, 2]
    t0 = 1.0 - p0
    t1 = p2 / (p1 + p2 + _EPS)
    w1 = p1 + p2
    l0 = F.binary_cross_entropy_with_logits(logits[:, 0], t0, reduction="mean")
    l1 = (w1 * F.binary_cross_entropy_with_logits(logits[:, 1], t1, reduction="none")).sum() / (w1.sum() + _EPS)
    return l0 + l1


def corn_probs(logits: torch.Tensor) -> torch.Tensor:
    """``[B, 2]`` CORN logits -> ``[B, 3]`` class probabilities ``(1 - a, a(1 - b), ab)``."""
    a = torch.sigmoid(logits[..., 0])
    b = torch.sigmoid(logits[..., 1])
    return torch.stack([1.0 - a, a * (1.0 - b), a * b], dim=-1)


def corn_probs_k(logits: torch.Tensor) -> torch.Tensor:
    """Generic CORN: ``[B, K-1]`` conditional logits -> ``[B, K]`` class probabilities.

    ``P(y > k) = prod_{j <= k} sigmoid(logit_j)``; ``P(y = k) = P(y > k - 1) - P(y > k)``.
    """
    cond = torch.sigmoid(logits)
    surv = torch.cumprod(cond, dim=-1)                                   # P(y > k), k = 0..K-2
    ones = torch.ones_like(surv[..., :1])
    upper = torch.cat([ones, surv], dim=-1)                              # P(y > k - 1), k = 0..K-1
    lower = torch.cat([surv, torch.zeros_like(ones)], dim=-1)            # P(y > k)
    return (upper - lower).clamp_min(0.0)


def corn_predict(logits: torch.Tensor) -> torch.Tensor:
    """Predicted rank = number of ``P(y > k) > 0.5`` (CORN decoding), as long."""
    surv = torch.cumprod(torch.sigmoid(logits), dim=-1)
    return (surv > 0.5).sum(dim=-1).long()


def corn_loss(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Standard (hard-label) CORN loss for ``K`` ordered classes.

    Task ``k`` (``k = 0..K-2``) is trained on the conditional subset ``{i : y_i >= k}`` with binary target
    ``1[y_i > k]``; the loss is the sum over tasks of the mean BCE on each subset (tasks with an empty subset are
    skipped). Rows with ``y < 0`` (missing label) or ``mask == False`` are ignored.

    Args:
        logits: ``[B, K-1]``.
        y: ``[B]`` integer labels in ``0..K-1`` (``-1`` = missing).
        mask: optional ``[B]`` bool.
    """
    if logits.ndim != 2:
        raise ValueError(f"corn_loss expects logits [B,K-1], got {tuple(logits.shape)}")
    y = y.to(logits.device).long().reshape(-1)
    valid = y >= 0
    if mask is not None:
        valid = valid & mask.to(logits.device).bool().reshape(-1)
    logits, y = logits[valid].float(), y[valid]
    total = logits.sum() * 0.0
    for k in range(logits.shape[1]):
        sel = y >= k
        if bool(sel.any()):
            target = (y[sel] > k).float()
            total = total + F.binary_cross_entropy_with_logits(logits[sel, k], target, reduction="mean")
    return total


def expected_rank(probs: ArrayT) -> ArrayT:
    """``p1 + 2 * p2`` (0..2) for torch tensors or numpy arrays of shape ``[..., 3]``."""
    return probs[..., 1] + 2.0 * probs[..., 2]


def vsi_from_probs(probs: ArrayT) -> ArrayT:
    """Vascular Severity Index ``1 + 4 * (p1 + 2 p2)`` (1..9). Works for torch and numpy ``[..., 3]``."""
    return 1.0 + 4.0 * expected_rank(probs)


def vsi_from_logits(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """VSI from ``[B, 2]`` CORN logits after temperature scaling (``logits / T``)."""
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    return vsi_from_probs(corn_probs(logits / float(temperature)))


# ----------------------------------------------------------------------------------------------- numpy twins
def np_sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    x = np.asarray(x, dtype=np.float64)
    e = np.exp(-np.abs(x))  # in (0, 1]: never overflows
    return np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def np_corn_probs(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    """Numpy twin of :func:`corn_probs` with temperature ``T``: ``[..., 2]`` -> ``[..., 3]`` (float64)."""
    if T <= 0:
        raise ValueError("temperature must be > 0")
    z = np.asarray(logits, dtype=np.float64) / float(T)
    a = np_sigmoid(z[..., 0])
    b = np_sigmoid(z[..., 1])
    return np.stack([1.0 - a, a * (1.0 - b), a * b], axis=-1)


def np_corn_probs_k(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    """Numpy twin of :func:`corn_probs_k`: ``[..., K-1]`` -> ``[..., K]``."""
    z = np.asarray(logits, dtype=np.float64) / float(T)
    surv = np.cumprod(np_sigmoid(z), axis=-1)
    ones = np.ones_like(surv[..., :1])
    upper = np.concatenate([ones, surv], axis=-1)
    lower = np.concatenate([surv, np.zeros_like(ones)], axis=-1)
    return np.clip(upper - lower, 0.0, None)


def np_vsi(probs: np.ndarray) -> np.ndarray | float:
    """Numpy VSI ``1 + 4 * (p1 + 2 p2)``; returns a float for a single ``[3]`` vector."""
    p = np.asarray(probs, dtype=np.float64)
    v = 1.0 + 4.0 * (p[..., 1] + 2.0 * p[..., 2])
    return float(v) if np.ndim(v) == 0 else v
