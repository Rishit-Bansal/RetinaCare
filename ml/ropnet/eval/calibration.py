"""Temperature scaling for the CORN plus head (CLAUDE.md B5.1 "Calibration", docs/INTERFACES.md section 3).

One scalar temperature ``T`` divides both CORN logits. It is fitted on **validation data only** by minimising the
soft CORN negative log-likelihood::

    NLL(T) = mean_i  - sum_k s_ik * log q_ik(T),   q(T) = corn_probs(logits / T)

which, per sample, equals ``BCE(logit0/T, 1 - p0) + (p1 + p2) * BCE(logit1/T, p2 / (p1 + p2))`` -- the two terms of
the soft CORN loss. ``log T`` is optimised with bounded scalar minimisation, ``T`` in ``[0.05, 20]``.

``calibration_report`` produces the ``calibration.json`` structure::

    {"temperature": T, "fitted_on": "val", "n_val": N, "ece_val_before": x, "ece_val_after": y,
     "per_external": {dataset: {"ece": e, "n": n, "ece_before": e0}}, ...}
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from ropnet.eval.metrics import _soft_array, ece, json_safe
from ropnet.losses.corn_soft import np_corn_probs

__all__ = ["T_BOUNDS", "soft_corn_nll", "fit_temperature", "apply_temperature", "calibration_report"]

T_BOUNDS: tuple[float, float] = (0.05, 20.0)


def _log_sigmoid(x: np.ndarray) -> np.ndarray:
    return -np.logaddexp(0.0, -x)


def _valid(logits: Any, soft: Any, mask: Any | None = None) -> tuple[np.ndarray, np.ndarray]:
    z = np.asarray(logits.detach().cpu().numpy() if hasattr(logits, "detach") else logits, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != 2:
        raise ValueError(f"expected CORN logits [N,2], got {z.shape}")
    s = _soft_array(soft, z.shape[0])
    ok = np.isfinite(z).all(axis=1) & np.isfinite(s).all(axis=1)
    if mask is not None:
        ok &= np.asarray(mask, dtype=bool).ravel()
    return z[ok], s[ok]


def soft_corn_nll(logits: Any, soft: Any, temperature: float = 1.0) -> float:
    """Mean soft CORN NLL of ``logits / temperature`` against grader shares ``soft`` (rows with NaN dropped)."""
    z, s = _valid(logits, soft)
    if z.shape[0] == 0:
        return math.nan
    z = z / float(temperature)
    la, l1a = _log_sigmoid(z[:, 0]), _log_sigmoid(-z[:, 0])
    lb, l1b = _log_sigmoid(z[:, 1]), _log_sigmoid(-z[:, 1])
    logq = np.stack([l1a, la + l1b, la + lb], axis=1)
    return float(-(s * logq).sum(axis=1).mean())


def fit_temperature(logits: Any, soft: Any, mask: Any | None = None,
                    bounds: tuple[float, float] = T_BOUNDS) -> float:
    """Fit one temperature on validation logits ``[N, 2]`` and soft targets ``[N, 3]`` (one-hot for hard labels).

    Raises:
        ValueError: no valid row.
    """
    from scipy.optimize import minimize_scalar

    z, s = _valid(logits, soft, mask)
    if z.shape[0] == 0:
        raise ValueError("fit_temperature: no valid validation rows")
    lo, hi = math.log(bounds[0]), math.log(bounds[1])
    res = minimize_scalar(lambda lt: soft_corn_nll(z, s, math.exp(lt)), bounds=(lo, hi), method="bounded",
                          options={"xatol": 1e-6, "maxiter": 500})
    t = float(math.exp(res.x))
    # bounded Brent can stop a hair inside a bound; compare with the identity explicitly
    if soft_corn_nll(z, s, 1.0) < soft_corn_nll(z, s, t):
        t = 1.0
    return float(min(max(t, bounds[0]), bounds[1]))


def apply_temperature(logits: Any, temperature: float) -> Any:
    """``logits / T`` (works for numpy arrays and torch tensors)."""
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    return logits / float(temperature)


def _labels_for_ece(soft: np.ndarray, labels: Any | None, n: int) -> np.ndarray:
    if labels is not None:
        y = np.asarray(labels, dtype=np.float64).ravel()
        if y.shape[0] != n:
            raise ValueError("labels must align with logits")
        return np.where(np.isfinite(y), y, -1).astype(np.int64)
    ok = np.isfinite(soft).all(axis=1)
    y = np.full(n, -1, dtype=np.int64)
    y[ok] = soft[ok].argmax(axis=1)  # majority vote of the graders
    return y


def _ece_of(logits: np.ndarray, labels: np.ndarray, t: float, n_bins: int) -> tuple[float, int]:
    probs = np_corn_probs(logits, t)
    keep = (labels >= 0) & np.isfinite(probs).all(axis=1)
    if not keep.any():
        return math.nan, 0
    return float(ece(probs[keep], labels[keep], n_bins)["ece"]), int(keep.sum())


def calibration_report(val_logits: Any, val_soft: Any, val_labels: Any | None = None,
                       temperature: float | None = None, external: Mapping[str, Any] | None = None,
                       n_bins: int = 15) -> dict[str, Any]:
    """Fit (unless ``temperature`` is given) and report calibration in the ``calibration.json`` format.

    Args:
        val_logits: validation CORN logits ``[N, 2]``.
        val_soft: validation grader shares ``[N, 3]`` (one-hot for single-grader data; None / NaN rows dropped).
        val_labels: hard labels for ECE (default: argmax of ``val_soft``).
        temperature: use this T instead of fitting.
        external: ``{dataset: (logits, labels)}`` or ``{dataset: {"logits": ..., "labels": ...}}`` -- ECE after
            temperature scaling on every unseen dataset (``ece_before`` = at T = 1).
        n_bins: ECE bins (15).

    Returns:
        JSON-safe dict (NaN -> None).
    """
    z = np.asarray(val_logits.detach().cpu().numpy() if hasattr(val_logits, "detach") else val_logits,
                   dtype=np.float64)
    s = _soft_array(val_soft, z.shape[0])
    t = fit_temperature(z, s) if temperature is None else float(temperature)
    y = _labels_for_ece(s, val_labels, z.shape[0])
    e_before, n_val = _ece_of(z, y, 1.0, n_bins)
    e_after, _ = _ece_of(z, y, t, n_bins)
    per_ext: dict[str, Any] = {}
    for name, item in (external or {}).items():
        if isinstance(item, Mapping):
            lg, lb = item["logits"], item.get("labels")
            if lb is None and item.get("soft") is not None:
                lb = _labels_for_ece(_soft_array(item["soft"], len(lg)), None, len(lg))
        else:
            lg, lb = item
        lg = np.asarray(lg, dtype=np.float64)
        lb = np.where(np.isfinite(np.asarray(lb, dtype=np.float64)), np.asarray(lb, dtype=np.float64), -1)
        lb = lb.astype(np.int64)
        e_ext, n_ext = _ece_of(lg, lb, t, n_bins)
        e_ext0, _ = _ece_of(lg, lb, 1.0, n_bins)
        per_ext[str(name)] = {"ece": e_ext, "n": n_ext, "ece_before": e_ext0}
    report = {
        "temperature": t,
        "fitted_on": "val",
        "n_val": n_val,
        "ece_val_before": e_before,
        "ece_val_after": e_after,
        "per_external": per_ext,
        "nll_val_before": soft_corn_nll(z, s, 1.0),
        "nll_val_after": soft_corn_nll(z, s, t),
        "n_bins": int(n_bins),
        "ece_definition": "top-label ECE, 15 equal-width bins, labels = hard label (or grader majority)",
    }
    return json_safe(report)
