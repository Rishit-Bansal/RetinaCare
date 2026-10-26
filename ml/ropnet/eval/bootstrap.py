"""Patient-level bootstrap confidence intervals (CLAUDE.md B6: 1,000 resamples, 95%).

Images of the same baby are correlated, so the resampling unit is the patient: each resample draws
``n_patients`` patients with replacement and takes *all* images of every drawn patient (a patient drawn twice
contributes its images twice). Resamples on which the metric is undefined (NaN, or ``ValueError`` -- e.g. only one
class present for an AUC) are skipped and counted out of ``n_boot_valid``. The interval is the percentile interval
``[alpha/2, 1 - alpha/2]`` of the valid resample values.

Index construction is fully vectorised, and :func:`patient_bootstrap_cis` evaluates several metrics on the same
resamples. ``metric_fn`` receives a DataFrame (restrict ``columns`` for speed).
"""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

__all__ = ["patient_bootstrap_ci", "patient_bootstrap_cis", "resample_indices"]

MetricFn = Callable[[pd.DataFrame], float]


def resample_indices(patient_ids: Sequence[Any] | np.ndarray, n_boot: int = 1000,
                     seed: int = 42) -> list[np.ndarray]:
    """Row-index arrays of ``n_boot`` patient-level bootstrap resamples (deterministic for a given seed)."""
    codes, _ = pd.factorize(pd.Series(np.asarray(patient_ids)), sort=True)
    n_pat = int(codes.max()) + 1 if codes.size else 0
    if n_pat == 0:
        return []
    order = np.argsort(codes, kind="stable")
    lengths = np.bincount(codes, minlength=n_pat)
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(int(n_boot)):
        drawn = rng.integers(0, n_pat, size=n_pat)
        lens = lengths[drawn]
        total = int(lens.sum())
        offsets = np.repeat(np.cumsum(lens) - lens, lens)
        within = np.arange(total) - offsets
        out.append(order[np.repeat(starts[drawn], lens) + within])
    return out


def _safe_eval(fn: MetricFn, frame: pd.DataFrame) -> float:
    try:
        v = fn(frame)
    except (ValueError, ZeroDivisionError, FloatingPointError):
        return math.nan
    if v is None:
        return math.nan
    try:
        v = float(v)
    except (TypeError, ValueError):
        return math.nan
    return v if math.isfinite(v) else math.nan


def patient_bootstrap_cis(df: pd.DataFrame, metric_fns: Mapping[str, MetricFn], patient_col: str = "patient_id",
                          n_boot: int = 1000, seed: int = 42, alpha: float = 0.05,
                          columns: Sequence[str] | None = None) -> dict[str, dict[str, Any]]:
    """Bootstrap several metrics on shared patient-level resamples.

    Returns ``{name: {"point", "lo", "hi", "n_boot_valid", "n_boot", "n_patients", "n_images", "alpha"}}``.
    ``point`` is the metric on the full data; ``lo`` / ``hi`` are NaN if no resample was valid.
    """
    if patient_col not in df.columns:
        raise ValueError(f"patient column {patient_col!r} not in DataFrame")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    frame = df.reset_index(drop=True)
    if columns is not None:
        frame = frame[list(dict.fromkeys([*columns]))]
    pids = df[patient_col].to_numpy()
    point = {k: _safe_eval(fn, frame) for k, fn in metric_fns.items()}
    vals: dict[str, list[float]] = {k: [] for k in metric_fns}
    for idx in resample_indices(pids, n_boot, seed):
        sub = frame.take(idx)
        for k, fn in metric_fns.items():
            vals[k].append(_safe_eval(fn, sub))
    n_pat = int(pd.Series(pids).nunique())
    out: dict[str, dict[str, Any]] = {}
    for k in metric_fns:
        arr = np.asarray(vals[k], dtype=np.float64)
        ok = arr[np.isfinite(arr)]
        lo, hi = ((float(np.percentile(ok, 100 * alpha / 2)), float(np.percentile(ok, 100 * (1 - alpha / 2))))
                  if ok.size else (math.nan, math.nan))
        out[k] = {"point": point[k], "lo": lo, "hi": hi, "n_boot_valid": int(ok.size), "n_boot": int(n_boot),
                  "n_patients": n_pat, "n_images": int(len(df)), "alpha": float(alpha)}
    return out


def patient_bootstrap_ci(df: pd.DataFrame, metric_fn: MetricFn, patient_col: str = "patient_id",
                         n_boot: int = 1000, seed: int = 42, alpha: float = 0.05,
                         columns: Sequence[str] | None = None) -> dict[str, Any]:
    """Patient-level bootstrap CI of one metric.

    Args:
        df: one row per image with ``patient_col`` and whatever ``metric_fn`` needs.
        metric_fn: ``f(DataFrame) -> float``.
        patient_col: resampling unit.
        n_boot: number of resamples (1000).
        seed: RNG seed (42).
        alpha: 0.05 for a 95% interval.
        columns: optional subset of columns passed to ``metric_fn`` (faster for wide frames).

    Returns:
        ``{"point", "lo", "hi", "n_boot_valid", "n_boot", "n_patients", "n_images", "alpha"}``.
    """
    return patient_bootstrap_cis(df, {"m": metric_fn}, patient_col, n_boot, seed, alpha, columns)["m"]
