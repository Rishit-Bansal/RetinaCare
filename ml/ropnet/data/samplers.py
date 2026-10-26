"""Dataset-balanced, then class-balanced sampling (CLAUDE.md B5.1 "Training").

:func:`balanced_weights` gives every dataset the same total probability mass (or a custom share), then splits each
dataset's mass equally between the classes present in it. Rows whose label is missing (``-1`` / NaN) form their own
``missing`` class, so they keep a share of their dataset's mass (they still train the other heads) without diluting
the labelled classes. Weights sum to 1.

Hand example (tested): datasets A with labels ``[0, 0, 1, -1]`` and B with ``[2, 2]``::

    A: mass 1/2, classes {0, 1, missing} -> 1/6 each -> rows: 1/12, 1/12, 1/6, 1/6
    B: mass 1/2, class {2}               -> 1/2      -> rows: 1/4, 1/4
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd
import torch
from torch.utils.data import WeightedRandomSampler

__all__ = ["balanced_weights", "make_sampler"]

_MISSING = "__missing__"


def balanced_weights(df: pd.DataFrame, label_col: str | None = "plus_label", dataset_col: str = "dataset",
                     dataset_weights: Mapping[str, float] | None = None) -> np.ndarray:
    """Per-row sampling weights (float64, sum 1): equal mass per dataset, then equal mass per class within it.

    Args:
        df: rows to sample from (row order is kept).
        label_col: class column (``-1`` / NaN = missing -> own class); ``None`` balances datasets only.
        dataset_col: dataset column.
        dataset_weights: optional relative mass per dataset (default: equal); datasets not listed get 0.

    Raises:
        ValueError: empty frame, missing columns or all dataset weights zero.
    """
    if len(df) == 0:
        raise ValueError("balanced_weights: empty DataFrame")
    if dataset_col not in df.columns:
        raise ValueError(f"balanced_weights: no column {dataset_col!r}")
    if label_col is not None and label_col not in df.columns:
        raise ValueError(f"balanced_weights: no column {label_col!r}")
    ds = df[dataset_col].astype(str).to_numpy()
    if label_col is None:
        cls = np.full(len(df), "all", dtype=object)
    else:
        lab = pd.to_numeric(df[label_col], errors="coerce").to_numpy(dtype=np.float64)
        cls = np.array([_MISSING if (not np.isfinite(v) or v < 0) else str(int(v)) for v in lab], dtype=object)
    names = sorted(set(ds))
    if dataset_weights is None:
        mass = {d: 1.0 for d in names}
    else:
        mass = {d: float(dataset_weights.get(d, 0.0)) for d in names}
        if any(v < 0 for v in mass.values()):
            raise ValueError("dataset_weights must be non-negative")
    total = sum(mass.values())
    if total <= 0:
        raise ValueError("balanced_weights: all dataset weights are zero")
    w = np.zeros(len(df), dtype=np.float64)
    for d in names:
        in_d = ds == d
        classes = sorted(set(cls[in_d]))
        per_class = mass[d] / total / len(classes)
        for c in classes:
            sel = in_d & (cls == c)
            w[sel] = per_class / sel.sum()
    return w


def make_sampler(df: pd.DataFrame, label_col: str | None = "plus_label", dataset_col: str = "dataset",
                 num_samples: int | None = None, seed: int = 42, replacement: bool = True,
                 dataset_weights: Mapping[str, float] | None = None) -> WeightedRandomSampler:
    """``WeightedRandomSampler`` over :func:`balanced_weights` (``num_samples`` default ``len(df)`` per epoch).

    The sampler owns a ``torch.Generator`` seeded with ``seed``, so the draw sequence is reproducible.
    """
    w = balanced_weights(df, label_col, dataset_col, dataset_weights)
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    n = int(num_samples) if num_samples is not None else len(df)
    if n <= 0:
        raise ValueError("num_samples must be > 0")
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=n, replacement=replacement,
                                 generator=gen)
