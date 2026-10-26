"""Batch inference of the severity model on manifest rows (CLAUDE.md B5.1; used by train_severity and evaluation).

:func:`predict_df` returns one row per image with identity columns, labels, the grader shares, raw logits and raw
(uncalibrated) probabilities; the 256-d embeddings are returned separately and saved as ``.npy`` aligned row by row
with the parquet (:func:`save_predictions`). :func:`add_calibrated` adds temperature-scaled probabilities and the
VSI. Screening support only. Not a diagnosis.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn

from ropnet.data.datasets import SeverityDataset
from ropnet.data.manifest import parse_extra
from ropnet.losses.corn_soft import np_corn_probs, np_corn_probs_k, np_sigmoid, np_vsi

__all__ = ["PASSTHROUGH_COLUMNS", "predict_df", "add_calibrated", "save_predictions", "load_predictions",
           "embeddings_path"]

log = logging.getLogger(__name__)

#: manifest columns copied into every prediction frame when present
PASSTHROUGH_COLUMNS: tuple[str, ...] = (
    "image_id", "dataset", "subset", "camera", "patient_id", "eye", "split", "plus_label", "plus_soft", "n_graders",
    "rop_label", "stage_label", "bleeding_label", "ga_weeks", "bw_grams", "pma_weeks", "extra",
)


def _majority(extra: Any, label: int) -> int:
    try:
        mv = parse_extra(extra).get("majority_vote")
        mv = int(mv) if mv is not None else None
    except (TypeError, ValueError):
        mv = None
    if mv in (0, 1, 2):
        return int(mv)
    return int(label)


@torch.no_grad()
def predict_df(model: nn.Module, df: pd.DataFrame, size: int, batch: int = 32, *, device: torch.device | None = None,
               num_workers: int = 0, amp: bool = True, cache_root: str | Path | None = None,
               data_root: str | Path | None = None, use_cache: bool = True,
               return_embeddings: bool = False) -> pd.DataFrame | tuple[pd.DataFrame, np.ndarray]:
    """Run the severity model (eval mode, no augmentation) on every row of ``df``.

    Args:
        model: :class:`ropnet.models.severity.SeverityNet`.
        df: manifest rows (with a ``split`` column if available).
        size: input size (the training size).
        batch: inference batch size.
        return_embeddings: also return the ``[N, emb_dim]`` float32 embedding matrix.

    Returns:
        DataFrame with :data:`PASSTHROUGH_COLUMNS` (present ones), ``plus_majority`` (FARFUM-RoP majority vote,
        else the plus label), ``plus_logit0/1``, ``rop_logit``, ``stage_logit0..K-2``, raw probabilities
        ``p_normal, p_preplus, p_plus``, ``vsi_raw``, ``rop_prob``, ``stage_p0..K-1`` -- plus the embeddings if
        requested. Row order equals ``df`` order.
    """
    from ropnet.train.common import make_loader, pad_batch

    if device is None:
        device = next(model.parameters()).device
    model.eval()
    d = df.reset_index(drop=True)
    ds = SeverityDataset(d, size=size, train=False, label_mode="soft", cache_root=cache_root, data_root=data_root,
                         use_cache=use_cache)
    loader = make_loader(ds, batch, shuffle=False, num_workers=num_workers, device=device, persistent_workers=False)
    use_amp = bool(amp) and device.type == "cuda"
    plus, rop, stage, emb = [], [], [], []
    for b in loader:
        x, n = pad_batch(b["image"], batch)  # constant input shape (no new cudnn.benchmark pass)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model(x.to(device, non_blocking=True))
        plus.append(out["plus_logits"][:n].float().cpu().numpy())
        rop.append(out["rop_logit"][:n].float().reshape(-1).cpu().numpy())
        stage.append(out["stage_logits"][:n].float().cpu().numpy())
        emb.append(out["embedding"][:n].float().cpu().numpy())
    n_stage = int(stage[0].shape[1]) if stage else 3
    plus_l = np.concatenate(plus) if plus else np.zeros((0, 2), np.float32)
    rop_l = np.concatenate(rop) if rop else np.zeros((0,), np.float32)
    stage_l = np.concatenate(stage) if stage else np.zeros((0, n_stage), np.float32)
    embs = np.concatenate(emb).astype(np.float32) if emb else np.zeros((0, 0), np.float32)

    out_df = pd.DataFrame({c: d[c].to_numpy() for c in PASSTHROUGH_COLUMNS if c in d.columns})
    if "plus_label" in d.columns:
        extra = d["extra"] if "extra" in d.columns else pd.Series([""] * len(d))
        out_df["plus_majority"] = [(-1 if int(lbl) < 0 else _majority(e, int(lbl)))
                                   for e, lbl in zip(extra, d["plus_label"])]
    out_df["plus_logit0"] = plus_l[:, 0]
    out_df["plus_logit1"] = plus_l[:, 1]
    out_df["rop_logit"] = rop_l
    for k in range(n_stage):
        out_df[f"stage_logit{k}"] = stage_l[:, k]
    probs = np_corn_probs(plus_l, 1.0)
    out_df["p_normal"], out_df["p_preplus"], out_df["p_plus"] = probs[:, 0], probs[:, 1], probs[:, 2]
    out_df["vsi_raw"] = np_vsi(probs) if len(probs) else np.zeros(0)
    out_df["rop_prob"] = np_sigmoid(rop_l)
    sp = np_corn_probs_k(stage_l, 1.0)
    for k in range(sp.shape[1] if sp.ndim == 2 else n_stage + 1):
        out_df[f"stage_p{k}"] = sp[:, k]
    if return_embeddings:
        return out_df, embs
    return out_df


def add_calibrated(pred: pd.DataFrame, temperature: float) -> pd.DataFrame:
    """Add ``p_normal_cal, p_preplus_cal, p_plus_cal`` (CORN logits / T) and the calibrated ``vsi``."""
    out = pred.copy()
    logits = out[["plus_logit0", "plus_logit1"]].to_numpy(dtype=np.float64)
    probs = np_corn_probs(logits, float(temperature)) if len(out) else np.zeros((0, 3))
    out["p_normal_cal"], out["p_preplus_cal"], out["p_plus_cal"] = probs[:, 0], probs[:, 1], probs[:, 2]
    out["vsi"] = np_vsi(probs) if len(out) else np.zeros(0)
    out["temperature"] = float(temperature)
    return out


def embeddings_path(parquet_path: str | Path) -> Path:
    """``val_preds.parquet`` -> ``val_embeddings.npy`` (same directory)."""
    p = Path(parquet_path)
    stem = p.stem[:-len("_preds")] if p.stem.endswith("_preds") else p.stem
    return p.with_name(f"{stem}_embeddings.npy")


def save_predictions(pred: pd.DataFrame, path: str | Path, embeddings: np.ndarray | None = None) -> Path:
    """Write ``pred`` to parquet (``plus_soft`` as ``list<double>``) and the aligned embeddings as ``.npy``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pred.copy()
    if "plus_soft" in df.columns:
        df["plus_soft"] = [None if v is None or (isinstance(v, float) and np.isnan(v)) else
                           [float(x) for x in np.asarray(v, dtype=np.float64).ravel()] for v in df["plus_soft"]]
    df.to_parquet(path, index=False)
    if embeddings is not None:
        if len(embeddings) != len(df):
            raise ValueError(f"embeddings ({len(embeddings)}) not aligned with predictions ({len(df)})")
        np.save(embeddings_path(path), np.asarray(embeddings, dtype=np.float32))
    return path


def load_predictions(path: str | Path, with_embeddings: bool = False) -> pd.DataFrame | tuple[pd.DataFrame, np.ndarray]:
    """Read a predictions parquet (and its aligned embeddings)."""
    df = pd.read_parquet(path)
    if not with_embeddings:
        return df
    return df, np.load(embeddings_path(path))


def group_indices(df: pd.DataFrame, col: str) -> dict[str, np.ndarray]:
    """``{value: row positions}`` for a column (used for per-dataset / per-camera metrics)."""
    out: dict[str, np.ndarray] = {}
    if col not in df.columns:
        return out
    vals = df[col].astype(str).to_numpy()
    for v in sorted(set(vals)):
        out[v] = np.flatnonzero(vals == v)
    return out


def soft_matrix(values: Sequence[Any]) -> np.ndarray:
    """``[N, 3]`` float array from a column of ``[3]`` / None entries (None -> NaN row)."""
    rows = []
    for v in values:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            rows.append([np.nan] * 3)
        else:
            a = np.asarray(v, dtype=np.float64).ravel()
            rows.append(a.tolist() if a.size == 3 else [np.nan] * 3)
    return np.asarray(rows, dtype=np.float64).reshape(-1, 3)
