"""Per-task metrics with patient-level bootstrap CIs on a prediction frame (one row per image).

Tasks follow CLAUDE.md B3: plus status (3 ordered classes), ROP vs normal (binary), stage (0..3 ordinal).
Rows whose label for a task is -1 are excluded from that task (loss masking mirrored at evaluation).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ropnet.eval import metrics as M
from ropnet.eval.bootstrap import patient_bootstrap_cis
from ropnet.eval.runs import grader_mean, probs_cal, probs_raw, stage_probs

N_BOOT = 1000


def _cis(df: pd.DataFrame, fns: dict, n_boot: int) -> dict:
    if len(df) == 0 or df["patient_id"].nunique() < 2:
        return {k: {"point": float("nan"), "lo": float("nan"), "hi": float("nan")} for k in fns}
    return patient_bootstrap_cis(df, fns, n_boot=n_boot)


def _finite_rows(d: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, int]:
    """Drop rows with non-finite model outputs and return how many were dropped (always reported)."""
    ok = np.isfinite(d[cols].to_numpy(np.float64)).all(axis=1)
    return d[ok].reset_index(drop=True), int((~ok).sum())


def plus_task(df: pd.DataFrame, n_boot: int = N_BOOT, calibrated: bool = True,
              thresholds: dict | None = None) -> dict[str, Any]:
    d = df[df["plus_label"] >= 0].reset_index(drop=True)
    d, n_bad = _finite_rows(d, ["plus_logit0", "plus_logit1"]) if len(d) else (d, 0)
    if len(d) == 0:
        return {"n": 0, "n_nonfinite": n_bad}
    P = probs_cal(d) if calibrated else probs_raw(d)
    y = d["plus_label"].to_numpy(int)
    soft = d["plus_soft"].tolist()
    vsi = d["vsi"].to_numpy() if calibrated else d["vsi_raw"].to_numpy()
    out = M.severity_metrics(P, y, soft=soft, vsi=vsi, thresholds=thresholds)
    out["classes_present"] = sorted(int(c) for c in np.unique(y))
    # predicted classes at the argmax: one class only means QWK / pre-plus recall / sens@0.5 are 0 by construction
    out["pred_class_counts"] = {str(int(k)): int(v) for k, v in zip(*np.unique(P.argmax(1), return_counts=True))}
    out["n_nonfinite"] = n_bad
    out["n_patients"] = int(d["patient_id"].nunique())
    cols = ["p_normal_cal", "p_preplus_cal", "p_plus_cal"] if calibrated else ["p_normal", "p_preplus", "p_plus"]
    d2 = d.assign(_y=y, _p0=P[:, 0], _p1=P[:, 1], _p2=P[:, 2], _gm=grader_mean(d), _vsi=vsi)

    def f_auc_plus(x):
        return M.auc((x._y == 2).astype(int), x._p2)

    def f_auc_pw(x):
        return M.auc((x._y >= 1).astype(int), x._p1 + x._p2)

    def f_qwk(x):
        if np.unique(x._y).size < 2:  # kappa is undefined with one true class: count the resample as invalid
            return float("nan")
        return M.quadratic_weighted_kappa(x._y, np.stack([x._p0, x._p1, x._p2], 1).argmax(1), n_classes=3)

    fns = {"auc_plus": f_auc_plus, "auc_preplus_or_worse": f_auc_pw, "qwk": f_qwk}
    if (y == 1).any():
        fns["preplus_recall"] = lambda x: M.preplus_recall(np.stack([x._p0, x._p1, x._p2], 1).argmax(1), x._y)
    if np.isfinite(d2._gm).sum() > 10:
        fns["spearman_vsi_grader_mean"] = lambda x: M.spearman(x._vsi[np.isfinite(x._gm)], x._gm[np.isfinite(x._gm)])
    out["ci"] = _cis(d2[["patient_id", "_y", "_p0", "_p1", "_p2", "_gm", "_vsi"]], fns, n_boot)
    del cols
    return out


def rop_task(df: pd.DataFrame, n_boot: int = N_BOOT, threshold: float = 0.5) -> dict[str, Any]:
    d = df[df["rop_label"] >= 0].reset_index(drop=True)
    d, n_bad = _finite_rows(d, ["rop_prob"]) if len(d) else (d, 0)
    if len(d) == 0:
        return {"n": 0, "n_nonfinite": n_bad}
    y = d["rop_label"].to_numpy(int)
    p = d["rop_prob"].to_numpy(float)
    out = M.binary_metrics(y, p, threshold=threshold)
    out["accuracy"] = float(((p >= threshold).astype(int) == y).mean())
    out["n_nonfinite"] = n_bad
    out["n_patients"] = int(d["patient_id"].nunique())
    d2 = d.assign(_y=y, _p=p)[["patient_id", "_y", "_p"]]
    out["ci"] = _cis(d2, {"auc": lambda x: M.auc(x._y, x._p),
                          "accuracy": lambda x: float(((x._p >= threshold).astype(int) == x._y).mean())}, n_boot)
    return out


def stage_task(df: pd.DataFrame, n_boot: int = N_BOOT) -> dict[str, Any]:
    d = df[df["stage_label"] >= 0].reset_index(drop=True)
    if len(d) == 0:
        return {"n": 0}
    d, n_bad = _finite_rows(d, [c for c in d.columns if c.startswith("stage_p")])
    if len(d) == 0:
        return {"n": 0, "n_nonfinite": n_bad}
    P = stage_probs(d)
    y = d["stage_label"].to_numpy(int)
    out = M.ordinal_metrics(P, y)
    out["n_nonfinite"] = n_bad
    out["n_patients"] = int(d["patient_id"].nunique())
    cols = {f"_s{k}": P[:, k] for k in range(P.shape[1])}
    d2 = d.assign(_y=y, **cols)[["patient_id", "_y", *cols]]
    k = P.shape[1]

    def f_qwk(x):
        if np.unique(x._y).size < 2:
            return float("nan")
        return M.quadratic_weighted_kappa(x._y, x[[f"_s{i}" for i in range(k)]].to_numpy().argmax(1), n_classes=k)

    out["ci"] = _cis(d2, {"qwk": f_qwk}, n_boot)
    return out


def all_tasks(df: pd.DataFrame, n_boot: int = N_BOOT) -> dict[str, Any]:
    return {"plus": plus_task(df, n_boot), "rop": rop_task(df, n_boot), "stage": stage_task(df, n_boot),
            "n_images": int(len(df)), "n_patients": int(df["patient_id"].nunique()) if len(df) else 0}
