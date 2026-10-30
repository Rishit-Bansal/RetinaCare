"""Load training-run outputs (models/runs/<name>/) for the evaluation reports.

A run written by ``ropnet.train.train_severity`` contains ``{val,test,external}_preds.parquet`` (+ aligned
``*_embeddings.npy``), ``calibration.json``, ``metrics.json`` and ``model_card.json``. Held-out (LODO) rows carry
``split == "external"``; :func:`with_base_split` re-attaches the base 70/15/15 split so the *same* test images can
be compared between the home model and the model that never saw the dataset.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ropnet.config import CONFIGS, INTERIM, RUNS, load_config, load_json
from ropnet.losses.corn_soft import np_corn_probs, np_vsi


@dataclass
class Run:
    name: str
    dir: Path
    preds: dict[str, pd.DataFrame] = field(default_factory=dict)
    calibration: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    card: dict = field(default_factory=dict)

    @property
    def temperature(self) -> float:
        t = self.calibration.get("temperature")
        return float(t) if t else 1.0

    def all_preds(self) -> pd.DataFrame:
        frames = [df.assign(pred_split=k) for k, df in self.preds.items() if len(df)]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def embeddings(self, split: str) -> np.ndarray | None:
        p = self.dir / f"{split}_embeddings.npy"
        return np.load(p) if p.exists() else None


#: Research home model of the leave-one-dataset-out, soft-label and adult-strategy reports: EfficientNet-B3 trained on
#: every infant dataset with the same recipe (configs/severity.yaml) as the research runs, so home vs unseen differ only
#: in the held-out data. It is also the release candidate of that backbone and the soft-label arm with seed 42.
RESEARCH_HOME = "sev_mt_effb3_s42"

#: Plain words for each checkpoint-selection monitor (metrics.json ``monitor``, configs/severity.yaml ``train.monitor``).
MONITOR_TEXT = {
    "val_multitask": "the mean of validation plus macro-AUC, ROP AUC and stage QWK",
    "val_plus_macro_auc": "validation plus macro-AUC alone",
    "val_rop_auc": "validation ROP AUC",
    "val_stage_qwk": "validation stage QWK",
    "val_stage_macro_auc": "validation stage macro-AUC",
    "val_neg_loss": "validation loss",
}


def selection_recipe(names: list[str] | tuple[str, ...]) -> dict[str, Any]:
    """Checkpoint-selection recipe of each finished run in ``names``, read from its own files (metrics.json monitor,
    config.yaml early stopping), so a report can state which recipe its numbers come from and flag a mix."""
    per: dict[str, dict] = {}
    for name in names:
        d = RUNS / name
        if not (d / "DONE").exists():
            continue
        m = load_json(d / "metrics.json") if (d / "metrics.json").exists() else {}
        cfg = load_config(d / "config.yaml") if (d / "config.yaml").exists() else {}
        es = (cfg.get("train") or {}).get("early_stopping") or {}
        per[name] = {"monitor": m.get("monitor"), "patience": es.get("patience"),
                     "min_epochs": es.get("min_epochs", 0) if es else None, "backbone": m.get("backbone"),
                     "best_epoch": m.get("best_epoch"), "epochs_run": m.get("epochs_run")}
    recipes = {tuple(v[k] for k in RECIPE_KEYS) for v in per.values()}
    out: dict[str, Any] = {"runs": per, "uniform": len(recipes) <= 1}
    if len(recipes) == 1:
        out.update(zip(RECIPE_KEYS, next(iter(recipes))))
    return out


#: What makes two runs' checkpoint selection "the same recipe".
RECIPE_KEYS = ("monitor", "patience", "min_epochs")


def recipe_match(a: dict[str, Any], b: dict[str, Any]) -> bool | None:
    """Do two :func:`selection_recipe` results share one recipe? None when either has no finished run (unknown)."""
    if not a.get("runs") or not b.get("runs"):
        return None
    if not (a.get("uniform") and b.get("uniform")):
        return False
    return all(a.get(k) == b.get(k) for k in RECIPE_KEYS)


def recipe_sentence(sel: dict[str, Any], what: str = "the severity runs in this report") -> str:
    """One sentence for a report: the shared checkpoint-selection recipe of ``sel`` or the runs that differ."""
    per = sel.get("runs") or {}
    if not per:
        return f"Checkpoint selection of {what}: no finished runs yet."
    if not sel.get("uniform"):
        groups: dict[str, list[str]] = {}
        for name, v in per.items():
            groups.setdefault(f"`{v.get('monitor') or 'not recorded'}` (patience {v.get('patience')}, "
                              f"min epochs {v.get('min_epochs')})", []).append(name)
        return (f"**Mixed checkpoint-selection recipes** among {what}, so they are not directly comparable: "
                + "; ".join(f"{k}: {', '.join(sorted(v))}" for k, v in groups.items()) + ".")
    mon = sel.get("monitor")
    if not mon:
        return f"Checkpoint selection of {what}: monitor not recorded in metrics.json."
    rule = MONITOR_TEXT.get(str(mon), f"`{mon}`")
    extra = f", patience {sel.get('patience')}" if sel.get("patience") is not None else ""
    extra += f", at least {sel.get('min_epochs')} epochs" if sel.get("min_epochs") else ""
    return (f"All {len(per)} of {what} use one recipe: best checkpoint and early stopping on {rule} "
            f"(`{mon}`{extra}), chosen on validation only.")


def release_severity_run(default: str = RESEARCH_HOME) -> str:
    """The severity run the app serves: ``release.severity`` in configs/experiments.yaml (``default`` if absent)."""
    p = CONFIGS / "experiments.yaml"
    cfg = load_config(p) if p.exists() else {}
    return str((cfg.get("release") or {}).get("severity") or default)


def run_done(name: str) -> bool:
    return (RUNS / name / "DONE").exists()


@lru_cache(maxsize=1)
def base_splits() -> pd.DataFrame:
    return pd.read_parquet(INTERIM / "splits_base.parquet").rename(columns={"split": "base_split"})


def with_base_split(df: pd.DataFrame) -> pd.DataFrame:
    if "base_split" in df.columns:
        return df
    return df.merge(base_splits(), on="image_id", how="left")


def calibrate(df: pd.DataFrame, temperature: float) -> pd.DataFrame:
    """Calibrated probabilities ``p_*_cal`` and VSI from the CORN logits (adds them if absent)."""
    if len(df) == 0 or "p_plus_cal" in df.columns:
        return df
    out = df.copy()
    probs = np_corn_probs(out[["plus_logit0", "plus_logit1"]].to_numpy(np.float64), float(temperature))
    out["p_normal_cal"], out["p_preplus_cal"], out["p_plus_cal"] = probs[:, 0], probs[:, 1], probs[:, 2]
    out["vsi"] = np_vsi(probs)
    return out


def load_run(name: str, require_done: bool = True) -> Run | None:
    d = RUNS / name
    if not d.exists() or (require_done and not (d / "DONE").exists()):
        return None
    run = Run(name=name, dir=d)
    for f in ("calibration", "metrics", "model_card"):
        p = d / f"{f}.json"
        if p.exists():
            setattr(run, "card" if f == "model_card" else f, load_json(p))
    for split in ("val", "test", "external"):
        p = d / f"{split}_preds.parquet"
        if p.exists():
            df = pd.read_parquet(p)
            run.preds[split] = with_base_split(calibrate(df, run.temperature))
    return run


def grader_mean(df: pd.DataFrame) -> np.ndarray:
    """Mean grader rank p1 + 2*p2 from plus_soft (NaN where no soft label)."""
    out = np.full(len(df), np.nan)
    for i, s in enumerate(df["plus_soft"].tolist()):
        if s is not None and len(s) == 3 and np.isfinite(np.asarray(s, float)).all():
            out[i] = float(s[1]) + 2.0 * float(s[2])
    return out


def probs_cal(df: pd.DataFrame) -> np.ndarray:
    return df[["p_normal_cal", "p_preplus_cal", "p_plus_cal"]].to_numpy(np.float64)


def probs_raw(df: pd.DataFrame) -> np.ndarray:
    return df[["p_normal", "p_preplus", "p_plus"]].to_numpy(np.float64)


def stage_probs(df: pd.DataFrame) -> np.ndarray:
    cols = sorted([c for c in df.columns if c.startswith("stage_p")], key=lambda c: int(c[7:]))
    return df[cols].to_numpy(np.float64)


def summary_of(obj: Any) -> Any:
    return obj
