"""End-to-end tests of the evaluation report generators (`make eval` code paths) on SYNTHETIC run directories.

The fixture writes run directories exactly like ``ropnet.train.train_severity`` does after training: the
experiment split (``experiment_split`` + "at least one label" filter), prediction frames with the
``ropnet.train.predict.predict_df`` columns, the validation-only temperature (``fit_calibration``),
``add_calibrated`` + ``save_predictions`` (parquet + aligned ``*_embeddings.npy``), ``calibration.json``,
``metrics.json`` (``split_report``), ``model_card.json`` and ``DONE``. Labels mimic data/DATASETS_FOUND.md:
FARFUM-RoP 1-3 graders per image (all ROP-positive), Czech no pre-plus and 3 plus babies, HVDROPDB no plus / stage
labels, SZEH ROP + stage only. No real dataset, model or GPU is used.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ropnet.config import save_json
from ropnet.data.splits import LODO_TASKS, experiment_split
from ropnet.eval import metrics as M
from ropnet.losses.corn_soft import np_corn_probs, np_corn_probs_k, np_sigmoid, np_vsi
from ropnet.train.predict import PASSTHROUGH_COLUMNS, _majority, add_calibrated, save_predictions

N_BOOT = 40
EMB_DIM = 16
DISCLAIMER = "Screening support only. Not a diagnosis."


# ============================================================================================ synthetic data
def synthetic_manifest(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []

    def add(ds, pid, k, camera, subset="", plus=-1, soft=None, n_graders=0, rop=-1, stage=-1, bleeding=-1,
            extra=None):
        iid = f"{ds}/{pid}/{k}"
        rows.append({"image_id": iid, "path": f"data/raw/{iid}.png", "dataset": ds, "domain": "baby",
                     "subset": subset, "patient_id": f"{ds}_{pid}", "eye": "OD" if k % 2 else "OS",
                     "camera": camera, "plus_label": plus, "plus_soft": soft, "n_graders": n_graders,
                     "rop_label": rop, "stage_label": stage, "bleeding_label": bleeding, "ga_weeks": np.nan,
                     "bw_grams": np.nan, "pma_weeks": np.nan, "md5": f"md5-{iid}",
                     "extra": json.dumps(extra or {})})

    # FARFUM-RoP: 1-3 graders per image, consensus = plus_label, majority vote in extra, every image ROP+
    for p in range(30):
        cls = int(rng.choice(3, p=[0.45, 0.35, 0.20]))
        for k in range(4):
            g = int(rng.integers(1, 4))
            votes = [int(np.clip(cls + rng.choice([-1, 0, 0, 0, 1]), 0, 2)) for _ in range(g)]
            share = np.bincount(votes, minlength=3) / g
            mv = int(np.argmax(np.bincount(votes, minlength=3)))
            add("farfum", p, k, "retcam_shuttle", plus=cls, soft=share.tolist(), n_graders=g,
                rop=1 if k else -1 if p % 7 == 0 else 1, stage=int(rng.integers(1, 4)),
                extra={"consensus": cls, "majority_vote": mv, "votes": votes})
    # Czech: plus 0 / 2 only (3 plus babies), ROP 0/1, stage 0-3 (some missing), three cameras, bleeding labels
    cams = ["retcam3", "phoenix_icon", "retcam_envision"]
    for p in range(30):
        plus = 2 if p < 3 else 0
        rop = 1 if (p < 3 or rng.random() < 0.35) else 0
        for k in range(4):
            st = 0 if rop == 0 else int(rng.integers(1, 4))
            add("czech", p, k, cams[p % 3], plus=plus, soft=np.eye(3)[plus].tolist(), n_graders=1,
                rop=rop if k != 3 or p % 5 else -1, stage=st if k != 2 else -1,
                bleeding=int(rng.random() < 0.05), extra={"rare_non_rop": bool(p == 29 and k == 0)})
    # HVDROPDB: no plus / stage labels; cls subset ROP 0/1, ridge_seg ROP 1, vessel_seg unlabelled
    for p in range(40):
        cam = "retcam" if p % 2 else "neo"
        sub = "cls" if p < 24 else ("ridge_seg" if p < 32 else "vessel_seg")
        rop = (p % 3 != 0) * 1 if sub == "cls" else (1 if sub == "ridge_seg" else -1)
        for k in range(2):
            add("hvdropdb", p, k, cam, subset=sub, rop=rop)
    # SZEH: ROP + stage only
    for p in range(30):
        rop = int(rng.random() < 0.7)
        for k in range(3):
            add("szeh", p, k, "unknown", rop=rop, stage=(0 if not rop else int(rng.integers(1, 4))) if k else -1)
    return pd.DataFrame(rows)


def synthetic_base_splits(manifest: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Patient-level 70/15/15 split inside each dataset (like make_base_splits)."""
    rng = np.random.default_rng(seed)
    out = {}
    for ds, g in manifest.groupby("dataset"):
        pids = np.array(sorted(g.patient_id.unique()))
        rng.shuffle(pids)
        n = len(pids)
        n_tr, n_va = int(round(0.7 * n)), int(round(0.15 * n))
        for i, pid in enumerate(pids):
            out[pid] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
    return pd.DataFrame({"image_id": manifest.image_id, "split": manifest.patient_id.map(out)})


def fake_predict(df: pd.DataFrame, rng: np.random.Generator, noise: float = 0.6) -> tuple[pd.DataFrame, np.ndarray]:
    """Same columns as ropnet.train.predict.predict_df(return_embeddings=True), logits correlated with labels."""
    d = df.reset_index(drop=True)
    n = len(d)
    out = pd.DataFrame({c: d[c].to_numpy() for c in PASSTHROUGH_COLUMNS if c in d.columns})
    out["plus_majority"] = [(-1 if int(lbl) < 0 else _majority(e, int(lbl))) for e, lbl in zip(d.extra, d.plus_label)]
    plus = d.plus_label.to_numpy(int)
    sev = np.where(plus >= 0, plus, rng.uniform(0, 2, n)) + rng.normal(0, noise, n)
    plus_l = np.stack([3.0 * (sev - 0.5), 3.0 * (sev - 1.5)], 1)
    rop = d.rop_label.to_numpy(int)
    rop_l = np.where(rop >= 0, 2.0 * (2 * rop - 1), 0.0) + rng.normal(0, 1.5 * noise + 0.5, n)
    st = d.stage_label.to_numpy(int)
    lat = np.where(st >= 0, st, rng.uniform(0, 3, n)) + rng.normal(0, noise, n)
    stage_l = np.stack([2.5 * (lat - (k + 0.5)) for k in range(3)], 1)
    out["plus_logit0"], out["plus_logit1"] = plus_l[:, 0], plus_l[:, 1]
    out["rop_logit"] = rop_l
    for k in range(3):
        out[f"stage_logit{k}"] = stage_l[:, k]
    probs = np_corn_probs(plus_l, 1.0)
    out["p_normal"], out["p_preplus"], out["p_plus"] = probs[:, 0], probs[:, 1], probs[:, 2]
    out["vsi_raw"] = np_vsi(probs)
    out["rop_prob"] = np_sigmoid(rop_l)
    sp = np_corn_probs_k(stage_l, 1.0)
    for k in range(sp.shape[1]):
        out[f"stage_p{k}"] = sp[:, k]
    return out, rng.normal(size=(n, EMB_DIM)).astype(np.float32)


def build_severity_run(runs_dir: Path, name: str, manifest: pd.DataFrame, base: pd.DataFrame,
                       holdout: list[str] | None = None, label_mode: str = "soft", seed: int = 0,
                       noise: float = 0.6) -> Path:
    """Write a run directory the way train_severity.main does after training."""
    from ropnet.train.train_severity import fit_calibration, split_report

    rng = np.random.default_rng(seed)
    exp = experiment_split(manifest, base, holdout=holdout or None)
    labelled = (exp[["plus_label", "rop_label", "stage_label"]].to_numpy() >= 0).any(axis=1)
    exp = exp[labelled].reset_index(drop=True)
    splits = {s: exp[exp["split"] == s].reset_index(drop=True) for s in ("train", "val", "test", "external")}
    preds, embs = {}, {}
    for s, df in splits.items():
        if len(df):
            preds[s], embs[s] = fake_predict(df, rng, noise)
    empty = pd.DataFrame(columns=["plus_logit0", "plus_logit1", "dataset", "plus_label"])
    calib = fit_calibration({k: preds.get(k, empty) for k in ("val", "test", "external")}, splits["val"], label_mode)
    temperature = float(calib.get("temperature") or 1.0)
    run_dir = runs_dir / name
    save_json(run_dir / "calibration.json", calib)
    split_metrics = {}
    for s, p in preds.items():
        preds[s] = add_calibrated(p, temperature)
        save_predictions(preds[s], run_dir / f"{s}_preds.parquet", embs[s])
        split_metrics[s] = split_report(preds[s])
    save_json(run_dir / "metrics.json", M.json_safe({"run_name": name, "task": "severity", "label_mode": label_mode,
                                                      "holdout": holdout or [], "temperature": temperature,
                                                      "splits": split_metrics, "disclaimer": DISCLAIMER}))
    save_json(run_dir / "model_card.json", {"run_name": name, "kind": "severity", "trained": True, "task": "severity",
                                            "model": {"backbone": "efficientnet_b3", "emb_dim": EMB_DIM},
                                            "label_mode": label_mode, "holdout": holdout or [],
                                            "config": {"model": {"backbone": "efficientnet_b3"}},
                                            "disclaimer": DISCLAIMER})
    (run_dir / "DONE").write_text(json.dumps({"run_name": name}))
    return run_dir


SEVERITY_RUNS: dict[str, dict] = {
    "sev_soft_s42": {}, "sev_soft_s1": {"seed": 1}, "sev_soft_s2": {"seed": 2},
    "sev_hard_s42": {"label_mode": "hard", "seed": 3}, "sev_hard_s1": {"label_mode": "hard", "seed": 4},
    "sev_hard_s2": {"label_mode": "hard", "seed": 5},
    "sev_soft_farfum_only": {"holdout": ["czech", "hvdropdb", "szeh"], "seed": 6, "noise": 1.0},
    **{f"sev_soft_lodo_{d}": {"holdout": [d], "seed": 10 + i, "noise": 0.9}
       for i, d in enumerate(["farfum", "czech", "hvdropdb", "szeh"])},
    **{f"sev_s4_lodo_{d}": {"holdout": [d], "seed": 20 + i, "noise": 0.8}
       for i, d in enumerate(["farfum", "czech", "hvdropdb", "szeh"])},
}


def _patch_paths(monkeypatch: pytest.MonkeyPatch, root: Path) -> dict[str, Path]:
    """Point every evaluation module at ``root`` (modules import the path constants by value)."""
    import ropnet.config as C
    from ropnet.eval import (adult_report, explain_report, inference, lodo_report, model_card, runs, safety_report,
                             seg_infer, softlabel_report)

    paths = {"ROOT": root, "MODELS": root / "models", "RUNS": root / "models" / "runs",
             "RELEASE": root / "models" / "release", "REPORTS": root / "reports", "INTERIM": root / "data" / "interim",
             "PROCESSED": root / "data" / "processed"}
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    for mod in (C, runs, inference, lodo_report, softlabel_report, adult_report, model_card, explain_report,
                safety_report, seg_infer):
        for k, v in paths.items():
            if hasattr(mod, k):
                monkeypatch.setattr(mod, k, v)
    runs.base_splits.cache_clear()
    return paths


@pytest.fixture(scope="module")
def synthetic_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("eval_root")
    manifest = synthetic_manifest()
    base = synthetic_base_splits(manifest)
    (root / "data" / "interim").mkdir(parents=True)
    base.to_parquet(root / "data" / "interim" / "splits_base.parquet", index=False)
    manifest.to_parquet(root / "data" / "interim" / "manifest.parquet", index=False)
    for name, kw in SEVERITY_RUNS.items():
        build_severity_run(root / "models" / "runs", name, manifest, base, **kw)
    return root


@pytest.fixture()
def env(synthetic_root: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    paths = _patch_paths(monkeypatch, synthetic_root)
    yield paths
    from ropnet.eval import runs

    runs.base_splits.cache_clear()


# ============================================================================================ helpers
def _strict_json(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    for bad in ("NaN", "Infinity"):
        assert re.search(rf"\b{bad}\b", text) is None, f"{path.name} contains {bad} (not strict JSON)"
    return json.loads(text)


def _check_markdown(lines: list[str]) -> str:
    md = "\n".join(lines)
    assert DISCLAIMER in md
    assert "nan" not in re.sub(r"[A-Za-z_]*nan[A-Za-z_]*", lambda m: m.group(0) if m.group(0) != "nan" else "NAN!",
                               md).replace("NAN!", "nan") or "| nan" not in md
    # every markdown table has the same number of cells in each row as in its header
    block: list[str] = []
    for line in md.split("\n") + [""]:
        if line.startswith("|"):
            block.append(line)
            continue
        if block:
            widths = {ln.count("|") for ln in block}
            assert len(widths) == 1, f"ragged markdown table:\n" + "\n".join(block)
            assert re.fullmatch(r"\|(---\|)+", block[1]), block[1]
            block = []
    for bad in ("| nan", "nan |", "None |", "| None"):
        assert bad not in md, f"raw {bad!r} printed in a report"
    return md
