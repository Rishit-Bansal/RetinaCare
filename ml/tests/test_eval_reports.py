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
import yaml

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
                       noise: float = 0.6, monitor: str = "val_multitask") -> Path:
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
                                                      "monitor": monitor, "best_epoch": 5, "epochs_run": 13,
                                                      "splits": split_metrics, "disclaimer": DISCLAIMER}))
    (run_dir / "config.yaml").write_text(yaml.safe_dump(
        {"train": {"monitor": monitor, "early_stopping": {"patience": 8, "min_delta": 0.0, "min_epochs": 12}}}),
        encoding="utf-8")
    save_json(run_dir / "model_card.json", {"run_name": name, "kind": "severity", "trained": True, "task": "severity",
                                            "model": {"backbone": "efficientnet_b3", "emb_dim": EMB_DIM},
                                            "label_mode": label_mode, "holdout": holdout or [],
                                            "config": {"model": {"backbone": "efficientnet_b3"}},
                                            "disclaimer": DISCLAIMER})
    (run_dir / "DONE").write_text(json.dumps({"run_name": name}))
    return run_dir


SEVERITY_RUNS: dict[str, dict] = {
    "sev_mt_effb3_s42": {}, "sev_soft_s1": {"seed": 1}, "sev_soft_s2": {"seed": 2},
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


# ============================================================================================ model card
def test_model_card_reports_the_released_run(env: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    """The card's home-test numbers come from the released run's own test predictions, not the research home model."""
    import ropnet.data.manifest as man
    from ropnet.eval import model_card
    from ropnet.eval.lodo_report import _dedupe
    from ropnet.eval.runs import load_run
    from ropnet.eval.task_metrics import plus_task, rop_task

    synth = pd.read_parquet(env["INTERIM"] / "manifest.parquet")
    monkeypatch.setattr(man, "load_manifest", lambda *a, **k: synth)
    rel = env["RELEASE"]
    comps = {"severity": {"source": str(env["RUNS"] / "sev_soft_s1" / "best.pt")},
             **{c: {"source": str(env["RUNS"] / c / "best.pt")} for c in ("vessel", "disc", "ridge")}}
    save_json(rel / "release.json", {"model_version": "severity-test", "components": comps, "severity_size": 64,
                                     "seg_size": 64, "disc_ridge_size": 64})
    (rel / "severity.onnx").write_bytes(b"")
    try:
        card = model_card.build(n_boot=N_BOOT)
    finally:
        (rel / "release.json").unlink()
        (rel / "severity.onnx").unlink()
    m = card["metrics"]
    assert card["training"]["severity"]["run"] == m["home_test_model"] == "sev_soft_s1"
    test = _dedupe(load_run("sev_soft_s1").preds["test"])
    want_plus = plus_task(test[test.dataset == "farfum"], N_BOOT)["ci"]["auc_plus"]["point"]
    want_rop = rop_task(test[test.dataset == "szeh"], N_BOOT)["ci"]["auc"]["point"]
    assert m["home_test"]["farfum"]["plus_auc_plus"]["point"] == pytest.approx(want_plus)
    assert m["home_test"]["szeh"]["rop_auc"]["point"] == pytest.approx(want_rop)
    assert m["unseen_leave_one_dataset_out_research_runs"]["metrics"] == {}  # no reports/lodo_results.json here
    md = _check_markdown(model_card.render_md(card))
    assert "released model `sev_soft_s1`" in md


# ============================================================================================ one recipe everywhere
def _write_run(runs_dir: Path, name: str, monitor: str | None, patience: int = 8, min_epochs: int = 12) -> None:
    d = runs_dir / name
    d.mkdir(parents=True, exist_ok=True)
    save_json(d / "metrics.json", {"run_name": name, **({"monitor": monitor} if monitor else {})})
    (d / "config.yaml").write_text(yaml.safe_dump({"train": {"early_stopping": {"patience": patience,
                                                                                 "min_epochs": min_epochs}}}),
                                   encoding="utf-8")
    (d / "DONE").write_text("{}")


def test_selection_recipe_states_one_recipe_or_flags_a_mix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ropnet.eval import runs

    monkeypatch.setattr(runs, "RUNS", tmp_path)
    _write_run(tmp_path, "a", "val_multitask")
    _write_run(tmp_path, "b", "val_multitask")
    (tmp_path / "unfinished").mkdir()  # no DONE marker -> ignored
    sel = runs.selection_recipe(["a", "b", "unfinished", "missing"])
    assert sel["uniform"] and sel["monitor"] == "val_multitask" and sel["patience"] == 8 and sel["min_epochs"] == 12
    assert sorted(sel["runs"]) == ["a", "b"]
    text = runs.recipe_sentence(sel, "the test runs")
    assert text == ("All 2 of the test runs use one recipe: best checkpoint and early stopping on the mean of validation "
                    "plus macro-AUC, ROP AUC and stage QWK (`val_multitask`, patience 8, at least 12 epochs), chosen "
                    "on validation only.")
    # the original recipe (plus-only, patience 6, no minimum) mixed in is flagged, never silently averaged
    _write_run(tmp_path, "old", "val_plus_macro_auc", patience=6, min_epochs=0)
    sel = runs.selection_recipe(["a", "b", "old"])
    assert not sel["uniform"] and "monitor" not in sel
    text = runs.recipe_sentence(sel, "the test runs")
    assert text.startswith("**Mixed checkpoint-selection recipes** among the test runs")
    assert "`val_plus_macro_auc` (patience 6, min epochs 0): old" in text and "a, b" in text
    assert runs.recipe_sentence(runs.selection_recipe([]), "x") == "Checkpoint selection of x: no finished runs yet."
    # same recipe = same monitor, patience and minimum epochs; unknown when a side has no finished run
    _write_run(tmp_path, "short", "val_multitask", patience=6, min_epochs=0)
    ab = runs.selection_recipe(["a", "b"])
    assert runs.recipe_match(ab, runs.selection_recipe(["a"])) is True
    assert runs.recipe_match(ab, runs.selection_recipe(["short"])) is False  # same monitor, other early stopping
    assert runs.recipe_match(runs.selection_recipe(["a", "old"]), ab) is False
    assert runs.recipe_match(ab, runs.selection_recipe(["missing"])) is None


def test_research_reports_use_the_research_home_and_one_recipe(env: dict[str, Path],
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    """LODO and soft-label reports read the release-recipe home model and state the shared recipe of their runs."""
    import ropnet.data.manifest as man
    from ropnet.eval import adult_report, lodo_report, softlabel_report
    from ropnet.eval.runs import RESEARCH_HOME

    synth = pd.read_parquet(env["INTERIM"] / "manifest.parquet")
    monkeypatch.setattr(man, "load_manifest", lambda *a, **k: synth)
    assert RESEARCH_HOME == "sev_mt_effb3_s42"
    assert softlabel_report.arm_run("soft", 42) == RESEARCH_HOME
    assert softlabel_report.arm_run("hard", 42) == "sev_hard_s42"
    assert softlabel_report.arm_run("soft", 1) == "sev_soft_s1"

    lodo = lodo_report.compute(n_boot=N_BOOT, tta=False)
    assert lodo["home_run"] == RESEARCH_HOME and not lodo["missing"]
    sel = lodo["research_selection"]
    assert sel["uniform"] and sel["monitor"] == "val_multitask"
    assert sorted(sel["runs"]) == sorted([RESEARCH_HOME, "sev_soft_farfum_only",
                                          *(f"sev_soft_lodo_{d}" for d in lodo_report.LODO_DATASETS)])
    md = _check_markdown(lodo_report.render(lodo))
    assert f"research home model `{RESEARCH_HOME}`" in md
    assert "All 6 of the research home and leave-one-dataset-out runs use one recipe" in md
    assert "original recipe" not in md and "Mixed checkpoint-selection" not in md

    soft = softlabel_report.compute(n_boot=N_BOOT)
    assert not soft["missing"] and soft["arms"]["soft"][42]["run"] == RESEARCH_HOME
    md = _check_markdown(softlabel_report.render(soft))
    assert "All 6 of the soft-label and majority-vote runs use one recipe" in md

    adult = adult_report.compute(n_boot=N_BOOT)
    assert adult["selection"]["uniform"] and len(adult["selection"]["runs"]) == 8
    assert adult["selection_s2"]["runs"] == {}  # no S2 runs in the synthetic tree
    md = _check_markdown(adult_report.render(adult))
    assert "All 8 of the S1 and S4 runs use one recipe" in md


def test_adult_report_counts_each_hvdropdb_photo_once(env: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    """A photograph that sits in two HVDROPDB sub-sets (same md5) is counted once, as in lodo_results.md, and both arms
    keep the same copy so the paired S4 − S1 difference still covers every photograph."""
    import ropnet.data.manifest as man
    from ropnet.eval import adult_report
    from ropnet.eval.runs import load_run

    synth = pd.read_parquet(env["INTERIM"] / "manifest.parquet")
    hv = synth[synth.dataset == "hvdropdb"]
    with_copies_manifest = pd.concat([synth, hv.assign(image_id=hv.image_id + "/copy")], ignore_index=True)
    monkeypatch.setattr(man, "load_manifest", lambda *a, **k: with_copies_manifest)
    base = adult_report.compute(n_boot=N_BOOT)["strategies"]["hvdropdb"]

    def load_with_copies(name: str, *a, **k):
        r = load_run(name, *a, **k)
        if r is not None and "external" in r.preds:
            ext = r.preds["external"]
            dup = ext[ext.dataset == "hvdropdb"]
            r.preds["external"] = pd.concat([ext, dup.assign(image_id=dup.image_id + "/copy")], ignore_index=True)
        return r

    monkeypatch.setattr(adult_report, "load_run", load_with_copies)
    got = adult_report.compute(n_boot=N_BOOT)["strategies"]["hvdropdb"]
    for arm in ("S1", "S4"):
        assert got[arm]["rop"]["n"] == base[arm]["rop"]["n"] > 0
        assert got[arm]["rop"]["auc"] == pytest.approx(base[arm]["rop"]["auc"])
    assert got["diff_rop_auc"]["point"] == pytest.approx(base["diff_rop_auc"]["point"])


def test_model_card_takes_lodo_provenance_from_the_lodo_json(env: dict[str, Path],
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """Unseen numbers and their recipe label come from the same reports/lodo_results.json; a JSON written before the
    recipe was recorded is labelled as such instead of inheriting the recipe of the run folders as they are now."""
    import ropnet.data.manifest as man
    from ropnet.eval import lodo_report, model_card

    synth = pd.read_parquet(env["INTERIM"] / "manifest.parquet")
    monkeypatch.setattr(man, "load_manifest", lambda *a, **k: synth)
    rel = env["RELEASE"]
    comps = {"severity": {"source": str(env["RUNS"] / "sev_soft_s1" / "best.pt")},
             **{c: {"source": str(env["RUNS"] / c / "best.pt")} for c in ("vessel", "disc", "ridge")}}
    save_json(rel / "release.json", {"model_version": "severity-test", "components": comps, "severity_size": 64,
                                     "seg_size": 64, "disc_ridge_size": 64})
    (rel / "severity.onnx").write_bytes(b"")
    lodo_p = env["REPORTS"] / "lodo_results.json"
    lodo = M.json_safe(lodo_report.compute(n_boot=N_BOOT, tta=False))
    try:
        save_json(lodo_p, lodo)
        card = model_card.build(n_boot=N_BOOT)
        un = card["metrics"]["unseen_leave_one_dataset_out_research_runs"]
        assert un["metrics"] and "same checkpoint-selection recipe as the released model" in un["models"]
        assert "val_multitask" in un["models"]
        stale = {k: v for k, v in lodo.items() if k != "research_selection"}
        save_json(lodo_p, stale)
        card = model_card.build(n_boot=N_BOOT)
        un = card["metrics"]["unseen_leave_one_dataset_out_research_runs"]
        assert "recipe not recorded in reports/lodo_results.json" in un["models"]
        assert "same checkpoint-selection recipe" not in un["models"]
    finally:
        for f in (rel / "release.json", rel / "severity.onnx", lodo_p):
            f.unlink(missing_ok=True)


def test_one_class_predictions_are_explained(env: dict[str, Path]) -> None:
    """A model whose calibrated argmax is one class gets a generated note instead of bare zero QWK / recall cells."""
    from ropnet.eval.lodo_report import one_class_notes
    from ropnet.eval.runs import load_run
    from ropnet.eval.task_metrics import plus_task

    test = load_run("sev_mt_effb3_s42").preds["test"]
    far = test[(test.dataset == "farfum") & (test.plus_label >= 0)]
    res = plus_task(far, N_BOOT)
    assert sum(res["pred_class_counts"].values()) == res["n"]
    flat = far.assign(p_normal_cal=1.0, p_preplus_cal=0.0, p_plus_cal=0.0)  # every image predicted normal
    one = plus_task(flat, N_BOOT)
    assert one["pred_class_counts"] == {"0": one["n"]} and one["qwk"] == 0.0
    notes = one_class_notes({"farfum": {"home_test": res, "unseen_test": one}})
    assert notes == [f"The unseen model on farfum assigns all {one['n']} scored images to normal at the calibrated "
                     "argmax, so its QWK, pre-plus recall and plus sensitivity at 0.5 are 0 by construction; its AUCs "
                     "still measure how it ranks the images."]
    assert one_class_notes({"farfum": {"home_test": None, "unseen_test": None}}) == []
    two = plus_task(flat.assign(p_normal_cal=[0.0, *[1.0] * (len(flat) - 1)],
                                p_plus_cal=[1.0, *[0.0] * (len(flat) - 1)]), N_BOOT)
    assert len(two["pred_class_counts"]) == 2 and one_class_notes({"farfum": {"unseen_test": two}}) == []


def _repeated_photo_frame() -> pd.DataFrame:
    """Macretina-style rows: two ROP photographs listed twice (same md5), plus HVDROPDB and FARFUM rows."""
    return pd.DataFrame({
        "image_id": ["macretina/ridge/ROP/ROP36", "macretina/ridge/ROP/ROP245", "macretina/ridge/ROP/ROP21",
                     "macretina/ridge/ROP/ROP230", "macretina/ridge/Normal/N1", "hvdropdb/cls/a", "hvdropdb/vessel/a",
                     "farfum/1", "farfum/2"],
        "dataset": ["macretina"] * 5 + ["hvdropdb"] * 2 + ["farfum"] * 2,
        "rop_label": [1, 1, 1, 1, 0, 1, -1, 1, 1],
        "md5": ["m36", "m36", "m21", "m21", "n1", "h1", "h1", "f1", "f1"],
        "rop_prob": [0.9, 0.9, 0.8, 0.8, 0.1, 0.7, 0.7, 0.6, 0.6],
    })


def test_dedupe_counts_each_macretina_and_hvdropdb_photo_once() -> None:
    """Repeated Macretina and HVDROPDB photographs are counted once, the labelled copy with the smallest image_id is
    kept whatever the row order, and other datasets are untouched (two FARFUM rows that share an md5 stay)."""
    from ropnet.eval.lodo_report import _dedupe

    df = _repeated_photo_frame()
    got = _dedupe(df)
    assert sorted(got[got.dataset == "macretina"].image_id) == [
        "macretina/ridge/Normal/N1", "macretina/ridge/ROP/ROP21", "macretina/ridge/ROP/ROP245"]
    assert got[got.dataset == "hvdropdb"].image_id.tolist() == ["hvdropdb/cls/a"]
    assert len(got[got.dataset == "farfum"]) == 2
    shuffled = _dedupe(df.sample(frac=1.0, random_state=3))
    assert sorted(shuffled.image_id) == sorted(got.image_id)


def test_dedupe_drops_a_photo_whose_copies_disagree() -> None:
    from ropnet.eval.lodo_report import _dedupe

    df = _repeated_photo_frame()
    df.loc[df.image_id == "macretina/ridge/ROP/ROP230", "rop_label"] = 0
    got = _dedupe(df)
    assert "m21" not in set(got.md5)
    assert len(got[got.dataset == "macretina"]) == 2


def test_safety_one_copy_mask_keeps_row_order_for_aligned_arrays() -> None:
    """The safety report filters test rows and their embeddings with one mask, so the mask must follow row order and
    keep exactly the rows ``_dedupe`` keeps."""
    from ropnet.eval.lodo_report import _dedupe
    from ropnet.eval.safety_report import _one_copy_mask

    df = _repeated_photo_frame()
    mask = _one_copy_mask(df)
    assert mask.dtype == bool and len(mask) == len(df)
    assert sorted(df[mask].image_id) == sorted(_dedupe(df).image_id)
    emb = np.arange(len(df))
    assert emb[mask].tolist() == [i for i, keep in enumerate(mask) if keep]
    assert _one_copy_mask(df.iloc[:0]).size == 0
