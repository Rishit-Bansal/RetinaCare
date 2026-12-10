"""models/model_card.json + reports/model_card.md — the ONLY source of numbers shown in the app (CLAUDE.md B6).

Every number is copied from a file written by an evaluation script (reports/*.json, models/runs/*/metrics.json,
models/release/*.json). If the release bundle is missing, the card says "not trained yet".
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from ropnet.config import DISCLAIMER, INTERIM, MODELS, RELEASE, REPORTS, ROOT, RUNS, git_hash, load_json, save_json
from ropnet.eval.report_utils import fmt, fmt_ci, md_table, write_report
from ropnet.eval.runs import MONITOR_TEXT, RECIPE_KEYS, RESEARCH_HOME, recipe_match, selection_recipe

#: Key metric of each task on the card (CLAUDE.md B3 tasks; same keys as reports/lodo_results.json).
TASK_KEY = {"plus": "auc_plus", "rop": "auc", "stage": "qwk"}
#: Release candidates of B5.1 (configs/experiments.yaml): same recipe, the backbone is chosen on validation only.
RELEASE_CANDIDATES = ("sev_mt_effb3_s42", "sev_mt_convnext_s42")

GAPS = {
    "G1": ("No open, cross-dataset continuous score identified", "Public-data severity scoring (VSI 1-9)",
           "reports/lodo_results.md"),
    "G2": ("Camera and population shifts", "Baby-level splits; leave-one-dataset-out; per-camera reporting",
           "reports/lodo_results.md"),
    "G3": ("Pre-plus ambiguity and expert disagreement", "Grader soft targets with ordered (CORN) learning",
           "reports/softlabel_ablation.md"),
    "G4": ("Limited measurable vessel explanations", "Infant vessel segmentation; tortuosity, thickness, density",
           "reports/explainability.md"),
    "G5": ("Uncertain adult transfer and safety", "Adult-data strategies compared; calibration and safety flags",
           "reports/adult_data_study.md, reports/safety.md"),
}
OBJECTIVES = {
    "O1": "Open severity scoring using public retinal datasets",
    "O2": "Learning from the FARFUM-RoP doctors' annotations as soft targets",
    "O3": "Vessel-based explainability: segmentation and measured characteristics",
    "O4": "Comparison of adult retinal data strategies",
    "O5": "Confidence and safety: uncertainty, bleeding, unusual findings, image quality",
    "O6": "Screening-support application with a referral-support report",
}
RQS = {
    "RQ1": ("Soft-label ordinal score vs hard-label classifier, especially pre-plus", "reports/softlabel_ablation.md"),
    "RQ2": ("Drop on unseen datasets and cameras; fixes that reduce it", "reports/lodo_results.md"),
    "RQ3": ("Do vessel measurements agree with the score and explain its errors?", "reports/explainability.md"),
    "RQ4": ("Which use of adult retinal data helps infant models on unseen data?", "reports/adult_data_study.md"),
    "RQ5": ("Does a 'not sure, please refer' option reduce serious errors without excessive referrals?",
            "reports/safety.md"),
}


def _load(p: Path) -> Any:
    return load_json(p) if p.exists() else None


def _ci(res: dict | None, key: str) -> dict | None:
    if not res or not res.get("n"):
        return None
    ci = (res.get("ci") or {}).get(key)
    if ci and ci.get("point") is not None:
        return {"point": ci["point"], "lo": ci.get("lo"), "hi": ci.get("hi"), "n": res.get("n")}
    v = res.get(key)
    return {"point": v, "n": res.get("n")} if v is not None else None


def release_home_test(run_name: str, n_boot: int = 1000) -> dict[str, dict[str, dict]]:
    """Home test-split metrics of the RELEASED severity run, from its own ``test_preds.parquet``.

    Same tasks, datasets and HVDROPDB de-duplication as the home column of reports/lodo_results.md, with
    patient-level bootstrap 95% CIs (``n_boot`` resamples). Test data is only scored here, never used for selection.
    """
    import pandas as pd

    from ropnet.data.splits import LODO_TASKS
    from ropnet.eval import metrics as M
    from ropnet.eval.lodo_report import TASK_FN, _dedupe
    from ropnet.eval.runs import load_run

    run = load_run(run_name)
    if run is None or len(run.preds.get("test", pd.DataFrame())) == 0:
        return {}
    test = _dedupe(run.preds["test"])
    home: dict[str, dict[str, dict]] = {}
    for task, datasets in LODO_TASKS.items():
        key = TASK_KEY[task]
        for ds in datasets:
            res = TASK_FN[task](test[test.dataset == ds], n_boot)
            for k in ((key, "auc_preplus_or_worse", "qwk") if task == "plus" else (key,)):
                c = _ci(M.json_safe(res), k)  # NaN (metric not estimable, e.g. FARFUM-RoP ROP AUC) -> left out
                if c and c.get("point") is not None:
                    home.setdefault(ds, {})[f"{task}_{k}"] = c
    return home


def release_macretina(run_name: str, n_boot: int = 1000) -> dict | None:
    """ROP vs no ROP AUC of the RELEASED run on Macretina-Ridge (never trained or tuned on); its predictions are
    cached as models/runs/<run>/macretina_preds.parquet by :func:`ropnet.eval.external.severity_preds`."""
    from ropnet.eval import external as X
    from ropnet.eval import metrics as M
    from ropnet.eval.runs import load_run
    from ropnet.eval.task_metrics import rop_task

    if load_run(run_name) is None or not X.available():
        return None
    return _ci(M.json_safe(rop_task(X.severity_preds(run_name), n_boot)), "auc")


def unique_photos() -> dict[str, int]:
    """Distinct photographs (md5) per dataset. HVDROPDB lists one photograph in several annotation sub-sets and the
    Macretina release repeats 10 photographs, so manifest rows overcount photographs for those two datasets."""
    try:
        from ropnet.data.manifest import load_manifest

        return {str(k): int(v) for k, v in load_manifest().groupby("dataset").md5.nunique().items()}
    except Exception:  # noqa: BLE001 - manifest not built yet
        return {}


def checkpoint_selection(sev_run: str, sev_metrics: dict) -> dict[str, Any]:
    """How the released checkpoint and backbone were chosen (validation only), copied from each run's metrics.json."""
    be = sev_metrics.get("best_epoch")
    out: dict[str, Any] = {"monitor": sev_metrics.get("monitor"), "best_val_metric": sev_metrics.get("best_val_metric"),
                           "best_epoch_1_based": be + 1 if isinstance(be, int) else None,
                           "epochs_run": sev_metrics.get("epochs_run")}
    cands = {}
    for name in RELEASE_CANDIDATES:
        m = _load(RUNS / name / "metrics.json")
        if m and m.get("monitor") == sev_metrics.get("monitor"):
            cands[name] = {"backbone": m.get("backbone"), "best_val_metric": m.get("best_val_metric")}
    if sev_run in cands:
        out["candidates_validation"] = cands
        out["rule"] = ("best checkpoint of each candidate = highest validation monitor; the released backbone is the "
                       "candidate with the higher validation monitor (test data never used for selection)")
    return out


def build(n_boot: int = 1000) -> dict[str, Any]:
    release = _load(RELEASE / "release.json")
    if not release or not (RELEASE / "severity.onnx").exists():
        return {"trained": False, "message": "not trained yet", "disclaimer": DISCLAIMER}
    lodo = _load(REPORTS / "lodo_results.json") or {}
    soft = _load(REPORTS / "softlabel_ablation.json") or {}
    expl = _load(REPORTS / "explainability.json") or {}
    adult = _load(REPORTS / "adult_data_study.json") or {}
    safety = _load(REPORTS / "safety.json") or {}
    counts = _load(INTERIM / "manifest_counts.json") or {}
    uniq = unique_photos()
    calib = _load(RELEASE / "calibration.json") or {}
    comps = release.get("components") or {}

    def run_of(comp: str) -> str | None:
        src = (comps.get(comp) or {}).get("source")
        if not src:
            return None
        p = Path(src)
        return p.name if p.is_dir() or p.suffix != ".pt" else p.parent.name

    sev_run = run_of("severity") or RESEARCH_HOME
    sev_card = _load(RUNS / sev_run / "model_card.json") or {}
    sev_metrics = _load(RUNS / sev_run / "metrics.json") or {}

    # Home test split: the RELEASED run's own test predictions (not the LODO report's research home model).
    home = release_home_test(sev_run, n_boot)
    # Unseen (leave-one-dataset-out): the research runs sev_soft_lodo_*, copied from reports/lodo_results.json. They are
    # not the released model and are labelled as such. Their backbone and checkpoint-selection recipe come from the same
    # file as the numbers (research_selection, written by lodo_report), never from the run folders as they are now.
    unseen: dict[str, dict] = {}
    for task, rows in (lodo.get("tasks") or {}).items():
        key = TASK_KEY[task]
        for ds, e in rows.items():
            for k in ((key, "auc_preplus_or_worse", "qwk") if task == "plus" else (key,)):
                u = _ci(e.get("unseen_test"), k)
                if u:
                    unseen.setdefault(ds, {})[f"{task}_{k}"] = u
    lodo_runs = sorted(f"sev_soft_lodo_{ds}" for ds in unseen)
    rec_runs = (lodo.get("research_selection") or {}).get("runs") or {}
    lodo_meta = [rec_runs[r] for r in lodo_runs if r in rec_runs]
    lodo_bb = sorted({str(m.get("backbone")) for m in lodo_meta if m.get("backbone")})
    lodo_mon = sorted({str(m.get("monitor")) for m in lodo_meta if m.get("monitor")})
    if lodo_runs and len(lodo_meta) < len(lodo_runs):
        lodo_recipe = "checkpoint-selection recipe not recorded in reports/lodo_results.json; re-run eval_all lodo"
    else:
        recipes = {tuple(m.get(k) for k in RECIPE_KEYS) for m in lodo_meta}
        lodo_sel = {"runs": dict(zip(lodo_runs, lodo_meta)), "uniform": len(recipes) <= 1,
                    **(dict(zip(RECIPE_KEYS, next(iter(recipes)))) if len(recipes) == 1 else {})}
        lodo_recipe = {True: "same checkpoint-selection recipe as the released model",
                       False: "a different checkpoint-selection recipe from the released model",
                       None: "checkpoint-selection recipe of the released model not recorded"}[
            recipe_match(lodo_sel, selection_recipe([sev_run]))]
    from ropnet.eval.lodo_report import one_class_notes

    one_class = one_class_notes({ds: {"unseen_test": e.get("unseen_test")}
                                 for ds, e in ((lodo.get("tasks") or {}).get("plus") or {}).items()})
    seg = {}
    for r in (expl.get("segmentation_ablation") or {}).get("rows", []):
        if r.get("available"):
            seg[r["run"]] = {"label": r["stage"], "dice": r.get("dice"), "iou": r.get("iou"), "n": r.get("n")}
    soft_agg = soft.get("aggregate") or {}
    card: dict[str, Any] = {
        "trained": True,
        "model_version": release.get("model_version"),
        "created": time.strftime("%Y-%m-%d %H:%M"),
        "git": git_hash(),
        "disclaimer": DISCLAIMER,
        "intended_use": ("Screening support for health workers photographing premature babies' retinas: a continuous "
                         "Vascular Severity Index (VSI 1-9) for plus status with class probabilities, measured vessel "
                         "evidence, calibrated confidence and safety flags, to help decide on referral to an ROP "
                         "specialist. Screening support only. Not a diagnosis."),
        "out_of_scope": ["Diagnosis or treatment decisions", "Adult retinal images", "Staging or zone assessment as "
                         "the primary output (stage head and ridge map are secondary evidence)",
                         "Use without specialist review of referred and 'not sure' cases"],
        "datasets": {ds: {"images": e["images"], "unique_photos": uniq.get(ds, e["images"]), "babies": e["babies"],
                          "domain": e["domain"],
                          "cameras": {c: v["images"] for c, v in e["cameras"].items()}}
                     for ds, e in (counts.get("datasets") or {}).items()},
        "training": {
            "severity": {"run": sev_run, "backbone": sev_card.get("backbone") or (sev_card.get("config") or {}).get("model", {}).get("backbone"),
                         "label_mode": "soft (grader vote shares, CORN ordinal)",
                         "checkpoint_selection": checkpoint_selection(sev_run, sev_metrics),
                         "input_size": release.get("severity_size"), "temperature": calib.get("temperature"),
                         "splits": "patient-level 70/15/15 per dataset; test splits never used for training or tuning"},
            "vessel": {"run": run_of("vessel"), "input_size": release.get("seg_size")},
            "disc": {"run": run_of("disc"), "input_size": release.get("disc_ridge_size")},
            "ridge": {"run": run_of("ridge"), "input_size": release.get("disc_ridge_size")},
        },
        "metrics": {
            "home_test_model": sev_run,
            "home_test": home,
            "unseen_leave_one_dataset_out_research_runs": {
                "models": (f"research runs {', '.join(lodo_runs)} (backbone {', '.join(lodo_bb) or 'n/a'}; best "
                           f"checkpoint on {', '.join(lodo_mon) or 'n/a'}; {lodo_recipe}), NOT the released model; "
                           "full results in reports/lodo_results.md") if lodo_runs else "see reports/lodo_results.md",
                "metrics": unseen},
            "segmentation_heldout_infant": seg,
            "external_macretina_unseen": {
                "rop_auc_model": sev_run,
                "rop_auc_main_model": release_macretina(sev_run, n_boot),
                "vessel_traced_pixels_found_2px": ((expl.get("external_vessel") or {}).get(run_of("vessel") or "")
                                                   or {}).get("recall_2px"),
                "disc_centre_in_box_rate": (expl.get("external_disc") or {}).get("centre_in_box_rate"),
            },
            "softlabel_vs_majority_farfum_test": {arm: {k: {"mean": v["mean"], "sd": v["sd"], "n_seeds": v["n_seeds"]}
                                                       for k, v in a.items()} for arm, a in soft_agg.items()},
        },
        "calibration": {"temperature": calib.get("temperature"), "fitted_on": calib.get("fitted_on"),
                        "ece_val_before": calib.get("ece_val_before"), "ece_val_after": calib.get("ece_val_after"),
                        "per_dataset": safety.get("calibration")},
        "safety": {
            "quality_thresholds": safety.get("quality_thresholds"),
            "ood": {k: safety.get("ood", {}).get(k) for k in ("threshold", "q", "test_flag_rate")} |
                   {"sets": {k: {"auroc": v.get("auroc"), "flag_rate": v.get("ood_flag_rate"), "n": v.get("n_ood")}
                             for k, v in (safety.get("ood", {}).get("sets") or {}).items()}},
            "bleeding": safety.get("bleeding"),
            "policy_thresholds": (safety.get("policy") or {}).get("thresholds"),
            "policy_home_test": ((safety.get("policy") or {}).get("test_with_not_sure") or {}).get("overall"),
        },
        "adult_data_strategies": {"S2_retfound": adult.get("s2"),
                                  "S2_retfound_vs_mae_imagenet": {ds: {k: v for k, v in e.items() if k.startswith("diff_")}
                                                                  for ds, e in (adult.get("s2_results") or {}).items()},
                                  "S1_vs_S4": {ds: {k: v for k, v in e.items() if k.startswith("diff_")}
                                               for ds, e in (adult.get("strategies") or {}).items()}},
        "limitations": [
            "Public datasets only; no prospective or clinical validation.",
            "FARFUM-RoP images were graded by 1-3 of 5 graders; the Czech set has no pre-plus labels and only 3 plus "
            "babies; HVDROPDB and SZEH have no plus labels.",
            "Indian (HVDROPDB) images are evaluated for ROP vs normal only; pre-plus on Indian images could not be "
            "measured with the public release.",
            "The VSI is this project's own index; it is similar in idea to the i-ROP 1-9 score, not the same score.",
            "Bleeding: fewer than 50 positive babies, so it is folded into the unusual-image flag.",
            "Quality thresholds: " + str((load_json(RELEASE / "quality.json") if (RELEASE / "quality.json").exists()
                                          else {}).get("tuned_on") or "not tuned") + ".",
            "The severity checkpoint and backbone were selected on validation data only; the validation plus status "
            "rests on few plus babies, so the monitor is noisy (training curves are in each run's metrics.json).",
            "The leave-one-dataset-out (unseen-dataset) results come from research runs (backbone "
            f"{', '.join(lodo_bb) or 'n/a'}; best checkpoint on {', '.join(lodo_mon) or 'n/a'}; {lodo_recipe}), not "
            "from the released model.",
            *(n.replace("The unseen model", "The unseen (leave-one-dataset-out) research model") for n in one_class),
            "Disc and ridge U-Nets run at 512 px on every GPU profile (about 100 masks each; the disc is a compact blob), "
            "not at the B12 U-Net size.",
            *(["DRIVE comes from a public Kaggle mirror (official registration, manual step H3, not done)."]
              if (ROOT / "data" / "raw" / "adult" / "drive" / "archives").exists() else []),
            "Two Czech patient IDs (040, 041) share identical photographs; one copy of each duplicate was dropped, but the "
            "two IDs fall in different splits (train/validation; the test split is not affected).",
            "Each model's policy, OOD and calibration thresholds were fitted on validation data only; the reports print "
            "the achieved values next to each target.",
        ],
        "research_gaps": {k: {"gap": g, "response": r, "evidence": e} for k, (g, r, e) in GAPS.items()},
        "objectives": OBJECTIVES,
        "research_questions": {k: {"question": q, "report": rep} for k, (q, rep) in RQS.items()},
        "not_claimed": ["a new network architecture", "state-of-the-art accuracy on any single dataset",
                        "clinical validity"],
    }
    few = {ds: e.get("plus_babies_test") for ds, e in ((lodo.get("tasks") or {}).get("plus") or {}).items()
           if e.get("plus_babies_test") is not None}
    if few:
        card["limitations"].append("Plus babies in the test splits: " + ", ".join(f"{ds} {n}" for ds, n in few.items())
                                   + " - plus-status test metrics rest on very few babies; see the bootstrap intervals.")
    return card


def render_md(card: dict) -> list[str]:
    L = ["# Model card", "", f"*Generated by `scripts/make_model_card.py` from evaluation files. {DISCLAIMER}*", ""]
    if not card.get("trained"):
        return L + ["**Not trained yet.**"]
    L += [f"- **Model version:** {card['model_version']}", f"- **Created:** {card['created']} (git {card['git']})", "",
          "## Intended use", "", card["intended_use"], "", "Out of scope: " + "; ".join(card["out_of_scope"]) + ".", "",
          "## Data", "", md_table([[ds, e["domain"], e["images"], e.get("unique_photos", e["images"]), e["babies"],
                                     ", ".join(f"{c} {n}" for c, n in e["cameras"].items())]
                                    for ds, e in card["datasets"].items()],
                                   ["Dataset", "Domain", "Images (manifest rows)", "Unique photos", "Babies",
                                    "Cameras"]), ""]
    t = card["training"]
    L += ["## Models", "", md_table([[k, v.get("run"), v.get("input_size"), v.get("backbone", ""), fmt(v.get("temperature"))]
                                     for k, v in t.items()], ["Model", "Run", "Input size", "Backbone", "Temperature"]), ""]
    sel = (t.get("severity") or {}).get("checkpoint_selection") or {}
    if sel.get("candidates_validation"):
        L += [f"Severity checkpoint: epoch {sel.get('best_epoch_1_based', 'n/a')} of {sel.get('epochs_run', 'n/a')}, "
              f"selected on validation `{sel.get('monitor')}` ({MONITOR_TEXT.get(str(sel.get('monitor')), 'n/a')}). "
              "Backbone chosen on the same validation score: " +
              ", ".join(f"{k} ({v.get('backbone')}) {fmt(v.get('best_val_metric'))}"
                        for k, v in sel["candidates_validation"].items()) + ". Test data was not used for selection.", ""]
    m = card["metrics"]
    rows = [[ds, k, fmt_ci(v)] for ds in sorted(m["home_test"]) for k, v in sorted(m["home_test"][ds].items())]
    L += [f"## Performance of the released model `{m.get('home_test_model')}` (home test split, patient-bootstrap 95% "
          "CIs)", "", md_table(rows, ["Dataset", "Metric", "Home (test split)"]) if rows else "n/a", ""]
    un = m.get("unseen_leave_one_dataset_out_research_runs") or {}
    rows = [[ds, k, fmt_ci(v)] for ds in sorted(un.get("metrics") or {}) for k, v in sorted(un["metrics"][ds].items())]
    if rows:
        L += ["### Unseen datasets (leave-one-dataset-out research runs, not the released model)", "",
              f"Models: {un.get('models')}.", "", md_table(rows, ["Held-out dataset", "Metric", "Unseen (same test images)"]),
              ""]
    if m["segmentation_heldout_infant"]:
        L += [md_table([[v["label"], fmt_ci(v["dice"]), fmt_ci(v["iou"]), v["n"]] for v in m["segmentation_heldout_infant"].values()],
                       ["Segmentation model", "Dice", "IoU", "Held-out images"]), ""]
    ext = m.get("external_macretina_unseen") or {}
    if ext.get("rop_auc_main_model"):
        L += ["**Second Indian test set (Macretina, 3nethra Neo; never used for training or tuning):** "
              f"released model `{ext.get('rop_auc_model')}` ROP vs no ROP AUC {fmt_ci(ext['rop_auc_main_model'])} "
              f"({ext['rop_auc_main_model'].get('n')} images); "
              f"release vessel model finds {fmt_ci(ext.get('vessel_traced_pixels_found_2px'))} of the traced vessel "
              f"pixels within 2 px; predicted disc centre inside the annotated box in "
              f"{fmt(ext.get('disc_centre_in_box_rate'), pct=True)} of optic-disc test images.", ""]
    s = card["safety"]
    L += ["## Safety", "", f"- OOD threshold {fmt((s.get('ood') or {}).get('threshold'))}; flag rate on infant test images "
          f"{fmt((s.get('ood') or {}).get('test_flag_rate'), pct=True)}.",
          f"- Bleeding: {(s.get('bleeding') or {}).get('reason', 'n/a')}",
          "- Policy thresholds (validation only): " + ", ".join(f"{k}={fmt(v)}" for k, v in (s.get("policy_thresholds") or {}).items()
                                                               if isinstance(v, (int, float)) and not isinstance(v, bool)), ""]
    L += ["## Limitations", ""] + [f"- {x}" for x in card["limitations"]] + [""]
    L += ["## Research gaps, objectives and questions", "",
          md_table([[k, v["gap"], v["response"], v["evidence"]] for k, v in card["research_gaps"].items()],
                   ["Gap", "Research gap", "Proposed response", "Evidence"]), "",
          md_table([[k, v] for k, v in card["objectives"].items()], ["Objective", "Description"]), "",
          md_table([[k, v["question"], v["report"]] for k, v in card["research_questions"].items()], ["RQ", "Question", "Report"]),
          "", "Not claimed: " + "; ".join(card["not_claimed"]) + "."]
    return L


def main(n_boot: int = 1000) -> dict:
    card = build(n_boot)
    save_json(MODELS / "model_card.json", card)
    write_report(REPORTS / "model_card.md", render_md(card))
    return card


if __name__ == "__main__":
    main()
