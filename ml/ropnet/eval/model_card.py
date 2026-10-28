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


def build() -> dict[str, Any]:
    release = _load(RELEASE / "release.json")
    if not release or not (RELEASE / "severity.onnx").exists():
        return {"trained": False, "message": "not trained yet", "disclaimer": DISCLAIMER}
    lodo = _load(REPORTS / "lodo_results.json") or {}
    soft = _load(REPORTS / "softlabel_ablation.json") or {}
    expl = _load(REPORTS / "explainability.json") or {}
    adult = _load(REPORTS / "adult_data_study.json") or {}
    safety = _load(REPORTS / "safety.json") or {}
    counts = _load(INTERIM / "manifest_counts.json") or {}
    calib = _load(RELEASE / "calibration.json") or {}
    comps = release.get("components") or {}

    def run_of(comp: str) -> str | None:
        src = (comps.get(comp) or {}).get("source")
        if not src:
            return None
        p = Path(src)
        return p.name if p.is_dir() or p.suffix != ".pt" else p.parent.name

    sev_run = run_of("severity") or "sev_soft_s42"
    sev_card = _load(RUNS / sev_run / "model_card.json") or {}

    home, unseen = {}, {}
    for task, rows in (lodo.get("tasks") or {}).items():
        key = {"plus": "auc_plus", "rop": "auc", "stage": "qwk"}[task]
        for ds, e in rows.items():
            h = _ci(e.get("home_test"), key)
            u = _ci(e.get("unseen_test"), key)
            if h:
                home.setdefault(ds, {})[f"{task}_{key}"] = h
            if u:
                unseen.setdefault(ds, {})[f"{task}_{key}"] = u
            if task == "plus":
                for k2 in ("auc_preplus_or_worse", "qwk"):
                    h2, u2 = _ci(e.get("home_test"), k2), _ci(e.get("unseen_test"), k2)
                    if h2:
                        home.setdefault(ds, {})[f"plus_{k2}"] = h2
                    if u2:
                        unseen.setdefault(ds, {})[f"plus_{k2}"] = u2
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
        "datasets": {ds: {"images": e["images"], "babies": e["babies"], "domain": e["domain"],
                          "cameras": {c: v["images"] for c, v in e["cameras"].items()}}
                     for ds, e in (counts.get("datasets") or {}).items()},
        "training": {
            "severity": {"run": sev_run, "backbone": sev_card.get("backbone") or (sev_card.get("config") or {}).get("model", {}).get("backbone"),
                         "label_mode": "soft (grader vote shares, CORN ordinal)",
                         "input_size": release.get("severity_size"), "temperature": calib.get("temperature"),
                         "splits": "patient-level 70/15/15 per dataset; test splits never used for training or tuning"},
            "vessel": {"run": run_of("vessel"), "input_size": release.get("seg_size")},
            "disc": {"run": run_of("disc"), "input_size": release.get("disc_ridge_size")},
            "ridge": {"run": run_of("ridge"), "input_size": release.get("disc_ridge_size")},
        },
        "metrics": {
            "home_test": home,
            "unseen_leave_one_dataset_out": unseen,
            "segmentation_heldout_infant": seg,
            "external_macretina_unseen": {
                "rop_auc_main_model": _ci((lodo.get("external_macretina") or {}).get("sev_soft_s42"), "auc"),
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
            "Quality thresholds were tuned on 89 train/validation images marked by AI visual review pending human "
            "verification (11 marked test-split images were excluded).",
            "Severity training early-stops within a few epochs: validation plus status rests on few plus babies, so the "
            "monitor is noisy (training curves are in each run's metrics.json).",
            "Disc and ridge U-Nets run at 512 px on every GPU profile (about 100 masks each; the disc is a compact blob), "
            "not at the B12 U-Net size.",
            *(["DRIVE comes from a public Kaggle mirror (official registration, human step H3, not done)."]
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
          "## Data", "", md_table([[ds, e["domain"], e["images"], e["babies"], ", ".join(f"{c} {n}" for c, n in e["cameras"].items())]
                                    for ds, e in card["datasets"].items()], ["Dataset", "Domain", "Images", "Babies", "Cameras"]), ""]
    t = card["training"]
    L += ["## Models", "", md_table([[k, v.get("run"), v.get("input_size"), v.get("backbone", ""), fmt(v.get("temperature"))]
                                     for k, v in t.items()], ["Model", "Run", "Input size", "Backbone", "Temperature"]), ""]
    m = card["metrics"]
    rows = []
    for ds in sorted(set(m["home_test"]) | set(m["unseen_leave_one_dataset_out"])):
        for k in sorted(set(m["home_test"].get(ds, {})) | set(m["unseen_leave_one_dataset_out"].get(ds, {}))):
            rows.append([ds, k, fmt_ci(m["home_test"].get(ds, {}).get(k)),
                         fmt_ci(m["unseen_leave_one_dataset_out"].get(ds, {}).get(k))])
    L += ["## Performance (patient-bootstrap 95% CIs)", "", md_table(rows, ["Dataset", "Metric", "Home (test split)",
                                                                             "Unseen (leave-one-dataset-out)"]), ""]
    if m["segmentation_heldout_infant"]:
        L += [md_table([[v["label"], fmt_ci(v["dice"]), fmt_ci(v["iou"]), v["n"]] for v in m["segmentation_heldout_infant"].values()],
                       ["Segmentation model", "Dice", "IoU", "Held-out images"]), ""]
    ext = m.get("external_macretina_unseen") or {}
    if ext.get("rop_auc_main_model"):
        L += ["**Second Indian test set (Macretina, 3nethra Neo; never used for training or tuning):** "
              f"ROP vs no ROP AUC {fmt_ci(ext['rop_auc_main_model'])} ({ext['rop_auc_main_model'].get('n')} images); "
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


def main() -> dict:
    card = build()
    save_json(MODELS / "model_card.json", card)
    write_report(REPORTS / "model_card.md", render_md(card))
    return card


if __name__ == "__main__":
    main()
