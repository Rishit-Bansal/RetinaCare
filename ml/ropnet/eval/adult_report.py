"""reports/adult_data_study.md — RQ4 / G5 / O4: which use of adult retinal data helps infant models on unseen data?

Strategies (CLAUDE.md B5.5): same splits, same model and budget; only the initialisation changes.
* S1 ImageNet only            -> sev_soft_lodo_<D>
* S2 RETFound                 -> run only when weights exist (manual step H4); otherwise reported as not run
* S3 adult vessel masks       -> vessel U-Net stage 1; evaluated by Dice on held-out infant masks (from
                                 reports/explainability.json, segmentation-stage ablation)
* S4 SimCLR (adult + infant train images, held-out dataset excluded) -> sev_s4_lodo_<D>
The comparison is on each held-out dataset D (unseen), with paired patient-bootstrap differences S4 − S1.
HVDROPDB photographs that appear in several annotation sub-sets are counted once (``lodo_report._dedupe``), so the
numbers match reports/lodo_results.md.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ropnet.config import REPORTS, RUNS, load_json, save_json
from ropnet.data.splits import LODO_TASKS
from ropnet.eval import metrics as M
from ropnet.eval.bootstrap import resample_indices
from ropnet.eval.lodo_report import _dedupe
from ropnet.eval.report_utils import fmt, fmt_ci, md_table, report_header, write_report
from ropnet.eval.runs import load_run, recipe_sentence, selection_recipe
from ropnet.eval.task_metrics import plus_task, rop_task, stage_task


def paired_diff(a: pd.DataFrame, b: pd.DataFrame, metric, n_boot: int = 1000) -> dict[str, float]:
    """Bootstrap the difference metric(b) - metric(a) on the same images, resampling patients."""
    m = a.merge(b, on=["image_id", "patient_id"], suffixes=("_a", "_b"))
    if len(m) == 0:
        return {"point": float("nan"), "lo": float("nan"), "hi": float("nan")}
    point = metric(m, "_b") - metric(m, "_a")
    vals = []
    for idx in resample_indices(m["patient_id"].to_numpy(), n_boot, 42):
        s = m.take(idx)
        try:
            v = metric(s, "_b") - metric(s, "_a")
        except Exception:  # noqa: BLE001
            v = np.nan
        if np.isfinite(v):
            vals.append(v)
    lo, hi = (np.percentile(vals, [2.5, 97.5]) if vals else (np.nan, np.nan))
    return {"point": float(point), "lo": float(lo), "hi": float(hi), "n_boot_valid": len(vals)}


def _pair(ds: str, run_a: str, run_b: str, n_boot: int) -> dict[str, Any] | None:
    """Two LODO runs (same held-out dataset ``ds``) on that dataset: task metrics and paired AUC differences B - A."""
    ra, rb = load_run(run_a), load_run(run_b)
    if ra is None or rb is None:
        return None
    frames = {}
    entry: dict[str, Any] = {}
    for key, r in (("A", ra), ("B", rb)):
        ext = r.preds.get("external", pd.DataFrame())
        frames[key] = _dedupe(ext[ext.dataset == ds]) if len(ext) else ext
        entry[key] = {"rop": rop_task(frames[key], n_boot),
                      "plus": plus_task(frames[key], n_boot) if ds in LODO_TASKS["plus"] else None,
                      "stage": stage_task(frames[key], n_boot) if ds in LODO_TASKS["stage"] else None}
    a, b = frames["A"], frames["B"]
    entry["diff_rop_auc"] = paired_diff(a[a.rop_label >= 0][["image_id", "patient_id", "rop_label", "rop_prob"]],
                                        b[b.rop_label >= 0][["image_id", "patient_id", "rop_prob"]],
                                        lambda m, s: M.auc(m["rop_label"], m[f"rop_prob{s}"]), n_boot)
    if ds in LODO_TASKS["plus"]:
        entry["diff_plus_auc"] = paired_diff(
            a[a.plus_label >= 0][["image_id", "patient_id", "plus_label", "p_plus_cal"]],
            b[b.plus_label >= 0][["image_id", "patient_id", "p_plus_cal"]],
            lambda m, s: M.auc((m["plus_label"] == 2).astype(int), m[f"p_plus_cal{s}"]), n_boot)
    return entry


def _macretina_pair(run_a: str, run_b: str, n_boot: int) -> dict[str, Any] | None:
    """Two runs on the Macretina external test set (never trained on): ROP AUC of each and the paired B - A."""
    from ropnet.eval import external as X

    if not X.available() or load_run(run_a) is None or load_run(run_b) is None:
        return None
    a = X.severity_preds(run_a)
    b = X.severity_preds(run_b)
    a = a[a.rop_label >= 0][["image_id", "patient_id", "rop_label", "rop_prob"]]
    b = b[b.rop_label >= 0][["image_id", "patient_id", "rop_prob"]]
    return {"A": rop_task(a.assign(dataset="macretina"), n_boot),
            "B": rop_task(b.merge(a[["image_id", "rop_label"]], on="image_id").assign(dataset="macretina"), n_boot),
            "diff_rop_auc": paired_diff(a, b, lambda m, s: M.auc(m["rop_label"], m[f"rop_prob{s}"]), n_boot)}


def adult_pool() -> list[str]:
    """Adult datasets in the manifest (the unlabelled SimCLR pool and the adult OOD set)."""
    from ropnet.data.manifest import load_manifest

    try:
        return sorted(load_manifest().query("domain == 'adult'").dataset.unique().tolist())
    except FileNotFoundError:
        return []


def compute(n_boot: int = 1000) -> dict[str, Any]:
    out: dict[str, Any] = {"strategies": {}, "missing": [], "s2": {}, "s3": {}}
    status_p = RUNS / "_train_all_status.json"
    if status_p.exists():
        out["s2"] = load_json(status_p).get("_S2_retfound", {})
    datasets = sorted({d for v in LODO_TASKS.values() for d in v})
    for ds in datasets:
        s1, s4 = load_run(f"sev_soft_lodo_{ds}"), load_run(f"sev_s4_lodo_{ds}")
        for n, r in ((f"sev_soft_lodo_{ds}", s1), (f"sev_s4_lodo_{ds}", s4)):
            if r is None:
                out["missing"].append(n)
        entry: dict[str, Any] = {}
        frames = {}
        for key, r in (("S1", s1), ("S4", s4)):
            if r is None:
                continue
            ext = r.preds.get("external", pd.DataFrame())
            ext = _dedupe(ext[ext.dataset == ds]) if len(ext) else ext
            frames[key] = ext
            entry[key] = {"rop": rop_task(ext, n_boot),
                          "plus": plus_task(ext, n_boot) if ds in LODO_TASKS["plus"] else None,
                          "stage": stage_task(ext, n_boot) if ds in LODO_TASKS["stage"] else None}
            if key == "S4":
                card = load_json(RUNS / f"simclr_ex_{ds}" / "model_card.json") if \
                    (RUNS / f"simclr_ex_{ds}" / "model_card.json").exists() else {}
                entry["S4_pretraining"] = {k: card.get(k) for k in ("backbone", "n_images", "excluded", "epochs",
                                                                     "datasets", "exclude_dataset") if k in card}
        if "S1" in frames and "S4" in frames:
            a = frames["S1"][frames["S1"].rop_label >= 0][["image_id", "patient_id", "rop_label", "rop_prob"]]
            b = frames["S4"][frames["S4"].rop_label >= 0][["image_id", "patient_id", "rop_prob"]]
            entry["diff_rop_auc"] = paired_diff(a, b, lambda m, s: M.auc(m["rop_label"], m[f"rop_prob{s}"]), n_boot)
            if ds in LODO_TASKS["plus"]:
                a = frames["S1"][frames["S1"].plus_label >= 0][["image_id", "patient_id", "plus_label", "p_plus_cal"]]
                b = frames["S4"][frames["S4"].plus_label >= 0][["image_id", "patient_id", "p_plus_cal"]]
                entry["diff_plus_auc"] = paired_diff(
                    a, b, lambda m, s: M.auc((m["plus_label"] == 2).astype(int), m[f"p_plus_cal{s}"]), n_boot)
        out["strategies"][ds] = entry
    mac = {ds: _macretina_pair(f"sev_soft_lodo_{ds}", f"sev_s4_lodo_{ds}", n_boot) for ds in datasets}
    out["macretina"] = {ds: {"S1": e["A"], "S4": e["B"], "diff_rop_auc": e["diff_rop_auc"]}
                        for ds, e in mac.items() if e}
    # S2: ViT-L/16 with RETFound weights vs the same ViT-L with MAE ImageNet weights (runs exist only after H4)
    s2 = {ds: _pair(ds, f"sev_s2_mae_lodo_{ds}", f"sev_s2_retfound_lodo_{ds}", n_boot) for ds in datasets}
    out["s2_results"] = {ds: e for ds, e in s2.items() if e}
    if (out["s2"] or {}).get("state") == "available":  # weights present: an unfinished S2 run is pending, not skipped
        out["missing"] += [n for ds in datasets for n in (f"sev_s2_mae_lodo_{ds}", f"sev_s2_retfound_lodo_{ds}")
                           if load_run(n) is None]
    s2m ={ds: _macretina_pair(f"sev_s2_mae_lodo_{ds}", f"sev_s2_retfound_lodo_{ds}", n_boot) for ds in datasets}
    out["s2_macretina"] = {ds: e for ds, e in s2m.items() if e}
    out["adult_pool"] = adult_pool()
    out["selection"] = selection_recipe([f"sev_{k}_lodo_{ds}" for k in ("soft", "s4") for ds in datasets])
    out["selection_s2"] = selection_recipe([f"sev_s2_{k}_lodo_{ds}" for k in ("mae", "retfound") for ds in datasets])
    ex = REPORTS / "explainability.json"
    if ex.exists():
        out["s3"] = load_json(ex).get("segmentation_ablation", {})
    return out


def render(res: dict) -> list[str]:
    L = report_header("Adult retinal data strategies (S1–S4)", "adult",
                      ["models/runs/sev_soft_lodo_*/external_preds.parquet", "models/runs/sev_s4_lodo_*/external_preds.parquet",
                       "models/runs/simclr_ex_*/model_card.json", "reports/explainability.json", "reports/adult_data_study.json"])
    if res.get("missing"):
        L += [f"**Runs not available yet:** {', '.join(res['missing'])}.", ""]
    s2 = res.get("s2") or {}
    s2_res = res.get("s2_results") or {}
    pool = res.get("adult_pool") or []
    # the status file's reason holds a local weights path when available: never printed
    s2_status = (f"run on {len(s2_res)} LODO fold(s): ViT-L/16 at 224 px; control = the same ViT-L with MAE ImageNet "
                 "weights" if s2_res else
                 "RETFound weights available; LODO runs not finished yet" if s2.get("state") == "available" else
                 s2.get("reason", "not run — RETFound weights not available (manual step H4)"))
    names = {"fives": "FIVES", "hrf": "HRF", "drive": "DRIVE", "stare": "STARE", "chase": "CHASE_DB1", "aptos": "APTOS"}
    pool_txt = ", ".join(names.get(d, d) for d in pool) or "none"
    aptos_txt = ("APTOS 2019 is included." if "aptos" in pool else
                 "APTOS was unavailable (competition rules not accepted, manual step H2), so the pool has no APTOS images.")
    L += ["## Strategies", "",
          md_table([["S1 ImageNet only", "Backbone initialisation (baseline)", "LODO severity metrics", "run"],
                    ["S2 RETFound", "Adult foundation model, fine-tuned", "LODO severity metrics",
                     s2_status],
                    ["S3 Adult vessel masks", "Vessel U-Net stage 1", "Dice on held-out infant masks; feature agreement",
                     "see table below"],
                    ["S4 SimCLR (adult + infant, held-out dataset excluded)", "Backbone initialisation",
                     "LODO severity metrics", "run"]],
                   ["Strategy", "What changes", "Evaluated by", "Status"]), "",
          "Same splits, model (EfficientNet-B3), sampler, schedule and fine-tuning budget for S1 and S4; only the "
          f"initial weights differ. SimCLR pretraining for fold D never sees dataset D. Adult unlabelled pool: {pool_txt}. "
          f"{aptos_txt}", "", recipe_sentence(res.get("selection") or {}, "the S1 and S4 runs"), ""]
    rows = []
    for ds, e in res.get("strategies", {}).items():
        for task, key in (("rop", "auc"), ("plus", "auc_plus"), ("stage", "qwk")):
            a = (e.get("S1") or {}).get(task)
            b = (e.get("S4") or {}).get(task)
            if not a and not b:
                continue
            ca = fmt_ci((a or {}).get("ci", {}).get(key)) if a and a.get("n") else "n/a"
            cb = fmt_ci((b or {}).get("ci", {}).get(key)) if b and b.get("n") else "n/a"
            d = e.get(f"diff_{task}_auc") if task in ("rop", "plus") else None
            rows.append([ds, f"{task} ({key})", ca, cb, fmt_ci(d) if d else "n/a"])
    L += ["## S1 vs S4 on the unseen dataset", "",
          md_table(rows, ["Unseen dataset", "Task (metric)", "S1 ImageNet", "S4 SimCLR", "S4 − S1 (paired bootstrap 95% CI)"]),
          "", "An interval that contains 0 means no clear gain or loss from self-supervised adult+infant pretraining; "
          "\"no gain\" is reported as such.", ""]
    mac = res.get("macretina") or {}
    if mac:
        rows = [[f"fold without {ds}", fmt_ci((e.get("S1") or {}).get("ci", {}).get("auc")),
                 fmt_ci((e.get("S4") or {}).get("ci", {}).get("auc")), fmt_ci(e.get("diff_rop_auc"))]
                for ds, e in mac.items()]
        L += ["## S1 vs S4 on the second Indian test set (Macretina, never trained on)", "",
              md_table(rows, ["Model pair", "S1 ROP AUC", "S4 ROP AUC", "S4 − S1 (paired bootstrap 95% CI)"]), ""]
    if s2_res:
        rows = []
        for ds, e in s2_res.items():
            for task, key in (("rop", "auc"), ("plus", "auc_plus"), ("stage", "qwk")):
                a, b = (e.get("A") or {}).get(task), (e.get("B") or {}).get(task)
                if not (a and a.get("n")) and not (b and b.get("n")):
                    continue
                d = e.get(f"diff_{task}_auc") if task in ("rop", "plus") else None
                rows.append([ds, f"{task} ({key})", fmt_ci((a or {}).get("ci", {}).get(key)),
                             fmt_ci((b or {}).get("ci", {}).get(key)), fmt_ci(d) if d else "n/a"])
        L += ["## S2 — RETFound vs the same ViT-L with MAE ImageNet weights, on the unseen dataset", "",
              "Both arms: ViT-L/16 at 224 px, the main recipe (sampler, schedule, budget, early stopping) and the same "
              "LODO split; only the MAE pretraining data differ (adult colour fundus photographs vs ImageNet). The "
              "EfficientNet-B3 S1 rows above use a different architecture, so S2 is compared with its own control. "
              "To fit the 8 GB GPU the patch embedding and the first 12 of 24 transformer blocks stay frozen in both "
              "arms. Both arms see the project's preprocessed inputs (FOV crop, illumination correction, CLAHE; "
              "ImageNet mean/std), not the raw photographs RETFound was pretrained on; this input gap may "
              "disadvantage the RETFound arm. " + recipe_sentence(res.get("selection_s2") or {}, "the S2 runs"), "",
              md_table(rows, ["Unseen dataset", "Task (metric)", "ViT-L MAE ImageNet", "ViT-L RETFound",
                              "RETFound − ImageNet (paired bootstrap 95% CI)"]), ""]
        s2m = res.get("s2_macretina") or {}
        if s2m:
            L += ["S2 on the second Indian test set (Macretina, never trained on), ROP AUC:", "",
                  md_table([[f"fold without {ds}", fmt_ci((e.get("A") or {}).get("ci", {}).get("auc")),
                             fmt_ci((e.get("B") or {}).get("ci", {}).get("auc")), fmt_ci(e.get("diff_rop_auc"))]
                            for ds, e in s2m.items()],
                           ["Model pair", "ViT-L MAE ImageNet", "ViT-L RETFound", "RETFound − ImageNet"]), ""]
    s3 = res.get("s3") or {}
    if s3.get("rows"):
        L += ["## S3 — adult vessel masks (segmentation-stage ablation, held-out infant HVDROPDB masks)", "",
              md_table([[r["stage"], fmt_ci(r.get("dice")) if r.get("available") else r.get("reason", "n/a"),
                         fmt_ci(r.get("iou")) if r.get("available") else "", r.get("n", "")]
                        for r in s3["rows"] if str(r.get("run", "")).startswith("vessel_")],
                       ["Vessel training", "Dice", "IoU", "Held-out images"]), "",
              "Full details, including feature agreement per stage, are in reports/explainability.md.", ""]
    else:
        L += ["## S3 — adult vessel masks", "", "Segmentation-stage results not available yet (reports/explainability.json).", ""]
    return L


def main(n_boot: int = 1000) -> dict:
    res = compute(n_boot)
    save_json(REPORTS / "adult_data_study.json", M.json_safe(res))
    write_report(REPORTS / "adult_data_study.md", render(res))
    return res


if __name__ == "__main__":
    main()
