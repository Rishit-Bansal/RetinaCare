"""reports/explainability.md — RQ3 / G4 / O3: do vessel measurements agree with the score and explain its errors?

Pipeline
1. Segmentation-stage ablation (S3): held-out infant Dice/IoU for adult-only, infant-only, adult->infant and
   +pseudo-label vessel U-Nets (from each run's metrics.json, per image -> bootstrap CI), plus disc/ridge Dice.
2. Vessel maps (release vessel U-Net) and disc estimates (disc U-Net) for every FARFUM-RoP and Czech image;
   tortuosity / thickness / density in the posterior-pole ROI (2.5 x disc diameter, radius sensitivity 2.0-3.0).
3. Agreement: Spearman of each feature with the VSI and the grader mean; a vessel-only classifier (logistic
   regression, LightGBM; patient-grouped CV) vs the deep model on the same images; does score-vs-vessel
   disagreement predict deep-model errors? The deep scores come from the leave-one-dataset-out research model that
   never saw the dataset (so every image is unseen).
4. Feature agreement per vessel training stage (S3) and a CAM check (share of CAM mass on vessel pixels) of the
   released severity model (configs/experiments.yaml ``release.severity``), whose heatmap the app shows.
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import pandas as pd

from ropnet.config import REPORTS, RUNS, load_json, save_json
from ropnet.eval import metrics as M
from ropnet.eval.report_utils import fmt, fmt_ci, md_table, report_header, write_report
from ropnet.eval.runs import grader_mean, load_run

FEATURES = ["tortuosity_top10", "tortuosity_median", "width_top20_px", "density", "branches"]
VESSEL_STAGES = [("vessel_adult", "Adult only (S3 stage 1)"), ("vessel_infant", "Infant only"),
                 ("vessel_adult2infant", "Adult → infant"), ("vessel_pseudo_r1", "+ pseudo-labels (round 1)"),
                 ("vessel_pseudo_r2", "+ pseudo-labels (round 2)")]


def _dice_ci(per_image: list[dict], key: str, n_boot: int = 1000) -> dict:
    v = np.array([r[key] for r in per_image if r.get(key) is not None and np.isfinite(r[key])], float)
    if v.size == 0:
        return {"point": float("nan")}
    rng = np.random.default_rng(42)
    boots = [rng.choice(v, v.size, replace=True).mean() for _ in range(n_boot)]
    return {"point": float(v.mean()), "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5))}


def segmentation_ablation() -> dict[str, Any]:
    rows = []
    for name, label in VESSEL_STAGES + [("disc", "Optic disc U-Net"), ("ridge", "Ridge U-Net")]:
        p = RUNS / name / "metrics.json"
        if not (RUNS / name / "DONE").exists() or not p.exists():
            reason = "not trained yet"
            if name.startswith("vessel_pseudo_r"):
                stop = RUNS.parent.parent / "data" / "processed" / f"pseudo_r{name[-1]}" / "STOPPED.json"
                if stop.exists():
                    reason = "not run: " + str(load_json(stop).get("reason", "stop rule"))
            rows.append({"run": name, "stage": label, "available": False, "reason": reason})
            continue
        m = load_json(p)
        t = m.get("infant_test") or m.get("test") or {}
        per = t.get("per_image") or []
        n_img = m.get("n_images") or {}
        rows.append({"run": name, "stage": label, "available": True, "n": len(per),
                     "n_train": n_img.get("train") if isinstance(n_img, dict) else None,
                     "n_val": n_img.get("val") if isinstance(n_img, dict) else None,
                     "dice": _dice_ci(per, "dice"), "iou": _dice_ci(per, "iou"),
                     "per_camera": {c: {"dice": v.get("dice_mean"), "n": v.get("n_images")}
                                    for c, v in (t.get("per_camera") or {}).items()},
                     "skipped": m.get("skipped")})
    return {"rows": rows}


def pick_release_vessel(ablation: dict) -> str | None:
    """The vessel model actually released (models/release/release.json) when it exists, else the same rule as
    scripts/export_onnx.py (best infant VALIDATION Dice among the release candidates)."""
    rel = RUNS.parent / "release" / "release.json"
    if rel.exists():
        src = ((load_json(rel).get("components") or {}).get("vessel") or {}).get("source")
        if src:
            from pathlib import Path as _P

            sp = _P(src)
            name = sp.name if sp.suffix != ".pt" else sp.parent.name
            if (RUNS / name / "DONE").exists():
                return name
    return _pick_release_vessel_by_val(ablation)


def _pick_release_vessel_by_val(ablation: dict) -> str | None:
    cands = [r for r in ablation["rows"] if r.get("available") and r["run"].startswith("vessel_")
             and r["run"] != "vessel_adult" and not r.get("skipped")]
    if not cands:
        return None
    # chosen on the infant VALIDATION Dice to avoid selecting on the test set
    def val_dice(name):
        m = load_json(RUNS / name / "metrics.json")
        return ((m.get("val") or {}).get("dice_mean")) or -1.0
    return max(cands, key=lambda r: val_dice(r["run"]))["run"]


def _rows_for_study():
    from ropnet.eval.inference import manifest_rows

    rows = manifest_rows(domain="baby", dataset=["farfum", "czech"])
    return rows[rows.plus_label >= 0].reset_index(drop=True)


def _deep_scores() -> pd.DataFrame:
    frames = []
    for ds in ("farfum", "czech"):
        r = load_run(f"sev_soft_lodo_{ds}")
        if r is None:
            continue
        e = r.preds["external"]
        frames.append(e[e.dataset == ds].assign(deep_source=f"sev_soft_lodo_{ds} (unseen)"))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def cam_vessel_overlap(vessel_idx: pd.DataFrame, n_max: int = 300) -> dict[str, Any]:
    """Share of CAM mass on (dilated) vessel pixels divided by the vessel-area share (1.0 = no preference)."""
    import torch

    from ropnet.eval.inference import load_severity
    from ropnet.preprocess import preprocess_image
    from ropnet.preprocess.augment import to_tensor
    from ropnet.config import ROOT

    from ropnet.eval.runs import release_severity_run

    run_name = release_severity_run()
    main = load_run(run_name)
    if main is None:
        return {}
    test = main.preds["test"]
    ids = set(test[test.dataset.isin(["farfum", "czech"])].image_id)
    sub = vessel_idx[vessel_idx.image_id.isin(ids)].head(n_max)
    if sub.empty:
        return {}
    model, size = load_severity(run_name)
    dev = next(model.parameters()).device
    w_emb = model.embed.weight.detach() if hasattr(model, "embed") else None
    w_plus = model.plus_head.weight.detach()
    v = (w_emb.T @ (w_plus[0] + w_plus[1])) if w_emb is not None else None
    from ropnet.data.manifest import load_manifest

    paths = load_manifest().set_index("image_id").path
    ratios = []
    for r in sub.itertuples():
        res = preprocess_image(str(ROOT / paths[r.image_id]), size=size)
        x = to_tensor(res.image).unsqueeze(0).to(dev)
        with torch.no_grad():
            out = model(x, return_features=True)
        F = out["features"][0].float()
        cam = torch.relu(torch.einsum("c,chw->hw", v.float(), F)).cpu().numpy()
        vmap = cv2.imread(r.prob_path, cv2.IMREAD_GRAYSCALE)
        vm = cv2.resize((vmap > 127).astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
        vm = cv2.dilate(vm, np.ones((5, 5), np.uint8)).astype(bool) & res.fov
        cam_full = cv2.resize(cam, (size, size), interpolation=cv2.INTER_LINEAR) * res.fov
        tot = cam_full.sum()
        if tot <= 0 or vm.sum() == 0:
            continue
        ratios.append((cam_full[vm].sum() / tot) / (vm.sum() / max(1, res.fov.sum())))
    ratios = np.asarray(ratios)
    return {"model": run_name, "n": int(ratios.size),
            "median_enrichment": float(np.median(ratios)) if ratios.size else float("nan"),
            "share_above_1": float((ratios > 1).mean()) if ratios.size else float("nan")}


def external_results() -> dict[str, Any]:
    """Vessel and disc U-Nets on the Macretina external infant test set (never trained on)."""
    from ropnet.eval import external as X

    if not X.available():
        return {}
    return {"external_vessel": {name: {"stage": label, **X.vessel_external(name)}
                                for name, label in VESSEL_STAGES if (RUNS / name / "DONE").exists()},
            "external_disc": X.disc_external("disc")}


def compute(n_boot: int = 1000) -> dict[str, Any]:
    from ropnet.explain.agreement import (compare_with_deep, disagreement_error_analysis,
                                          feature_score_correlations, vessel_only_classifier)
    from ropnet.eval.seg_infer import EXPLAIN_ROOT, compute_features, disc_estimates, predict_seg

    out: dict[str, Any] = {"segmentation_ablation": segmentation_ablation()}
    vrun = pick_release_vessel(out["segmentation_ablation"])
    out["vessel_run"] = vrun
    if vrun is None or not (RUNS / "disc" / "DONE").exists():
        out["missing"] = "vessel and/or disc models not trained yet"
        return out
    rows = _rows_for_study()
    vidx = predict_seg(vrun, rows, EXPLAIN_ROOT / vrun)
    didx = predict_seg("disc", rows, EXPLAIN_ROOT / "disc")
    discs = disc_estimates(didx, int(vidx["size"].iloc[0]))
    feats = compute_features(vidx, discs, factors=(2.0, 2.5, 3.0), cache=EXPLAIN_ROOT / vrun / "features.parquet")
    out["disc_found_rate"] = float(np.mean([d["found"] for d in discs.values()])) if discs else float("nan")
    deep = _deep_scores()
    df = rows[["image_id", "dataset", "camera", "patient_id", "plus_label", "plus_soft", "base_split"]].merge(
        feats, on="image_id")
    df["grader_mean"] = grader_mean(df)
    if len(deep):
        df = df.merge(deep[["image_id", "vsi", "p_normal_cal", "p_preplus_cal", "p_plus_cal"]], on="image_id", how="left")
    df.drop(columns=["plus_soft"]).to_parquet(EXPLAIN_ROOT / "features_table.parquet", index=False)
    studies = {}
    for ds in ("farfum", "czech"):
        d = df[df.dataset == ds].reset_index(drop=True)
        if d.empty:
            continue
        targets = ("vsi", "grader_mean") if ds == "farfum" else ("vsi",)
        corr = feature_score_correlations(d, FEATURES, targets=[t for t in targets if t in d.columns], n_boot=n_boot)
        sens = {}
        for f in (2.0, 2.5, 3.0):
            tgt = "grader_mean" if ds == "farfum" else "vsi"
            feats_f = ("tortuosity_top10", "width_top20_px", "density")
            if all(f"{k}@{f}" in d.columns for k in feats_f) and tgt in d.columns:
                sens[str(f)] = {k: M.spearman(d[f"{k}@{f}"].to_numpy(float), d[tgt].to_numpy(float)) for k in feats_f}
        entry = {"n": int(len(d)), "n_patients": int(d.patient_id.nunique()),
                 "correlations": corr.to_dict(orient="records"), "radius_sensitivity": sens}
        try:
            vo = vessel_only_classifier(d, FEATURES, "plus_label", n_boot=n_boot)
            entry["vessel_only"] = vo["metrics"].to_dict(orient="records")
            if "p_normal_cal" in d.columns:
                cmp_ = compare_with_deep(vo, d.rename(columns={"p_normal_cal": "p_normal", "p_preplus_cal": "p_preplus",
                                                               "p_plus_cal": "p_plus"}), n_boot=n_boot)
                entry["deep_vs_vessel"] = cmp_.to_dict(orient="records")
                oof = vo["oof"]
                score = oof["lgbm_p1"] + 2 * oof["lgbm_p2"] if "lgbm_p2" in oof else oof["lgbm_p1"]
                dd = d.loc[oof.index].assign(vessel_score=score.values)
                pred = dd[["p_normal_cal", "p_preplus_cal", "p_plus_cal"]].to_numpy().argmax(1)
                dd["deep_error"] = (pred != dd.plus_label.to_numpy()).astype(int)
                if dd.deep_error.nunique() == 2:
                    da = disagreement_error_analysis(dd, "vessel_score", "vsi", "deep_error", n_boot=n_boot,
                                                     cross_fit=True)
                    entry["disagreement"] = {k: v for k, v in da.items() if k != "rows"}
        except ValueError as exc:
            entry["vessel_only_error"] = str(exc)
        studies[ds] = entry
    out["studies"] = studies
    # S3 feature agreement per vessel stage (FARFUM-RoP, grader mean)
    stage_agree = []
    farfum_rows = rows[rows.dataset == "farfum"]
    fdisc = {k: v for k, v in discs.items() if k in set(farfum_rows.image_id)}
    for name, label in VESSEL_STAGES:
        if not (RUNS / name / "DONE").exists():
            continue
        idx = predict_seg(name, farfum_rows, EXPLAIN_ROOT / name)
        f2 = compute_features(idx, fdisc, cache=EXPLAIN_ROOT / name / "features_farfum.parquet").merge(farfum_rows[["image_id", "patient_id", "plus_soft"]], on="image_id")
        gm = grader_mean(f2)
        stage_agree.append({"run": name, "stage": label, "n": int(len(f2)),
                            **{k: M.spearman(f2[k], gm) for k in ("tortuosity_top10", "width_top20_px", "density")}})
    out["segmentation_ablation"]["feature_agreement"] = stage_agree
    out.update(external_results())
    out["cam_vessel_overlap"] = cam_vessel_overlap(vidx)
    return out


def render(res: dict) -> list[str]:
    L = report_header("Vessel evidence vs the severity score", "explainability",
                      ["models/runs/vessel_*/metrics.json", "models/runs/disc|ridge/metrics.json",
                       "models/runs/sev_soft_lodo_{farfum,czech}/external_preds.parquet", "reports/explainability.json"])
    seg = res.get("segmentation_ablation", {})
    L += ["## Segmentation-stage ablation (S3) — held-out infant masks (HVDROPDB, 20% hold-out)", ""]
    rows = []
    for r in seg.get("rows", []):
        if not r.get("available"):
            rows.append([r["stage"], r.get("reason", "not trained yet"), "", "", ""])
            continue
        cams = "; ".join(f"{c}: {fmt(v.get('dice'))}" for c, v in (r.get("per_camera") or {}).items())
        rows.append([r["stage"], fmt_ci(r.get("dice")), fmt_ci(r.get("iou")), r.get("n", ""), cams or "n/a"])
    L += [md_table(rows, ["Model", "Dice (95% CI)", "IoU (95% CI)", "Held-out images", "Dice per camera"]), "",
          "HVDROPDB masks are coarse for RetCam images (thick hand-drawn vessels), which caps attainable Dice. The "
          "disc and ridge models are small-data models (" + "; ".join(
              f"{r['stage']}: {r.get('n_train')} training / {r.get('n_val')} validation images"
              for r in seg.get("rows", []) if r.get("available") and r["run"] in ("disc", "ridge")) +
          "), trained at 512 px (the B12 U-Net size is not used for them: about 100 masks per task and the disc is a "
          "single compact blob).", ""]
    if seg.get("feature_agreement"):
        L += ["**Feature agreement per vessel stage** (Spearman with the FARFUM-RoP grader mean, all FARFUM images):", "",
              md_table([[r["stage"], r["n"], fmt(r["tortuosity_top10"]), fmt(r["width_top20_px"]), fmt(r["density"])]
                        for r in seg["feature_agreement"]],
                       ["Vessel model", "Images", "Tortuosity (top-10)", "Width (top-20%)", "Density"]), ""]
    ev = res.get("external_vessel") or {}
    if ev:
        L += ["**External infant vessel test (Macretina, 3nethra Neo, never trained on).** The Macretina masks are thin "
              "traces of selected vessels (partial annotation), so Dice is low by construction; the share of traced "
              "pixels that the model marks as vessel within 2 px is the more meaningful number here.", "",
              md_table([[v["stage"], v.get("n", 0), fmt_ci(v.get("dice")), fmt_ci(v.get("recall_2px"))]
                        for v in ev.values() if v.get("n")],
                       ["Vessel model", "Images", "Dice vs traces", "Traced pixels found (2 px)"]), ""]
    ed = res.get("external_disc") or {}
    if ed.get("n"):
        L += [f"**External optic-disc localisation (Macretina-OD test, {ed['n']} images):** disc found by the U-Net in "
              f"{fmt(ed['found_rate'], pct=True)}; predicted centre inside the annotated box in "
              f"{fmt(ed['centre_in_box_rate'], pct=True)}; median box IoU {fmt(ed['median_iou'])} "
              f"({fmt(ed['iou_ge_0_5_rate'], pct=True)} with IoU >= 0.5).", ""]
    if res.get("missing"):
        L += [f"**Not available yet:** {res['missing']}.", ""]
        return L
    L += [f"Release vessel model (chosen on validation Dice): `{res.get('vessel_run')}`. Disc found by the disc U-Net "
          f"in {fmt(res.get('disc_found_rate'), pct=True)} of study images (otherwise the FOV centre is used).", ""]
    for ds, e in res.get("studies", {}).items():
        L += [f"## {ds}: {e['n']} images, {e['n_patients']} babies", ""]
        rows = [[c["feature"], c["target"], fmt(c["rho"]), f"{fmt(c['ci_low'])}–{fmt(c['ci_high'])}", c["n"]]
                for c in e.get("correlations", [])]
        L += ["Spearman correlations (patient-bootstrap 95% CI). VSI from the leave-one-out model that never saw this "
              "dataset:", "", md_table(rows, ["Feature", "Target", "rho", "95% CI", "n"]), ""]
        if e.get("radius_sensitivity"):
            L += ["ROI radius sensitivity (Spearman with " + ("grader mean" if ds == "farfum" else "VSI") + "):", "",
                  md_table([[f, fmt(v["tortuosity_top10"]), fmt(v["width_top20_px"]), fmt(v["density"])]
                            for f, v in e["radius_sensitivity"].items()],
                           ["Radius × disc diameter", "Tortuosity", "Width", "Density"]), ""]
        if e.get("deep_vs_vessel"):
            rows = []
            for r in e["deep_vs_vessel"]:
                rows.append([r.get("model"), fmt(r.get("auc_plus")), fmt(r.get("auc_preplus_or_worse")), fmt(r.get("qwk")),
                             r.get("n")])
            L += ["Vessel-only classifiers (patient-grouped 5-fold CV) vs the deep model on the same images:", "",
                  md_table(rows, ["Model", "AUC plus", "AUC pre-plus or worse", "QWK", "n"]), ""]
        elif e.get("vessel_only"):
            L += [md_table([[r.get("model"), fmt(r.get("auc_plus")), fmt(r.get("qwk"))] for r in e["vessel_only"]],
                           ["Vessel-only model", "AUC plus", "QWK"]), ""]
        da = e.get("disagreement")
        if da:
            L += [f"Score–vessel disagreement as an error flag: AUC {fmt(da.get('auc_abs_z'))} "
                  f"({fmt(da.get('auc_ci_low'))}–{fmt(da.get('auc_ci_high'))}), {da.get('n_errors')} deep-model errors "
                  f"among {da.get('n')} images; mean |z| errors {fmt(da.get('mean_abs_z_error'))} vs correct "
                  f"{fmt(da.get('mean_abs_z_correct'))}.", ""]
    cam = res.get("cam_vessel_overlap") or {}
    if cam.get("n"):
        L += ["## Heatmap check (secondary evidence)", "",
              f"On {cam['n']} test images, the share of the released severity model's (`{cam.get('model', 'n/a')}`) CAM "
              "mass that falls on (dilated) vessel pixels, "
              f"divided by the vessels' share of the field of view, has a median of {fmt(cam['median_enrichment'])} "
              "(1.0 = no preference for vessels, below 1 = less CAM on vessels than their area would suggest); "
              f"{fmt(cam['share_above_1'], pct=True)} of images exceed 1. The heatmap therefore does not single out "
              "vessels and is shown in the app only as secondary evidence next to the measured vessel features.", ""]
    L += ["## Reading (generated from the values above)", ""]
    studies = res.get("studies", {})
    rhos = [c["rho"] for e in studies.values() for c in e.get("correlations", []) if c.get("rho") is not None]
    if rhos:
        top = max(abs(r) for r in rhos if r == r)
        strength = "weak" if top < 0.3 else ("moderate" if top < 0.5 else "strong")
        L.append(f"- Largest |Spearman rho| between a vessel measurement and the score or the graders: {fmt(top)} ({strength}).")
    for ds, e in studies.items():
        dv = {r.get("model"): r for r in e.get("deep_vs_vessel", [])}
        if "deep" in dv and ("logreg" in dv or "lgbm" in dv):
            best_v = max((dv[m].get("auc_plus") or float("nan")) for m in ("logreg", "lgbm") if m in dv)
            rel = "lower than" if best_v < (dv["deep"].get("auc_plus") or 0) else "not lower than"
            L.append(f"- {ds}: best vessel-only plus AUC {fmt(best_v)} is {rel} the deep model's {fmt(dv['deep'].get('auc_plus'))} "
                     "on the same images.")
        da = e.get("disagreement")
        if da and da.get("auc_abs_z") is not None:
            lo, hi = da.get("auc_ci_low"), da.get("auc_ci_high")
            verdict = ("flags errors better than chance" if lo is not None and lo > 0.5 else
                       "does not flag errors (interval includes or lies below 0.5)")
            L.append(f"- {ds}: score–vessel disagreement {verdict} (AUC {fmt(da['auc_abs_z'])}).")
    fa = (res.get("segmentation_ablation") or {}).get("feature_agreement") or []
    if fa:
        best = max(fa, key=lambda r: r.get("tortuosity_top10") or -1)
        L.append(f"- Feature agreement with the FARFUM-RoP graders is highest for the `{best['stage']}` vessel model "
                 f"(tortuosity rho {fmt(best['tortuosity_top10'])}); the release vessel model `{res.get('vessel_run')}` was "
                 "fixed in advance by validation Dice and was not re-selected on this evaluation.")
    if "czech" in studies:
        L.append("- Czech vessel-only cross-validation has only 3 plus babies, so its fold models are unstable.")
    L.append("")
    L += ["## Limitations", "",
          "- Vessel masks for infants exist only for 100 HVDROPDB images; features on FARFUM/Czech use model "
          "predictions, not manual masks.",
          "- Feature values are in pixels of the 640-px preprocessed image; widths are not converted to micrometres.",
          "- The Czech set has no pre-plus labels and only 3 plus babies.", ""]
    return L


def main(n_boot: int = 1000, render_only: bool = False) -> dict:
    if render_only and (REPORTS / "explainability.json").exists():
        res = load_json(REPORTS / "explainability.json")
        fa = (res.get("segmentation_ablation") or {}).get("feature_agreement")
        res["segmentation_ablation"] = segmentation_ablation()  # cheap: re-read run metrics
        if fa is not None:
            res["segmentation_ablation"]["feature_agreement"] = fa
        res.update(external_results())  # cheap: cached probability maps
        save_json(REPORTS / "explainability.json", M.json_safe(res))
        write_report(REPORTS / "explainability.md", render(res))
        return res
    res = compute(n_boot)
    save_json(REPORTS / "explainability.json", M.json_safe(res))
    write_report(REPORTS / "explainability.md", render(res))
    return res


if __name__ == "__main__":
    main()
