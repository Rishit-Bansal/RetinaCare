"""reports/safety.md — RQ5 / G5 / O5: calibration, quality / unusual-image / bleeding flags and the "not sure" option.

Also writes the safety artefacts of the release bundle (models/release/): ood.json, bleeding.json, policy.json
(quality.json comes from scripts/tune_quality.py). Everything is fitted on TRAIN (OOD Gaussians) or VALIDATION
(thresholds) data; test and external data are only scored.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd

from ropnet.config import RELEASE, REPORTS, ROOT, load_config, load_json, save_json
from ropnet.data.manifest import load_manifest, parse_extra
from ropnet.eval import metrics as M
from ropnet.eval.report_utils import fmt, md_table, report_header, write_report
from ropnet.eval.runs import RESEARCH_HOME, load_run, recipe_sentence, selection_recipe, with_base_split

#: The released severity run (configs/experiments.yaml ``release.severity``): the OOD detector, bleeding probe and
#: decision thresholds written here must match the severity model the app serves.
MAIN = str((load_config(ROOT / "configs" / "experiments.yaml").get("release") or {}).get("severity") or RESEARCH_HOME)


def _quality_one(task: tuple) -> dict:
    image_id, path, th = task
    from ropnet.preprocess import load_image
    from ropnet.safety.quality import quality_check

    try:
        q = quality_check(load_image(path), th)
        return {"image_id": image_id, "quality_ok": bool(q["ok"]), "quality_reasons": "; ".join(q["reasons"]),
                **{f"q_{k}": v for k, v in q.get("scores", {}).items()}}
    except Exception as exc:  # noqa: BLE001
        return {"image_id": image_id, "quality_ok": True, "quality_reasons": f"error: {exc}"}


def quality_table(rows: pd.DataFrame, th: dict) -> pd.DataFrame:
    tasks = [(r.image_id, str(ROOT / r.path), th) for r in rows.itertuples()]
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 4) - 4)) as ex:
        return pd.DataFrame(list(ex.map(_quality_one, tasks, chunksize=32)))


def _ood_classes(df: pd.DataFrame) -> np.ndarray:
    cls = np.where(df.plus_label >= 0, df.plus_label.astype(int),
                   np.where(df.rop_label >= 0, 10 + df.rop_label.astype(int), 20))
    return cls


def _non_fundus_images(n: int = 24) -> list[np.ndarray]:
    from skimage import data as skdata

    from ropnet.safety.degrade import random_texture

    imgs = []
    for name in ("astronaut", "coffee", "chelsea", "rocket", "camera", "coins", "moon", "page", "text", "brick",
                 "grass", "gravel", "hubble_deep_field", "immunohistochemistry", "motorcycle_left", "logo"):
        try:
            im = getattr(skdata, name)()
        except Exception:  # noqa: BLE001 - optional sample data
            continue
        if im.ndim == 2:
            im = np.stack([im] * 3, -1)
        imgs.append(np.ascontiguousarray(im[..., :3]).astype(np.uint8))
    rng = np.random.default_rng(42)
    kinds = ("noise", "stripes", "checker", "blobs")
    while len(imgs) < n:
        imgs.append(random_texture(512, 512, kinds[len(imgs) % len(kinds)], rng))
    return imgs[:n]


def _embed_arrays(run_name: str, images: list[np.ndarray]) -> np.ndarray:
    import torch

    from ropnet.eval.inference import load_severity
    from ropnet.preprocess import preprocess_image
    from ropnet.preprocess.augment import to_tensor

    model, size = load_severity(run_name)
    dev = next(model.parameters()).device
    out = []
    with torch.no_grad():
        for im in images:
            x = to_tensor(preprocess_image(im, size=size).image).unsqueeze(0).to(dev)
            out.append(model(x)["embedding"].float().cpu().numpy()[0])
    return np.stack(out)


def fit_ood(run_name: str, q: float = 95.0) -> tuple[Any, dict[str, np.ndarray], pd.DataFrame]:
    """Fit class-conditional Gaussians on the run's TRAIN-split infant embeddings, threshold on validation."""
    from ropnet.eval.inference import manifest_rows, predict_rows
    from ropnet.safety.ood import MahalanobisOOD

    r = load_run(run_name)
    holdout = set(r.card.get("holdout") or (r.card.get("data") or {}).get("holdout") or [])
    train = manifest_rows(domain="baby", base_split="train")
    train = train[~train.dataset.isin(holdout)]
    train = train[(train.plus_label >= 0) | (train.rop_label >= 0) | (train.stage_label >= 0)]
    held = set(r.preds.get("val", pd.DataFrame()).get("patient_id", [])) | \
        set(r.preds.get("test", pd.DataFrame()).get("patient_id", []))
    assert not (set(train.patient_id) & held), "OOD fit: training patients overlap validation/test patients"
    assert not (set(train.dataset) & holdout), "OOD fit: held-out dataset in the training rows"
    _, emb_train = predict_rows(run_name, train)
    det = MahalanobisOOD().fit(emb_train, _ood_classes(train), fitted_on=f"{run_name} train split ({len(train)} infant images)")
    val_emb = r.embeddings("val")
    det.calibrate(val_emb, q=q)
    embs = {"train": emb_train, "val": val_emb, "test": r.embeddings("test"), "external": r.embeddings("external")}
    return det, embs, train


def visit_key(row: Any) -> str:
    """Screening visit: Czech series, FARFUM-RoP exam; datasets without visit ids use the image itself."""
    e = parse_extra(row.extra) if isinstance(row.extra, str) else {}
    if row.dataset == "czech" and e.get("series") is not None:
        return f"{row.patient_id}/S{e['series']}"
    if row.dataset == "farfum" and e.get("exam"):
        return f"{row.patient_id}/{e['exam']}"
    return str(row.image_id)


def grouped_policy(df: pd.DataFrame, th: dict, level: str) -> dict[str, Any]:
    """Policy at the visit or baby level: the most urgent photo decides (as in the app's screening summary).

    Coverage matches :func:`ropnet.safety.tuning.evaluate_policy`: a unit is covered when its deciding photo has an
    automatic plus decision (REFER_URGENT, REFER_REVIEW or NO_REFERRAL) AND a confident plus output (max calibrated
    probability >= tau_conf). A deciding photo that is referred by the ROP-signs rule although its plus output is not
    confident counts as ``rop_review_plus_uncertain_rate``. Among equally urgent photos the most confident one decides.
    """
    from ropnet.safety.policy import DECISION_PRIORITY, validate_policy
    from ropnet.safety.tuning import KEPT_CODES, decisions_for_frame

    d = df[df.plus_label >= 0].reset_index(drop=True)
    if len(d) == 0:
        return {"n": 0}
    codes = [x["code"] for x in decisions_for_frame(d, th)]
    tau = float(validate_policy(th)["tau_conf"])
    conf = d[["p_normal", "p_preplus", "p_plus"]].to_numpy(np.float64).max(axis=1)
    key = d.apply(visit_key, axis=1) if level == "visit" else d.patient_id
    d = d.assign(code=codes, rank=[DECISION_PRIORITY[c] for c in codes], conf=conf, _k=key.to_numpy())
    deciding = d.sort_values(["rank", "conf"], ascending=False, kind="mergesort").drop_duplicates("_k")
    g = deciding.set_index("_k")[["code", "conf", "dataset"]].join(d.groupby("_k").plus_label.max().rename("label"))
    decided = g.code.isin(KEPT_CODES)
    confident = g.conf >= tau
    auto = decided & confident
    referred = g.code.isin(["REFER_URGENT", "REFER_REVIEW"])
    onward = g.code.isin(["REFER_URGENT", "REFER_REVIEW", "NOT_SURE"])  # RETAKE is not a referral
    gradable = g.code != "RETAKE"
    sick = g.label >= 1
    plus_g = (g.label == 2) & gradable
    out = {"n": int(len(g)), "coverage": float(auto.mean()),
           "rop_review_plus_uncertain_rate": float((decided & ~confident).mean()),
           "referral_rate": float(referred.mean()),
           "not_sure_rate": float((g.code == "NOT_SURE").mean()), "retake_rate": float((g.code == "RETAKE").mean()),
           "n_preplus_or_worse": int(sick.sum()), "n_plus": int((g.label == 2).sum()),
           "serious_errors": int((sick & (g.code == "NO_REFERRAL")).sum()),
           "serious_error_rate": float((sick & (g.code == "NO_REFERRAL")).sum() / max(1, sick.sum())),
           "plus_retake": float((g[g.label == 2].code == "RETAKE").mean()) if (g.label == 2).any() else float("nan"),
           "n_plus_gradable": int(plus_g.sum()),
           "plus_referred_gradable": float(onward[plus_g].mean()) if plus_g.any() else float("nan"),
           "plus_urgent": float((g[g.label == 2].code == "REFER_URGENT").mean()) if (g.label == 2).any() else float("nan")}
    out["per_dataset"] = {ds: {"n": int(len(x)), "serious_errors": int(((x.label >= 1) & (x.code == "NO_REFERRAL")).sum()),
                               "n_preplus_or_worse": int((x.label >= 1).sum()),
                               "referral_rate": float(x.code.isin(["REFER_URGENT", "REFER_REVIEW"]).mean()),
                               "not_sure_rate": float((x.code == "NOT_SURE").mean())}
                          for ds, x in g.groupby("dataset")}
    return out


def _one_copy_mask(df: pd.DataFrame) -> np.ndarray:
    """Boolean mask that keeps one copy of every photograph (``lodo_report._dedupe``: HVDROPDB and Macretina list some
    photographs more than once). It keeps row order, so arrays aligned with ``df`` (embeddings) can use the same mask."""
    from ropnet.eval.lodo_report import _dedupe

    if len(df) == 0:
        return np.ones(0, bool)
    kept = set(_dedupe(df.assign(_row=np.arange(len(df))))._row)
    return np.isin(np.arange(len(df)), list(kept))


def compute(n_boot: int = 1000) -> dict[str, Any]:
    from ropnet.eval.inference import manifest_rows, predict_rows
    from ropnet.safety import bleeding as B
    from ropnet.safety.ood import evaluate_ood
    from ropnet.safety.policy import save_policy
    from ropnet.safety.quality import load_thresholds
    from ropnet.safety.tuning import evaluate_policy, tune_policy

    cfg = load_json(ROOT / "configs" / "safety_eval.json") if (ROOT / "configs" / "safety_eval.json").exists() else {}
    q_ood = float(cfg.get("ood_q", 95.0))
    out: dict[str, Any] = {"missing": []}
    main = load_run(MAIN)
    if main is None:
        out["missing"].append(MAIN)
        return out
    RELEASE.mkdir(parents=True, exist_ok=True)
    # ---------------- quality ----------------
    qpath = RELEASE / "quality.json"
    qth = load_thresholds(qpath if qpath.exists() else None)
    out["quality_thresholds"] = qth
    qt = REPORTS / "quality_tuning.json"
    out["quality_tuning"] = load_json(qt) if qt.exists() else {}
    baby = manifest_rows(domain="baby")
    qtab = quality_table(baby, qth)
    baby = baby.merge(qtab, on="image_id", how="left")
    out["quality_flag_rates"] = {f"{ds}/{cam}": {"n": int(len(g)), "fail_rate": float(1 - g.quality_ok.mean())}
                                 for (ds, cam), g in baby.groupby(["dataset", "camera"])}
    qmap = baby.set_index("image_id").quality_ok
    # synthetic degradations of good marked images
    try:
        from ropnet.preprocess import load_image
        from ropnet.safety.degrade import DEGRADATIONS, apply_degradation
        from ropnet.safety.quality import quality_check

        marks = pd.read_csv(ROOT / "data" / "interim" / "quality_marks.csv")
        good = marks[marks.label == "good"].head(20)
        paths = load_manifest().set_index("image_id").path
        det_rates: dict[str, list] = {}
        for iid in good.image_id:
            img = load_image(str(ROOT / paths[iid]))
            for name in DEGRADATIONS:
                deg, _ = apply_degradation(img, name, -1, 7)
                det_rates.setdefault(name, []).append(0 if quality_check(deg, qth)["ok"] else 1)
        out["synthetic_detection"] = {k: {"n": len(v), "detected": float(np.mean(v))} for k, v in det_rates.items()}
    except Exception as exc:  # noqa: BLE001
        out["synthetic_detection_error"] = str(exc)
    # ---------------- OOD ----------------
    det, embs, _ = fit_ood(MAIN, q=q_ood)
    det.save(RELEASE / "ood.json")
    test = main.preds["test"]
    # "Home test" = the test split of the datasets the model was trained on. Newer runs also score the Macretina
    # test-only set with their test split; it is never trained on and is reported separately (reports/lodo_results.md).
    trained_on = set(((main.metrics or {}).get("n_images") or {}).get("train") or {})
    home = test.dataset.isin(trained_on).to_numpy() if trained_on else np.ones(len(test), bool)
    test = test[home].reset_index(drop=True)
    embs["test"] = embs["test"][home]
    # every test rate counts each photograph once (HVDROPDB repeats photographs across its annotation sub-sets);
    # the thresholds below are still tuned on the validation rows as released
    one = _one_copy_mask(test)
    out["test_rows_before_dedupe"] = int(len(test))
    test = test[one].reset_index(drop=True)
    embs["test"] = embs["test"][one]
    in_d = det.distance(embs["test"])
    sets: dict[str, np.ndarray] = {}
    adult = manifest_rows(domain="adult")
    adult_names = {"fives": "FIVES", "hrf": "HRF", "drive": "DRIVE", "stare": "STARE", "chase": "CHASE", "aptos": "APTOS"}
    adult_label = "adult fundus (" + ", ".join(adult_names.get(d, d) for d in sorted(adult.dataset.unique())) + ")"
    _, sets[adult_label] = predict_rows(MAIN, adult)
    out["adult_ood_datasets"] = sorted(adult.dataset.unique().tolist())
    sets["non-fundus images"] = _embed_arrays(MAIN, _non_fundus_images())
    ext_flags = test.extra.map(lambda e: parse_extra(e).get("rare_non_rop", False))
    rare_idx = np.where(ext_flags.to_numpy(bool))[0]
    if rare_idx.size:
        sets["rare Czech non-ROP findings (test split)"] = embs["test"][rare_idx]
    hem_idx = np.where((test.bleeding_label == 1).to_numpy())[0]
    if hem_idx.size:
        sets["Czech haemorrhage (test split)"] = embs["test"][hem_idx]
    keep_in = np.setdiff1d(np.arange(len(test)), np.concatenate([rare_idx, hem_idx]))
    out["ood_rare_lodo"] = {}
    if load_run("sev_soft_lodo_czech") is not None:
        det_c, embs_c, _ = fit_ood("sev_soft_lodo_czech", q=q_ood)
        rc = load_run("sev_soft_lodo_czech")
        ext = rc.preds["external"]
        rare_c = ext.extra.map(lambda e: parse_extra(e).get("rare_non_rop", False)).to_numpy(bool)
        phys_c = ext.extra.map(lambda e: parse_extra(e).get("dg") == 0).to_numpy(bool)
        if rare_c.any() and phys_c.any():
            out["ood_rare_lodo"] = {
                "model": "sev_soft_lodo_czech (never trained on Czech)",
                "rare_vs_physiological": evaluate_ood(det_c.distance(embs_c["external"][phys_c]),
                                                      det_c.distance(embs_c["external"][rare_c]), det_c.threshold),
                "n_rare_babies": int(ext[rare_c].patient_id.nunique())}
    out["ood"] = {"threshold": float(det.threshold), "q": q_ood, "n_train": int(len(embs["train"])),
                  "sets": {k: evaluate_ood(in_d[keep_in], det.distance(v), det.threshold) for k, v in sets.items()},
                  "test_flag_rate": float((in_d[keep_in] > det.threshold).mean()),
                  "n_reference": int(keep_in.size)}
    # ---------------- bleeding ----------------
    man = load_manifest()
    avail, reason, n_pos = B.decide_bleeding_availability(man[man.dataset == "czech"])
    out["bleeding"] = {"available": avail, "reason": reason, "n_pos_babies": n_pos}
    try:
        val, tst = main.preds["val"], test  # the home test rows (aligned with embs["test"])
        trn_rows = manifest_rows(domain="baby", base_split="train", dataset="czech")
        trn_rows = trn_rows[trn_rows.bleeding_label >= 0]
        _, trn_emb = predict_rows(MAIN, trn_rows)
        probe = B.BleedingProbe(in_dim=trn_emb.shape[1]).fit(trn_emb, trn_rows.bleeding_label.to_numpy(),
                                                             groups=trn_rows.patient_id.to_numpy())
        sel = (tst.dataset == "czech") & (tst.bleeding_label >= 0)
        p = probe.predict_proba(embs["test"][sel.to_numpy()])
        out["bleeding"]["exploratory_test_auc"] = M.auc(tst.loc[sel, "bleeding_label"].to_numpy(), p)
        out["bleeding"]["exploratory_n_test"] = int(sel.sum())
        del val
    except Exception as exc:  # noqa: BLE001
        out["bleeding"]["exploratory_error"] = str(exc)
    if avail:
        probe.save(RELEASE / "bleeding.json", available=True, reason=reason)
    else:
        B.save_unavailable(RELEASE / "bleeding.json", reason=reason, n_pos_babies=n_pos)
    # ---------------- calibration per dataset ----------------
    cal = {}
    for ds, g in test.groupby("dataset"):
        g = g[g.plus_label >= 0]
        if len(g) == 0:
            continue
        y = g.plus_label.to_numpy(int)
        cal[f"{ds} (test, home)"] = {"n": int(len(g)), "ece_raw": M.ece(g[["p_normal", "p_preplus", "p_plus"]].to_numpy(), y)["ece"],
                                     "ece_cal": M.ece(g[["p_normal_cal", "p_preplus_cal", "p_plus_cal"]].to_numpy(), y)["ece"]}
    for ds in ("farfum", "czech"):
        r = load_run(f"sev_soft_lodo_{ds}")
        if r is None:
            continue
        g = r.preds["external"]
        g = g[(g.dataset == ds) & (g.plus_label >= 0)]
        y = g.plus_label.to_numpy(int)
        cal[f"{ds} (unseen, LODO)"] = {"n": int(len(g)), "ece_raw": M.ece(g[["p_normal", "p_preplus", "p_plus"]].to_numpy(), y)["ece"],
                                       "ece_cal": M.ece(g[["p_normal_cal", "p_preplus_cal", "p_plus_cal"]].to_numpy(), y)["ece"],
                                       "temperature": r.temperature}
        rel = M.ece(g[["p_normal_cal", "p_preplus_cal", "p_plus_cal"]].to_numpy(), y)
        cal[f"{ds} (unseen, LODO)"]["reliability"] = {k: rel[k] for k in rel if k != "ece"} if isinstance(rel, dict) else {}
    out["calibration"] = cal
    out["temperature"] = main.temperature
    # ---------------- decision policy ----------------
    def frame(df: pd.DataFrame, emb: np.ndarray, detector) -> pd.DataFrame:
        f = df.drop(columns=["p_normal", "p_preplus", "p_plus"]).rename(
            columns={"p_normal_cal": "p_normal", "p_preplus_cal": "p_preplus", "p_plus_cal": "p_plus"})
        f["ood_flag"] = detector.distance(emb) > detector.threshold
        f["quality_ok"] = f.image_id.map(qmap).fillna(True).astype(bool)
        return f

    val_f = frame(main.preds["val"], embs["val"], det).assign(split="val")
    tuned = tune_policy(val_f, target_plus_sensitivity=float(cfg.get("target_plus_sensitivity", 0.95)),
                        target_rop_sensitivity=float(cfg.get("target_rop_sensitivity", 0.95)),
                        tuned_on=f"{MAIN} validation split ({len(val_f)} images)")
    th = tuned["thresholds"]
    save_policy(RELEASE / "policy.json", th)
    test_f = frame(test, embs["test"], det)
    no_ns = dict(th, tau_conf=0.0)
    test_no_ood = test_f.assign(ood_flag=False)
    out["policy"] = {"thresholds": th, "validation": tuned["operating_point"], "steps": tuned.get("steps"),
                     "test_with_not_sure": evaluate_policy(test_f, th),
                     "test_without_not_sure": evaluate_policy(test_no_ood, no_ns)}
    out["policy"]["grouped"] = {
        lvl: {"with_not_sure": grouped_policy(test_f, th, lvl),
              "without_not_sure": grouped_policy(test_no_ood, no_ns, lvl)} for lvl in ("visit", "baby")}
    czech_plus = test_f[(test_f.dataset == "czech") & (test_f.plus_label == 2)]
    out["policy"]["czech_test_plus_babies"] = sorted(czech_plus.patient_id.unique().tolist())
    ext_eval = {}
    for ds in ("farfum", "czech", "hvdropdb", "szeh"):
        r = load_run(f"sev_soft_lodo_{ds}")
        if r is None:
            continue
        d2, e2, _ = fit_ood(r.name, q=q_ood)
        vf = frame(r.preds["val"], e2["val"], d2).assign(split="val")
        th2 = tune_policy(vf, target_plus_sensitivity=float(cfg.get("target_plus_sensitivity", 0.95)),
                          target_rop_sensitivity=float(cfg.get("target_rop_sensitivity", 0.95)),
                          tuned_on=f"{r.name} validation")["thresholds"]
        ef = frame(r.preds["external"], e2["external"], d2)
        ef = ef[ef.dataset == ds]
        ef = ef[_one_copy_mask(ef)]
        ext_eval[ds] = {"with_not_sure": evaluate_policy(ef, th2)["overall"],
                        "without_not_sure": evaluate_policy(ef.assign(ood_flag=False), dict(th2, tau_conf=0.0))["overall"],
                        "ood_flag_rate": float(ef.ood_flag.mean()), "thresholds": th2}
    out["policy"]["external"] = ext_eval
    out["policy"]["external_selection"] = selection_recipe([f"sev_soft_lodo_{ds}" for ds in ext_eval])
    out["policy"]["macretina"] = macretina_policy(frame, det, th, main.temperature)
    _refresh_release_hashes(["ood.json", "bleeding.json", "policy.json", "quality.json", "calibration.json"])
    return out


def macretina_policy(frame, det, th: dict, temperature: float) -> dict[str, Any]:
    """Release policy on the second Indian test set (Macretina-Ridge, never trained on): decision mix by ROP label.

    The policy is driven by plus-disease probabilities, and Macretina only labels ridge presence (ROP vs no ROP), so this
    is a descriptive check of how often the flags fire on a new Indian camera population, not a sensitivity target."""
    from ropnet.eval import external as X
    from ropnet.eval.inference import manifest_rows, predict_rows
    from ropnet.eval.runs import calibrate
    from ropnet.safety.tuning import decisions_for_frame

    if not X.available():
        return {}
    rows = manifest_rows(dataset="macretina", subset="ridge_cls")
    pred, emb = predict_rows(MAIN, rows)
    f = frame(calibrate(pred, temperature), emb, det)
    n_rows = int(len(f))
    f = f[_one_copy_mask(f)].reset_index(drop=True)  # 10 Macretina photographs are listed twice: count them once
    f["code"] = [x["code"] for x in decisions_for_frame(f, th)]
    out: dict[str, Any] = {"n": int(len(f)), "n_rows": n_rows, "ood_flag_rate": float(f.ood_flag.mean()),
                           "quality_fail_rate": float((~f.quality_ok).mean())}
    for name, g in (("rop", f[f.rop_label == 1]), ("no_rop", f[f.rop_label == 0])):
        mix = g.code.value_counts(normalize=True)
        out[name] = {"n": int(len(g)), **{c: float(mix.get(c, 0.0)) for c in
                                         ("REFER_URGENT", "REFER_REVIEW", "NOT_SURE", "RETAKE", "NO_REFERRAL")},
                     "onward": float(g.code.isin(["REFER_URGENT", "REFER_REVIEW", "NOT_SURE"]).mean())}
    return out


def _refresh_release_hashes(names: list[str]) -> None:
    """Keep models/release/release.json hashes in sync with safety files rewritten after export (the service refuses
    files whose SHA-256 does not match)."""
    from ropnet.train.export import sha256_file

    rel_p = RELEASE / "release.json"
    if not rel_p.exists():
        return
    rel = load_json(rel_p)
    files = rel.setdefault("files", {})
    for n in names:
        f = RELEASE / n
        if f.exists():
            files[n] = {"sha256": sha256_file(f), "bytes": f.stat().st_size}
    save_json(rel_p, rel)


def render(res: dict) -> list[str]:
    L = report_header("Safety layer: calibration, flags and the 'not sure' option", "safety",
                      ["models/release/{quality,ood,bleeding,policy}.json", "reports/quality_tuning.json",
                       f"models/runs/{MAIN}/*_preds.parquet", "models/runs/sev_soft_lodo_*/external_preds.parquet",
                       "reports/safety.json"])
    if res.get("missing"):
        L += [f"**Not available yet:** {', '.join(res['missing'])}.", ""]
        return L
    qt = res.get("quality_tuning") or {}
    th = res.get("quality_thresholds") or {}
    L += ["## Image quality check", "",
          f"Thresholds ({th.get('tuned_on', 'provisional defaults')}): " +
          ", ".join(f"{k} {fmt(v)}" for k, v in th.items() if isinstance(v, (int, float)) and not isinstance(v, bool)), ""]
    if qt:
        rules = qt.get("rules") or qt.get("per_rule") or {}
        rows = [[k, v.get("n_pos", ""), fmt(v.get("sensitivity")), fmt(v.get("specificity")), fmt(v.get("threshold"))]
                for k, v in rules.items() if isinstance(v, dict)]
        if rows:
            L += ["Tuning on the 100 marked images (marks are AI visual review pending human verification):", "",
                  md_table(rows, ["Rule", "Marked failures", "Sensitivity", "Specificity", "Threshold"]), ""]
        ov = qt.get("overall") or {}
        if ov:
            L += [f"Overall on the marked set: balanced accuracy {fmt(ov.get('balanced_accuracy'))}, sensitivity "
                  f"{fmt(ov.get('sensitivity'))}, specificity {fmt(ov.get('specificity'))}.", ""]
    gf = qt.get("graded_floor") or th.get("graded_floor") or {}
    if gf.get("applied"):
        keys = [k for k in ("blur_min", "brightness_min", "brightness_max", "glare_max") if k in (gf.get("after") or {})]
        fb, fa = gf.get("fail_rate_before") or {}, gf.get("fail_rate_after") or {}
        n_cam = gf.get("per_camera_sample")
        L += ["**Graded-photo floor.** Every infant photo in these datasets was graded by specialists, so it was "
              "gradable. After tuning on the marked images, the blur, dark, bright and glare thresholds were relaxed "
              f"(never tightened) so that each rule on its own fails at most {fmt(gf.get('rate'), pct=True)} of the "
              "expert-graded TRAIN/VALIDATION photos of every dataset and camera"
              + (f" (a sample of up to {n_cam} photos per camera)" if n_cam else "") + "; test photos were never read.",
              "", md_table([[k, fmt((gf.get("before") or {}).get(k)), fmt(gf["after"][k])] for k in keys],
                           ["Threshold", "Tuned on the marked images", "After the floor (deployed)"]), "",
              md_table([[grp, fmt(fb.get(grp), pct=True) if fb else "n/a", fmt(v, pct=True)] for grp, v in fa.items()],
                       ["Dataset/camera (train/val sample)", "Fail rate before", "Fail rate after"]), "",
              "Fail rates count a photo failing any rule, so they can exceed the per-rule floor."]
        ma = gf.get("metrics_on_marked_after") or {}
        mb = th.get("metrics_on_marked") or {}
        if ma:
            L += [f"On the marked images, the deployed thresholds give sensitivity {fmt(ma.get('sensitivity'))}, "
                  f"specificity {fmt(ma.get('specificity'))} and balanced accuracy {fmt(ma.get('balanced_accuracy'))}"
                  + (f" (before the floor: {fmt(mb.get('sensitivity'))}, {fmt(mb.get('specificity'))} and "
                     f"{fmt(mb.get('balanced_accuracy'))})." if mb else ".")]
        L += [""]
    if res.get("synthetic_detection"):
        L += ["Synthetic degradations of good images flagged by the rules:", "",
              md_table([[k, v["n"], fmt(v["detected"], pct=True)] for k, v in res["synthetic_detection"].items()],
                       ["Degradation", "Images", "Flagged"]), ""]
    L += ["Share of images failing the quality check, per dataset and camera:", "",
          md_table([[k, v["n"], fmt(v["fail_rate"], pct=True)] for k, v in res.get("quality_flag_rates", {}).items()],
                   ["Dataset/camera", "Images", "Fail rate"]), ""]
    o = res.get("ood", {})
    L += ["## Unusual-image (OOD) flag", "",
          f"Mahalanobis distance of the 256-d embedding to class-conditional Gaussians (shared shrinkage covariance) "
          f"fitted on {o.get('n_train')} infant training images; threshold = {fmt(o.get('q'), 0)}th percentile of "
          f"validation distances ({fmt(o.get('threshold'))}). Flag rate on the {o.get('n_reference', '')} in-distribution "
          f"reference test images (haemorrhage and rare findings excluded): {fmt(o.get('test_flag_rate'), pct=True)}.", "",
          md_table([[k, v["n_ood"], fmt(v["auroc"]), fmt(v["fpr_at_95_tpr"]), fmt(v["ood_flag_rate"], pct=True)]
                    for k, v in o.get("sets", {}).items()],
                   ["OOD set", "Images", "AUROC vs infant test", "FPR @95% TPR", "Flagged at deployed threshold"]), "",
          ("APTOS 2019 adult images are part of the adult OOD set." if "aptos" in (res.get("adult_ood_datasets") or [])
           else "APTOS was unavailable (manual step H2); the adult set uses the other adult datasets instead."), ""]
    rl = res.get("ood_rare_lodo") or {}
    if rl.get("rare_vs_physiological"):
        e = rl["rare_vs_physiological"]
        L += [f"Rare Czech non-ROP findings (hamartoma, optic nerve hypoplasia, toxoplasmosis; {rl['n_rare_babies']} babies) "
              f"scored by the detector of the model that never saw the Czech set ({e['n_ood']} rare vs {e['n_in']} "
              f"physiological images): AUROC {fmt(e['auroc'])}, flagged {fmt(e['ood_flag_rate'], pct=True)} vs "
              f"{fmt(e['in_flag_rate'], pct=True)} of physiological images.", ""]
    b = res.get("bleeding", {})
    L += ["## Bleeding", "", f"- {b.get('reason')}",
          f"- Exploratory probe (not deployed) on Czech test images: AUC {fmt(b.get('exploratory_test_auc'))} "
          f"(n = {b.get('exploratory_n_test', 'n/a')}).", "- In the app, `bleeding.available = false`; haemorrhage images "
          "are covered by the unusual-image flag (see the OOD table row for Czech haemorrhage).", ""]
    hem = (o.get("sets") or {}).get("Czech haemorrhage (test split)")
    if hem:
        weak = (hem.get("auroc") or 0) < 0.7
        L += [f"- Finding: the unusual-image flag caught {fmt(hem['ood_flag_rate'], pct=True)} of haemorrhage test images "
              f"(AUROC {fmt(hem['auroc'])}). " + (
                  "Haemorrhage babies are part of the infant training distribution, so the fallback the spec prescribes "
                  "for few positive babies does not detect bleeding here; this is reported as a negative result, and a "
                  "dedicated probe would need more positive babies before deployment." if weak else
                  "The fallback separates haemorrhage images from other infant images to this extent."), ""]
    L += ["## Calibration per dataset (each model's temperature was fitted on its own validation split only)", "",
          md_table([[k, v["n"], fmt(v.get("temperature", res.get("temperature"))), fmt(v["ece_raw"]), fmt(v["ece_cal"])]
                    for k, v in res.get("calibration", {}).items()],
                   ["Dataset (model)", "Images", "T", "ECE raw", "ECE calibrated"]), ""]
    p = res.get("policy", {})
    if p:
        th = p["thresholds"]
        L += ["## Decision policy (RQ5)", "",
              "Thresholds set on the validation split only (targets: plus sensitivity ≥ 95%; ROP-signs rule ≥ 95% of "
              "photos with ROP referred): " +
              ", ".join(f"{k} = {fmt(v)}" for k, v in th.items() if isinstance(v, (int, float)) and not isinstance(v, bool)), ""]
        def row(name, m):
            return [name, fmt(m.get("coverage"), pct=True), fmt(m.get("rop_review_plus_uncertain_rate"), pct=True),
                    fmt(m.get("referral_rate"), pct=True),
                    fmt(m.get("not_sure_rate"), pct=True), fmt(m.get("kept_error_rate"), pct=True),
                    fmt(m.get("serious_error_rate"), pct=True), m.get("serious_errors", ""),
                    fmt(m.get("plus_referred_gradable")), fmt(m.get("plus_sensitivity_urgent")),
                    fmt(m.get("plus_retake_rate")), fmt(m.get("ece"))]
        head = ["Setting", "Coverage", "ROP review, plus uncertain", "Referral rate", "Not sure", "Error among kept",
                "Serious errors", "Serious (count)", "Plus referred (gradable)", "Plus urgent", "Plus retake", "ECE"]
        i_plus = head.index("Plus referred (gradable)")
        cov_note = ("*Coverage* = share of photos with an automatic plus decision: the decision is REFER_URGENT, "
                    "REFER_REVIEW or NO_REFERRAL **and** the plus output is confident (max calibrated probability ≥ "
                    f"tau_conf = {fmt(th.get('tau_conf'))}). *ROP review, plus uncertain* = referred by the ROP-signs rule "
                    "although the plus output was not confident; these photos are referred but not counted as covered, "
                    "and 'Error among kept' is computed on covered photos only. Without NOT_SURE, tau_conf = 0, so every "
                    "referral or no-referral counts as covered.")
        e2e = (p.get("steps") or {}).get("end_to_end") or {}
        tgt = th.get("target_plus_sensitivity")
        L += [f"**Target:** at least {fmt(tgt, pct=True)} of gradable plus images (photo not sent back for a retake) "
              "must end in a refer decision (urgent, review or not sure). The tuner checks this on the validation split "
              f"with the full rule order (end-to-end step: {e2e.get('status', 'n/a')}; achieved "
              f"{fmt(e2e.get('plus_referred_gradable'), pct=True)} on validation). 'Plus urgent' is the stricter share "
              "routed to REFER_URGENT; 'Plus retake' is the share of plus photos rejected for quality.", ""]
        rows = [row("Validation (tuning split)", (p.get("validation") or {}).get("overall") or {}),
                row("Home test — with NOT_SURE", p["test_with_not_sure"]["overall"]),
                row("Home test — without NOT_SURE", p["test_without_not_sure"]["overall"])]
        for ds, e in p.get("external", {}).items():
            rows.append(row(f"Unseen {ds} — with NOT_SURE", e["with_not_sure"]))
            rows.append(row(f"Unseen {ds} — without NOT_SURE", e["without_not_sure"]))
        missed = [r[0] for r in rows[1:] if r[i_plus] != "n/a" and tgt is not None and float(r[i_plus]) < float(tgt)]
        L += [md_table(rows, head), "", cov_note, "",
              "*Serious error* = a pre-plus or plus image sent to NO_REFERRAL. *Without NOT_SURE* removes the OOD and "
              "confidence rules (tau_conf = 0) while keeping the same referral thresholds. Plus and pre-plus labels "
              "exist only in FARFUM-RoP and Czech, so serious-error rates on HVDROPDB and SZEH are not defined.", "",
              "Test and unseen-data rows count each photograph once (HVDROPDB repeats some photographs across its "
              "annotation sub-sets"
              + (f"; the home test split has {res['test_rows_before_dedupe']} rows before this" if
                 res.get("test_rows_before_dedupe") else "") + "). The thresholds were tuned on the validation rows "
              "as released, so the validation row is the tuner's own record.", ""]
        if p.get("external"):
            L += [f"*Unseen <dataset>* rows are not the released model `{MAIN}`: each scores the leave-one-dataset-out "
                  "research model `sev_soft_lodo_<dataset>` (EfficientNet-B3) on the dataset it never saw, with its "
                  "own OOD detector and its own policy thresholds tuned by the same procedure and targets on that "
                  "model's validation split (the thresholds are in reports/safety.json under policy.external). They "
                  "show how the policy behaves on an unseen dataset, not the released model's own unseen-data "
                  "performance. " + recipe_sentence(p.get("external_selection") or {},
                                                    "these leave-one-dataset-out runs"), ""]
        if missed:
            L += [f"The {fmt(tgt, pct=True)} target was met on validation but **not** in: {'; '.join(missed)}.", ""]
        gp = p.get("grouped") or {}
        if gp:
            def grow(name, m):
                return [name, m.get("n"), fmt(m.get("coverage"), pct=True),
                        fmt(m.get("rop_review_plus_uncertain_rate"), pct=True), fmt(m.get("referral_rate"), pct=True),
                        fmt(m.get("not_sure_rate"), pct=True), fmt(m.get("retake_rate"), pct=True),
                        f"{m.get('serious_errors')} / {m.get('n_preplus_or_worse')}",
                        fmt(m.get("plus_referred_gradable")), fmt(m.get("plus_urgent")), fmt(m.get("plus_retake"))]
            rows = []
            for lvl, e in gp.items():
                rows.append(grow(f"{lvl} — with NOT_SURE", e["with_not_sure"]))
                rows.append(grow(f"{lvl} — without NOT_SURE", e["without_not_sure"]))
            L += ["**Per visit and per baby** (home test split, FARFUM-RoP + Czech; the most urgent photo decides, as in the "
                  "app's screening summary):", "",
                  md_table(rows, ["Level", "Units", "Coverage", "ROP review, plus uncertain", "Referral rate",
                                  "Not sure", "Retake", "Serious errors / pre-plus-or-worse", "Plus referred (gradable)",
                                  "Plus urgent", "Plus retake"]), "",
                  "Coverage per visit or baby is judged on the deciding photo (the most urgent one; among equally "
                  "urgent photos, the most confident): covered when it is REFER_URGENT, REFER_REVIEW or NO_REFERRAL "
                  "with a confident plus output, as for single photos above.", ""]
        if p.get("czech_test_plus_babies"):
            L += [f"Caveat: all Czech plus images in the test split come from {len(p['czech_test_plus_babies'])} baby "
                  f"({', '.join(p['czech_test_plus_babies'])}), an aggressive-ROP case with very hazy photos, so Czech plus "
                  "sensitivity on the test split is effectively measured on one baby.", ""]
        per = p["test_with_not_sure"].get("per_dataset", {})
        if per:
            L += ["Home test, per dataset (with NOT_SURE):", "",
                  md_table([row(k, v) for k, v in per.items()], ["Dataset"] + head[1:]), ""]
        rop_step = (p.get("steps") or {}).get("rop_signs") or {}
        if rop_step:
            def rrow(name, m):
                return [name, m.get("n_rop", 0), fmt(m.get("rop_referred_gradable"), pct=True), m.get("n_no_rop", 0),
                        fmt(m.get("no_rop_sent_onward_gradable"), pct=True)]
            rrows = [rrow("Validation (tuning split)", (p.get("validation") or {}).get("overall") or {}),
                     rrow("Home test", p["test_with_not_sure"]["overall"])]
            rrows += [rrow(f"Home test — {k}", v) for k, v in (p["test_with_not_sure"].get("per_dataset") or {}).items()
                      if v.get("n_rop")]
            rrows += [rrow(f"Unseen {ds} (its own LODO model)", e["with_not_sure"]) for ds, e in p.get("external", {}).items()
                      if (e.get("with_not_sure") or {}).get("n_rop")]
            L += ["**ROP-signs rule** (added 2026-10-29 at the project owner's request): photos whose ROP-signs "
                  f"probability is at least t_rop = {fmt(th.get('t_rop'))} go to REFER_REVIEW even without plus signs, so "
                  "stage 1-3 ROP is no longer sent home. t_rop is the largest threshold that sends at least "
                  f"{fmt(th.get('target_rop_sensitivity'), pct=True)} of gradable validation photos with ROP onward with "
                  f"the full rule order (tuner: {rop_step.get('status')}; "
                  f"{fmt(rop_step.get('rop_referred_gradable'), pct=True)} on validation). The cost is the share of "
                  "photos without ROP that are sent onward (last column).", "",
                  md_table(rrows, ["Setting", "Photos with ROP", "ROP referred (gradable)", "Photos without ROP",
                                   "No-ROP sent onward (gradable)"]), ""]
        mac = p.get("macretina") or {}
        if mac.get("n"):
            codes = ("REFER_URGENT", "REFER_REVIEW", "NOT_SURE", "RETAKE", "NO_REFERRAL")
            L += ["**Second Indian test set (Macretina-Ridge, 3nethra Neo; never used for training, tuning or "
                  f"thresholds), release policy unchanged:** {mac['n']} unique photographs"
                  + (f" ({mac['n_rows']} files; 10 photographs are listed twice in the public release)"
                     if mac.get("n_rows") and mac["n_rows"] != mac["n"] else "") + "; unusual-image flag on "
                  f"{fmt(mac['ood_flag_rate'], pct=True)}, quality failure on {fmt(mac['quality_fail_rate'], pct=True)}.", "",
                  md_table([[lab, (mac.get(k) or {}).get("n", 0)] + [fmt((mac.get(k) or {}).get(c), pct=True) for c in codes]
                            + [fmt((mac.get(k) or {}).get("onward"), pct=True)]
                            for k, lab in (("rop", "ROP (ridge present)"), ("no_rop", "No ROP"))],
                           ["Macretina label", "Images", *codes, "Referred or not sure"]), "",
                  "Macretina labels ridge presence only (no plus labels), so this table shows how the release policy, "
                  "including the ROP-signs rule, behaves on a new Indian population that no model or threshold ever "
                  f"saw: {fmt((mac.get('rop') or {}).get('onward'), pct=True)} of ridge-positive photos are referred or "
                  f"'not sure', and {fmt((mac.get('no_rop') or {}).get('onward'), pct=True)} of photos without a ridge are "
                  f"sent onward; {fmt((mac.get('rop') or {}).get('NO_REFERRAL'), pct=True)} of ridge-positive photos still "
                  "leave as NO_REFERRAL.", ""]
    return L


def main(n_boot: int = 1000) -> dict:
    res = compute(n_boot)
    save_json(REPORTS / "safety.json", M.json_safe(res))
    write_report(REPORTS / "safety.md", render(res))
    return res


if __name__ == "__main__":
    main()
