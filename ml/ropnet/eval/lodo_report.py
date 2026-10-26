"""reports/lodo_results.md — RQ2 / G2: performance on unseen datasets and cameras, and which fixes reduce the drop.

Design (CLAUDE.md B3, B6):
* **Home** = the main model (sev_soft_s42) trained on the TRAIN split of every dataset, scored on dataset D's TEST split.
* **Unseen** = the LODO model sev_soft_lodo_D that never saw D, scored on the *same* D test images (fair drop) and
  on *all* of D.
* Per camera: RetCam vs Neo (HVDROPDB) and the three Czech cameras.
* Fixes compared on unseen data: multi-source training (LODO) vs a single-source model (FARFUM only),
  temperature recalibration (validation T) vs raw probabilities, and horizontal-flip test-time augmentation.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ropnet.config import REPORTS, RUNS, save_json
from ropnet.data.splits import LODO_TASKS
from ropnet.eval import metrics as M
from ropnet.eval.report_utils import fmt, fmt_ci, md_table, report_header, write_report
from ropnet.eval.runs import calibrate, load_run, with_base_split
from ropnet.eval.task_metrics import plus_task, rop_task, stage_task

TASK_FN = {"plus": plus_task, "rop": rop_task, "stage": stage_task}
KEY = {"plus": ("auc_plus", "AUC plus vs rest"), "rop": ("auc", "AUC ROP vs normal"), "stage": ("qwk", "Stage QWK")}
CAMERAS = {"czech": ["retcam3", "phoenix_icon", "retcam_envision"], "hvdropdb": ["retcam", "neo"]}


def _key_ci(res: dict, task: str) -> dict | None:
    k = KEY[task][0]
    if not res or res.get("n", 0) == 0:
        return None
    ci = res.get("ci", {}).get(k)
    return ci if ci else {"point": res.get(k)}


def _drop(home: dict | None, unseen: dict | None) -> float:
    if not home or not unseen:
        return float("nan")
    try:
        return float(home["point"]) - float(unseen["point"])
    except (TypeError, KeyError):
        return float("nan")


def _dedupe(df: pd.DataFrame) -> pd.DataFrame:
    """HVDROPDB reuses one photograph in several annotation sub-sets: count each photograph once per task and drop
    photographs whose copies carry conflicting ROP labels (final audit). Other datasets are returned unchanged."""
    if len(df) == 0 or "hvdropdb" not in set(df.dataset):
        return df
    if "md5" not in df.columns:
        from ropnet.data.manifest import load_manifest

        df = df.merge(load_manifest()[["image_id", "md5"]], on="image_id", how="left")
    hv = df[df.dataset == "hvdropdb"]
    lab = hv[hv.rop_label >= 0]
    conflict = lab.groupby("md5").rop_label.nunique()
    bad = set(conflict[conflict > 1].index)
    hv = hv[~hv.md5.isin(bad)].sort_values("rop_label", ascending=False).drop_duplicates("md5")
    return pd.concat([df[df.dataset != "hvdropdb"], hv], ignore_index=True)


def compute(n_boot: int = 1000, tta: bool = False) -> dict[str, Any]:
    home = load_run("sev_soft_s42")
    out: dict[str, Any] = {"home_run": "sev_soft_s42", "tasks": {}, "cameras": {}, "fixes": {}, "missing": []}
    if home is None:
        out["missing"].append("sev_soft_s42")
        return out
    home_test = _dedupe(home.preds.get("test", pd.DataFrame()))
    lodo_runs = {}
    for ds in sorted({d for v in LODO_TASKS.values() for d in v}):
        r = load_run(f"sev_soft_lodo_{ds}")
        if r is None:
            out["missing"].append(f"sev_soft_lodo_{ds}")
        lodo_runs[ds] = r
    for task, datasets in LODO_TASKS.items():
        fn = TASK_FN[task]
        rows = {}
        for ds in datasets:
            h = fn(home_test[home_test.dataset == ds], n_boot)
            r = lodo_runs.get(ds)
            ext = r.preds.get("external", pd.DataFrame()) if r else pd.DataFrame()
            ext = _dedupe(ext[ext.dataset == ds]) if len(ext) else ext
            u_test = fn(ext[ext.base_split == "test"], n_boot) if len(ext) else None
            u_all = fn(ext, n_boot) if len(ext) else None
            ht = home_test[home_test.dataset == ds]
            rows[ds] = {"home_test": h, "unseen_test": u_test, "unseen_all": u_all,
                        "drop_key": _drop(_key_ci(h, task), _key_ci(u_test, task) if u_test else None),
                        "plus_babies_test": int(ht[ht.plus_label == 2].patient_id.nunique()) if task == "plus" else None}
        out["tasks"][task] = rows
    # per camera
    for ds, cams in CAMERAS.items():
        r = lodo_runs.get(ds)
        ext = _dedupe(r.preds.get("external", pd.DataFrame())) if r else pd.DataFrame()
        for cam in cams:
            entry = {}
            for task in ("plus", "rop"):
                if ds not in LODO_TASKS[task]:
                    continue
                hsub = home_test[(home_test.dataset == ds) & (home_test.camera == cam)]
                usub = ext[(ext.dataset == ds) & (ext.camera == cam) & (ext.base_split == "test")] if len(ext) else ext
                uall = ext[(ext.dataset == ds) & (ext.camera == cam)] if len(ext) else ext
                entry[task] = {"home_test": TASK_FN[task](hsub, n_boot),
                               "unseen_test": TASK_FN[task](usub, n_boot) if len(usub) else None,
                               "unseen_all": TASK_FN[task](uall, n_boot) if len(uall) else None}
            out["cameras"][f"{ds}/{cam}"] = entry
    # fixes
    single = load_run("sev_soft_farfum_only")
    fx_ms = {}
    for ds in ("czech", "hvdropdb", "szeh"):
        r = lodo_runs.get(ds)
        if single is None or r is None:
            continue
        s_ext = single.preds.get("external", pd.DataFrame())
        s_ext = s_ext[(s_ext.dataset == ds) & (s_ext.base_split == "test")]
        m_ext = r.preds["external"]
        m_ext = m_ext[(m_ext.dataset == ds) & (m_ext.base_split == "test")]
        # FARFUM-RoP has (almost) no ROP-negative labels, so a FARFUM-only model never learned the ROP head: the ROP
        # comparison is not estimable and is reported as such (final audit); only the plus comparison is valid.
        fx_ms[ds] = {"single_source_rop": None, "multi_source_rop": rop_task(m_ext, n_boot)}
        if ds in LODO_TASKS["plus"]:
            fx_ms[ds]["single_source_plus"] = plus_task(s_ext, n_boot)
            fx_ms[ds]["multi_source_plus"] = plus_task(m_ext, n_boot)
    out["fixes"]["multi_source"] = fx_ms
    fx_cal = {}
    for ds in LODO_TASKS["plus"]:
        r = lodo_runs.get(ds)
        if r is None:
            continue
        ext = r.preds["external"]
        ext = ext[(ext.dataset == ds) & (ext.plus_label >= 0)]
        y = ext.plus_label.to_numpy(int)
        raw = ext[["p_normal", "p_preplus", "p_plus"]].to_numpy()
        cal = ext[["p_normal_cal", "p_preplus_cal", "p_plus_cal"]].to_numpy()
        fx_cal[ds] = {"temperature": r.temperature, "n": int(len(ext)),
                      "ece_raw": M.ece(raw, y)["ece"] if len(y) else float("nan"),
                      "ece_calibrated": M.ece(cal, y)["ece"] if len(y) else float("nan"),
                      "ece_plus_raw": M.ece_binary((y == 2).astype(int), raw[:, 2])["ece"] if len(y) else float("nan"),
                      "ece_plus_calibrated": M.ece_binary((y == 2).astype(int), cal[:, 2])["ece"] if len(y) else float("nan")}
    out["fixes"]["recalibration"] = fx_cal
    if tta:
        from ropnet.eval.inference import manifest_rows, predict_rows

        fx_tta = {}
        for ds, r in lodo_runs.items():
            if r is None:
                continue
            rows = manifest_rows(dataset=ds, base_split="test", domain="baby")
            if ds == "hvdropdb":
                rows = rows[rows.rop_label >= 0]
            pred, _ = predict_rows(r.name, rows, tta=True)
            pred = with_base_split(calibrate(pred, r.temperature))
            base = r.preds["external"]
            base = base[base.image_id.isin(pred.image_id)]
            fx_tta[ds] = {"no_tta_rop": rop_task(base, n_boot), "tta_rop": rop_task(pred, n_boot)}
            if ds in LODO_TASKS["plus"]:
                fx_tta[ds]["no_tta_plus"] = plus_task(base, n_boot)
                fx_tta[ds]["tta_plus"] = plus_task(pred, n_boot)
        out["fixes"]["tta"] = fx_tta
    # reference point (B: do not tune on test) - HVDROPDB normal vs ROP accuracy at the fixed 0.5 threshold
    r = lodo_runs.get("hvdropdb")
    if r is not None:
        ext = r.preds["external"]
        cls = ext[(ext.dataset == "hvdropdb") & (ext.subset == "cls")]
        # duplicate photographs inside the classification set are counted once; a photograph whose copies carry both
        # labels (normal and ROP) is excluded
        if "md5" not in cls.columns:
            from ropnet.data.manifest import load_manifest

            cls = cls.merge(load_manifest()[["image_id", "md5"]], on="image_id", how="left")
        conflict = cls.groupby("md5").rop_label.nunique()
        bad = set(conflict[conflict > 1].index)
        dedup = cls[~cls.md5.isin(bad)].drop_duplicates("md5")
        out["reference_hvdropdb_cls"] = rop_task(dedup, n_boot)
        out["reference_hvdropdb_cls_meta"] = {"n_rows": int(len(cls)), "n_unique": int(len(dedup)),
                                              "n_conflicting_photos": int(len(bad))}
    # second Indian test set: Macretina (3nethra Neo), never used by any model -> every model is "unseen" there
    from ropnet.eval import external as X

    if X.available():
        ext_runs = ["sev_soft_s42"] + [f"sev_soft_lodo_{d}" for d in ("farfum", "czech", "hvdropdb", "szeh")] + \
                   ["sev_soft_farfum_only", "sev_soft_convnext"]
        mac = {}
        for name in ext_runs:
            if load_run(name) is None:
                continue
            pred = X.severity_preds(name)
            mac[name] = rop_task(pred, n_boot)
        out["external_macretina"] = mac
    # backbone comparison (B5.1): EfficientNet-B3 vs ConvNeXt-Tiny, same data, splits and recipe; release fixed in advance
    cnx = load_run("sev_soft_convnext")
    if cnx is not None:
        bb = {}
        for ds in LODO_TASKS["plus"]:
            for name, r in (("efficientnet_b3 (release)", home), ("convnext_tiny", cnx)):
                t = r.preds.get("test", pd.DataFrame())
                bb.setdefault(ds, {})[name] = plus_task(t[t.dataset == ds], n_boot)
        for ds in LODO_TASKS["rop"]:
            for name, r in (("efficientnet_b3 (release)", home), ("convnext_tiny", cnx)):
                t = r.preds.get("test", pd.DataFrame())
                bb.setdefault(ds, {})[name + " rop"] = rop_task(t[t.dataset == ds], n_boot)
        out["backbones"] = bb
        out["backbones_val"] = {"efficientnet_b3 (release)": (home.metrics.get("best_val_metric")),
                                "convnext_tiny": (cnx.metrics.get("best_val_metric"))}
    return out


def _cell(res: dict | None, task: str, metric: str | None = None) -> str:
    if not res or res.get("n", 0) == 0:
        return "n/a"
    metric = metric or KEY[task][0]
    ci = res.get("ci", {}).get(metric)
    return fmt_ci(ci) if ci else fmt(res.get(metric))


def render(res: dict) -> list[str]:
    L = report_header("Leave-one-dataset-out and per-camera results", "lodo",
                      ["models/runs/sev_soft_s42/test_preds.parquet", "models/runs/sev_soft_lodo_*/external_preds.parquet",
                       "models/runs/sev_soft_farfum_only/external_preds.parquet", "reports/lodo_results.json"])
    if res.get("missing"):
        L += [f"**Runs not available yet:** {', '.join(res['missing'])} — their cells show n/a.", ""]
    L += ["## How to read this", "",
          "*Home* = main model trained on the training split of every dataset, scored on the dataset's test split. "
          "*Unseen* = a model trained without that dataset at all (leave-one-dataset-out), scored on the **same** test "
          "images, and on every image of the dataset. Drop = home − unseen on the key metric. Brackets are "
          "patient-level bootstrap 95% CIs (1,000 resamples).", ""]
    names = {"plus": "Plus status (normal / pre-plus / plus)", "rop": "ROP vs normal", "stage": "Stage (0-3)"}
    for task, rows in res.get("tasks", {}).items():
        L += [f"## {names[task]} — {KEY[task][1]}", ""]
        tab = []
        for ds, e in rows.items():
            h = e["home_test"]
            n = f"{h.get('n', 0)} ({h.get('n_patients', 0)})" if h else "0"
            row = [ds, n, _cell(h, task), _cell(e["unseen_test"], task), fmt(e["drop_key"]), _cell(e["unseen_all"], task)]
            if task == "plus":
                row.insert(2, e.get("plus_babies_test", ""))
            tab.append(row)
        head = ["Held-out dataset", "Test images (babies)", "Home", "Unseen (same images)", "Drop", "Unseen (all images)"]
        if task == "plus":
            head.insert(2, "Plus babies in test")
        L += [md_table(tab, head), ""]
        if task == "plus" and any((e.get("plus_babies_test") or 0) <= 1 for e in rows.values()):
            few = [ds for ds, e in rows.items() if (e.get("plus_babies_test") or 0) <= 1]
            L += [f"Plus AUC on {', '.join(few)} is measured on the plus images of a single baby in the test split, so "
                  "home-vs-unseen differences there reflect that one baby rather than a general drop or gain.", ""]
        if task == "plus":
            tab = []
            for ds, e in rows.items():
                for label, r in (("home", e["home_test"]), ("unseen", e["unseen_test"])):
                    if not r or r.get("n", 0) == 0:
                        continue
                    tab.append([ds, label, _cell(r, task, "auc_preplus_or_worse"), _cell(r, task, "qwk"),
                                fmt(r.get("preplus_recall")) if 1 in r.get("classes_present", []) else "no pre-plus labels",
                                fmt(r.get("ece")), fmt(r.get("plus_sens")), fmt(r.get("plus_spec"))])
            L += ["Secondary plus metrics:", "",
                  md_table(tab, ["Dataset", "Model", "AUC pre-plus or worse", "QWK", "Pre-plus recall", "ECE (15 bins)",
                                 "Plus sens @0.5", "Plus spec @0.5"]), ""]
    if res.get("cameras"):
        L += ["## Per camera", ""]
        tab = []
        for key, e in res["cameras"].items():
            for task, r in e.items():
                tab.append([key, task, _cell(r["home_test"], task), _cell(r["unseen_test"], task),
                            _cell(r["unseen_all"], task)])
        L += [md_table(tab, ["Dataset/camera", "Task", "Home (test)", "Unseen (test)", "Unseen (all)"]), ""]
    fx = res.get("fixes", {})
    L += ["## Which fixes reduce the drop?", ""]
    if fx.get("multi_source"):
        tab = []
        for ds, e in fx["multi_source"].items():
            tab.append([ds, "ROP AUC", "not estimable (no ROP-negative labels in FARFUM-RoP)",
                        _cell(e["multi_source_rop"], "rop")])
            if "single_source_plus" in e:
                tab.append([ds, "Plus AUC", _cell(e["single_source_plus"], "plus"), _cell(e["multi_source_plus"], "plus")])
        L += ["**Multi-source training.** Single-source model (FARFUM-RoP only) vs the leave-one-out model trained on all "
              "other datasets, both unseen on the target test images:", "",
              md_table(tab, ["Target dataset", "Metric", "Single source (FARFUM only)", "Multi-source (LODO)"]), ""]
    if fx.get("recalibration"):
        tab = [[ds, fmt(e["temperature"]), e["n"], fmt(e["ece_raw"]), fmt(e["ece_calibrated"]),
                fmt(e["ece_plus_raw"]), fmt(e["ece_plus_calibrated"])] for ds, e in fx["recalibration"].items()]
        L += ["**Temperature recalibration** (T fitted on the validation split of the training datasets only), on the "
              "unseen dataset:", "",
              md_table(tab, ["Unseen dataset", "T", "Images", "ECE raw", "ECE calibrated", "Plus ECE raw",
                             "Plus ECE calibrated"]), ""]
    if fx.get("tta"):
        tab = []
        for ds, e in fx["tta"].items():
            tab.append([ds, "ROP AUC", _cell(e["no_tta_rop"], "rop"), _cell(e["tta_rop"], "rop")])
            if "tta_plus" in e:
                tab.append([ds, "Plus AUC", _cell(e["no_tta_plus"], "plus"), _cell(e["tta_plus"], "plus")])
        L += ["**Test-time augmentation** (average of the image and its horizontal flip):", "",
              md_table(tab, ["Unseen dataset", "Metric", "No TTA", "Flip TTA"]), ""]
    mac = res.get("external_macretina") or {}
    if mac:
        labels = {"sev_soft_s42": "main model (all four infant datasets)", "sev_soft_lodo_farfum": "without FARFUM-RoP",
                  "sev_soft_lodo_czech": "without Czech", "sev_soft_lodo_hvdropdb": "without HVDROPDB",
                  "sev_soft_lodo_szeh": "without SZEH", "sev_soft_farfum_only": "FARFUM-RoP only",
                  "sev_soft_convnext": "main recipe, ConvNeXt-Tiny"}
        rows = [[labels.get(k, k), _cell(v, "rop", "auc"), _cell(v, "rop", "accuracy"), fmt(v.get("sens")),
                 fmt(v.get("spec")), v.get("n", 0)] for k, v in mac.items()]
        L += ["## Second Indian test set: Macretina (3nethra Neo, Indore) — never used for training or tuning", "",
              "ROP vs no ROP on the Macretina-Ridge images (image-level ridge / demarcation-line presence as released). "
              "No model saw any Macretina image, so every row is an unseen-dataset result; threshold 0.5, no "
              "re-tuning. 'FARFUM-RoP only' has no ROP-negative training labels, so its ROP output is not meaningful.", "",
              md_table(rows, ["Model", "ROP AUC", "Accuracy", "Sens @0.5", "Spec @0.5", "Images"]), ""]
    bb = res.get("backbones") or {}
    if bb:
        rows = []
        for ds, e in bb.items():
            for name, r in e.items():
                task = "rop" if name.endswith(" rop") else "plus"
                key = "auc" if task == "rop" else "auc_plus"
                if not r or not r.get("n"):
                    continue
                rows.append([ds, name.replace(" rop", ""), task, _cell(r, task, key),
                             _cell(r, task, "qwk") if task == "plus" else "",
                             fmt(r.get("ece")) if task == "plus" else fmt(r.get("ece"))])
        bv = res.get("backbones_val") or {}
        L += ["## Backbone comparison (B5.1): EfficientNet-B3 vs ConvNeXt-Tiny", "",
              "Same data, splits, recipe and budget; the release backbone (EfficientNet-B3) was fixed in advance and is "
              "not re-selected on these test results. Best validation plus macro-AUC: " +
              ", ".join(f"{k} {fmt(v)}" for k, v in bv.items()) + ".", "",
              md_table(rows, ["Dataset (home test)", "Backbone", "Task", "AUC", "QWK", "ECE"]), ""]
    L += ["## Comparison reference points (prior work; not tuned on test data)", ""]
    ref = res.get("reference_hvdropdb_cls")
    L += ["- *HVDROPDB normal vs ROP:* prior reports give about 80% accuracy for standard CNNs and 93.3% for ROPDeepX "
          "(different training data and protocol). Our leave-one-out model (never trained on HVDROPDB) on the 185 "
          f"HVDROPDB classification images ({(res.get('reference_hvdropdb_cls_meta') or {}).get('n_unique', 'n/a')} unique "
          f"photographs after removing duplicates and {(res.get('reference_hvdropdb_cls_meta') or {}).get('n_conflicting_photos', 0)} "
          f"photograph(s) labelled both normal and ROP), fixed threshold 0.5: accuracy {_cell(ref, 'rop', 'accuracy')}, AUC "
          f"{_cell(ref, 'rop', 'auc')}. Protocols differ, so this is context, not a head-to-head comparison.",
          "- *Pre-plus detection on Indian images (56% in the cross-centre study):* not measurable here — the public "
          "HVDROPDB release has no plus or pre-plus labels (see data/DATASETS_FOUND.md).",
          "- *i-ROP validation style (score vs experts' mean, 0.89):* see the Spearman of VSI with the grader mean in "
          "reports/softlabel_ablation.md (FARFUM-RoP, the only dataset with individual grader labels).", ""]
    L += ["## Limitations", "",
          "- The Czech set has only 3 plus babies and no pre-plus labels; plus metrics on Czech have wide intervals.",
          "- HVDROPDB has no baby IDs; its rows are grouped by near-duplicate images. LODO results are unaffected because "
          "the whole dataset is held out.",
          "- SZEH camera model is not released; it is reported as 'unknown'.", ""]
    return L


def main(n_boot: int = 1000, tta: bool = True) -> dict:
    res = compute(n_boot=n_boot, tta=tta)
    save_json(REPORTS / "lodo_results.json", M.json_safe(res))
    write_report(REPORTS / "lodo_results.md", render(res))
    return res


if __name__ == "__main__":
    main()
