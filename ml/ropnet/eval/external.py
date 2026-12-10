"""External (never-trained-on) test set: Macretina (Indore, India; 3nethra Neo).

Every model in the project was trained without Macretina, so all of them are scored on it as unseen data:
* severity models -> ROP vs no-ROP on the Macretina-Ridge images (cached per run as macretina_preds.parquet);
* vessel U-Nets   -> Dice and traced-pixel recall (2 px tolerance) on the Macretina vessel traces;
* disc U-Net      -> optic-disc localisation against the Macretina-OD boxes (centre inside box, box IoU).
"""
from __future__ import annotations

import json
from typing import Any

import cv2
import numpy as np
import pandas as pd

from ropnet.config import ROOT, RUNS
from ropnet.data.manifest import parse_extra

DATASET = "macretina"


def available() -> bool:
    from ropnet.eval.inference import manifest_rows

    return len(manifest_rows(dataset=DATASET)) > 0


def severity_preds(run_name: str) -> pd.DataFrame:
    """Calibrated predictions of ``run_name`` on the Macretina-Ridge images (cached in the run directory).

    The cache holds every manifest row; the frame returned counts each photograph once (the public release lists 10
    ROP photographs twice, see ``lodo_report._dedupe``), so every Macretina metric is computed on unique photographs."""
    from ropnet.eval.lodo_report import _dedupe

    return _dedupe(_severity_preds_all_rows(run_name))


def _severity_preds_all_rows(run_name: str) -> pd.DataFrame:
    from ropnet.eval.inference import manifest_rows, predict_rows
    from ropnet.eval.runs import calibrate, load_run

    cache = RUNS / run_name / f"{DATASET}_preds.parquet"
    key_p = cache.with_suffix(".json")
    rows = manifest_rows(dataset=DATASET, subset="ridge_cls")
    run = load_run(run_name)
    best = RUNS / run_name / "best.pt"
    st = best.stat() if best.exists() else None
    key = {"best_pt_size": st.st_size if st else None, "best_pt_mtime": st.st_mtime if st else None,
           "temperature": float(run.temperature) if run else 1.0}
    if cache.exists() and key_p.exists() and json.loads(key_p.read_text()) == key:  # same weights + temperature
        old = pd.read_parquet(cache)
        if set(rows.image_id) == set(old.image_id):
            return old
    pred, _ = predict_rows(run_name, rows)
    pred = calibrate(pred, key["temperature"])
    pred.to_parquet(cache, index=False)
    key_p.write_text(json.dumps(key))
    return pred


def vessel_external(run_name: str, recall_tol_px: int = 2) -> dict[str, Any]:
    """Dice / IoU and traced-pixel recall of a vessel U-Net on the Macretina traces (seg-size coordinates)."""
    from ropnet.eval.inference import manifest_rows
    from ropnet.eval.metrics import dice, iou
    from ropnet.eval.seg_infer import EXPLAIN_ROOT, predict_seg
    from ropnet.preprocess.cache import load_cache_index, read_png

    rows = manifest_rows(dataset=DATASET, subset="vessel_seg")
    if rows.empty:
        return {"n": 0}
    idx = predict_seg(run_name, rows, EXPLAIN_ROOT / run_name)
    size = int(idx["size"].iloc[0])
    cache = load_cache_index("seg", size).set_index("image_id")
    per = []
    k = np.ones((2 * recall_tol_px + 1, 2 * recall_tol_px + 1), np.uint8)
    for r in idx.itertuples():
        if r.image_id not in cache.index or not str(cache.loc[r.image_id, "vessel_mask_cache"]):
            continue
        gt = read_png(cache.loc[r.image_id, "vessel_mask_cache"], gray=True) > 127
        pr = cv2.imread(r.prob_path, cv2.IMREAD_GRAYSCALE) > 127
        if gt.shape != pr.shape:
            gt = cv2.resize(gt.astype(np.uint8), pr.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        near = cv2.dilate(pr.astype(np.uint8), k) > 0
        per.append({"image_id": r.image_id, "dice": dice(pr, gt), "iou": iou(pr, gt),
                    "recall_tol": float((near & gt).sum() / max(1, gt.sum()))})
    if not per:
        return {"n": 0}
    d = pd.DataFrame(per)
    rng = np.random.default_rng(42)

    def ci(col: str) -> dict[str, float]:
        v = d[col].to_numpy()
        b = [rng.choice(v, v.size).mean() for _ in range(1000)]
        return {"point": float(v.mean()), "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5))}

    return {"n": int(len(d)), "dice": ci("dice"), "iou": ci("iou"), "recall_2px": ci("recall_tol"),
            "tolerance_px": recall_tol_px}


def disc_external(run_name: str = "disc") -> dict[str, Any]:
    """Optic-disc localisation on Macretina-OD test images (boxes in original-image pixels, YOLO format)."""
    from ropnet.eval.inference import manifest_rows
    from ropnet.eval.seg_infer import EXPLAIN_ROOT, predict_seg
    from ropnet.explain.vessel_features import disc_from_prob
    from ropnet.preprocess import load_image, preprocess_image
    from ropnet.preprocess.pipeline import unwarp_length, unwarp_points

    rows = manifest_rows(dataset=DATASET, subset="od_det")
    if rows.empty or not (RUNS / run_name / "DONE").exists():
        return {"n": 0}
    idx = predict_seg(run_name, rows, EXPLAIN_ROOT / f"{run_name}_macretina").set_index("image_id")
    out = []
    for r in rows.itertuples():
        boxes = parse_extra(r.extra).get("od_boxes_yolo") or []
        if not boxes or r.image_id not in idx.index:
            continue
        img = load_image(str(ROOT / r.path))
        h, w = img.shape[:2]
        cx, cy, bw, bh = boxes[0]
        gx0, gy0, gx1, gy1 = (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h
        size = int(idx.loc[r.image_id, "size"])
        meta = preprocess_image(img, size=size).meta
        prob = cv2.imread(idx.loc[r.image_id, "prob_path"], cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        fov = cv2.imread(idx.loc[r.image_id, "fov_path"], cv2.IMREAD_GRAYSCALE) > 127
        dsc = disc_from_prob(prob, fov=fov)
        (px, py), = unwarp_points(np.array([[dsc["x"], dsc["y"]]]), meta)
        pd_ = float(unwarp_length(np.array(dsc["diameter_px"]), meta))
        bx0, by0, bx1, by1 = px - pd_ / 2, py - pd_ / 2, px + pd_ / 2, py + pd_ / 2
        inter = max(0.0, min(bx1, gx1) - max(bx0, gx0)) * max(0.0, min(by1, gy1) - max(by0, gy0))
        union = (bx1 - bx0) * (by1 - by0) + (gx1 - gx0) * (gy1 - gy0) - inter
        out.append({"found": bool(dsc["found"]), "centre_in_box": bool(gx0 <= px <= gx1 and gy0 <= py <= gy1),
                    "iou": float(inter / union) if union > 0 else 0.0,
                    "centre_error_rel": float(np.hypot(px - (gx0 + gx1) / 2, py - (gy0 + gy1) / 2) /
                                              max(1e-6, np.hypot(gx1 - gx0, gy1 - gy0)))})
    if not out:
        return {"n": 0}
    d = pd.DataFrame(out)
    return {"n": int(len(d)), "found_rate": float(d.found.mean()), "centre_in_box_rate": float(d.centre_in_box.mean()),
            "median_iou": float(d.iou.median()), "iou_ge_0_5_rate": float((d.iou >= 0.5).mean()),
            "median_centre_error_rel_to_box_diag": float(d.centre_error_rel.median())}


