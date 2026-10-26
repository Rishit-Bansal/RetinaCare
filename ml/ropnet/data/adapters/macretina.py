"""Macretina adapter (Indore, India; 3nethra Neo; external test set only).

Layout found on download (figshare item linked from the paper's Data Availability statement):
    extracted/Macretina/Ridge Detection/{ROP,NOROP}/<name>.jpg           465 images, binary ridge labels
    extracted/Macretina/Bv Segmentation/{Images/<id>.jpg, Masks/<id>.png} 38 images with vessel traces
    extracted/Macretina/OD Detection/{train,valid,test}/{images,labels}  YOLO optic-disc boxes (Roboflow export;
                                                                         train/valid are augmented copies)
No baby IDs, plus or stage labels are released. Every row is marked official_split=test so the dataset is
never used for training, tuning or calibration (second Indian test set, CLAUDE.md B2).
"""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .common import label_map, md5_file, rel, row
from .hvdropdb import _dhash, _group_duplicates

FINDINGS: list[str] = []
log = logging.getLogger("ropnet.adapters.macretina")


def _binarised_mask(src: Path, image_shape: tuple[int, int], thr: int, out: Path) -> Path:
    """Masks are RGBA traces, some at a different size than their image: write a 0/255 PNG at the image size."""
    m = cv2.imdecode(np.fromfile(str(src), np.uint8), cv2.IMREAD_UNCHANGED)
    if m.ndim == 3:
        m = m[..., :3].max(axis=2)
    if m.shape[:2] != image_shape:
        m = cv2.resize(m, (image_shape[1], image_shape[0]), interpolation=cv2.INTER_NEAREST)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), ((m >= thr) * 255).astype(np.uint8))
    return out


def build(raw_dir: Path) -> pd.DataFrame:
    FINDINGS.clear()
    lm = label_map("macretina")
    base = raw_dir / "extracted" / "Macretina"
    thr = int(lm["vessel_mask_threshold"])
    recs = []
    for folder, rop in lm["ridge_folders"].items():
        for p in sorted((base / "Ridge Detection" / folder).glob("*.jpg")):
            recs.append(dict(path=p, subset="ridge_cls", rop=int(rop), local=f"ridge/{folder}/{p.stem}"))
    vdir = base / lm["vessel_subset"]
    resized = 0
    for p in sorted((vdir / "Images").glob("*.jpg")):
        mp = vdir / "Masks" / (p.stem + ".png")
        if not mp.exists():  # five masks carry a " 1" suffix in the release (e.g. "NOROP38 1.png")
            alt = sorted((vdir / "Masks").glob(p.stem + " *.png"))
            if not alt:
                continue
            mp = alt[0]
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE)
        raw_mask = cv2.imdecode(np.fromfile(str(mp), np.uint8), cv2.IMREAD_UNCHANGED)
        resized += int(raw_mask.shape[:2] != img.shape[:2])
        out = _binarised_mask(mp, img.shape[:2], thr, raw_dir / "converted" / "vessel_masks" / (p.stem + ".png"))
        recs.append(dict(path=p, subset="vessel_seg", rop=-1, local=f"vessel/{p.stem}", vessel=out))
    od = base / lm["od_subset"]
    n_boxes = 0
    for p in sorted((od / "images").glob("*.jpg")):
        lab = od / "labels" / (p.stem + ".txt")
        boxes = []
        if lab.exists():
            for line in lab.read_text().split("\n"):
                parts = line.split()
                if len(parts) == 5:
                    boxes.append([float(v) for v in parts[1:]])
        n_boxes += len(boxes)
        recs.append(dict(path=p, subset="od_det", rop=-1, local=f"od/{p.stem.split('_jpg')[0]}", boxes=boxes))
    groups = _group_duplicates([_dhash(r["path"]) for r in recs])
    sizes = pd.Series(groups).value_counts()
    rows = []
    for r, g in zip(recs, groups):
        dup = sizes[g] > 1
        rows.append(row(
            image_id=f"macretina/{r['local']}", path=rel(r["path"]), dataset="macretina", domain="baby",
            subset=r["subset"], patient_id=f"macretina/grp{g:04d}" if dup else f"macretina/{r['local']}",
            camera=lm["camera"], rop_label=r["rop"],
            has_vessel_mask="vessel" in r, vessel_mask_path=rel(r["vessel"]) if "vessel" in r else "",
            md5=md5_file(r["path"]),
            extra={"official_split": "test", "external_only": True, "patient_id_fallback": not dup,
                   "od_boxes_yolo": r.get("boxes"), "dup_group": int(g) if dup else None},
        ))
    df = pd.DataFrame(rows)
    # image ids must be unique: two OD test files can share a source id after Roboflow renaming
    if not df.image_id.is_unique:
        df["image_id"] = df.image_id + df.groupby("image_id").cumcount().map(lambda k: "" if k == 0 else f"_{k}")
    ridge = df[df.subset == "ridge_cls"]
    FINDINGS.extend([
        f"{len(df)} image rows: ridge classification {len(ridge)} (ROP {int((ridge.rop_label == 1).sum())}, no ROP "
        f"{int((ridge.rop_label == 0).sum())}); vessel traces {int((df.subset == 'vessel_seg').sum())} "
        f"({resized} masks resized to their image); optic-disc test images {int((df.subset == 'od_det').sum())} with "
        f"{n_boxes} boxes. Camera 3nethra Neo (single camera).",
        "Labels are image-level ridge / demarcation-line presence as released (ROP vs no ROP); no plus or stage labels.",
        "Vessel masks are thin hand traces of selected vessels (partial annotation, mostly A-ROP cases), so Dice is not "
        "comparable to fully annotated sets; the share of traced pixels found within 2 px is reported as well.",
        "The OD train/valid folders are Roboflow-augmented copies of the same photographs; only the test folder is used.",
        f"No baby IDs: {int((sizes > 1).sum())} near-duplicate groups share a pseudo patient id. The whole dataset is an "
        "external test set (official_split=test), never used for training, tuning or calibration.",
        "Source: figshare item linked from the paper's Data Availability statement (private link; licence shown on the "
        "item: CC BY 4.0). The automatic downloader cannot fetch it (the server rejects scripted requests); it was "
        "downloaded through a browser.",
    ])
    return df
