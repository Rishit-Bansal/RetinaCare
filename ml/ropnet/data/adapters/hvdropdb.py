"""HVDROPDB adapter (Pune, India; RetCam 640x480 and 3nethra Neo 2040x2040).

Layout found on download (Mendeley xw5xc7xrmp v3):
    extracted/{RetCam,Neo}_{Normal,ROP}/<n>.png                      classification (185 images)
    extracted/HVDROPDB_RetCam_Neo_Segmentation/HVDROPDB-{BV,OD,RIDGE}/<cam>_<x>_{images,masks}/<n>.png
Masks share the image file name. No baby IDs, plus or stage labels are released.
The same photograph can appear in several sub-sets, so near-duplicates are grouped with a perceptual
hash and share one pseudo patient id (prevents leakage across splits).
"""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .common import label_map, md5_file, rel, row

FINDINGS: list[str] = []
log = logging.getLogger("ropnet.adapters.hvdropdb")


def _dhash(path: Path, size: int = 16) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
    small = cv2.resize(img, (size + 1, size), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).flatten()


def _mask_nonempty(path: Path, thr: int) -> bool:
    m = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
    if m.ndim == 3:
        m = m.max(axis=2)
    return bool((m >= thr).any())


def _group_duplicates(hashes: list[np.ndarray], max_dist: int = 12) -> list[int]:
    """Union-find over pairs with Hamming distance <= max_dist (of 256 bits)."""
    n = len(hashes)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    H = np.stack(hashes).astype(np.uint8)
    for i in range(n):
        d = (H[i + 1:] != H[i]).sum(axis=1)
        for j in np.nonzero(d <= max_dist)[0]:
            a, b = find(i), find(i + 1 + int(j))
            if a != b:
                parent[b] = a
    return [find(i) for i in range(n)]


def build(raw_dir: Path) -> pd.DataFrame:
    FINDINGS.clear()
    lm = label_map("hvdropdb")
    ex = raw_dir / "extracted"
    seg_root = ex / "HVDROPDB_RetCam_Neo_Segmentation"
    thr = int(lm["mask_threshold"])
    recs = []
    for folder, (camera, rop) in lm["classification_folders"].items():
        for p in sorted((ex / folder).glob("*.png"), key=lambda q: int(q.stem) if q.stem.isdigit() else q.stem):
            recs.append(dict(path=p, subset="cls", camera=camera, rop=int(rop), local=f"cls/{folder}/{p.stem}"))
    for subset, entries in lm["segmentation_folders"].items():
        kind = subset.split("_")[0]
        for img_dir, mask_dir, camera in entries:
            for p in sorted((seg_root / img_dir).glob("*.png"), key=lambda q: int(q.stem) if q.stem.isdigit() else q.stem):
                mp = seg_root / mask_dir / p.name
                rec = dict(path=p, subset=subset, camera=camera, rop=-1,
                           local=f"{subset}/{img_dir.split('/')[-1]}/{p.stem}", kind=kind,
                           mask=mp if mp.exists() else None)
                if kind == "ridge" and rec["mask"] is not None and _mask_nonempty(mp, thr):
                    rec["rop"] = int(lm["ridge_subset_rop"])
                recs.append(rec)
    hashes = [_dhash(r["path"]) for r in recs]
    groups = _group_duplicates(hashes)
    group_sizes = pd.Series(groups).value_counts()
    rows = []
    missing_masks = 0
    for r, g in zip(recs, groups):
        kind = r.get("kind")
        mp = r.get("mask")
        if kind and mp is None:
            missing_masks += 1
        dup = group_sizes[g] > 1
        pid = f"hvdropdb/grp{g:04d}" if dup else f"hvdropdb/{r['local']}"
        rows.append(row(
            image_id=f"hvdropdb/{r['local']}", path=rel(r["path"]), dataset="hvdropdb", domain="baby",
            subset=r["subset"], patient_id=pid, camera=r["camera"],
            rop_label=r["rop"],
            has_vessel_mask=bool(kind == "vessel" and mp is not None),
            has_disc_mask=bool(kind == "disc" and mp is not None),
            has_ridge_mask=bool(kind == "ridge" and mp is not None),
            vessel_mask_path=rel(mp) if kind == "vessel" and mp is not None else "",
            disc_mask_path=rel(mp) if kind == "disc" and mp is not None else "",
            ridge_mask_path=rel(mp) if kind == "ridge" and mp is not None else "",
            md5=md5_file(r["path"]),
            extra={"patient_id_fallback": not dup, "dup_group": int(g) if dup else None,
                   "mask_threshold": thr},
        ))
    df = pd.DataFrame(rows)
    n_fallback = int(df.extra.str.contains('"patient_id_fallback": true', regex=False).sum())
    if n_fallback:
        log.warning("HVDROPDB: %d images have no baby id; image id used as patient id", n_fallback)
    dup_groups = int((group_sizes > 1).sum())
    cls = df[df.subset == "cls"]
    FINDINGS.extend([
        f"{len(df)} image rows: classification {len(cls)} (" + ", ".join(
            f"{c}/{'ROP' if r else 'normal'}: {n}" for (c, r), n in cls.groupby(['camera', 'rop_label']).size().items())
        + "); vessel/disc/ridge segmentation 100 each (50 RetCam + 50 Neo) with masks "
        f"({missing_masks} missing masks).",
        "RetCam images are 640x480 PNG; Neo images 2040x2040 PNG. RetCam masks are binary 0/255, Neo masks are "
        "anti-aliased (0-255) and thresholded at 128.",
        "No plus-status or stage labels are present in the public v3 release (the spec expected plus/stage subsets; "
        "we did not find them) -> HVDROPDB is used for ROP-vs-normal, per-camera (RetCam vs Neo) reporting and the "
        "segmentation models; plus and stage LODO run without it.",
        "Ridge-subset images with a non-empty ridge mask are labelled ROP=1 (a demarcation line/ridge is stage >= 1 "
        "by ICROP definition); vessel and disc subsets carry no disease label.",
        f"No baby IDs are released: {dup_groups} near-duplicate groups (perceptual hash) share a pseudo patient id; "
        f"{n_fallback} images fall back to their image id (warning). Residual same-baby leakage inside HVDROPDB "
        "cannot be ruled out; it does not affect leave-one-dataset-out results.",
    ])
    return df
