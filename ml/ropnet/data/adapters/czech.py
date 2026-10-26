"""Czech RIDIRP adapter (Ostrava; 188 babies, 6,004 images; RetCam 3, Phoenix ICON, RetCam Envision).

Layout found on download (Kaggle jananowakova/retinal-image-dataset-of-infants-and-rop):
    images/images/<ID>/<series>/<name>.jpg              original images
    images_stack/images_stack/<name>.jpg                same images, flat
    images_stack_without_captions/.../<name>.jpg        camera captions blacked out  <- used
    infant_retinal_database_info.csv / .xlsx            one row per (patient, series)
File name: ID_SEX_GAxx_BWxxxx_PAxx_DGx_PFx_Dx_Sxx_k.jpg (all labels are encoded in the name).
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from PIL import Image

from .common import label_map, md5_file, rel, row

FINDINGS: list[str] = []
NAME_RE = re.compile(r"^(\d+)_([FM])_GA(\d+)_BW(\d+)_PA(\d+)_DG(\d+)_PF(\d+)_D(\d+)_S(\d+)_(\d+)\.(jpg|png)$", re.I)
EXPECTED_SIZE = {1: (640, 480), 2: (1240, 1240), 3: (1440, 1080)}


def build(raw_dir: Path) -> pd.DataFrame:
    FINDINGS.clear()
    lm = label_map("czech")
    folder = raw_dir / "extracted" / lm["image_folder"] / lm["image_folder"]
    info = pd.read_csv(raw_dir / "extracted" / "infant_retinal_database_info.csv", sep=";", encoding="utf-8-sig")
    info.columns = ["ID", "SEX", "GA", "BW", "PA", "DG", "PF", "D", "S"]
    info_keys = set(zip(info.ID, info.S))
    rows, unmatched, size_mismatch, not_in_info = [], [], 0, 0
    for path in sorted(folder.iterdir()):
        m = NAME_RE.match(path.name)
        if not m:
            unmatched.append(path.name)
            continue
        pid, sex, ga, bw, pa, dg, pf, dev, ser, k = (m.group(i) for i in range(1, 11))
        pid, dg, pf, dev, ser = int(pid), int(dg), int(pf), int(dev), int(ser)
        if (pid, ser) not in info_keys:
            not_in_info += 1
        with Image.open(path) as im:
            if im.size != EXPECTED_SIZE.get(dev):
                size_mismatch += 1
        rop, stage, bleed, dg_name = lm["diagnosis"][dg]
        rows.append(row(
            image_id=f"czech/{path.stem}", path=rel(path), dataset="czech", domain="baby",
            patient_id=f"czech/{pid:03d}", camera=lm["device"][dev],
            plus_label=int(lm["plus_form"][pf]), n_graders=1,
            rop_label=int(rop), stage_label=int(stage), bleeding_label=int(bleed),
            ga_weeks=float(ga), bw_grams=float(bw), pma_weeks=float(pa),
            md5=md5_file(path),
            extra={"dg": dg, "dg_name": dg_name, "pf": pf, "device": dev, "series": ser, "image_no": int(k),
                   "sex": sex, "rare_non_rop": dg in lm["rare_non_rop_codes"]},
        ))
    df = pd.DataFrame(rows)
    by_cam = df.groupby("camera").agg(images=("image_id", "size"), babies=("patient_id", "nunique"))
    n_rare = int(df.extra.str.contains('"rare_non_rop": true', regex=False).sum())
    FINDINGS.extend([
        f"{len(df)} images, {df.patient_id.nunique()} babies, {len(info)} (patient, series) rows in the info CSV; "
        f"{len(unmatched)} file names did not match the documented pattern; {not_in_info} images without an info row.",
        "Three folders hold the same 6,004 images; 'images_stack_without_captions' is used so burned-in camera "
        "captions cannot leak device/label information.",
        "Device codes verified by resolution: D1=640x480 RetCam 3, D2=1240x1240 Phoenix ICON, "
        f"D3=1440x1080 RetCam Envision ({size_mismatch} images deviate). Per camera: "
        + "; ".join(f"{c}: {r.images} images / {r.babies} babies" for c, r in by_cam.iterrows()) + ".",
        "Plus form: only PF0 (normal) and PF2 (plus) occur — no pre-plus in this release; plus babies: "
        f"{df[df.plus_label == 2].patient_id.nunique()} ({(df.plus_label == 2).sum()} images).",
        f"Haemorrhage (DG11): {df[df.bleeding_label == 1].patient_id.nunique()} babies / "
        f"{(df.bleeding_label == 1).sum()} images — below the ~50 positive-baby rule, so bleeding is folded into "
        "the OOD flag (B5.6) and the probe is reported as exploratory only.",
        "Diagnosis codes 10/12/13 (hamartoma, optic nerve hypoplasia, toxoplasmosis) are kept as rare non-ROP findings "
        f"for OOD validation ({n_rare} images).",
        "Diagnosis can change across series of one baby; labels are per series (from the file name).",
    ])
    return df
