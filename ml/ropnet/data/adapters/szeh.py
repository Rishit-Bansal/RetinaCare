"""SZEH adapter (Shenzhen Eye Hospital; 1,099 images, 483 babies; Normal, Stage 1-3, laser scars).

Layout found on download (figshare 25514449):
    extracted/ROP dataset/image/{Normal,Stage1,Stage2,Stage3,laser scars}/<name>.jpg
    archives/zip information.xlsx  Sheet1: ID, img_name, eye   Sheet2: ID, Gender, GA weeks, GA days, BW
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .common import label_map, md5_file, rel, row

FINDINGS: list[str] = []


def build(raw_dir: Path) -> pd.DataFrame:
    FINDINGS.clear()
    lm = label_map("szeh")
    img_root = raw_dir / "extracted" / "ROP dataset" / "image"
    xls = pd.read_excel(raw_dir / "archives" / "zip information.xlsx", sheet_name=None, dtype={"ID": str})
    sheets = list(xls.values())
    info, demo = sheets[0], sheets[1]
    info.columns = ["ID", "img_name", "eye"]
    demo.columns = ["ID", "gender", "ga_w", "ga_d", "bw"]
    info["ID"] = info["ID"].astype(str).str.zfill(5)
    demo["ID"] = demo["ID"].astype(str).str.zfill(5)
    by_name = info.set_index("img_name")
    demo = demo.set_index("ID")
    rows, no_info = [], 0
    for folder, (rop, stage) in lm["folders"].items():
        for p in sorted((img_root / folder).glob("*.jpg")):
            if p.name in by_name.index:
                rec = by_name.loc[p.name]
                pid, eye = str(rec["ID"]), str(rec["eye"]).upper()
            else:
                no_info += 1
                pid, eye = None, "unknown"
            d = demo.loc[pid] if pid is not None and pid in demo.index else None
            ga = float(d["ga_w"]) + float(d["ga_d"]) / 7.0 if d is not None else np.nan
            rows.append(row(
                image_id=f"szeh/{p.stem}", path=rel(p), dataset="szeh", domain="baby",
                patient_id=f"szeh/{pid}" if pid else f"szeh/img_{p.stem}", eye=eye if eye in ("OD", "OS") else "unknown",
                camera=lm["camera"], rop_label=int(rop), stage_label=int(stage),
                ga_weeks=round(ga, 3), bw_grams=float(d["bw"]) if d is not None else np.nan,
                md5=md5_file(p),
                extra={"folder": folder, "laser_scars": folder == "laser scars", "patient_id_fallback": pid is None},
            ))
    df = pd.DataFrame(rows)
    counts = df.extra.str.extract(r'"folder": "([^"]+)"')[0].value_counts()
    FINDINGS.extend([
        f"{len(df)} images, {df.patient_id.nunique()} babies ({no_info} images without an ID row); per class: "
        + ", ".join(f"{k}: {v}" for k, v in counts.items()) + ".",
        "Eye (OD/OS), gestational age (weeks + days) and birth weight come from 'zip information.xlsx'.",
        "Plus status is not annotated; camera model is not given per image (recorded as unknown).",
        "The released files do not contain an official train/test split (the spec expected one; we did not find "
        "it) -> the project's patient-level 70/15/15 split is used.",
        "Laser-scar images are treated ROP: ROP=1, stage not applicable (-1).",
    ])
    return df
