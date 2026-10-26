"""FARFUM-RoP adapter (Iran, RetCam Shuttle, 68 babies, 1,533 images).

Layout found on download (figshare collection 6721269):
    archives/patientNN.rar  -> extracted/patientNN/<exam-uuid>.<k>.jpg
    archives/Dataset_Labels.xlsx   two header rows (grader letter, field name), then one row per image:
        patient | image name | (grade, stage, diagnostic) x graders A..E | Label (consensus)
    archives/Dataset_Details.xlsx  Patient.id, BirthWeight, Gestation Age, Gender
Per-grader grade: 0 = not graded, 1 normal, 2 pre-plus, 3 plus. Not every grader graded every image.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .common import label_map, md5_file, rel, row, soft_from_votes

FINDINGS: list[str] = []
GRADERS = ["A", "B", "C", "D", "E"]


def _read_labels(xlsx: Path) -> pd.DataFrame:
    raw = pd.read_excel(xlsx, header=None)
    # Row 0 holds grader letters, row 1 the field names; data starts at row 2.
    cols = ["patient", "image"]
    for g in GRADERS:
        cols += [f"grade_{g}", f"stage_{g}", f"diag_{g}"]
    cols.append("label")
    df = raw.iloc[2:, : len(cols)].copy()
    df.columns = cols
    df = df.dropna(subset=["image"]).reset_index(drop=True)
    return df


def _stage_value(v, stage_map: dict) -> int | None:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    key = v if isinstance(v, str) else int(v)
    out = stage_map.get(key, stage_map.get(str(key)))
    return None if out is None or out < 0 else int(out)


def build(raw_dir: Path) -> pd.DataFrame:
    FINDINGS.clear()
    lm = label_map("farfum")
    labels = _read_labels(raw_dir / "archives" / "Dataset_Labels.xlsx")
    details = pd.read_excel(raw_dir / "archives" / "Dataset_Details.xlsx")
    details.columns = ["patient", "bw", "ga", "gender"]
    details = details.set_index("patient")
    img_root = raw_dir / "extracted"
    files = {p.stem: p for p in img_root.rglob("*.jpg")}
    stage_map = {k: v for k, v in lm["stage_values"].items()}

    rows, missing_files, n_votes = [], 0, Counter()
    disagree = 0
    for _, r in labels.iterrows():
        stem = str(r["image"]).strip()
        path = files.get(stem)
        if path is None:
            missing_files += 1
            continue
        votes = [int(r[f"grade_{g}"]) - 1 for g in GRADERS
                 if pd.notna(r[f"grade_{g}"]) and int(r[f"grade_{g}"]) in (1, 2, 3)]
        n_votes[len(votes)] += 1
        consensus = int(r["label"]) - 1
        soft = soft_from_votes(votes)
        if soft is None:  # no individual grade: fall back to consensus one-hot (counted below)
            soft = [1.0 if i == consensus else 0.0 for i in range(3)]
        if len(set(votes)) > 1:
            disagree += 1
        counts = Counter(votes)
        top = max(counts.values()) if counts else 0
        tied = sorted(k for k, v in counts.items() if v == top)
        majority = consensus if (len(tied) != 1) else tied[0]
        stages = [s for s in (_stage_value(r[f"stage_{g}"], stage_map) for g in GRADERS) if s is not None]
        if stages:
            sc = Counter(stages)
            st_top = max(sc.values())
            stage = max(k for k, v in sc.items() if v == st_top)
        else:
            stage = -1
        patient = str(r["patient"]).strip()
        det = details.loc[patient] if patient in details.index else None
        rows.append(row(
            image_id=f"farfum/{patient}/{stem}", path=rel(path), dataset="farfum", domain="baby",
            patient_id=f"farfum/{patient}", camera=lm["camera"],
            plus_label=consensus, plus_soft=soft, n_graders=len(votes),
            rop_label=1 if stages else -1, stage_label=stage, bleeding_label=-1,
            ga_weeks=float(det["ga"]) if det is not None else np.nan,
            bw_grams=float(det["bw"]) if det is not None else np.nan,
            md5=md5_file(path),
            extra={"votes": votes, "majority_vote": majority, "consensus": consensus,
                   "grader_stages": stages, "exam": stem.split(".")[0],
                   "diagnostic": [str(r[f"diag_{g}"]) for g in GRADERS if pd.notna(r[f"diag_{g}"])]},
        ))
    df = pd.DataFrame(rows)
    FINDINGS.extend([
        f"{len(df)} images matched to label rows ({missing_files} label rows without an image file), "
        f"{df.patient_id.nunique()} babies, camera RetCam Shuttle (single camera per paper).",
        "Per-grader plus grades exist for graders A-E (0 = not graded). Valid grades per image: "
        + ", ".join(f"{k} grader(s): {v} images" for k, v in sorted(n_votes.items())) + ".",
        f"Images where graders disagree: {disagree}. Soft labels = vote shares over the graders who graded "
        "the image (not /5, because no image was graded by all five). O2 is therefore possible with this release.",
        "Consensus 'Label' (Medical Advisory Team) is used as plus_label (evaluation ground truth); majority vote "
        "(ties -> consensus) is kept in extra.majority_vote for the RQ1 hard-label arm.",
        "Consensus distribution: " + ", ".join(f"{k}: {v}" for k, v in
                                                df.plus_label.map({0: 'normal', 1: 'pre-plus', 2: 'plus'})
                                                .value_counts().items()) + ".",
        "Stage per grader (1-5, '?') -> majority stage (>=3 merged); ROP status = 1 when a stage was given, else "
        "unknown. Eye side and post-menstrual age are not provided.",
    ])
    return df
