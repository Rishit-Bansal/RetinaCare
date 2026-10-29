"""Put every held-out TEST photo into data/test_images/<dataset>/<true label>/ for manual testing in the app.

Only the base TEST split is exported (photos no model trained or tuned on), plus the whole Macretina ridge set
(an external test set). Training photos are left out on purpose: uploading them would make the app look better
than it is. Files are hard links to the originals (no extra disk space; copies when linking is not possible).

Folder = the label the dataset itself gives the photo:
  farfum, czech      plus status: normal / preplus / plus     (the severity score is about plus disease)
  szeh               stage: normal / stage1 / stage2 / stage3 (no plus labels in this dataset)
  hvdropdb, macretina ROP vs no ROP: rop / no_rop              (no plus labels)

Also writes data/test_images/labels.csv (file, dataset, folder, plus_label, rop_label, stage_label, camera,
patient_id), which scripts/evaluate_app.py reads.

Usage:  python scripts/export_test_images.py [--out data/test_images]
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

import pandas as pd  # noqa: E402

PLUS = {0: "normal", 1: "preplus", 2: "plus"}
STAGE = {0: "normal", 1: "stage1", 2: "stage2", 3: "stage3"}


def folder_for(row) -> str | None:
    if row.dataset in ("farfum", "czech"):
        return PLUS.get(int(row.plus_label))
    if row.dataset == "szeh":
        return STAGE.get(int(row.stage_label))
    if row.dataset in ("hvdropdb", "macretina"):
        return {1: "rop", 0: "no_rop"}.get(int(row.rop_label))
    return None


def place(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "test_images"))
    args = ap.parse_args()
    out = Path(args.out)
    m = pd.read_parquet(ROOT / "data" / "interim" / "manifest.parquet")
    s = pd.read_parquet(ROOT / "data" / "interim" / "splits_base.parquet")
    d = m.merge(s, on="image_id")
    d = d[(d.domain == "baby") & (d.split == "test")]
    d = d[(d.dataset != "macretina") | (d.subset == "ridge_cls")]  # Macretina: the labelled ridge set only
    d = d.assign(folder=[folder_for(r) for r in d.itertuples()])
    d = d[d.folder.notna()]
    rows = []
    for r in d.itertuples():
        src = ROOT / r.path
        name = r.image_id.replace("/", "__")
        if not name.lower().endswith(src.suffix.lower()):
            name += src.suffix.lower()
        dst = out / r.dataset / r.folder / name
        place(src, dst)
        rows.append({"file": dst.relative_to(out).as_posix(), "dataset": r.dataset, "folder": r.folder,
                     "plus_label": int(r.plus_label), "rop_label": int(r.rop_label), "stage_label": int(r.stage_label),
                     "camera": r.camera, "patient_id": r.patient_id})
    labels = pd.DataFrame(rows).sort_values(["dataset", "folder", "file"])
    labels.to_csv(out / "labels.csv", index=False)
    (out / "README.txt").write_text(
        "Held-out TEST photos only (never used for training or tuning). Folder = the dataset's own label.\n"
        "farfum/czech: plus status; szeh: stage; hvdropdb/macretina: ROP vs no ROP.\n"
        "The severity score is about plus disease; photos with signs of ROP are also referred for review (ROP-signs\n"
        "rule). Stage and ROP signs are shown under 'Why this result?'. Measure the app on these photos with:\n"
        "python scripts/evaluate_app.py\n"
        "Screening support only. Not a diagnosis.\n", encoding="utf-8")
    print(f"exported {len(labels)} test photos to {out}")
    print(labels.groupby(["dataset", "folder"]).size().to_string())


if __name__ == "__main__":
    main()
