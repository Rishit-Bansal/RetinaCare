"""Adult retinal datasets (vessel stage-1 training and robustness only).

Hard rule (CLAUDE.md B2): adult images are never labelled "no ROP" and never used as negatives for
severity training - every disease label is -1 and domain = "adult".

Layouts found on download:
  stare  extracted/imXXXX.ppm.gz + imXXXX.ah.ppm.gz (Hoover labels)  -> decompressed to converted/*.png
  hrf    extracted/{images,manual1,mask}/NN_{dr,g,h}.{jpg,JPG,tif}
  fives  extracted/FIVES.../{train,test}/{Original,Ground truth}/NNN_{A,D,G,N}.png (+ Quality Assessment.xlsx)
  drive  Kaggle mirror: DRIVE/{training,test}/{images,1st_manual,mask}/NN_{training,test}.tif / .gif
  chase  Kaggle mirror: Image_NN{L,R}.jpg with Image_NN{L,R}_1stHO.png manual masks
  aptos  Kaggle competition zip: train_images/*.png (+ train.csv DR grades, not used as labels)
"""
from __future__ import annotations

import gzip
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .common import list_images, md5_file, rel, row

FINDINGS: list[str] = []


def _decompress_stare(raw_dir: Path) -> Path:
    out = raw_dir / "converted"
    out.mkdir(exist_ok=True)
    for gz in sorted((raw_dir / "extracted").glob("*.ppm.gz")):
        dest = out / (gz.name[: -len(".ppm.gz")] + ".png")
        if not dest.exists():
            with gzip.open(gz, "rb") as fh:
                Image.open(io.BytesIO(fh.read())).save(dest)
    return out


def _to_png(src: Path, cache: Path) -> Path:
    """GIF/TIF/PPM masks or images -> PNG copies so every loader can read them."""
    if src.suffix.lower() in (".png", ".jpg", ".jpeg"):
        return src
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / (src.stem + ".png")
    if not dest.exists():
        with Image.open(src) as im:
            im.convert("RGB" if im.mode not in ("L", "1", "P") else "L").save(dest)
    return dest


def _adult_row(dataset: str, img: Path, local: str, vessel: Path | None = None, fov: Path | None = None,
               subset: str = "", extra: dict | None = None) -> dict:
    return row(
        image_id=f"{dataset}/{local}", path=rel(img), dataset=dataset, domain="adult", subset=subset,
        patient_id=f"{dataset}/{local}", camera="unknown",
        has_vessel_mask=vessel is not None, vessel_mask_path=rel(vessel) if vessel is not None else "",
        fov_mask_path=rel(fov) if fov is not None else "", md5=md5_file(img), extra=extra or {},
    )


def _stare(raw_dir: Path) -> list[dict]:
    conv = _decompress_stare(raw_dir)
    rows = []
    for img in sorted(p for p in conv.glob("im*.png") if ".ah" not in p.name):
        mask = conv / (img.stem + ".ah.png")
        rows.append(_adult_row("stare", img, img.stem, mask if mask.exists() else None,
                               extra={"annotator": "ah (Hoover)"}))
    return rows


def _hrf(raw_dir: Path) -> list[dict]:
    ex = raw_dir / "extracted"
    rows = []
    for img in sorted((ex / "images").iterdir()):
        stem = img.stem
        vessel = next(iter(sorted((ex / "manual1").glob(stem + ".*"))), None)
        fov = next(iter(sorted((ex / "mask").glob(stem + "_mask.*"))), None)
        rows.append(_adult_row("hrf", img, stem, _to_png(vessel, raw_dir / "converted") if vessel else None,
                               _to_png(fov, raw_dir / "converted") if fov else None,
                               extra={"group": {"dr": "diabetic retinopathy", "g": "glaucoma",
                                                "h": "healthy"}.get(stem.split("_")[-1].lower(), "")}))
    return rows


def _fives(raw_dir: Path) -> list[dict]:
    base = next((raw_dir / "extracted").glob("FIVES*"))
    rows = []
    for part in ("train", "test"):
        for img in sorted((base / part / "Original").glob("*.png")):
            mask = base / part / "Ground truth" / img.name
            rows.append(_adult_row("fives", img, f"{part}/{img.stem}", mask if mask.exists() else None,
                                   subset=part, extra={"official_split": "test" if part == "test" else "train",
                                                       "category": img.stem.split("_")[-1]}))
    return rows


def _drive(raw_dir: Path) -> list[dict]:
    rows = []
    imgs = [p for p in list_images(raw_dir) if "archives" not in p.parts and "converted" not in p.parts
            and p.parent.name.lower() == "images"]
    for img in sorted(imgs):
        num = img.stem.split("_")[0]
        part_dir = img.parent.parent
        vessel = next(iter(sorted((part_dir / "1st_manual").glob(f"{num}_manual1.*"))), None) \
            if (part_dir / "1st_manual").exists() else None
        fov = next(iter(sorted((part_dir / "mask").glob(f"{num}_*mask.*"))), None) \
            if (part_dir / "mask").exists() else None
        conv = raw_dir / "converted" / part_dir.name
        img_png = _to_png(img, conv)
        rows.append(_adult_row("drive", img_png, f"{part_dir.name}/{img.stem}",
                               _to_png(vessel, conv) if vessel else None, _to_png(fov, conv) if fov else None,
                               subset=part_dir.name, extra={"source": "kaggle mirror" if (raw_dir / "archives").exists()
                                                            else "official (manual step H3)"}))
    return rows


def _chase(raw_dir: Path) -> list[dict]:
    rows = []
    allimgs = [p for p in list_images(raw_dir) if "archives" not in p.parts and "converted" not in p.parts]
    by_stem = {p.stem: p for p in allimgs}
    for img in sorted(p for p in allimgs if re.fullmatch(r"Image_\d+[LR]", p.stem)):
        vessel = by_stem.get(img.stem + "_1stHO")
        r = _adult_row("chase", img, img.stem, vessel, extra={"annotator": "1stHO", "eye": img.stem[-1]})
        r["patient_id"] = f"chase/child{img.stem[6:-1]}"  # left/right eye of the same child share an id
        rows.append(r)
    return rows


def _aptos(raw_dir: Path) -> list[dict]:
    rows = []
    folder = next((p for p in raw_dir.rglob("train_images") if p.is_dir()), None)
    if folder is None:
        return rows
    for img in sorted(folder.glob("*.png")):
        rows.append(_adult_row("aptos", img, img.stem, subset="unlabelled",
                               extra={"use": "SimCLR pretraining / near-OOD only; DR grades ignored"}))
    return rows


BUILDERS = {"stare": _stare, "hrf": _hrf, "fives": _fives, "drive": _drive, "chase": _chase, "aptos": _aptos}


def build(raw_dir: Path, key: str) -> pd.DataFrame:
    FINDINGS.clear()
    rows = BUILDERS[key](raw_dir)
    df = pd.DataFrame(rows)
    if df.empty:
        FINDINGS.append("no images found")
        return df
    sizes = []
    for p in df.path.head(3):
        with Image.open(Path(rel_root()) / p) as im:
            sizes.append(f"{im.size[0]}x{im.size[1]}")
    FINDINGS.append(f"{len(df)} images ({int(df.has_vessel_mask.sum())} with vessel masks, "
                    f"{int((df.fov_mask_path != '').sum())} with FOV masks); sampled sizes {', '.join(sizes)}. "
                    "All disease labels set to -1 (adults are never ROP negatives).")
    if key == "stare":
        FINDINGS.append("Images and Hoover ('ah') labels are gzip-compressed PPM; decompressed to converted/*.png.")
    if key == "fives":
        FINDINGS.append("Official train/test folders (600/200) kept in extra.official_split; categories A/D/G/N.")
    if key == "drive":
        n_test_masks = int(df[(df.subset == "test")].has_vessel_mask.sum())
        FINDINGS.append(f"DRIVE test images with manual masks in this copy: {n_test_masks}.")
    return df


def rel_root() -> Path:
    from ropnet.config import ROOT

    return ROOT
