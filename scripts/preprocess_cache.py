"""Cache preprocessed images to data/processed/ (CLAUDE.md B4.7) at the sizes chosen by the GPU profile.

* sev_{S}:  every image in the manifest (baby + adult) at the severity size (adult images are only used
            for unlabelled SimCLR pretraining and OOD validation, never as severity negatives).
* seg_{U}:  images with vessel masks (adult + HVDROPDB) and baby TRAIN-split images (for Frangi
            pseudo-labels) at the U-Net size.
* seg_{D}:  HVDROPDB disc / ridge images at the disc/ridge size.

Usage: python scripts/preprocess_cache.py [--workers N] [--overwrite]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

from ropnet.config import INTERIM, gpu_profile, load_config  # noqa: E402
from ropnet.data.manifest import load_manifest  # noqa: E402
from ropnet.preprocess.cache import build_cache  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--sev-size", type=int, default=None)
    ap.add_argument("--seg-size", type=int, default=None)
    ap.add_argument("--disc-ridge-size", type=int, default=None)
    args = ap.parse_args()
    prof = gpu_profile()
    sev_size = int(load_config("severity.yaml").get("size") or prof["severity"]["size"]) \
        if (ROOT / "configs" / "severity.yaml").exists() else int(prof["severity"]["size"])
    seg_size = int(prof["unet"]["size"])
    dr_size = 512 if seg_size >= 512 else seg_size
    sev_size = args.sev_size or sev_size
    seg_size = args.seg_size or seg_size
    dr_size = args.disc_ridge_size or dr_size
    df = load_manifest()
    import pandas as pd

    splits = pd.read_parquet(INTERIM / "splits_base.parquet")
    df = df.merge(splits, on="image_id", how="left")

    jobs = [
        ("sev", sev_size, df),
        ("seg", seg_size, df[df.has_vessel_mask | ((df.domain == "baby") & (df.split == "train"))]),
        ("seg", dr_size, df[df.has_disc_mask | df.has_ridge_mask]),
    ]
    for kind, size, sub in jobs:
        t = time.time()
        out = build_cache(sub, kind, size, workers=args.workers, overwrite=args.overwrite, progress=True)
        n_err = int((out.status == "error").sum()) if len(out) else 0
        print(f"{kind}_{size}: {len(out)} images ({(out.status == 'written').sum()} written, "
              f"{(out.status == 'skipped').sum()} skipped, {n_err} errors) in {time.time() - t:.0f}s; "
              f"FOV not found for {int((~out.fov_found.astype(bool)).sum()) if len(out) else 0}")
        if n_err:
            print(out[out.status == "error"][["image_id", "error"]].head(10).to_string())


if __name__ == "__main__":
    main()
