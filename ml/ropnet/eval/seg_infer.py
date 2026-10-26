"""Run trained vessel / disc / ridge U-Nets (PyTorch checkpoints) on manifest rows for the explainability study.

Outputs per image: vessel probability (uint8 PNG, preprocessed seg-size coordinates), FOV and the disc estimate
(``disc_from_prob`` on the disc U-Net output, rescaled to the vessel map's coordinates).
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch

from ropnet.config import PROCESSED, ROOT, RUNS
from ropnet.preprocess import preprocess_image
from ropnet.preprocess.augment import IMAGENET_MEAN, IMAGENET_STD
from ropnet.preprocess.cache import safe_id

EXPLAIN_ROOT = PROCESSED / "explain"


def load_seg(run_name: str, device: str | None = None) -> tuple[torch.nn.Module, dict]:
    from ropnet.models.unet import build_unet

    state = torch.load(RUNS / run_name / "best.pt", map_location="cpu", weights_only=False)
    mc = state.get("model_config") or {}
    if not mc:
        import yaml

        cfg = yaml.safe_load(open(RUNS / run_name / "config.yaml", encoding="utf-8"))
        mc = {"encoder": cfg["model"].get("encoder", "efficientnet-b3"), "in_channels": cfg["model"]["in_channels"],
              "size": cfg["train"]["size"], "decoder_attention_type": cfg["model"].get("decoder_attention_type")}
    model = build_unet(encoder=mc["encoder"], in_channels=int(mc["in_channels"]), classes=1, encoder_weights=None,
                       decoder_attention_type=mc.get("decoder_attention_type"))
    model.load_state_dict(state["model"])
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    return model.to(dev).eval(), mc


def _to_input(res, in_channels: int) -> np.ndarray:
    rgb = (res.image.astype(np.float32) / 255.0 - np.asarray(IMAGENET_MEAN, np.float32)) / np.asarray(IMAGENET_STD, np.float32)
    chans = [rgb.transpose(2, 0, 1)]
    if in_channels == 4:
        chans.append((res.green.astype(np.float32) / 255.0)[None])
    return np.concatenate(chans, 0)


@torch.no_grad()
def predict_seg(run_name: str, rows: pd.DataFrame, out_dir: Path, batch: int = 8) -> pd.DataFrame:
    """Write ``{safe_id}.png`` probability maps (0-255) + ``{safe_id}_fov.png``; skip existing; return an index."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model, mc = load_seg(run_name)
    size, cin = int(mc["size"]), int(mc["in_channels"])
    dev = next(model.parameters()).device
    recs, todo = [], []
    for r in rows.itertuples():
        p = out_dir / f"{safe_id(r.image_id)}.png"
        recs.append({"image_id": r.image_id, "prob_path": str(p), "fov_path": str(out_dir / f"{safe_id(r.image_id)}_fov.png"),
                     "size": size})
        if not p.exists():
            todo.append(r)
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        res = [preprocess_image(str(ROOT / r.path), size=size, vessel=cin == 4) for r in chunk]
        x = torch.from_numpy(np.stack([_to_input(rr, cin) for rr in res])).to(dev)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            prob = torch.sigmoid(model(x).float()).cpu().numpy()[:, 0]
        for r, rr, pr in zip(chunk, res, prob):
            pr = pr * rr.fov
            cv2.imwrite(str(out_dir / f"{safe_id(r.image_id)}.png"), np.clip(pr * 255 + 0.5, 0, 255).astype(np.uint8))
            cv2.imwrite(str(out_dir / f"{safe_id(r.image_id)}_fov.png"), rr.fov.astype(np.uint8) * 255)
    (out_dir / "index.json").write_text(json.dumps({"run": run_name, "size": size, "n": len(recs)}))
    return pd.DataFrame(recs)


def disc_estimates(disc_idx: pd.DataFrame, target_size: int) -> dict[str, dict[str, Any]]:
    """Disc centre/diameter from disc probability maps, rescaled to ``target_size`` coordinates."""
    from ropnet.explain.vessel_features import disc_from_prob

    out = {}
    for r in disc_idx.itertuples():
        prob = cv2.imread(r.prob_path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        fov = cv2.imread(r.fov_path, cv2.IMREAD_GRAYSCALE) > 127
        d = disc_from_prob(prob, fov=fov)
        s = target_size / float(r.size)
        out[r.image_id] = {"x": float(d["x"]) * s, "y": float(d["y"]) * s, "diameter_px": float(d["diameter_px"]) * s,
                           "found": bool(d["found"])}
    return out


def _features_one(task: tuple) -> dict[str, Any]:
    image_id, prob_path, fov_path, disc, factors = task
    from ropnet.explain.vessel_features import radius_sensitivity, vessel_features

    prob = cv2.imread(prob_path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    fov = cv2.imread(fov_path, cv2.IMREAD_GRAYSCALE) > 127
    feats = vessel_features(None, prob, disc, fov=fov)
    out = {"image_id": image_id, **{k: feats[k] for k in feats}}
    if factors:
        sens = radius_sensitivity(None, prob, disc, factors=tuple(factors), fov=fov)
        for f, fd in sens.items():
            for k in ("tortuosity_top10", "tortuosity_median", "width_top20_px", "density"):
                out[f"{k}@{f}"] = fd.get(k)
    return out


def compute_features(vessel_idx: pd.DataFrame, discs: dict[str, dict], factors: tuple = (),
                     workers: int | None = None, cache: Path | None = None) -> pd.DataFrame:
    """Vessel features per image (multiprocessing); ``cache`` (parquet) is reused when it covers every image."""
    if cache is not None and Path(cache).exists():
        old = pd.read_parquet(cache)
        need = set(vessel_idx.image_id)
        has_factors = all(f"density@{f}" in old.columns for f in factors)
        if need.issubset(set(old.image_id)) and has_factors:
            return old[old.image_id.isin(need)].reset_index(drop=True)
    out = _compute_features(vessel_idx, discs, factors, workers)
    if cache is not None:
        out.to_parquet(cache, index=False)
    return out


def _compute_features(vessel_idx: pd.DataFrame, discs: dict[str, dict], factors: tuple = (),
                      workers: int | None = None) -> pd.DataFrame:
    tasks = [(r.image_id, r.prob_path, r.fov_path, discs.get(r.image_id) or
              {"x": r.size / 2, "y": r.size / 2, "diameter_px": 0.12 * r.size, "found": False}, factors)
             for r in vessel_idx.itertuples()]
    workers = workers or max(1, (os.cpu_count() or 4) - 4)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_features_one, tasks, chunksize=16))
    return pd.DataFrame(rows)
