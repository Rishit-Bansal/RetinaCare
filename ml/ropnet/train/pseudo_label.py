"""Frangi pseudo-labels for vessel self-training (CLAUDE.md B5.2 stage 3; O3, G4).

For each unlabelled infant image of the base TRAIN split (never val / test / external)::

    v = frangi(green_clahe, sigmas=range(1, 6), black_ridges=True) * fov
    hi, lo = quantile(v[fov], [0.92, 0.60])
    filter_vessel = v >= hi;  filter_band = lo < v < hi;  filter_background = v <= lo
    model_vessel  = P_stage2(vessel) >= 0.5

    mask   = filter_vessel & model_vessel                      (both say vessel)
    ignore = NOT [(filter_vessel & model_vessel) OR (filter_background & model_background)] OR outside FOV

i.e. a pixel gets a loss only where the Frangi filter and the stage-2 model agree; the uncertain band, every
disagreement and everything outside the FOV are ignored. Output: ``data/processed/pseudo_r{round}/{safe_id}.png``
(mask) and ``{safe_id}_ignore.png`` (uint8 0/255, preprocessed ``size x size`` coordinates; read by
``ropnet.data.datasets.SegDataset(pseudo_root=...)``) plus ``pseudo_meta.json``.

Rounds: round 1 uses the ``adult2infant`` model; round N >= 2 uses the model trained on round N-1. Before
generating round N >= 2, the held-out Dice of that model is compared with the Dice of the model it was initialised
from; if it dropped, round N is not generated (``STOPPED.json`` is written, the previous round is kept, and
``train_seg --stage pseudo`` on this root records a skipped run). The comparison uses the validation carve-out by
default (``configs/vessel.yaml: pseudo.stop_metric``) so the infant test set is never used for a decision.

    python -m ropnet.train.pseudo_label --model models/runs/vessel_adult2infant/best.pt --round 1 --max-images 2000
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch

from ropnet.config import DISCLAIMER, MANIFEST_PATH, PROCESSED, ROOT, load_config, load_json, save_json
from ropnet.data.manifest import load_manifest
from ropnet.data.splits import load_base_splits
from ropnet.preprocess.augment import normalize_image
from ropnet.preprocess.cache import safe_id, write_png
from ropnet.preprocess.pipeline import load_image, preprocess_image

__all__ = ["frangi_vesselness", "frangi_pseudo_labels", "combine_with_model", "select_images", "load_vessel_model",
           "load_seg_inputs", "predict_vessel_prob", "stop_check", "main"]

log = logging.getLogger("ropnet.train.pseudo_label")


# ============================================================================================ core
def frangi_vesselness(green: np.ndarray, fov: np.ndarray, sigmas: Sequence[float] = range(1, 6),
                      black_ridges: bool = True) -> np.ndarray:
    """Frangi vesselness of the CLAHE'd green channel, zero outside the FOV (float64, ``H x W``)."""
    from skimage.filters import frangi

    g = green.astype(np.float64) / 255.0 if green.dtype == np.uint8 else green.astype(np.float64)
    v = frangi(g, sigmas=list(sigmas), black_ridges=black_ridges)
    v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
    return v * fov.astype(bool)


def frangi_pseudo_labels(green: np.ndarray, fov: np.ndarray, hi_q: float = 0.92, lo_q: float = 0.60,
                         sigmas: Sequence[float] = range(1, 6), black_ridges: bool = True,
                         vesselness: np.ndarray | None = None) -> dict[str, Any]:
    """Frangi three-way split (B5.2): ``vessel`` (v >= hi), ``band`` (lo < v < hi), ``background`` (v <= lo).

    Quantiles are taken over the FOV pixels. Pixels outside the FOV are in none of the three sets. A vessel pixel
    must also have ``v > 0`` (if the FOV is mostly flat, a zero quantile would otherwise mark everything vessel).

    Returns:
        ``{"v", "hi", "lo", "vessel", "band", "background"}`` (boolean ``H x W`` masks).
    """
    fov = fov.astype(bool)
    v = frangi_vesselness(green, fov, sigmas, black_ridges) if vesselness is None else vesselness * fov
    if not fov.any():
        z = np.zeros(fov.shape, dtype=bool)
        return {"v": v, "hi": 0.0, "lo": 0.0, "vessel": z, "band": z.copy(), "background": z.copy()}
    hi, lo = np.quantile(v[fov], [hi_q, lo_q])
    vessel = (v >= hi) & (v > 0) & fov
    band = (v > lo) & (v < hi) & fov
    background = fov & ~vessel & ~band
    return {"v": v, "hi": float(hi), "lo": float(lo), "vessel": vessel, "band": band, "background": background}


def combine_with_model(f: dict[str, Any], model_prob: np.ndarray | None, fov: np.ndarray,
                       threshold: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Keep pixels where the Frangi filter and the stage-2 model agree (B5.2).

    Returns:
        ``(mask, ignore)`` booleans: ``mask`` = both say vessel; ``ignore`` = everything that is not an agreed
        vessel or an agreed background pixel (uncertain band, disagreements, outside the FOV). Without a model
        (``model_prob=None``) the filter alone decides (band and outside FOV ignored).
    """
    fov = fov.astype(bool)
    if model_prob is None:
        pos = f["vessel"]
        neg = f["background"]
    else:
        mv = model_prob >= threshold
        pos = f["vessel"] & mv
        neg = f["background"] & ~mv
    mask = pos & fov
    ignore = ~((pos | neg) & fov)
    return mask, ignore


# ============================================================================================ data / model
def select_images(manifest: pd.DataFrame, base: pd.DataFrame, max_images: int | None, seed: int = 42,
                  datasets: Sequence[str] | None = None, per_dataset_balance: bool = True) -> pd.DataFrame:
    """Unlabelled infant images of the base TRAIN split (no real vessel mask), optionally capped.

    The cap is spread equally over datasets (deterministic), so one large dataset does not dominate.
    Images that share a ``patient_id`` or an image file (``md5``) with any real-vessel-mask image are excluded:
    HVDROPDB ships the same file in several subsets, and such a copy of a vessel held-out (test / validation)
    image must never be pseudo-labelled (B3 / B5.2).
    """
    lookup = dict(zip(base["image_id"].astype(str), base["split"].astype(str)))
    has_mask = manifest["has_vessel_mask"].fillna(False).astype(bool)
    masked_pids = set(manifest.loc[has_mask, "patient_id"].astype(str)) - {""}
    masked_md5 = (set(manifest.loc[has_mask, "md5"].astype(str)) - {""}) if "md5" in manifest.columns else set()
    linked = manifest["patient_id"].astype(str).isin(masked_pids)
    if masked_md5:
        linked |= manifest["md5"].astype(str).isin(masked_md5)
    m = manifest[(manifest["domain"].astype(str) == "baby") & ~has_mask & ~linked].copy()
    m["_split"] = m["image_id"].astype(str).map(lookup)
    m = m[m["_split"] == "train"].drop(columns=["_split"])
    if datasets:
        m = m[m["dataset"].astype(str).isin([str(d) for d in datasets])]
    m = m.sort_values("image_id").reset_index(drop=True)
    if not max_images or len(m) <= max_images:
        return m
    rng = np.random.default_rng(seed)
    if not per_dataset_balance:
        return m.iloc[np.sort(rng.choice(len(m), int(max_images), replace=False))].reset_index(drop=True)
    names = sorted(m["dataset"].astype(str).unique())
    quota = {d: 0 for d in names}
    sizes = {d: int((m["dataset"] == d).sum()) for d in names}
    left = int(max_images)
    while left > 0:  # water-filling: equal share, leftover from small datasets goes to the others
        open_ = [d for d in names if quota[d] < sizes[d]]
        if not open_:
            break
        share = max(1, left // len(open_))
        for d in open_:
            add = min(share, sizes[d] - quota[d], left)
            quota[d] += add
            left -= add
            if left <= 0:
                break
    parts = []
    for d in names:
        idx = np.flatnonzero(m["dataset"].to_numpy() == d)
        parts.append(np.sort(rng.choice(idx, quota[d], replace=False)))
    return m.iloc[np.sort(np.concatenate(parts))].reset_index(drop=True)


def load_vessel_model(path: str | Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load a vessel U-Net checkpoint written by ``train_seg`` (``model`` + ``model_config``)."""
    from ropnet.models.unet import build_unet

    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = ROOT / p
    state = torch.load(p, map_location="cpu", weights_only=False)
    mc = dict(state.get("model_config") or {})
    model = build_unet(encoder=str(mc.get("encoder", "efficientnet-b3")), in_channels=int(mc.get("in_channels", 4)),
                       classes=1, encoder_weights=None, decoder_attention_type=mc.get("decoder_attention_type"))
    model.load_state_dict(state["model"])
    return model.to(device).eval(), mc


@torch.no_grad()
def predict_vessel_prob(model: torch.nn.Module, rgb: np.ndarray, green: np.ndarray, device: torch.device) -> np.ndarray:
    """Vessel probability ``H x W`` for one preprocessed image (4-channel input as in training)."""
    x = np.concatenate([normalize_image(rgb), (green.astype(np.float32) / 255.0)[None]], axis=0)
    t = torch.from_numpy(np.ascontiguousarray(x))[None].to(device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        logits = model(t)
    return torch.sigmoid(logits.float())[0, 0].cpu().numpy()


def load_seg_inputs(image_id: str, path: str, size: int, data_root: Path,
                    cache_root: Path | None = None) -> dict[str, Any]:
    """Preprocessed ``rgb`` (uint8 ``S x S x 3``), CLAHE'd ``green`` (uint8) and ``fov`` (bool) for one image.

    Reads the ``seg_{size}`` cache (``ropnet.preprocess.cache``) when all three files exist, otherwise
    preprocesses on the fly with ``preprocess_image(..., vessel=True)`` (identical pipeline). ``cached`` tells which.
    """
    from ropnet.preprocess.cache import cached_paths, read_png

    paths = cached_paths(image_id, "seg", size, cache_root)
    if all(paths[k].exists() for k in ("image", "green", "fov")):
        rgb = read_png(paths["image"])
        green = read_png(paths["green"], gray=True)
        fov = read_png(paths["fov"], gray=True) > 127
        if rgb.shape[:2] == (size, size) and green.shape == (size, size) and fov.shape == (size, size):
            return {"rgb": rgb, "green": green, "fov": fov, "cached": True}
    p = Path(path)
    res = preprocess_image(load_image(p if p.is_absolute() else data_root / p), size, vessel=True)
    assert res.green is not None
    return {"rgb": res.image, "green": res.green, "fov": res.fov, "cached": False}


def stop_check(model_path: str | Path, metric: str = "val_dice") -> dict[str, Any]:
    """Compare the held-out Dice of the model at ``model_path`` with the Dice of the model it was initialised
    from (both read from their runs' ``metrics.json``). ``{"stop": bool, "reason", "current", "previous"}``."""
    p = Path(model_path)
    if not p.is_absolute() and not p.exists():
        p = ROOT / p
    key = "val" if metric == "val_dice" else "infant_test"
    cur_m = p.parent / "metrics.json"
    if not cur_m.exists():
        return {"stop": False, "reason": f"no metrics.json next to {p}; not checked", "current": None,
                "previous": None}
    cur = load_json(cur_m)
    init = (cur.get("init") or {}).get("init_path")
    cur_v = (cur.get(key) or {}).get("dice_mean")
    prev_v = None
    if init:
        ip = Path(init)
        if not ip.is_absolute() and not ip.exists():
            ip = ROOT / ip
        pm = ip.parent / "metrics.json"
        if pm.exists():
            prev_v = (load_json(pm).get(key) or {}).get("dice_mean")
    if cur_v is None or prev_v is None:
        return {"stop": False, "reason": "previous / current Dice unavailable; not checked", "current": cur_v,
                "previous": prev_v, "metric": metric}
    stop = float(cur_v) < float(prev_v)
    reason = (f"held-out {metric} dropped ({float(cur_v):.4f} < {float(prev_v):.4f}); keeping the previous round"
              if stop else f"held-out {metric} did not drop ({float(cur_v):.4f} >= {float(prev_v):.4f})")
    return {"stop": stop, "reason": reason, "current": float(cur_v), "previous": float(prev_v), "metric": metric}


# ============================================================================================ CLI
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m ropnet.train.pseudo_label",
                                description="Frangi pseudo-labels for unlabelled infant TRAIN-split images.")
    p.add_argument("--model", required=True, help="stage-2 vessel checkpoint (round 1: vessel_adult2infant/best.pt)")
    p.add_argument("--round", type=int, default=1, dest="round_")
    p.add_argument("--max-images", type=int, default=None)
    p.add_argument("--config", default="configs/vessel.yaml", help="reads the 'pseudo' section")
    p.add_argument("--size", type=int, default=None, help="preprocessed size (default: the model's training size)")
    p.add_argument("--out-root", default=None, help="parent directory (default data/processed)")
    p.add_argument("--manifest", default=None)
    p.add_argument("--splits", default=None)
    p.add_argument("--data-root", default=None)
    p.add_argument("--cache-root", default=None, help="preprocessing cache root (default data/processed)")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--force", action="store_true", help="regenerate even if the output already exists")
    p.add_argument("--no-stop-check", action="store_true", help="skip the 'held-out Dice dropped' rule")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    from ropnet.train.common import config_path, select_device, setup_logging

    setup_logging()
    args = build_parser().parse_args(argv)
    cfg = load_config(config_path(args.config))
    pc = dict(cfg.get("pseudo", {}) or {})
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    out_root = Path(args.out_root) if args.out_root else PROCESSED
    out = out_root / f"pseudo_r{int(args.round_)}"
    if (out / "pseudo_meta.json").exists() and not args.force:
        print(f"[pseudo_label] {out} already complete; skipping (use --force to regenerate)")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    if args.round_ >= 2 and not args.no_stop_check:
        chk = stop_check(args.model, str(pc.get("stop_metric", "val_dice")))
        log.info("round %d stop check: %s", args.round_, chk["reason"])
        if chk["stop"]:
            save_json(out / "STOPPED.json", {**chk, "round": int(args.round_), "model": str(args.model),
                                             "created": time.strftime("%Y-%m-%d %H:%M:%S")})
            print(f"[pseudo_label] round {args.round_} not generated: {chk['reason']}")
            return 0
    if (out / "STOPPED.json").exists():
        (out / "STOPPED.json").unlink()

    device = select_device(args.device or "auto")
    model, mc = load_vessel_model(args.model, device)
    size = int(args.size or mc.get("size") or 512)
    manifest = load_manifest(args.manifest or MANIFEST_PATH)
    base = load_base_splits(args.splits or None)
    max_images = args.max_images if args.max_images is not None else pc.get("max_images")
    rows = select_images(manifest, base, max_images, seed, pc.get("datasets"))
    # never val / test / external: re-checked against the base split
    lookup = dict(zip(base["image_id"].astype(str), base["split"].astype(str)))
    assert all(lookup.get(i) == "train" for i in rows["image_id"].astype(str)), "non-train image selected"
    data_root = Path(args.data_root) if args.data_root else ROOT
    hi_q, lo_q = float(pc.get("hi_quantile", 0.92)), float(pc.get("lo_quantile", 0.60))
    sig = pc.get("sigmas", [1, 2, 3, 4, 5])
    thr = float(pc.get("model_threshold", 0.5))
    stats: list[dict[str, Any]] = []
    t0 = time.time()
    cache_root = Path(args.cache_root) if args.cache_root else None
    n_cached = 0
    for k, r in enumerate(rows.itertuples(index=False)):
        try:
            got = load_seg_inputs(str(r.image_id), str(r.path), size, data_root, cache_root)
            n_cached += int(got["cached"])
            rgb, green, fov = got["rgb"], got["green"], got["fov"]
            f = frangi_pseudo_labels(green, fov, hi_q, lo_q, sig, True)
            prob = predict_vessel_prob(model, rgb, green, device)
            mask, ignore = combine_with_model(f, prob, fov, thr)
            stem = safe_id(str(r.image_id))
            write_png(out / f"{stem}.png", mask)
            write_png(out / f"{stem}_ignore.png", ignore)
            n_fov = max(int(fov.sum()), 1)
            stats.append({"image_id": str(r.image_id), "dataset": str(r.dataset), "hi": f["hi"], "lo": f["lo"],
                          "pos_frac": float(mask.sum() / n_fov),
                          "neg_frac": float((~ignore & ~mask & fov).sum() / n_fov),
                          "ignore_frac_fov": float((ignore & fov).sum() / n_fov)})
        except Exception as exc:  # noqa: BLE001 - one unreadable image must not stop the round
            log.warning("pseudo-label failed for %s: %s", r.image_id, exc)
        if (k + 1) % 100 == 0:
            log.info("pseudo-labels: %d/%d (%.1f s)", k + 1, len(rows), time.time() - t0)
    st = pd.DataFrame(stats)
    st.to_csv(out / "index.csv", index=False)
    meta = {"round": int(args.round_), "model": str(args.model), "size": size, "n_images": len(stats),
            "n_selected": len(rows), "n_from_cache": n_cached, "hi_quantile": hi_q, "lo_quantile": lo_q,
            "sigmas": list(sig),
            "black_ridges": True, "model_threshold": thr, "source_split": "train (base splits)",
            "datasets": {str(k): int(v) for k, v in st["dataset"].value_counts().items()} if len(st) else {},
            "mean_pos_frac": float(st["pos_frac"].mean()) if len(st) else None,
            "mean_ignore_frac_fov": float(st["ignore_frac_fov"].mean()) if len(st) else None,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"), "disclaimer": DISCLAIMER}
    save_json(out / "pseudo_meta.json", meta)
    print(f"[pseudo_label] round {args.round_}: {len(stats)} pseudo-labels -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
