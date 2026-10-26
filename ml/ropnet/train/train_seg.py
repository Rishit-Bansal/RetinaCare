"""Train the vessel / optic-disc / ridge U-Nets (CLAUDE.md B5.2, B5.3, B5.5 S3; Module 3: O3, G4, RQ3/RQ4).

    python -m ropnet.train.train_seg --config configs/vessel.yaml --stage adult|infant|adult2infant|pseudo
        [--init PATH] [--pseudo-root PATH] [--run-name NAME] [--resume] [--epochs N]
    python -m ropnet.train.train_seg --config configs/disc.yaml  --task disc
    python -m ropnet.train.train_seg --config configs/ridge.yaml --task ridge

Vessel stages (the four ablation rows of B5.2, all evaluated on the same infant held-out set):

==============  ==========================================  =====================================  ==============
stage           training data                               initialisation                         ablation row
==============  ==========================================  =====================================  ==============
adult           DRIVE / STARE / CHASE / HRF / FIVES masks   ImageNet encoder                       adult only
infant          HVDROPDB vessel masks (80 % part)           ImageNet encoder                       infant only
adult2infant    HVDROPDB vessel masks (80 % part)           ``adult`` checkpoint                   adult -> infant
pseudo          HVDROPDB masks + Frangi pseudo-labels       ``adult2infant`` (or previous round)   + pseudo-labels
==============  ==========================================  =====================================  ==============

The HVDROPDB masks are split 80/20 at patient level (``ropnet.data.splits.seg_holdout``, stratified by camera,
seed from ``configs/splits.yaml``). The 20 % is the infant test set: it is never trained on (asserted) and never
used for model selection. Model selection / early stopping uses a validation carve-out of the 80 % part (and, for
the adult stage, a 10 % adult validation split). Training uses random crops of the preprocessed image; validation
and testing use the full image. Loss: Dice + BCE with ignore masks (outside the FOV, pseudo-label uncertain band).
"""
from __future__ import annotations

import argparse
import logging
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import WeightedRandomSampler

from ropnet.config import DISCLAIMER, MANIFEST_PATH, ROOT, gpu_profile, load_config, load_json
from ropnet.data.datasets import SegDataset
from ropnet.data.manifest import load_manifest
from ropnet.data.samplers import balanced_weights
from ropnet.data.splits import load_base_splits, load_splits_config, seg_holdout
from ropnet.eval.metrics import dice, iou, json_safe
from ropnet.losses.seg import dice_bce_loss
from ropnet.models.unet import TASK_CHANNELS, build_unet
from ropnet.preprocess.cache import safe_id
from ropnet.train.common import (
    EarlyStopping,
    GpuMonitor,
    MLflowLogger,
    OOMPolicy,
    RunContext,
    apply_overrides,
    config_path,
    make_amp,
    make_checkpoint,
    make_loader,
    make_scheduler,
    move_to_device,
    pad_batch,
    resolve_profile,
    restore_checkpoint,
    seed_everything,
    select_device,
    setup_logging,
    train_epoch,
)

log = logging.getLogger("ropnet.train.seg")

STAGES = ("adult", "infant", "adult2infant", "pseudo")
ABLATION_ROW = {"adult": "adult only", "infant": "infant only", "adult2infant": "adult -> infant",
                "pseudo": "+ pseudo-labels"}
DEFAULT_ADULT = ("drive", "stare", "chase", "hrf", "fives")


# ============================================================================================ CLI / config
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m ropnet.train.train_seg",
                                description="Train vessel / disc / ridge U-Nets (screening support only).")
    p.add_argument("--config", default="configs/vessel.yaml")
    p.add_argument("--task", choices=["vessel", "disc", "ridge"], default=None)
    p.add_argument("--stage", choices=list(STAGES), default=None, help="vessel training stage (B5.2)")
    p.add_argument("--init", default=None, help="segmentation checkpoint to initialise from (best.pt / last.pt)")
    p.add_argument("--pseudo-root", default=None, help="pseudo-label directory (stage pseudo; default "
                                                       "data/processed/pseudo_r1)")
    p.add_argument("--encoder-weights", default=None, help="imagenet | none (encoder init when --init is not used)")
    p.add_argument("--run-name", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--force", action="store_true", help="re-run even if the run is marked DONE")
    p.add_argument("--max-train-images", type=int, default=None)
    p.add_argument("--manifest", default=None)
    p.add_argument("--splits", default=None, help="base splits parquet (pseudo-label provenance check)")
    p.add_argument("--runs-root", default=None)
    p.add_argument("--cache-root", default=None)
    p.add_argument("--data-root", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", dest="overrides")
    return p


def _round32(v: int) -> int:
    return max(32, int(v) // 32 * 32)


def resolve_config(args: argparse.Namespace) -> dict[str, Any]:
    cfg = apply_overrides(load_config(config_path(args.config)), args.overrides)
    for k in ("model", "train", "data", "stages", "pseudo", "mlflow", "eval"):
        cfg.setdefault(k, {})
    task = args.task or cfg.get("task", "vessel")
    if task not in TASK_CHANNELS:
        raise ValueError(f"unknown task {task!r}")
    cfg["task"] = task
    stage = args.stage or cfg.get("stage") or ("infant" if task != "vessel" else None)
    if stage is None:
        raise SystemExit("train_seg: --stage adult|infant|adult2infant|pseudo is required for the vessel task")
    if task != "vessel" and stage != "infant":
        raise SystemExit("train_seg: disc / ridge U-Nets have a single stage (HVDROPDB masks)")
    cfg["stage"] = stage
    st = dict(cfg["stages"].get(stage, {}) or {})
    cfg["train"] = {**cfg["train"], **{k: v for k, v in st.items() if k != "init"}}
    # explicit ``--set train.X=...`` overrides beat the per-stage defaults
    cfg = apply_overrides(cfg, [o for o in (args.overrides or []) if o.startswith("train.")])
    if args.init:
        cfg["init"] = args.init
    elif cfg.get("init") is None:
        cfg["init"] = st.get("init")
    if args.pseudo_root:
        cfg["pseudo"]["root"] = args.pseudo_root
    if stage == "pseudo":
        cfg["pseudo"]["root"] = cfg["pseudo"].get("root") or "data/processed/pseudo_r1"
    if args.encoder_weights:
        cfg["model"]["encoder_weights"] = None if args.encoder_weights.lower() == "none" else args.encoder_weights
    cfg["model"]["in_channels"] = TASK_CHANNELS[task]
    if args.epochs is not None:
        cfg["train"]["epochs"] = int(args.epochs)
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    cfg["seed"] = int(cfg.get("seed", 42))
    for flag in ("manifest", "splits", "cache_root", "data_root"):
        if getattr(args, flag, None):
            cfg["data"][flag] = getattr(args, flag)
    if args.max_train_images is not None:
        cfg["data"]["max_train_images"] = int(args.max_train_images)
    if args.device:
        cfg["train"]["device"] = args.device
    if args.num_workers is not None:
        cfg["train"]["num_workers"] = int(args.num_workers)
    prof = gpu_profile()
    # vessel U-Net: profile "unet" section; disc / ridge: "disc_ridge" (B12; falls back to "unet")
    unet = (prof.get("disc_ridge") if task != "vessel" else None) or prof.get("unet", {}) or {}
    res = resolve_profile(cfg["train"], unet, ("size", "batch", "accum"))
    size = int(res["size"] or 512)
    if cfg["train"].get("max_size"):
        size = min(size, int(cfg["train"]["max_size"]))
    cfg["train"]["size"] = _round32(size)
    cfg["train"]["batch"] = int(res["batch"] or 2)
    cfg["train"]["accum"] = int(res["accum"] or 1)
    crop = cfg["train"].get("crop")
    if crop is None:
        frac = float(cfg["train"].get("crop_frac", 0.5))
        crop = _round32(int(cfg["train"]["size"] * frac))
    cfg["train"]["crop"] = min(_round32(int(crop)), cfg["train"]["size"])
    cfg["train"]["gpu_profile"] = prof.get("profile", "unknown")
    cfg["run_name"] = args.run_name or cfg.get("run_name") or (f"vessel_{stage}" if task == "vessel" else task)
    return cfg


# ============================================================================================ data
def _mask_rows(manifest: pd.DataFrame, task: str) -> pd.DataFrame:
    has, path = f"has_{task}_mask", f"{task}_mask_path"
    keep = manifest[has].fillna(False).astype(bool) & (manifest[path].fillna("").astype(str) != "")
    return manifest[keep]


def infant_partition(manifest: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """HVDROPDB masks of the task -> ``train`` / ``val`` (carved out of the 80 %) / ``test`` (the 20 % hold-out)."""
    task = cfg["task"]
    data = cfg["data"]
    sh = load_splits_config().get("seg_holdout", {}) or {}
    frac = float(data.get("holdout_frac", sh.get("frac", 0.2)))
    hseed = int(sh.get("seed", 42))
    strat = sh.get("stratify_col", "camera")
    rows = _mask_rows(manifest, task)
    rows = rows[rows["dataset"].astype(str) == str(data.get("infant_dataset", "hvdropdb"))]
    if data.get("infant_subset"):
        sub = rows[rows["subset"].astype(str) == str(data["infant_subset"])]
        rows = sub if len(sub) else rows
    empty = rows.iloc[0:0]
    if len(rows) == 0:
        return {"train": empty, "val": empty, "test": empty}
    held = seg_holdout(rows, frac=frac, seed=hseed, stratify_col=strat)
    test = held[held["split"] == "test"].drop(columns=["split"])
    part = held[held["split"] == "train"].drop(columns=["split"])
    vfrac = float(data.get("val_frac", 0.15))
    if len(part) >= 4 and vfrac > 0:
        v = seg_holdout(part, frac=vfrac, seed=hseed + 1, stratify_col=strat)
        val = v[v["split"] == "test"].drop(columns=["split"])
        train = v[v["split"] == "train"].drop(columns=["split"])
    else:
        train, val = part, part.iloc[0:0]
    return {"train": train.reset_index(drop=True), "val": val.reset_index(drop=True),
            "test": test.reset_index(drop=True)}


def adult_partition(manifest: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Adult vessel masks -> ``train`` / ``val`` (patient-level, stratified by dataset)."""
    names = [str(d) for d in cfg["data"].get("adult_datasets", DEFAULT_ADULT)]
    rows = _mask_rows(manifest, "vessel")
    rows = rows[(rows["domain"].astype(str) == "adult") & rows["dataset"].astype(str).isin(names)]
    if len(rows) == 0:
        raise ValueError(f"no adult rows with vessel masks among {names}")
    frac = float(cfg["data"].get("adult_val_frac", 0.1))
    s = seg_holdout(rows, frac=frac, seed=42, stratify_col="dataset")
    return {"train": s[s["split"] == "train"].drop(columns=["split"]).reset_index(drop=True),
            "val": s[s["split"] == "test"].drop(columns=["split"]).reset_index(drop=True)}


def pseudo_rows(manifest: pd.DataFrame, root: Path) -> pd.DataFrame:
    """Manifest rows that have a pseudo-label PNG in ``root`` (and no real vessel mask)."""
    if not root.is_dir():
        raise FileNotFoundError(f"pseudo-label directory not found: {root} (run ropnet.train.pseudo_label first)")
    have = {p.stem for p in root.glob("*.png") if not p.stem.endswith("_ignore")}
    ids = manifest["image_id"].astype(str)
    sel = np.array([safe_id(i) in have for i in ids], dtype=bool)
    sel = sel & ~manifest["has_vessel_mask"].fillna(False).astype(bool).to_numpy()
    return manifest[sel].reset_index(drop=True)


def assert_disjoint(train: pd.DataFrame, held: pd.DataFrame, what: str) -> None:
    """No image, patient or image file (md5) of ``held`` appears in ``train`` (raises AssertionError)."""
    if len(train) == 0 or len(held) == 0:
        return
    for col in ("image_id", "patient_id", "md5"):
        if col not in train.columns or col not in held.columns:
            continue
        a = set(train[col].astype(str)) - {""}
        b = set(held[col].astype(str)) - {""}
        both = sorted(a & b)
        if both:
            raise AssertionError(f"{what}: {len(both)} {col}(s) of the held-out set are in the training data, "
                                 f"e.g. {both[:3]}")


def assert_pseudo_train_only(pseudo: pd.DataFrame, base: pd.DataFrame) -> None:
    """Pseudo-labelled images must come from the TRAIN split of the base splits (never val / test / external)."""
    lookup = dict(zip(base["image_id"].astype(str), base["split"].astype(str)))
    bad = [i for i in pseudo["image_id"].astype(str) if lookup.get(i) != "train"]
    if bad:
        raise AssertionError(f"{len(bad)} pseudo-labelled image(s) are not in the base TRAIN split, e.g. {bad[:3]}")
    if (pseudo["domain"].astype(str) != "baby").any():
        raise AssertionError("pseudo-labels must be generated for infant images only")


def _cap(df: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    if not n or len(df) <= n:
        return df
    return df.sample(n=int(n), random_state=seed).reset_index(drop=True)


# ============================================================================================ evaluation
@torch.no_grad()
def evaluate_seg(model: torch.nn.Module, ds: SegDataset | None, device: torch.device, amp: Any, batch: int = 2,
                 threshold: float = 0.5, num_workers: int = 0) -> dict[str, Any]:
    """Full-image Dice / IoU (outside-FOV pixels ignored): per-image mean / std, pooled, per camera."""
    if ds is None or len(ds) == 0:
        return {"available": False, "n_images": 0, "reason": "no images in this set"}
    model.eval()
    loader = make_loader(ds, batch, num_workers=num_workers, device=device, persistent_workers=False)
    per: list[dict[str, Any]] = []
    preds, targets, ignores = [], [], []
    cams = ds.df["camera"].astype(str).tolist() if "camera" in ds.df.columns else ["unknown"] * len(ds)
    for b in loader:
        x, n = pad_batch(b["image"], batch)  # constant input shape (no new cudnn.benchmark pass)
        with amp.autocast():
            logits = model(x.to(device, non_blocking=True))[:n]
        prob = torch.sigmoid(logits.float()).cpu().numpy()
        for j in range(prob.shape[0]):
            i = int(b["index"][j])
            pr = prob[j, 0] >= threshold
            tg = b["mask"][j, 0].numpy() > 0.5
            ig = b["ignore"][j, 0].numpy() > 0.5
            per.append({"image_id": ds.image_ids[i], "camera": cams[i], "dice": dice(pr, tg, ig),
                        "iou": iou(pr, tg, ig)})
            preds.append(pr.ravel())
            targets.append(tg.ravel())
            ignores.append(ig.ravel())
    d = np.array([r["dice"] for r in per], dtype=np.float64)
    j = np.array([r["iou"] for r in per], dtype=np.float64)
    allp, allt, alli = np.concatenate(preds), np.concatenate(targets), np.concatenate(ignores)
    out: dict[str, Any] = {
        "available": True, "n_images": len(per), "threshold": float(threshold),
        "dice_mean": float(d.mean()), "dice_std": float(d.std()), "iou_mean": float(j.mean()),
        "iou_std": float(j.std()), "dice_pooled": dice(allp, allt, alli), "iou_pooled": iou(allp, allt, alli),
        "per_camera": {}, "per_image": per,
    }
    for cam in sorted(set(r["camera"] for r in per)):
        sel = [r for r in per if r["camera"] == cam]
        out["per_camera"][cam] = {"n_images": len(sel), "dice_mean": float(np.mean([r["dice"] for r in sel])),
                                  "iou_mean": float(np.mean([r["iou"] for r in sel]))}
    return out


# ============================================================================================ model init
def load_seg_checkpoint(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = ROOT / p
    if not p.exists():
        raise FileNotFoundError(f"segmentation checkpoint not found: {p}")
    return torch.load(p, map_location="cpu", weights_only=False)


def build_seg_model(cfg: dict[str, Any]) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Build the U-Net; with ``init`` load a previous stage's weights (strict, same encoder / channels)."""
    m = cfg["model"]
    init = cfg.get("init")
    weights = None if init else m.get("encoder_weights", "imagenet")
    model = build_unet(encoder=str(m.get("encoder", "efficientnet-b3")), in_channels=int(m["in_channels"]),
                       classes=1, encoder_weights=weights, decoder_attention_type=m.get("decoder_attention_type"))
    # smp models expose a read-only ``config`` property: keep ours under ``ropnet_config``
    model.ropnet_config = {"task": cfg["task"], "encoder": str(m.get("encoder", "efficientnet-b3")),  # type: ignore[attr-defined]
                    "in_channels": int(m["in_channels"]), "classes": 1,
                    "decoder_attention_type": m.get("decoder_attention_type"), "size": int(cfg["train"]["size"])}
    report: dict[str, Any] = {"init": init or f"encoder:{weights}"}
    if init:
        state = load_seg_checkpoint(init)
        mc = state.get("model_config") or {}
        for k in ("encoder", "in_channels"):
            want = model.ropnet_config[k]  # type: ignore[attr-defined]
            if mc.get(k) is not None and mc[k] != want:
                raise RuntimeError(f"--init {init}: checkpoint {k}={mc[k]!r} differs from {want!r}")
        model.load_state_dict(state["model"])
        report.update({"init_path": str(init), "init_epoch": state.get("epoch"),
                       "init_run": str(Path(init).parent.name)})
    return model, report


def _init_run_metrics(init: str | None) -> dict[str, Any] | None:
    if not init:
        return None
    p = Path(init)
    if not p.is_absolute() and not p.exists():
        p = ROOT / p
    m = p.parent / "metrics.json"
    return load_json(m) if m.exists() else None


# ============================================================================================ main
def _write_skipped(run: RunContext, cfg: dict[str, Any], reason: str) -> int:
    metrics = {"task": cfg["task"], "stage": cfg["stage"], "ablation_row": ABLATION_ROW.get(cfg["stage"]),
               "skipped": True, "reason": reason, "disclaimer": DISCLAIMER}
    run.finish(metrics, {"task": cfg["task"], "trained": False, "skipped": True, "reason": reason,
                         "intended_use": DISCLAIMER}, slim_last=False)
    print(f"[train_seg] skipped: {reason}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    setup_logging()
    args = build_parser().parse_args(argv)
    cfg = resolve_config(args)
    task, stage = cfg["task"], cfg["stage"]
    run = RunContext(cfg["run_name"], cfg, runs_root=args.runs_root, kind=f"seg_{task}")
    if run.is_done() and not args.force:
        print(f"[train_seg] {run.run_dir} is marked DONE; skipping (use --force to re-run)")
        return 0
    run.start()
    seed = int(cfg["seed"])
    seed_everything(seed)
    data, tr = cfg["data"], cfg["train"]
    pseudo_root = Path(cfg["pseudo"]["root"]) if stage == "pseudo" else None
    if pseudo_root is not None and not pseudo_root.is_absolute():
        pseudo_root = ROOT / pseudo_root
    if pseudo_root is not None and (pseudo_root / "STOPPED.json").exists():
        info = load_json(pseudo_root / "STOPPED.json")
        return _write_skipped(run, cfg, f"pseudo-label round not generated: {info.get('reason', 'stopped')}")
    if stage in ("adult2infant", "pseudo") and not cfg.get("init"):
        raise SystemExit(f"train_seg: stage {stage} needs --init (previous stage checkpoint)")

    manifest = load_manifest(data.get("manifest") or MANIFEST_PATH)
    infant = infant_partition(manifest, cfg)
    pseudo_n = 0
    if stage == "adult":
        ad = adult_partition(manifest, cfg)
        train_df, val_df = ad["train"], ad["val"]
    else:
        train_df, val_df = infant["train"], infant["val"]
        if len(train_df) == 0:
            raise ValueError(f"no HVDROPDB {task} masks found in the manifest")
        if stage == "pseudo":
            assert pseudo_root is not None
            pr = pseudo_rows(manifest, pseudo_root)
            base = load_base_splits(data.get("splits") or None)
            assert_pseudo_train_only(pr, base)
            assert_disjoint(pr, infant["val"], "pseudo-labels vs infant validation set")
            pseudo_n = len(pr)
            if pseudo_n == 0:
                raise ValueError(f"no pseudo-labels in {pseudo_root}")
            train_df = pd.concat([train_df, pr], ignore_index=True)
    train_df = _cap(train_df, data.get("max_train_images"), seed)
    # B3 / B5.2: the infant held-out (test) set is never trained on; validation is disjoint from training too
    assert_disjoint(train_df, infant["test"], f"{task} training data vs infant held-out test set")
    assert_disjoint(train_df, val_df, f"{task} training data vs validation set")
    log.info("%s/%s: %d train (%d pseudo), %d val, %d infant test images", task, stage, len(train_df), pseudo_n,
             len(val_df), len(infant["test"]))

    device = select_device(tr.get("device", "auto"))
    amp = make_amp(device, bool(tr.get("amp", True)), str(tr.get("amp_dtype", "fp16")))
    size, crop = int(tr["size"]), int(tr["crop"])
    nw = int(tr.get("num_workers", 0) or 0)
    kw = {"cache_root": data.get("cache_root"), "data_root": data.get("data_root"),
          "use_cache": bool(data.get("use_cache", True))}
    train_ds = SegDataset(train_df, task, size, train=True, crop=crop, pseudo_root=pseudo_root, seed=seed, **kw)
    val_ds = SegDataset(val_df, task, size, train=False, **kw) if len(val_df) else None
    test_ds = SegDataset(infant["test"], task, size, train=False, **kw) if len(infant["test"]) else None

    if stage == "pseudo":
        real = ~train_ds.pseudo
        rf = float(cfg["pseudo"].get("real_fraction", 0.5))
        w = np.where(real, rf / max(real.sum(), 1), (1.0 - rf) / max((~real).sum(), 1))
    elif tr.get("balance_datasets", False):
        w = balanced_weights(train_ds.df, label_col=None)
    else:
        w = np.full(len(train_ds), 1.0 / len(train_ds))
    samples_per_epoch = max(int(tr.get("samples_per_epoch") or len(train_ds)), int(tr["batch"]))
    gen = torch.Generator()
    gen.manual_seed(seed)
    sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), samples_per_epoch, replacement=True,
                                    generator=gen)

    model, init_report = build_seg_model(cfg)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tr.get("lr", 3e-4)),
                                  weight_decay=float(tr.get("weight_decay", 1e-4)))
    policy = OOMPolicy(int(tr["batch"]), int(tr["accum"]))
    epochs = int(tr.get("epochs", 40))
    spe = max(1, math.ceil(samples_per_epoch / policy.effective))
    scheduler = make_scheduler(optimizer, int(tr.get("warmup_epochs", 2)) * spe, epochs * spe,
                               float(tr.get("min_lr_factor", 0.01)))
    es = tr.get("early_stopping", {}) or {}
    early = EarlyStopping(int(es.get("patience", 10)), "max", float(es.get("min_delta", 0.0)))
    gpu = GpuMonitor()
    ml = MLflowLogger(bool(cfg["mlflow"].get("enabled", True)), str(cfg["mlflow"].get("experiment", f"seg_{task}")),
                      cfg["run_name"], cfg["mlflow"].get("tracking_uri"))
    dice_w = float(cfg.get("loss", {}).get("dice_weight", 0.5)) if isinstance(cfg.get("loss"), dict) else 0.5
    thr = float(cfg["eval"].get("threshold", 0.5))
    eval_batch = int(cfg["eval"].get("batch", 2))

    start_epoch, history, ml_run_id = 0, [], None
    if args.resume:
        state = run.ckpt.load("last")
        if state is not None and not state.get("slim"):
            info = restore_checkpoint(state, model, optimizer, scheduler, amp, policy, early)
            start_epoch, history = info["epoch"] + 1, list(info["extra"].get("history", []))
            ml_run_id = info["extra"].get("mlflow_run_id")
            log.info("resumed from epoch %d", info["epoch"])
            if early.should_stop:  # the run had already early-stopped: go straight to evaluation
                log.info("resumed run had early-stopped after epoch %d; skipping to evaluation", info["epoch"] + 1)
                start_epoch = epochs
    ml.start(run_id=ml_run_id, params=cfg, tags={"kind": f"seg_{task}", "stage": stage})

    cache: dict[str, Any] = {}

    def make_train_loader(bs: int) -> Any:
        if cache.get("bs") != bs:
            cache.pop("loader", None)
            cache["loader"] = make_loader(train_ds, bs, sampler=sampler, num_workers=nw, seed=seed, device=device,
                                          drop_last=True)
            cache["bs"] = bs
        return cache["loader"]

    def loss_fn(m: torch.nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        b = move_to_device(batch, device)
        return dice_bce_loss(m(b["image"]), b["mask"], b["ignore"], dice_weight=dice_w)

    monitor = "val_dice" if val_ds is not None else "train_neg_loss"
    epoch = start_epoch - 1
    for epoch in range(start_epoch, epochs):
        gen.manual_seed(seed * 1000 + epoch)
        res = train_epoch(model, make_train_loader, loss_fn, optimizer, amp, policy, scheduler=scheduler,
                          grad_clip=tr.get("grad_clip"), target_samples=samples_per_epoch,
                          max_batches=tr.get("max_batches_per_epoch"), desc=f"{task}/{stage} epoch {epoch + 1}")
        row: dict[str, Any] = {"epoch": epoch, "train_loss": res.loss, "train_neg_loss": -res.loss,
                               "epoch_seconds": res.seconds, "oom_events": res.oom_events,
                               "batch": policy.batch_size, "accum": policy.accum, "lr": res.lr[0] if res.lr else None}
        if val_ds is not None:
            v = evaluate_seg(model, val_ds, device, amp, eval_batch, thr)
            row.update({"val_dice": v["dice_mean"], "val_iou": v["iou_mean"], "val_dice_pooled": v["dice_pooled"]})
        value = float(row.get(monitor, float("nan")))
        is_best = early.step(value, epoch)
        row.update(gpu.stats())
        row["is_best"] = bool(is_best)
        history.append(json_safe(row))
        log.info("%s/%s epoch %d/%d: loss %.4f %s %.4f%s", task, stage, epoch + 1, epochs, res.loss, monitor, value,
                 " *best*" if is_best else "")
        ml.log_metrics({k: v for k, v in row.items() if isinstance(v, (int, float))}, step=epoch)
        state = make_checkpoint(model, optimizer, scheduler, amp, epoch, early.best, policy, early,
                                model_config=model.ropnet_config,  # type: ignore[attr-defined]
                                extra={"history": history, "mlflow_run_id": ml.run_id, "stage": stage})
        run.ckpt.save(state, is_best or not run.ckpt.best_path.exists())
        run.write_metrics({"status": "training", "history": history, "disclaimer": DISCLAIMER})
        if early.should_stop:
            log.info("early stopping after epoch %d", epoch + 1)
            break
        if epoch + 1 < epochs and device.type == "cuda":
            wait = gpu.wait_until_cool(float(tr.get("temp_limit_c", 87)), float(tr.get("temp_poll_s", 30)),
                                       float(tr.get("temp_max_wait_s", 1800)))
            if wait["polls"]:
                history[-1]["thermal_pause"] = json_safe(wait)

    cache.clear()
    best = run.ckpt.load("best") or run.ckpt.load("last")
    assert best is not None
    model.load_state_dict(best["model"])
    val_m = evaluate_seg(model, val_ds, device, amp, eval_batch, thr)
    test_m = evaluate_seg(model, test_ds, device, amp, eval_batch, thr)
    if not test_m.get("available", False):
        test_m["reason"] = f"no HVDROPDB {task} held-out masks in the manifest"
    metrics: dict[str, Any] = {
        "run_name": cfg["run_name"], "task": task, "stage": stage,
        "ablation_row": ABLATION_ROW[stage] if task == "vessel" else None, "init": init_report,
        "size": size, "crop": crop, "best_epoch": int(best.get("epoch", epoch)), "monitor": monitor,
        "best_val_metric": early.best, "epochs_run": len(history),
        "n_images": {"train": len(train_df), "train_pseudo": pseudo_n, "val": len(val_df),
                     "infant_test": len(infant["test"])},
        "val": val_m, "infant_test": test_m,
        "dice": test_m.get("dice_mean"), "iou": test_m.get("iou_mean"),
        "history": history, "oom_events": policy.events, "disclaimer": DISCLAIMER,
    }
    if stage == "adult":
        metrics["adult_val"] = val_m
    if stage == "pseudo":
        prev = _init_run_metrics(cfg.get("init"))
        metric = str(cfg["pseudo"].get("stop_metric", "val_dice"))
        cur = _stop_value(metrics, metric)
        before = _stop_value(prev, metric) if prev else None
        metrics["pseudo"] = {"root": str(pseudo_root), "n_images": pseudo_n,
                             "real_fraction": float(cfg["pseudo"].get("real_fraction", 0.5)),
                             "stop_metric": metric, "value": cur, "init_value": before,
                             "dropped": bool(before is not None and cur is not None and cur < before)}
    caveats = []
    if task in ("disc", "ridge"):
        caveats.append(f"Small data: trained on {len(train_df)} HVDROPDB {task} masks and tested on "
                       f"{len(infant['test'])}; Dice / IoU are indicative only.")
    if task == "vessel":
        caveats.append("Infant vessel masks are few (HVDROPDB); the held-out Dice has wide uncertainty.")
    card = {
        "task": task, "stage": stage, "ablation_row": metrics["ablation_row"],
        "model": {"architecture": "segmentation_models_pytorch U-Net", **model.ropnet_config},  # type: ignore[attr-defined]
        "init": init_report, "input": ("4 channels: ImageNet-normalised preprocessed RGB + CLAHE green / 255"
                                       if task == "vessel" else "3 channels: ImageNet-normalised preprocessed RGB"),
        "output": "probability map (sigmoid) [N,1,S,S]",
        "training": {"size": size, "crop": crop, "batch": policy.batch_size, "accum": policy.accum, "amp": amp.name,
                     "epochs_run": len(history), "best_epoch": metrics["best_epoch"], "device": str(device),
                     "loss": "Dice + BCE (ignore: outside FOV, pseudo-label uncertain band)"},
        "evaluation": {"held_out": "HVDROPDB 20 % patient-level hold-out (never trained on, not used for selection)",
                       "dice_mean": test_m.get("dice_mean"), "iou_mean": test_m.get("iou_mean"),
                       "n_images": test_m.get("n_images", 0)},
        "limitations": caveats,
        "intended_use": DISCLAIMER,
    }
    ml.log_metrics({"test_dice": test_m.get("dice_mean") or float("nan"),
                    "test_iou": test_m.get("iou_mean") or float("nan")})
    ml.end()
    run.finish(metrics, card)
    print(f"[train_seg] done: {run.run_dir} (held-out Dice {test_m.get('dice_mean')})")
    return 0


def _stop_value(metrics: dict[str, Any] | None, metric: str) -> float | None:
    """``val_dice`` -> metrics["val"]["dice_mean"]; ``test_dice`` -> metrics["infant_test"]["dice_mean"]."""
    if not metrics:
        return None
    key = "val" if metric == "val_dice" else "infant_test"
    v = (metrics.get(key) or {}).get("dice_mean")
    return float(v) if v is not None else None


if __name__ == "__main__":
    sys.exit(main())
