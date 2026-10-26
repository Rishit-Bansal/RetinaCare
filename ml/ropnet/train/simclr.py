"""SimCLR self-supervised pretraining of the severity backbone (CLAUDE.md B5.5 strategy S4; O4, G5, RQ4).

    python -m ropnet.train.simclr --config configs/simclr.yaml --exclude-dataset farfum [--run-name NAME]
        [--epochs N] [--resume]

* Same backbone as the severity model (``efficientnet_b3``; ``resnet18`` only when the small GPU profile demands
  it -- the choice is recorded in the model card and in ``backbone.pt`` so a mismatched init fails loudly).
* Data: unlabelled adult images (every adult dataset in the manifest: FIVES, DRIVE, STARE, CHASE, HRF, APTOS when
  present) + infant images of the base TRAIN split only. The LODO held-out dataset (``--exclude-dataset``) is
  removed entirely, together with any image sharing a patient or an image file with it -- asserted (B0.3, B5.5).
* lightly: ``SimCLRProjectionHead`` + ``NTXentLoss``; two views per image with fundus-friendly SimCLR transforms
  (moderate crops so the views keep retina, mild colour jitter, flips in both axes, rotation, blur; no grayscale).
* Budget: epochs (and optional steps per epoch) from ``configs/simclr.yaml`` -- identical for every LODO fold;
  AMP, checkpoint every epoch, ``--resume``, OOM recovery.
* Output: ``models/runs/<run>/backbone.pt`` (``{"state_dict", "backbone_name", ...}``) for
  ``train_severity --init simclr:PATH``, plus ``last.pt`` / ``best.pt``, ``metrics.json``, ``model_card.json``,
  ``config.yaml``, ``DONE``.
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
import timm
import torch
from torch import nn

from ropnet.config import DISCLAIMER, MANIFEST_PATH, gpu_profile, load_config
from ropnet.data.datasets import UnlabeledImageDataset, collate_views
from ropnet.data.manifest import load_manifest
from ropnet.data.splits import load_base_splits
from ropnet.eval.metrics import json_safe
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
    restore_checkpoint,
    seed_everything,
    select_device,
    setup_logging,
    train_epoch,
)

__all__ = ["SimCLRModel", "select_pretrain_rows", "assert_excluded", "fundus_simclr_transform", "main"]

log = logging.getLogger("ropnet.train.simclr")


class SimCLRModel(nn.Module):
    """timm backbone (created exactly like ``SeverityNet.backbone``) + GAP + lightly SimCLR projection head."""

    def __init__(self, backbone: str = "efficientnet_b3", pretrained: bool = True, hidden_dim: int = 1024,
                 out_dim: int = 128) -> None:
        from lightly.models.modules import SimCLRProjectionHead

        super().__init__()
        self.backbone_name = backbone
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, global_pool="")
        c = int(self.backbone.num_features)
        self.projection_head = SimCLRProjectionHead(c, int(hidden_dim), int(out_dim))
        self.config = {"backbone": backbone, "hidden_dim": int(hidden_dim), "out_dim": int(out_dim),
                       "pretrained_imagenet": bool(pretrained)}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.backbone.forward_features(x).mean(dim=(2, 3))
        return self.projection_head(f)


def fundus_simclr_transform(size: int, t: dict[str, Any] | None = None) -> Any:
    """lightly ``SimCLRTransform`` with fundus-friendly defaults (overridable from ``configs/simclr.yaml``)."""
    from lightly.transforms import SimCLRTransform

    t = dict(t or {})
    return SimCLRTransform(
        input_size=int(size), cj_prob=float(t.get("cj_prob", 0.8)), cj_strength=float(t.get("cj_strength", 0.5)),
        cj_bright=float(t.get("cj_bright", 0.4)), cj_contrast=float(t.get("cj_contrast", 0.4)),
        cj_sat=float(t.get("cj_sat", 0.3)), cj_hue=float(t.get("cj_hue", 0.05)),
        min_scale=float(t.get("min_scale", 0.35)), random_gray_scale=float(t.get("random_gray_scale", 0.0)),
        gaussian_blur=float(t.get("gaussian_blur", 0.3)), vf_prob=float(t.get("vf_prob", 0.5)),
        hf_prob=float(t.get("hf_prob", 0.5)), rr_prob=float(t.get("rr_prob", 0.5)),
        rr_degrees=t.get("rr_degrees", 25))


def select_pretrain_rows(manifest: pd.DataFrame, base: pd.DataFrame, exclude: Sequence[str],
                         adult_datasets: Sequence[str] | None = None,
                         infant_datasets: Sequence[str] | None = None) -> pd.DataFrame:
    """Unlabelled adult rows + infant base-TRAIN rows, without the excluded dataset(s) and anything sharing a
    patient or an image file (md5) with them."""
    excl = {str(d) for d in exclude}
    lookup = dict(zip(base["image_id"].astype(str), base["split"].astype(str)))
    dom = manifest["domain"].astype(str)
    ds = manifest["dataset"].astype(str)
    adult = dom == "adult"
    if adult_datasets:
        adult &= ds.isin([str(d) for d in adult_datasets])
    infant = (dom == "baby") & (manifest["image_id"].astype(str).map(lookup) == "train")
    if infant_datasets:
        infant &= ds.isin([str(d) for d in infant_datasets])
    keep = (adult | infant) & ~ds.isin(excl)
    held = manifest[ds.isin(excl)]
    if len(held):
        pids = set(held["patient_id"].astype(str))
        keep &= ~manifest["patient_id"].astype(str).isin(pids)
        if "md5" in manifest.columns:
            md5 = set(held["md5"].astype(str)) - {""}
            keep &= ~manifest["md5"].astype(str).isin(md5)
    return manifest[keep].reset_index(drop=True)


def assert_excluded(rows: pd.DataFrame, manifest: pd.DataFrame, exclude: Sequence[str]) -> None:
    """The held-out dataset never reaches pretraining: no row, patient or image file of it (B0.3, B5.5)."""
    excl = {str(d) for d in exclude}
    if not excl:
        return
    bad = rows["dataset"].astype(str).isin(excl)
    if bad.any():
        raise AssertionError(f"excluded dataset(s) {sorted(excl)} in SimCLR data: {int(bad.sum())} row(s)")
    held = manifest[manifest["dataset"].astype(str).isin(excl)]
    for col in ("patient_id", "md5"):
        if col in rows.columns and col in held.columns:
            both = (set(rows[col].astype(str)) - {""}) & (set(held[col].astype(str)) - {""})
            if both:
                raise AssertionError(f"SimCLR data shares {len(both)} {col}(s) with the excluded dataset(s)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m ropnet.train.simclr",
                                description="SimCLR pretraining of the severity backbone (adult strategy S4).")
    p.add_argument("--config", default="configs/simclr.yaml")
    p.add_argument("--exclude-dataset", nargs="+", default=None, metavar="DATASET",
                   help="LODO held-out dataset(s), excluded from pretraining")
    p.add_argument("--backbone", default=None)
    p.add_argument("--run-name", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--max-train-images", type=int, default=None)
    p.add_argument("--manifest", default=None)
    p.add_argument("--splits", default=None)
    p.add_argument("--runs-root", default=None)
    p.add_argument("--cache-root", default=None)
    p.add_argument("--data-root", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", dest="overrides")
    return p


def resolve_config(args: argparse.Namespace) -> dict[str, Any]:
    cfg = apply_overrides(load_config(config_path(args.config)), args.overrides)
    for k in ("model", "train", "data", "transform", "mlflow"):
        cfg.setdefault(k, {})
    prof = gpu_profile()
    sp = prof.get("simclr", {}) or {}
    if args.backbone:
        cfg["model"]["backbone"] = args.backbone
    if not cfg["model"].get("backbone"):
        small = prof.get("profile") == "small"
        cfg["model"]["backbone"] = str(sp.get("backbone") or ("resnet18" if small else "efficientnet_b3"))
        cfg["model"]["backbone_choice"] = (f"GPU profile '{prof.get('profile')}': "
                                           + ("resnet18 (small profile, B12)" if small
                                              else "same backbone as the severity model"))
    else:
        cfg["model"].setdefault("backbone_choice", "set in config / CLI")
    if args.exclude_dataset is not None:
        cfg["data"]["exclude"] = list(args.exclude_dataset)
    ex = cfg["data"].get("exclude") or []
    cfg["data"]["exclude"] = [ex] if isinstance(ex, str) else [str(e) for e in ex]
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
    cfg["train"]["size"] = int(cfg["train"].get("size") or sp.get("size") or 224)
    cfg["train"]["batch"] = int(cfg["train"].get("batch") or sp.get("batch") or 32)
    cfg["train"]["gpu_profile"] = prof.get("profile", "unknown")
    tag = "-".join(cfg["data"]["exclude"]) or "none"
    cfg["run_name"] = args.run_name or cfg.get("run_name") or f"simclr_ex_{tag}"
    return cfg


def main(argv: Sequence[str] | None = None) -> int:
    from lightly.loss import NTXentLoss

    setup_logging()
    args = build_parser().parse_args(argv)
    cfg = resolve_config(args)
    run = RunContext(cfg["run_name"], cfg, runs_root=args.runs_root, kind="simclr")
    if run.is_done() and not args.force:
        print(f"[simclr] {run.run_dir} is marked DONE; skipping (use --force to re-run)")
        return 0
    run.start()
    seed = int(cfg["seed"])
    seed_everything(seed)
    data, tr = cfg["data"], cfg["train"]
    exclude = cfg["data"]["exclude"]
    if not exclude:
        log.warning("no --exclude-dataset given: pretraining uses every dataset's TRAIN split (in-domain only)")
    manifest = load_manifest(data.get("manifest") or MANIFEST_PATH)
    base = load_base_splits(data.get("splits") or None)
    unknown = [d for d in exclude if d not in set(manifest["dataset"].astype(str))]
    if unknown:
        log.warning("excluded dataset(s) %s are not in the manifest", unknown)
    rows = select_pretrain_rows(manifest, base, exclude, data.get("adult_datasets"), data.get("infant_datasets"))
    assert_excluded(rows, manifest, exclude)  # B0.3: the held-out dataset is never pretrained on
    if data.get("max_train_images") and len(rows) > int(data["max_train_images"]):
        rows = rows.sample(n=int(data["max_train_images"]), random_state=seed).reset_index(drop=True)
    if len(rows) < 2:
        raise ValueError("SimCLR needs at least 2 images")
    counts = {str(k): int(v) for k, v in rows.groupby("dataset").size().items()}
    log.info("SimCLR on %d images (excluded %s): %s", len(rows), exclude, counts)

    device = select_device(tr.get("device", "auto"))
    amp = make_amp(device, bool(tr.get("amp", True)), str(tr.get("amp_dtype", "fp16")))
    size = int(tr["size"])
    nw = int(tr.get("num_workers", 0) or 0)
    # images are read from the severity cache (``sev_{cache_size}``, e.g. 448) and the SimCLR random-resized crop
    # produces ``size`` x ``size`` views, so no cache at the SimCLR size is needed
    cache_size = int(data.get("cache_size") or size)
    ds = UnlabeledImageDataset(rows, size=cache_size, transform=fundus_simclr_transform(size, cfg.get("transform")),
                               cache_root=data.get("cache_root"), data_root=data.get("data_root"), pil=True,
                               use_cache=bool(data.get("use_cache", True)))
    mcfg = cfg["model"]
    model = SimCLRModel(str(mcfg["backbone"]), pretrained=bool(mcfg.get("imagenet_init", True)),
                        hidden_dim=int(mcfg.get("proj_hidden_dim", 1024)), out_dim=int(mcfg.get("proj_out_dim", 128)))
    model.to(device)
    criterion = NTXentLoss(temperature=float(tr.get("temperature", 0.2)))
    groups = [{"params": list(model.backbone.parameters()), "lr": float(tr.get("lr_backbone", 3e-4)),
               "name": "backbone"},
              {"params": list(model.projection_head.parameters()), "lr": float(tr.get("lr_head", 1e-3)),
               "name": "head"}]
    optimizer = torch.optim.AdamW(groups, weight_decay=float(tr.get("weight_decay", 1e-4)))
    batch = min(int(tr["batch"]), len(ds))
    policy = OOMPolicy(batch, int(tr.get("accum", 1)), min_batch=2)
    epochs = int(tr.get("epochs", 30))
    steps_cap = tr.get("steps_per_epoch")
    samples_per_epoch = (int(steps_cap) * policy.batch_size if steps_cap else (len(ds) // policy.batch_size)
                         * policy.batch_size)
    samples_per_epoch = max(policy.batch_size, samples_per_epoch)
    spe = max(1, math.ceil(samples_per_epoch / policy.effective))
    scheduler = make_scheduler(optimizer, int(tr.get("warmup_epochs", 2)) * spe, epochs * spe,
                               float(tr.get("min_lr_factor", 0.01)))
    early = EarlyStopping(0, "min")  # no early stop: fixed budget; tracks the lowest loss for best.pt
    gpu = GpuMonitor()
    ml = MLflowLogger(bool(cfg["mlflow"].get("enabled", True)), str(cfg["mlflow"].get("experiment", "simclr")),
                      cfg["run_name"], cfg["mlflow"].get("tracking_uri"))
    start_epoch, history, ml_run_id = 0, [], None
    if args.resume:
        state = run.ckpt.load("last")
        if state is not None and not state.get("slim"):
            info = restore_checkpoint(state, model, optimizer, scheduler, amp, policy, early)
            start_epoch, history = info["epoch"] + 1, list(info["extra"].get("history", []))
            ml_run_id = info["extra"].get("mlflow_run_id")
    ml.start(run_id=ml_run_id, params=cfg, tags={"kind": "simclr", "exclude": ",".join(exclude) or "none"})

    cache: dict[str, Any] = {}

    def make_train_loader(bs: int) -> Any:
        if cache.get("bs") != bs:
            cache.pop("loader", None)
            cache["loader"] = make_loader(ds, bs, shuffle=True, num_workers=nw, drop_last=True, seed=seed,
                                          collate_fn=collate_views, device=device)
            cache["bs"] = bs
        return cache["loader"]

    def loss_fn(m: nn.Module, batch: dict[str, Any]) -> torch.Tensor:
        v0, v1 = move_to_device(batch["views"], device)
        z0, z1 = m(v0), m(v1)
        return criterion(z0.float(), z1.float())

    epoch = start_epoch - 1
    for epoch in range(start_epoch, epochs):
        if "loader" in cache:
            cache["loader"].generator.manual_seed(seed * 1000 + epoch)
        res = train_epoch(model, make_train_loader, loss_fn, optimizer, amp, policy, scheduler=scheduler,
                          grad_clip=tr.get("grad_clip"), target_samples=samples_per_epoch,
                          max_batches=tr.get("max_batches_per_epoch"), desc=f"simclr epoch {epoch + 1}")
        is_best = early.step(res.loss, epoch)
        row = {"epoch": epoch, "loss": res.loss, "samples": res.n_samples, "epoch_seconds": res.seconds,
               "oom_events": res.oom_events, "batch": policy.batch_size, "accum": policy.accum, **gpu.stats()}
        history.append(json_safe(row))
        log.info("simclr epoch %d/%d: NT-Xent %.4f (%.0f s)", epoch + 1, epochs, res.loss, res.seconds)
        ml.log_metrics({k: v for k, v in row.items() if isinstance(v, (int, float))}, step=epoch)
        state = make_checkpoint(model, optimizer, scheduler, amp, epoch, early.best, policy, early,
                                extra={"history": history, "mlflow_run_id": ml.run_id})
        run.ckpt.save(state, is_best or not run.ckpt.best_path.exists())
        run.write_metrics({"status": "training", "history": history, "disclaimer": DISCLAIMER})
        if epoch + 1 < epochs and device.type == "cuda":
            gpu.wait_until_cool(float(tr.get("temp_limit_c", 87)), float(tr.get("temp_poll_s", 30)),
                                float(tr.get("temp_max_wait_s", 1800)))
    cache.clear()
    # the backbone of the final epoch (fixed budget) initialises the severity model
    backbone_path = run.path("backbone.pt")
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.backbone.state_dict().items()},
                "backbone_name": model.backbone_name, "kind": "simclr", "exclude_dataset": exclude,
                "epochs": len(history), "image_size": size, "imagenet_init": bool(mcfg.get("imagenet_init", True)),
                "disclaimer": DISCLAIMER}, backbone_path)
    metrics = {"run_name": cfg["run_name"], "task": "simclr", "backbone": model.backbone_name,
               "backbone_choice": mcfg.get("backbone_choice"), "exclude_dataset": exclude,
               "n_images": counts, "n_total": int(len(rows)), "epochs_run": len(history),
               "final_loss": history[-1]["loss"] if history else None, "min_loss": early.best,
               "history": history, "oom_events": policy.events, "disclaimer": DISCLAIMER}
    card = {"task": "simclr", "strategy": "S4 self-supervised (SimCLR, lightly) on unlabelled adult + infant TRAIN "
                                          "images; held-out dataset excluded",
            "model": model.config, "backbone_choice": mcfg.get("backbone_choice"), "exclude_dataset": exclude,
            "data": {"n_images": counts, "rule": "adult (all) + infant base TRAIN split; excluded dataset removed "
                                                 "with any shared patient / image file"},
            "training": {"size": size, "batch": policy.batch_size, "accum": policy.accum, "amp": amp.name,
                         "epochs": len(history), "temperature": float(tr.get("temperature", 0.2))},
            "outputs": ["backbone.pt", "best.pt", "last.pt", "metrics.json", "model_card.json", "config.yaml"],
            "usage": f"train_severity --init simclr:{backbone_path.as_posix()}",
            "intended_use": DISCLAIMER}
    ml.end()
    run.finish(metrics, card)
    print(f"[simclr] done: {backbone_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
