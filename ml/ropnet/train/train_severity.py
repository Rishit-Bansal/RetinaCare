"""Train the multi-task severity model (CLAUDE.md B5.1, B5.5, B12; Module 2: O1, O2, O4, RQ1, RQ4).

    python -m ropnet.train.train_severity --config configs/severity.yaml [--holdout DATASET ...]
        [--label-mode soft|hard] [--backbone NAME] [--init imagenet|simclr:PATH|none] [--run-name NAME]
        [--epochs N] [--seed N] [--resume] [--max-train-images N] [--manifest PATH] [--splits PATH]

Protocol:
1. Manifest + base splits -> experiment split (``--holdout`` datasets become ``external``); the leakage assertions
   ``assert_no_patient_overlap`` and ``assert_external_not_in_train`` run before anything else (B3).
2. Adult rows are excluded entirely (hard rule: adults are never "no ROP" negatives); baby rows need at least one
   of the plus / ROP / stage labels.
3. Loss = ``w_plus * corn_soft_loss(plus) + w_rop * BCE(rop) + w_stage * corn_loss(stage)``, each masked to rows with
   that label. ``--label-mode hard`` trains the plus head on the majority vote (FARFUM-RoP) / one-hot labels.
4. Dataset-balanced then class-balanced sampler; an epoch is ``samples_per_epoch`` sampler draws (the Czech set is
   highly redundant). AdamW (backbone 3e-5, heads 3e-4), cosine with 3 warm-up epochs, AMP, gradient accumulation,
   out-of-memory recovery; best checkpoint and early stopping on ``train.monitor`` (configs/severity.yaml:
   ``val_multitask``, the mean of validation plus macro-AUC, ROP AUC and stage QWK; ``auto`` = plus macro-AUC,
   fallback ROP AUC).
5. Best checkpoint -> predictions on train / val / test / external (full splits), temperature fitted on validation
   only, ``*_preds.parquet`` + aligned ``*_embeddings.npy``, ``calibration.json``, ``metrics.json`` (per split, per
   dataset, per camera), ``model_card.json``, ``config.yaml`` and finally ``DONE``.

Screening support only. Not a diagnosis.
"""
from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ropnet.config import DISCLAIMER, MANIFEST_PATH, ROOT, gpu_profile, load_config, save_json
from ropnet.data.datasets import SeverityDataset, soft_targets
from ropnet.data.manifest import load_manifest
from ropnet.data.samplers import make_sampler
from ropnet.data.splits import (
    BASE_SPLITS_PATH,
    assert_external_not_in_train,
    assert_no_duplicate_images,
    assert_no_patient_overlap,
    experiment_split,
    load_base_splits,
)
from ropnet.eval.calibration import calibration_report
from ropnet.eval.metrics import (
    auc,
    binary_metrics,
    json_safe,
    macro_auc_ovr,
    ordinal_metrics,
    quadratic_weighted_kappa,
    severity_metrics,
)
from ropnet.losses.corn_soft import corn_loss, corn_probs, corn_probs_k, corn_soft_loss
from ropnet.models.severity import SeverityNet, backbone_short, load_backbone_weights, param_groups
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
    train_epoch,
)
from ropnet.train.predict import add_calibrated, predict_df, save_predictions, soft_matrix

log = logging.getLogger("ropnet.train.severity")

LABEL_COLS = ("plus_label", "rop_label", "stage_label")


# ============================================================================================ CLI / config
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m ropnet.train.train_severity",
                                description="Train the multi-task ROP severity model (screening support only).")
    p.add_argument("--config", default="configs/severity.yaml", help="YAML config (supports _base_)")
    p.add_argument("--holdout", nargs="+", default=None, metavar="DATASET",
                   help="dataset(s) held out as the unseen 'external' set (leave-one-dataset-out)")
    p.add_argument("--label-mode", choices=["soft", "hard"], default=None,
                   help="soft = grader shares (O2); hard = majority vote (RQ1 ablation)")
    p.add_argument("--backbone", default=None, help="timm backbone (efficientnet_b3, convnext_tiny, ...)")
    p.add_argument("--init", default=None,
                   help="imagenet | none | simclr:PATH | weights:PATH (backbone initialisation, B5.5)")
    p.add_argument("--run-name", default=None, help="run directory name under models/runs/")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--resume", action="store_true", help="resume from models/runs/<run>/last.pt")
    p.add_argument("--force", action="store_true", help="re-run even if the run is marked DONE")
    p.add_argument("--max-train-images", type=int, default=None, help="subsample the training rows (smoke tests)")
    p.add_argument("--max-eval-images", type=int, default=None, help="subsample val/test/external (smoke tests)")
    p.add_argument("--manifest", default=None, help=f"manifest parquet (default {MANIFEST_PATH})")
    p.add_argument("--splits", default=None, help=f"base splits parquet (default {BASE_SPLITS_PATH})")
    p.add_argument("--runs-root", default=None, help="parent of the run directory (default models/runs)")
    p.add_argument("--cache-root", default=None, help="preprocessing cache root (default data/processed)")
    p.add_argument("--data-root", default=None, help="base of relative manifest paths (default repo root)")
    p.add_argument("--device", default=None, help="auto | cuda | cpu")
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", dest="overrides",
                   help="config overrides, e.g. train.size=448 loss.w_rop=0.5")
    return p


def _as_list(v: Any) -> list[str]:
    if v is None or v == "" or v == []:
        return []
    if isinstance(v, str):
        return [v]
    return [str(x) for x in v]


def resolve_config(args: argparse.Namespace) -> dict[str, Any]:
    """Config file + ``--set`` overrides + CLI flags + GPU-profile defaults (B12) -> the resolved run config."""
    cfg = apply_overrides(load_config(config_path(args.config)), args.overrides)
    cfg.setdefault("model", {})
    cfg.setdefault("train", {})
    cfg.setdefault("data", {})
    cfg.setdefault("loss", {})
    cfg.setdefault("eval", {})
    cfg.setdefault("sampler", {})
    cfg.setdefault("mlflow", {})
    if args.label_mode:
        cfg["label_mode"] = args.label_mode
    cfg["label_mode"] = str(cfg.get("label_mode", "soft"))
    if args.backbone:
        cfg["model"]["backbone"] = args.backbone
    if args.init:
        cfg["init"] = args.init
    cfg["init"] = str(cfg.get("init", "imagenet"))
    if args.epochs is not None:
        cfg["train"]["epochs"] = int(args.epochs)
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    cfg["seed"] = int(cfg.get("seed", 42))
    if args.holdout is not None:
        cfg["data"]["holdout"] = list(args.holdout)
    cfg["data"]["holdout"] = _as_list(cfg["data"].get("holdout"))
    for flag, key in (("manifest", "manifest"), ("splits", "splits"), ("cache_root", "cache_root"),
                      ("data_root", "data_root")):
        if getattr(args, flag, None):
            cfg["data"][key] = getattr(args, flag)
    if args.max_train_images is not None:
        cfg["data"]["max_train_images"] = int(args.max_train_images)
    if args.max_eval_images is not None:
        cfg["data"]["max_eval_images"] = int(args.max_eval_images)
    if args.device:
        cfg["train"]["device"] = args.device
    if args.num_workers is not None:
        cfg["train"]["num_workers"] = int(args.num_workers)
    prof = gpu_profile()
    sev = prof.get("severity", {}) or {}
    resolved = resolve_profile(cfg["train"], sev, ("size", "batch", "accum", "grad_ckpt"))
    cfg["train"].update({k: v for k, v in resolved.items()})
    cfg["train"]["size"] = int(cfg["train"]["size"] or 384)
    cfg["train"]["batch"] = int(cfg["train"]["batch"] or 4)
    cfg["train"]["accum"] = int(cfg["train"]["accum"] or 1)
    if cfg["model"].get("grad_ckpt") is None:
        cfg["model"]["grad_ckpt"] = bool(cfg["train"].get("grad_ckpt") or False)
    cfg["train"]["gpu_profile"] = prof.get("profile", "unknown")
    if args.run_name:
        cfg["run_name"] = args.run_name
    if not cfg.get("run_name"):
        cfg["run_name"] = default_run_name(cfg)
    return cfg


def default_run_name(cfg: dict[str, Any]) -> str:
    """E.g. ``sev_soft_effb3_all_s42``, ``sev_hard_effb3_lodo-farfum_s1``, ``sev_soft_effb3_lodo-czech_simclr_s42``."""
    held = cfg["data"].get("holdout") or []
    where = "all" if not held else "lodo-" + "-".join(held)
    init = str(cfg.get("init", "imagenet"))
    tag = "" if init == "imagenet" else ("_" + init.split(":", 1)[0])
    return f"sev_{cfg['label_mode']}_{backbone_short(cfg['model'].get('backbone', 'efficientnet_b3'))}_{where}{tag}" \
           f"_s{cfg['seed']}"


# ============================================================================================ data
def load_experiment(cfg: dict[str, Any]) -> pd.DataFrame:
    """Experiment frame (baby rows with >= 1 label, ``split`` column) after the B3 leakage assertions."""
    data = cfg["data"]
    manifest = load_manifest(data.get("manifest") or MANIFEST_PATH)
    base = load_base_splits(data.get("splits") or None)
    holdout = data.get("holdout") or []
    n_adult = int((manifest["domain"] == "adult").sum())
    baby = manifest[manifest["domain"] == "baby"].copy()  # hard rule: adults never train / evaluate severity
    exp = experiment_split(baby, base, holdout=holdout or None)
    # B3: leakage assertions at the start of every training script
    assert_no_patient_overlap(exp)
    assert_external_not_in_train(exp, holdout or None)
    if data.get("check_duplicates", True):
        assert_no_duplicate_images(exp)
    labelled = np.zeros(len(exp), dtype=bool)
    for c in LABEL_COLS:
        labelled |= pd.to_numeric(exp[c], errors="coerce").fillna(-1).to_numpy() >= 0
    exp = exp[labelled].reset_index(drop=True)
    if (exp["domain"] != "baby").any():  # pragma: no cover - guarded above
        raise AssertionError("adult rows reached the severity experiment")
    assert_no_patient_overlap(exp)
    assert_external_not_in_train(exp, holdout or None)
    seed = int(cfg["seed"])
    if data.get("max_train_images"):
        exp = _cap(exp, "train", int(data["max_train_images"]), seed)
    if data.get("max_eval_images"):
        for s in ("val", "test", "external"):
            exp = _cap(exp, s, int(data["max_eval_images"]), seed)
    log.info("severity experiment: %d rows (%d adult rows excluded), holdout=%s", len(exp), n_adult, holdout)
    for (ds, sp), n in exp.groupby(["dataset", "split"]).size().items():
        log.info("  %-10s %-8s %6d images", ds, sp, n)
    if (exp["split"] == "train").sum() == 0:
        raise ValueError("no labelled training rows in this experiment")
    return exp


def _cap(df: pd.DataFrame, split: str, n: int, seed: int) -> pd.DataFrame:
    idx = np.flatnonzero(df["split"].to_numpy() == split)
    if len(idx) <= n:
        return df
    keep = np.random.default_rng(seed).choice(idx, size=n, replace=False)
    drop = np.setdiff1d(idx, keep)
    return df.drop(index=df.index[drop]).reset_index(drop=True)


def sampler_classes(df: pd.DataFrame, priority: Sequence[str]) -> np.ndarray:
    """Class key per row for class balancing: the first available label in ``priority``, offset by 10 per label
    type so classes of different heads never merge (plus 0-2, stage 10-13, ROP 20-21; -1 = unlabelled)."""
    out = np.full(len(df), -1, dtype=np.int64)
    for j, col in enumerate(priority):
        if col not in df.columns:
            continue
        v = pd.to_numeric(df[col], errors="coerce").fillna(-1).astype(int).to_numpy()
        sel = (out < 0) & (v >= 0)
        out[sel] = 10 * j + v[sel]
    return out


# ============================================================================================ loss / validation
def multitask_loss(out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor], w: dict[str, float]
                   ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Masked multi-task loss (B5.1): soft CORN (plus) + BCE (ROP) + CORN (stage)."""
    plus = corn_soft_loss(out["plus_logits"], batch["plus_soft"], batch["plus_mask"])
    y_rop = batch["rop_label"]
    m = y_rop >= 0
    rop_logit = out["rop_logit"].float()
    rop = (F.binary_cross_entropy_with_logits(rop_logit[m], y_rop[m].float()) if bool(m.any())
           else rop_logit.sum() * 0.0)
    stage = corn_loss(out["stage_logits"], batch["stage_label"])
    total = float(w.get("w_plus", 1.0)) * plus + float(w.get("w_rop", 0.5)) * rop + float(w.get("w_stage", 0.5)) * stage
    return total, {"plus": plus.detach(), "rop": rop.detach(), "stage": stage.detach()}


@torch.no_grad()
def collect_outputs(model: SeverityNet, loader: Any, device: torch.device, amp: Any) -> dict[str, np.ndarray]:
    """Validation logits and labels (the last batch is padded to the loader batch size: one cudnn shape)."""
    model.eval()
    full = int(getattr(loader, "batch_size", 0) or 0)
    keys = ("plus_logits", "rop_logit", "stage_logits")
    lab = ("plus_soft", "plus_mask", "plus_label", "rop_label", "stage_label")
    acc: dict[str, list[np.ndarray]] = {k: [] for k in keys + lab}
    for batch in loader:
        x, n = pad_batch(batch["image"], full)
        with amp.autocast():
            out = model(x.to(device, non_blocking=True))
        for k in keys:
            acc[k].append(out[k][:n].float().cpu().numpy())
        for k in lab:
            acc[k].append(batch[k].cpu().numpy())
    return {k: (np.concatenate(v) if v else np.zeros((0,))) for k, v in acc.items()}


MULTITASK_PARTS: tuple[str, ...] = ("val_plus_macro_auc", "val_rop_auc", "val_stage_qwk")
#: Values ``train.monitor`` may name (all maximised; see :func:`validation_summary`).
MONITOR_KEYS: frozenset[str] = frozenset({"val_multitask", "val_plus_macro_auc", "val_rop_auc", "val_stage_qwk",
                                          "val_stage_macro_auc", "val_neg_loss", "train_neg_loss"})


def choose_monitor(val_df: pd.DataFrame, requested: str = "auto") -> str:
    """Early-stopping / best-checkpoint metric.

    ``requested`` (config ``train.monitor``): ``"auto"`` = plus macro-AUC if validation has >= 2 plus classes, else
    ROP AUC, else stage macro-AUC, else the negative validation loss; ``"val_multitask"`` = mean of the validation
    plus macro-AUC, ROP AUC and stage QWK (the parts that can be computed), so the ROP and stage heads are not left
    under-trained by a plus-only selection; any other value is used as given (a ``validation_summary`` key)."""
    if requested and requested != "auto":
        if requested not in MONITOR_KEYS:
            raise ValueError(f"train.monitor must be 'auto' or one of {sorted(MONITOR_KEYS)}, got {requested!r}")
        return str(requested)

    def n_cls(col: str) -> int:
        v = pd.to_numeric(val_df[col], errors="coerce").fillna(-1).astype(int)
        return int(v[v >= 0].nunique())

    if n_cls("plus_label") >= 2:
        return "val_plus_macro_auc"
    if n_cls("rop_label") >= 2:
        return "val_rop_auc"
    if n_cls("stage_label") >= 2:
        return "val_stage_macro_auc"
    return "val_neg_loss"


def validation_summary(o: dict[str, np.ndarray], w: dict[str, float]) -> dict[str, float]:
    """Validation loss and AUCs from :func:`collect_outputs` arrays."""
    t = {k: torch.as_tensor(v) for k, v in o.items()}
    out = {"plus_logits": t["plus_logits"].float(), "rop_logit": t["rop_logit"].float(),
           "stage_logits": t["stage_logits"].float()}
    batch = {"plus_soft": t["plus_soft"].float(), "plus_mask": t["plus_mask"].bool(),
             "rop_label": t["rop_label"].long(), "stage_label": t["stage_label"].long()}
    loss, parts = multitask_loss(out, batch, w)
    plus_p = corn_probs(out["plus_logits"]).numpy()
    stage_p = corn_probs_k(out["stage_logits"]).numpy()
    rop_p = torch.sigmoid(out["rop_logit"]).numpy()
    res = {
        "val_loss": float(loss),
        "val_loss_plus": float(parts["plus"]),
        "val_loss_rop": float(parts["rop"]),
        "val_loss_stage": float(parts["stage"]),
        "val_plus_macro_auc": macro_auc_ovr(plus_p, o["plus_label"]),
        "val_rop_auc": auc(o["rop_label"], rop_p),
        "val_stage_macro_auc": macro_auc_ovr(stage_p, o["stage_label"]),
    }
    y_stage = np.asarray(o["stage_label"]).astype(int).reshape(-1)
    has_stage = y_stage >= 0
    res["val_stage_qwk"] = (quadratic_weighted_kappa(y_stage[has_stage], stage_p[has_stage].argmax(axis=1),
                                                     n_classes=stage_p.shape[1])
                            if len(np.unique(y_stage[has_stage])) >= 2 else float("nan"))
    parts_ok = [float(res[k]) for k in MULTITASK_PARTS if res[k] is not None and np.isfinite(res[k])]
    res["val_multitask"] = float(np.mean(parts_ok)) if parts_ok else float("nan")
    res["val_neg_loss"] = -res["val_loss"]
    return res


# ============================================================================================ metrics
def _labels(pred: pd.DataFrame, col: str) -> np.ndarray:
    return pd.to_numeric(pred[col], errors="coerce").fillna(-1).astype(int).to_numpy()


def head_metrics(pred: pd.DataFrame) -> dict[str, Any]:
    """Plus (calibrated and raw), ROP and stage metrics for one prediction frame (labelled rows only)."""
    out: dict[str, Any] = {"n": int(len(pred))}
    y_plus = _labels(pred, "plus_label")
    if (y_plus >= 0).any():
        soft = soft_matrix(pred["plus_soft"].tolist())
        cal = pred[["p_normal_cal", "p_preplus_cal", "p_plus_cal"]].to_numpy(dtype=np.float64)
        raw = pred[["p_normal", "p_preplus", "p_plus"]].to_numpy(dtype=np.float64)
        out["plus"] = severity_metrics(cal, y_plus, soft=soft, vsi=pred["vsi"].to_numpy(dtype=np.float64))
        out["plus_uncalibrated"] = severity_metrics(raw, y_plus, soft=soft,
                                                    vsi=pred["vsi_raw"].to_numpy(dtype=np.float64))
        if "plus_majority" in pred.columns:
            y_mv = _labels(pred, "plus_majority")
            out["plus_vs_majority_vote"] = severity_metrics(cal, y_mv, soft=soft,
                                                            vsi=pred["vsi"].to_numpy(dtype=np.float64))
    else:
        out["plus"] = {"n": int(len(pred)), "n_labelled": 0}
    y_rop = _labels(pred, "rop_label")
    out["rop"] = (binary_metrics(y_rop, pred["rop_prob"].to_numpy(dtype=np.float64)) if (y_rop >= 0).any()
                  else {"n": 0})
    y_stage = _labels(pred, "stage_label")
    stage_cols = sorted([c for c in pred.columns if c.startswith("stage_p")], key=lambda c: int(c[7:]))
    out["stage"] = (ordinal_metrics(pred[stage_cols].to_numpy(dtype=np.float64), y_stage) if (y_stage >= 0).any()
                    else {"n": 0})
    return out


def split_report(pred: pd.DataFrame) -> dict[str, Any]:
    rep: dict[str, Any] = {"all": head_metrics(pred), "per_dataset": {}, "per_camera": {}}
    for col, key in (("dataset", "per_dataset"), ("camera", "per_camera")):
        if col in pred.columns:
            for v, sub in pred.groupby(pred[col].astype(str), sort=True):
                rep[key][str(v)] = head_metrics(sub)
    return rep


def fit_calibration(preds: dict[str, pd.DataFrame], val_df: pd.DataFrame, label_mode: str) -> dict[str, Any]:
    """Temperature on validation only (soft CORN NLL against the run's training targets); ECE per external and
    per test dataset."""
    val = preds["val"]
    soft, mask = soft_targets(val_df.reset_index(drop=True), label_mode)
    if len(val) == 0 or not mask.any():
        return json_safe({"temperature": 1.0, "fitted_on": "none", "n_val": 0, "ece_val_before": None,
                          "ece_val_after": None, "per_external": {},
                          "reason": "no plus-labelled validation rows: temperature left at 1.0",
                          "disclaimer": DISCLAIMER})
    logits = val[["plus_logit0", "plus_logit1"]].to_numpy(dtype=np.float64)
    labels = _labels(val, "plus_label")

    def groups(frame: pd.DataFrame | None) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        if frame is None or len(frame) == 0:
            return out
        for ds, sub in frame.groupby(frame["dataset"].astype(str), sort=True):
            y = _labels(sub, "plus_label")
            if (y >= 0).any():
                out[str(ds)] = {"logits": sub[["plus_logit0", "plus_logit1"]].to_numpy(dtype=np.float64),
                                "labels": y}
        return out

    rep = calibration_report(logits[mask], soft[mask], val_labels=labels[mask], external=groups(preds.get("external")))
    t = float(rep["temperature"])
    test_rep = calibration_report(logits[mask], soft[mask], val_labels=labels[mask], temperature=t,
                                  external=groups(preds.get("test")))
    rep["per_test_dataset"] = test_rep["per_external"]
    rep["fit_targets"] = "grader shares (soft)" if label_mode == "soft" else "majority vote one-hot (hard)"
    rep["disclaimer"] = DISCLAIMER
    return json_safe(rep)


# ============================================================================================ main
def _build_model(cfg: dict[str, Any]) -> tuple[SeverityNet, dict[str, Any]]:
    init = str(cfg.get("init", "imagenet"))
    mcfg = cfg["model"]
    pretrained = init == "imagenet"
    model = SeverityNet(backbone=str(mcfg.get("backbone", "efficientnet_b3")), pretrained=pretrained,
                        emb_dim=int(mcfg.get("emb_dim", 256)), n_stage_classes=int(mcfg.get("n_stage_classes", 4)),
                        drop=float(mcfg.get("drop", 0.3)), grad_ckpt=bool(mcfg.get("grad_ckpt", False)),
                        backbone_kwargs=mcfg.get("backbone_kwargs") or None,
                        freeze_bn=bool(mcfg.get("freeze_bn", True)),
                        freeze_blocks=int(mcfg.get("freeze_blocks", 0) or 0))
    report: dict[str, Any] = {"init": init, "pretrained_imagenet": pretrained}
    if init not in ("imagenet", "none"):
        kind, _, path = init.partition(":")
        if not path:
            kind, path = "weights", init
        p = Path(path)
        if not p.is_absolute() and not p.exists():
            p = ROOT / p
        report.update({"kind": kind, **load_backbone_weights(model, p)})
    return model, report


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = resolve_config(args)
    run = RunContext(cfg["run_name"], cfg, runs_root=args.runs_root, kind="severity")
    if run.is_done() and not args.force:
        print(f"[train_severity] {run.run_dir} is marked DONE; skipping (use --force to re-run)")
        return 0
    run.start()
    log.info("run %s -> %s", cfg["run_name"], run.run_dir)
    seed = int(cfg["seed"])
    seed_everything(seed)

    exp = load_experiment(cfg)  # leakage assertions happen here, before any model is built
    tr = cfg["train"]
    data = cfg["data"]
    label_mode = cfg["label_mode"]
    device = select_device(tr.get("device", "auto"))
    amp = make_amp(device, bool(tr.get("amp", True)), str(tr.get("amp_dtype", "fp16")))
    size, num_workers = int(tr["size"]), int(tr.get("num_workers", 0) or 0)
    cache_root, data_root = data.get("cache_root"), data.get("data_root")
    use_cache = bool(data.get("use_cache", True))

    splits = {s: exp[exp["split"] == s].reset_index(drop=True) for s in ("train", "val", "test", "external")}
    train_df = splits["train"].copy()
    train_df["_sampler_class"] = sampler_classes(
        train_df, cfg["sampler"].get("label_priority", ["plus_label", "stage_label", "rop_label"]))
    # >= one full batch per epoch (the training loader drops a final partial batch: one cudnn input shape)
    samples_per_epoch = max(int(tr.get("samples_per_epoch") or len(train_df)), int(tr["batch"]))
    sampler = make_sampler(train_df, label_col="_sampler_class", num_samples=samples_per_epoch, seed=seed,
                           dataset_weights=cfg["sampler"].get("dataset_weights") or None)
    train_ds = SeverityDataset(train_df.drop(columns=["_sampler_class"]), size=size, train=True,
                               label_mode=label_mode, cache_root=cache_root, data_root=data_root, seed=seed,
                               use_cache=use_cache)
    val_ds = SeverityDataset(splits["val"], size=size, train=False, label_mode=label_mode, cache_root=cache_root,
                             data_root=data_root, use_cache=use_cache) if len(splits["val"]) else None

    model, init_report = _build_model(cfg)
    model.to(device)
    groups = param_groups(model, float(tr.get("lr_backbone", 3e-5)), float(tr.get("lr_heads", 3e-4)),
                          float(tr.get("weight_decay", 1e-2)))
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.999))
    policy = OOMPolicy(int(tr["batch"]), int(tr["accum"]))
    epochs = int(tr.get("epochs", 30))
    steps_per_epoch = max(1, math.ceil(samples_per_epoch / policy.effective))
    scheduler = make_scheduler(optimizer, int(tr.get("warmup_epochs", 3)) * steps_per_epoch, epochs * steps_per_epoch,
                               float(tr.get("min_lr_factor", 0.01)))
    es_cfg = tr.get("early_stopping", {}) or {}
    early = EarlyStopping(int(es_cfg.get("patience", 6)), "max", float(es_cfg.get("min_delta", 0.0)))
    # never stop before min_epochs (an early "best" during warm-up must not end the run)
    min_epochs = int(es_cfg.get("min_epochs", 0) or 0)
    monitor = (choose_monitor(splits["val"], str(tr.get("monitor", "auto") or "auto")) if len(splits["val"])
               else "train_neg_loss")
    w = {k: float(v) for k, v in cfg["loss"].items()}
    gpu = GpuMonitor()
    ml = MLflowLogger(bool(cfg["mlflow"].get("enabled", True)), str(cfg["mlflow"].get("experiment", "severity")),
                      cfg["run_name"], cfg["mlflow"].get("tracking_uri"))

    start_epoch, history, ml_run_id = 0, [], None
    stopped_early = False  # True only when the loop really ended before ``epochs`` because of early stopping
    if args.resume:
        state = run.ckpt.load("last")
        if state is not None and not state.get("slim"):
            info = restore_checkpoint(state, model, optimizer, scheduler, amp, policy, early)
            start_epoch = info["epoch"] + 1
            history = list(info["extra"].get("history", []))
            ml_run_id = info["extra"].get("mlflow_run_id")
            log.info("resumed from epoch %d (batch %d x accum %d)", info["epoch"], policy.batch_size, policy.accum)
            if early.should_stop and start_epoch >= min_epochs:  # already early-stopped: go straight to evaluation
                stopped_early = True
                log.info("resumed run had early-stopped after epoch %d; skipping to evaluation", info["epoch"] + 1)
                start_epoch = epochs
        else:
            log.info("--resume: no resumable last.pt in %s; starting fresh", run.run_dir)
    ml.start(run_id=ml_run_id, params=cfg, tags={"kind": "severity", "label_mode": label_mode,
                                                 "holdout": ",".join(data.get("holdout") or []) or "none"})

    cache: dict[str, Any] = {}

    def make_train_loader(batch_size: int) -> Any:
        if cache.get("bs") != batch_size:
            cache.pop("loader", None)
            cache["loader"] = make_loader(train_ds, batch_size, sampler=sampler, num_workers=num_workers,
                                          drop_last=True, seed=seed, device=device)
            cache["bs"] = batch_size
        return cache["loader"]

    val_loader = (make_loader(val_ds, int(cfg["eval"].get("batch", 2 * policy.batch_size)), num_workers=num_workers,
                              seed=seed, device=device) if val_ds is not None else None)
    part_sums: dict[str, float] = {}

    def loss_fn(m: SeverityNet, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        b = move_to_device(batch, device)
        out = m(b["image"])
        loss, parts = multitask_loss(out, b, w)
        for k, v in parts.items():
            part_sums[k] = part_sums.get(k, 0.0) + float(v)
        return loss

    best_metric = early.best
    epoch = start_epoch - 1
    for epoch in range(start_epoch, epochs):
        sampler.generator.manual_seed(seed * 1000 + epoch)  # reproducible draws per epoch (also after resume)
        part_sums.clear()
        res = train_epoch(model, make_train_loader, loss_fn, optimizer, amp, policy, scheduler=scheduler,
                          grad_clip=tr.get("grad_clip"), target_samples=samples_per_epoch,
                          max_batches=tr.get("max_batches_per_epoch"), desc=f"epoch {epoch + 1}/{epochs}")
        row: dict[str, Any] = {"epoch": epoch, "train_loss": res.loss, "train_samples": res.n_samples,
                               "optimizer_steps": res.n_steps, "epoch_seconds": res.seconds,
                               "oom_events": res.oom_events, "batch": policy.batch_size, "accum": policy.accum,
                               "lr_backbone": res.lr[0] if res.lr else None}
        n_b = max(1, res.n_samples // max(policy.batch_size, 1))
        row.update({f"train_loss_{k}": v / n_b for k, v in part_sums.items()})
        if val_loader is not None:
            row.update(validation_summary(collect_outputs(model, val_loader, device, amp), w))
        row["train_neg_loss"] = -res.loss
        value = row.get(monitor)
        value = float(value) if value is not None and np.isfinite(value) else float("nan")
        if not np.isfinite(value):
            # a monitor that cannot be computed never improves: best.pt would stay at the first epoch
            log.warning("epoch %d: monitor %s is not finite (missing validation labels?); best.pt is not updated",
                        epoch + 1, monitor)
        is_best = early.step(value, epoch)
        if is_best or best_metric is None:
            best_metric = early.best
        row.update(gpu.stats())
        row["monitor"] = monitor
        row["monitor_value"] = value
        row["is_best"] = bool(is_best)
        history.append(json_safe(row))
        log.info("epoch %d/%d: loss %.4f, %s %.4f%s (%.0f s, batch %d x %d, GPU %s C)", epoch + 1, epochs, res.loss,
                 monitor, value, " *best*" if is_best else "", res.seconds, policy.batch_size, policy.accum,
                 row.get("gpu_temp_c"))
        ml.log_metrics({k: v for k, v in row.items() if isinstance(v, (int, float))}, step=epoch)
        state = make_checkpoint(model, optimizer, scheduler, amp, epoch, early.best, policy, early,
                                extra={"history": history, "mlflow_run_id": ml.run_id, "monitor": monitor,
                                       "init_report": init_report})
        # first epoch always produces a best.pt (even if the monitor is NaN) so evaluation can proceed
        run.ckpt.save(state, is_best or not run.ckpt.best_path.exists())
        run.write_metrics({"status": "training", "history": history, "disclaimer": DISCLAIMER})
        if early.should_stop and epoch + 1 >= min_epochs:
            stopped_early = epoch + 1 < epochs
            log.info("early stopping after epoch %d (best epoch %d, %s=%.4f)", epoch + 1, early.best_epoch + 1,
                     monitor, early.best if early.best is not None else float("nan"))
            break
        if epoch + 1 < epochs and device.type == "cuda":
            wait = gpu.wait_until_cool(float(tr.get("temp_limit_c", 87)), float(tr.get("temp_poll_s", 30)),
                                       float(tr.get("temp_max_wait_s", 1800)))
            if wait["polls"]:
                history[-1]["thermal_pause"] = json_safe(wait)

    # ---------------------------------------------------------------------------------------- evaluation
    best = run.ckpt.load("best") or run.ckpt.load("last")
    if best is None:
        raise RuntimeError("no checkpoint was written")
    model.load_state_dict(best["model"])
    best_epoch = int(best.get("epoch", epoch))
    if val_loader is not None:
        del val_loader
    cache.clear()
    ev = cfg["eval"]
    eval_splits = ["train", "val", "test", "external"] if ev.get("predict_train", True) else ["val", "test", "external"]
    preds: dict[str, pd.DataFrame] = {}
    embs: dict[str, np.ndarray] = {}
    for s in eval_splits:
        if len(splits[s]) == 0:
            continue
        p, e = predict_df(model, splits[s], size, int(ev.get("batch", 32)), device=device, num_workers=num_workers,
                          cache_root=cache_root, data_root=data_root, use_cache=use_cache, return_embeddings=True)
        preds[s], embs[s] = p, e
    empty = pd.DataFrame(columns=["plus_logit0", "plus_logit1", "dataset", "plus_label"])
    calib = fit_calibration({k: preds.get(k, empty) for k in ("val", "test", "external")}, splits["val"], label_mode)
    temperature = float(calib.get("temperature") or 1.0)
    save_json(run.path("calibration.json"), calib)
    split_metrics: dict[str, Any] = {}
    for s, p in preds.items():
        preds[s] = add_calibrated(p, temperature)
        save_predictions(preds[s], run.path(f"{s}_preds.parquet"), embs[s])
        split_metrics[s] = split_report(preds[s])
        n_bad = int((~np.isfinite(p[["plus_logit0", "plus_logit1"]].to_numpy(np.float64))).any(axis=1).sum())
        split_metrics[s]["n_nonfinite_predictions"] = n_bad
        if n_bad:
            log.warning("%s: %d of %d predictions have non-finite plus logits", s, n_bad, len(p))

    counts = {s: {str(k): int(v) for k, v in df.groupby("dataset").size().items()} for s, df in splits.items()}
    patients = {s: int(df["patient_id"].nunique()) for s, df in splits.items()}
    metrics = {
        "run_name": cfg["run_name"], "task": "severity", "label_mode": label_mode,
        "holdout": data.get("holdout") or [], "init": cfg["init"], "backbone": cfg["model"].get("backbone"),
        "seed": seed, "size": size, "temperature": temperature, "monitor": monitor,
        "best_epoch": best_epoch, "best_val_metric": early.best, "epochs_run": len(history),
        "early_stopped": bool(stopped_early), "n_images": counts, "n_patients": patients,
        "splits": split_metrics, "history": history, "oom_events": policy.events,
        "calibration": {k: calib.get(k) for k in ("temperature", "fitted_on", "n_val", "ece_val_before",
                                                   "ece_val_after")},
        "disclaimer": DISCLAIMER,
    }
    outputs = ["best.pt", "last.pt", "calibration.json", "metrics.json", "model_card.json", "config.yaml"] + \
              [f"{s}_preds.parquet" for s in preds] + [f"{s}_embeddings.npy" for s in preds]
    card = {
        "task": "severity",
        "model": {"architecture": "SeverityNet: timm backbone -> GAP -> dropout -> Linear embedding -> linear "
                                  "heads (plus CORN 2 logits, ROP 1 logit, stage CORN 3 logits)",
                  **model.config},
        "init": init_report,
        "label_mode": label_mode,
        "holdout": data.get("holdout") or [],
        "seed": seed,
        "training": {"size": size, "batch": policy.batch_size, "accum": policy.accum, "amp": amp.name,
                     "epochs_planned": epochs, "epochs_run": len(history), "samples_per_epoch": samples_per_epoch,
                     "best_epoch": best_epoch, "monitor": monitor, "best_val_metric": early.best,
                     "gpu_profile": tr.get("gpu_profile"), "device": str(device)},
        "data": {"n_images": counts, "n_patients": patients,
                 "rule": "adult images excluded (never used as 'no ROP' negatives); baby rows with >= 1 label"},
        "calibration": metrics["calibration"],
        "outputs": outputs,
        "limitations": [
            "Trained only on public datasets; performance on other populations and cameras is not established.",
            "Validation-set numbers are used for model selection and calibration; report test / external numbers.",
            "The VSI is this project's own index (1-9); it is similar in idea to i-ROP's score, not the same score.",
        ],
        "intended_use": DISCLAIMER,
    }
    ml.log_metrics({"best_val_metric": early.best or float("nan"), "temperature": temperature})
    ml.log_artifact(run.path("calibration.json"))
    ml.end()
    run.finish(metrics, card)
    print(f"[train_severity] done: {run.run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
