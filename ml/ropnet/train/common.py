"""Shared training infrastructure for every training script (CLAUDE.md B0.6, B12).

* device selection, mixed precision (fp16 + ``GradScaler`` or bf16) and ``cudnn.benchmark`` always on for CUDA;
* :class:`CheckpointManager` -- ``last.pt`` every epoch (full state, atomic write) and ``best.pt`` (weights);
  ``--resume`` restores model / optimizer / scheduler / scaler / epoch / best metric / early stopping / RNG and
  the *current* batch size and gradient accumulation (after out-of-memory changes);
* out-of-memory handling (:class:`OOMPolicy`, :func:`train_epoch`): ``torch.cuda.OutOfMemoryError`` in a step ->
  free memory, halve the batch, double the accumulation (effective batch kept), rebuild the DataLoader, continue;
* GPU temperature logging via pynvml every epoch and a pause between epochs while the GPU is above the limit
  (87 C default, poll every 30 s, bounded wait) -- :class:`GpuMonitor`;
* cosine learning-rate schedule with linear warm-up (:func:`warmup_cosine_factor`), :class:`EarlyStopping`;
* :class:`MLflowLogger` -- file store under ``mlruns/``; any MLflow failure is logged as a warning and training
  continues;
* :class:`RunContext` -- ``models/runs/<run_name>/`` with ``config.yaml``, ``metrics.json``, ``model_card.json``
  (via :func:`ropnet.config.save_run_metadata`), ``train.log`` and a ``DONE`` marker written last;
* Windows-safe DataLoader settings (:func:`make_loader`).
"""
from __future__ import annotations

import contextlib
import copy
import json
import logging
import math
import os
import random
import shutil
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

from ropnet.config import DISCLAIMER, ROOT, RUNS, save_json, save_run_metadata, set_seed

__all__ = [
    "Amp",
    "CheckpointManager",
    "EarlyStopping",
    "EpochResult",
    "GpuMonitor",
    "MLflowLogger",
    "OOMPolicy",
    "RunContext",
    "apply_overrides",
    "config_path",
    "batch_size_of",
    "capture_rng_state",
    "free_memory",
    "is_oom_error",
    "make_amp",
    "make_loader",
    "make_scheduler",
    "move_to_device",
    "pad_batch",
    "resolve_profile",
    "restore_rng_state",
    "seed_everything",
    "select_device",
    "setup_logging",
    "train_epoch",
    "warmup_cosine_factor",
]

log = logging.getLogger(__name__)


# ============================================================================================ device / precision
def select_device(name: str | None = "auto") -> torch.device:
    """``"auto"`` -> CUDA if available else CPU; ``"cuda"``, ``"cuda:1"``, ``"cpu"`` are honoured.

    Raises:
        RuntimeError: CUDA requested but unavailable.
    """
    name = (name or "auto").lower()
    if name == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(name)
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False "
                               "(run scripts/check_gpu.py, or pass --device cpu)")
    if dev.type == "cuda":
        setup_cuda_backends()
    return dev


def setup_cuda_backends() -> None:
    """cudnn.benchmark always on (B12) and TF32 matmuls allowed (Ampere+)."""
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


@dataclass
class Amp:
    """Mixed-precision bundle: ``with amp.autocast(): ...``; ``amp.scaler`` is a (possibly disabled) GradScaler.

    fp16 uses a GradScaler; bf16 does not need one. Disabled on CPU (``enabled=False`` -> plain fp32).
    Contiguous NCHW is kept: channels_last + fp16 is ~5x slower for EfficientNet on this GPU (INTERFACES §0).
    """

    device: torch.device
    enabled: bool
    dtype: torch.dtype
    scaler: torch.amp.GradScaler

    def autocast(self) -> contextlib.AbstractContextManager[Any]:
        if not self.enabled:
            return contextlib.nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.dtype)

    @property
    def name(self) -> str:
        return {torch.float16: "fp16", torch.bfloat16: "bf16"}.get(self.dtype, "fp32") if self.enabled else "fp32"


def make_amp(device: torch.device, enabled: bool = True, dtype: str = "fp16") -> Amp:
    """AMP for ``device``: CUDA -> fp16 + GradScaler (default) or bf16; CPU -> disabled."""
    use = bool(enabled) and device.type == "cuda"
    dt = torch.bfloat16 if str(dtype).lower() in ("bf16", "bfloat16") else torch.float16
    if use and dt == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        log.warning("bf16 not supported on this GPU; using fp16 + GradScaler")
        dt = torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use and dt == torch.float16)
    return Amp(device=device, enabled=use, dtype=dt if use else torch.float32, scaler=scaler)


def seed_everything(seed: int = 42) -> None:
    """Seed python / numpy / torch (all devices); cudnn.benchmark stays on (B12: speed over bit-exactness)."""
    set_seed(int(seed), deterministic=False)
    torch.backends.cudnn.benchmark = True


def capture_rng_state() -> dict[str, Any]:
    """Python, numpy, torch CPU and CUDA RNG states (for exact resume)."""
    state: dict[str, Any] = {"python": random.getstate(), "numpy": np.random.get_state(),
                             "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Mapping[str, Any] | None) -> None:
    if not state:
        return
    try:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"].cpu() if hasattr(state["torch"], "cpu") else state["torch"])
        if "cuda" in state and torch.cuda.is_available() and len(state["cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(state["cuda"])
    except Exception as exc:  # noqa: BLE001 - never block a resume on RNG restoration
        log.warning("could not restore RNG state: %s", exc)


# ============================================================================================ config helpers
def apply_overrides(cfg: dict[str, Any], overrides: Sequence[str] | None) -> dict[str, Any]:
    """Apply ``KEY=VALUE`` overrides (dotted keys, YAML-parsed values) to a copy of ``cfg``.

    Example: ``["train.epochs=2", "model.backbone=convnext_tiny", "data.holdout=[czech]"]``.
    """
    out = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must be KEY=VALUE, got {item!r}")
        key, raw = item.split("=", 1)
        value = yaml.safe_load(raw) if raw != "" else None
        node = out
        parts = key.strip().split(".")
        for p in parts[:-1]:
            if not isinstance(node.get(p), dict):
                node[p] = {}
            node = node[p]
        node[parts[-1]] = value
    return out


def config_path(p: str | Path) -> Path:
    """Resolve a ``--config`` argument: as given if it exists, else relative to the repo root (so
    ``configs/severity.yaml`` works from any working directory), else unchanged (``load_config`` then looks in
    ``configs/``)."""
    path = Path(p)
    if path.is_absolute() or path.exists():
        return path
    return ROOT / path if (ROOT / path).exists() else path


def resolve_profile(section: Mapping[str, Any], profile_section: Mapping[str, Any],
                    keys: Iterable[str]) -> dict[str, Any]:
    """For each key: the config value if it is set (not None), else the GPU-profile value (B12 defaults)."""
    out: dict[str, Any] = {}
    for k in keys:
        v = section.get(k)
        out[k] = v if v is not None else profile_section.get(k)
    return out


def setup_logging(log_file: str | Path | None = None, level: int = logging.INFO) -> None:
    """Console logging plus an optional file handler (``train.log`` in the run directory)."""
    root = logging.getLogger()
    if not any(getattr(h, "_ropnet_console", False) for h in root.handlers):
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S"))
        h._ropnet_console = True  # type: ignore[attr-defined]
        root.addHandler(h)
    root.setLevel(level)
    if log_file is not None:
        path = str(Path(log_file).resolve())
        for h in list(root.handlers):
            if getattr(h, "_ropnet_file", None) is not None:
                root.removeHandler(h)
                h.close()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(path, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        fh._ropnet_file = path  # type: ignore[attr-defined]
        root.addHandler(fh)


def close_file_logging() -> None:
    root = logging.getLogger()
    for h in list(root.handlers):
        if getattr(h, "_ropnet_file", None) is not None:
            root.removeHandler(h)
            h.close()


# ============================================================================================ schedule / stopping
def warmup_cosine_factor(step: int, warmup_steps: int, total_steps: int, min_factor: float = 0.0) -> float:
    """LR multiplier: linear warm-up ``(step + 1) / warmup`` then cosine decay to ``min_factor``.

    ``f = min + (1 - min) * 0.5 * (1 + cos(pi * t))`` with ``t = (step - warmup) / (total - warmup)`` clipped to
    ``[0, 1]``.
    """
    if total_steps <= 0:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    span = max(1, total_steps - warmup_steps)
    t = min(1.0, max(0.0, (step - warmup_steps) / span))
    return float(min_factor + (1.0 - min_factor) * 0.5 * (1.0 + math.cos(math.pi * t)))


def make_scheduler(optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int,
                   min_factor: float = 0.01) -> torch.optim.lr_scheduler.LambdaLR:
    """Per-optimizer-step LambdaLR with :func:`warmup_cosine_factor`."""
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: warmup_cosine_factor(s, int(warmup_steps), int(total_steps), float(min_factor)))


class EarlyStopping:
    """Stop when the monitored value has not improved by ``min_delta`` for ``patience`` epochs.

    ``step(value) -> True`` if the value is a new best. NaN values never improve.
    """

    def __init__(self, patience: int = 6, mode: str = "max", min_delta: float = 0.0) -> None:
        if mode not in ("max", "min"):
            raise ValueError("mode must be 'max' or 'min'")
        self.patience = int(patience)
        self.mode = mode
        self.min_delta = float(min_delta)
        self.best: float | None = None
        self.best_epoch: int = -1
        self.bad_epochs = 0

    def is_better(self, value: float) -> bool:
        if value is None or not math.isfinite(float(value)):
            return False
        if self.best is None:
            return True
        return value > self.best + self.min_delta if self.mode == "max" else value < self.best - self.min_delta

    def step(self, value: float, epoch: int = -1) -> bool:
        if self.is_better(value):
            self.best = float(value)
            self.best_epoch = int(epoch)
            self.bad_epochs = 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.patience > 0 and self.bad_epochs >= self.patience

    def state_dict(self) -> dict[str, Any]:
        return {"patience": self.patience, "mode": self.mode, "min_delta": self.min_delta, "best": self.best,
                "best_epoch": self.best_epoch, "bad_epochs": self.bad_epochs}

    def load_state_dict(self, s: Mapping[str, Any]) -> None:
        self.best = s.get("best")
        self.best_epoch = int(s.get("best_epoch", -1))
        self.bad_epochs = int(s.get("bad_epochs", 0))


# ============================================================================================ OOM handling
def is_oom_error(exc: BaseException) -> bool:
    """``torch.cuda.OutOfMemoryError`` or a RuntimeError whose message reports CUDA out-of-memory."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def free_memory() -> None:
    """Release cached CUDA blocks after an OOM (call after every reference to the failed step is gone)."""
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        with contextlib.suppress(Exception):
            torch.cuda.reset_peak_memory_stats()


class OOMPolicy:
    """Batch-size / accumulation policy for out-of-memory recovery (B12).

    ``on_oom()`` halves the batch (floor, at least ``min_batch``) and raises the accumulation so the effective
    batch ``batch * accum`` is kept (``accum = ceil(effective / batch)``; for even batches this exactly doubles
    it). Raises ``RuntimeError`` when the batch is already at ``min_batch``.

    Hand example: batch 12, accum 2 (effective 24) -> 6 x 4 -> 3 x 8 -> 1 x 24 -> RuntimeError.
    """

    def __init__(self, batch_size: int, accum: int = 1, min_batch: int = 1) -> None:
        if batch_size < 1 or accum < 1:
            raise ValueError("batch_size and accum must be >= 1")
        self.batch_size = int(batch_size)
        self.accum = int(accum)
        self.min_batch = max(1, int(min_batch))
        self.effective = self.batch_size * self.accum
        self.events: list[dict[str, Any]] = []

    def on_oom(self) -> tuple[int, int]:
        if self.batch_size <= self.min_batch:
            raise RuntimeError(f"out of memory at the minimum batch size {self.batch_size}; "
                               "lower the image size or use a smaller GPU profile")
        old = (self.batch_size, self.accum)
        self.batch_size = max(self.min_batch, self.batch_size // 2)
        self.accum = max(1, math.ceil(self.effective / self.batch_size))
        self.events.append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "from": list(old),
                            "to": [self.batch_size, self.accum]})
        log.warning("CUDA out of memory: batch %d x accum %d -> batch %d x accum %d",
                    old[0], old[1], self.batch_size, self.accum)
        return self.batch_size, self.accum

    def state_dict(self) -> dict[str, Any]:
        return {"batch_size": self.batch_size, "accum": self.accum, "min_batch": self.min_batch,
                "effective": self.effective, "events": list(self.events)}

    def load_state_dict(self, s: Mapping[str, Any]) -> None:
        self.batch_size = int(s["batch_size"])
        self.accum = int(s["accum"])
        self.min_batch = int(s.get("min_batch", self.min_batch))
        self.effective = int(s.get("effective", self.batch_size * self.accum))
        self.events = list(s.get("events", []))


# ============================================================================================ data loading
def make_loader(dataset: Dataset, batch_size: int, *, sampler: Sampler | None = None, shuffle: bool = False,
                num_workers: int = 0, drop_last: bool = False, seed: int = 42,
                collate_fn: Callable[..., Any] | None = None, device: torch.device | None = None,
                persistent_workers: bool = True, prefetch_factor: int | None = 2) -> DataLoader:
    """Windows-safe DataLoader: spawn-compatible workers (``seed_worker`` re-seeds augmentations), persistent
    workers when ``num_workers > 0``, pinned memory for CUDA, a seeded generator for shuffling / worker seeds."""
    from ropnet.data.datasets import seed_worker

    gen = torch.Generator()
    gen.manual_seed(int(seed))
    nw = max(0, int(num_workers))
    kwargs: dict[str, Any] = {}
    if nw > 0:
        kwargs["persistent_workers"] = bool(persistent_workers)
        if prefetch_factor:
            kwargs["prefetch_factor"] = int(prefetch_factor)
    return DataLoader(dataset, batch_size=int(batch_size), sampler=sampler,
                      shuffle=bool(shuffle) if sampler is None else False, num_workers=nw,
                      pin_memory=bool(device is not None and device.type == "cuda"), drop_last=drop_last,
                      worker_init_fn=seed_worker, generator=gen, collate_fn=collate_fn, **kwargs)


def move_to_device(batch: Any, device: torch.device) -> Any:
    """Recursively move tensors in dicts / lists to ``device`` (non-blocking)."""
    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=True)
    if isinstance(batch, dict):
        return {k: move_to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, (list, tuple)):
        return type(batch)(move_to_device(v, device) for v in batch)
    return batch


def pad_batch(x: torch.Tensor, size: int) -> tuple[torch.Tensor, int]:
    """Pad a (final, smaller) evaluation batch to ``size`` rows by repeating its last row.

    Returns ``(x_padded, n_real)``; slice every output with ``[:n_real]``. Keeping one input shape avoids a new
    ``cudnn.benchmark`` auto-tuning pass (~1 minute per new shape for EfficientNet on this GPU). Only valid for
    models in ``eval()`` mode (BatchNorm uses running statistics, rows are independent).
    """
    n = int(x.shape[0])
    if n >= size or n == 0:
        return x, n
    pad = x[-1:].expand(size - n, *x.shape[1:])
    return torch.cat([x, pad], dim=0), n


def batch_size_of(batch: Any) -> int:
    """Number of samples in a batch dict (``image`` or the first of ``views``) or a tensor / sequence."""
    if isinstance(batch, dict):
        if "image" in batch:
            return int(batch["image"].shape[0])
        if "views" in batch:
            return int(batch["views"][0].shape[0])
        for v in batch.values():
            if isinstance(v, torch.Tensor) and v.ndim > 0:
                return int(v.shape[0])
    if isinstance(batch, torch.Tensor):
        return int(batch.shape[0])
    if isinstance(batch, (list, tuple)) and batch:
        return batch_size_of(batch[0])
    raise ValueError("cannot determine the batch size")


@dataclass
class EpochResult:
    loss: float
    n_samples: int
    n_steps: int
    oom_events: int
    seconds: float
    skipped_nonfinite: int = 0
    lr: list[float] = field(default_factory=list)


def _optimizer_step(model: nn.Module, optimizer: torch.optim.Optimizer, amp: Amp, grad_clip: float | None,
                    scheduler: Any | None) -> None:
    if grad_clip:
        amp.scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
    amp.scaler.step(optimizer)
    amp.scaler.update()
    optimizer.zero_grad(set_to_none=True)
    if scheduler is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # GradScaler-skipped steps
            scheduler.step()


def train_epoch(model: nn.Module, make_loader_fn: Callable[[int], Iterable[Any]],
                loss_fn: Callable[[nn.Module, Any], torch.Tensor], optimizer: torch.optim.Optimizer, amp: Amp,
                policy: OOMPolicy, *, scheduler: Any | None = None, grad_clip: float | None = None,
                target_samples: int | None = None, max_batches: int | None = None,
                log_every: int = 50, desc: str = "train") -> EpochResult:
    """One training epoch with gradient accumulation and out-of-memory recovery.

    Args:
        make_loader_fn: ``batch_size -> iterable of batches`` (rebuilt after an OOM with the new batch size).
        loss_fn: ``(model, batch) -> scalar loss`` (runs inside autocast; moves the batch to the device itself).
        policy: current batch size / accumulation (mutated on OOM).
        target_samples: samples per epoch (default: one pass of the first loader).
        max_batches: hard cap on micro-batches (smoke tests).

    On ``torch.cuda.OutOfMemoryError``: the partial accumulation is dropped, memory freed, ``policy.on_oom()``
    halves the batch / doubles the accumulation, the loader is rebuilt and the epoch continues until
    ``target_samples`` samples have been processed.
    """
    model.train()
    t0 = time.time()
    optimizer.zero_grad(set_to_none=True)
    samples = 0
    micro = 0
    steps = 0
    batches = 0
    ooms = 0
    skipped = 0
    loss_sum = 0.0
    target = target_samples
    while True:
        loader = make_loader_fn(policy.batch_size)
        if target is None:
            try:
                sampler = getattr(loader, "sampler", None)
                target = len(sampler) if sampler is not None else len(loader.dataset)  # type: ignore[attr-defined]
            except TypeError:
                target = 0
        oom = False
        try:
            for batch in loader:
                if (target and samples >= target) or (max_batches is not None and batches >= max_batches):
                    break
                bs = batch_size_of(batch)
                with amp.autocast():
                    loss = loss_fn(model, batch)
                if not torch.isfinite(loss.detach()):
                    skipped += 1
                    log.warning("%s: non-finite loss skipped (batch %d)", desc, batches)
                    optimizer.zero_grad(set_to_none=True)
                    micro = 0
                    del loss
                    batches += 1
                    continue
                amp.scaler.scale(loss / policy.accum).backward()
                loss_sum += float(loss.detach().item()) * bs
                del loss
                samples += bs
                micro += 1
                batches += 1
                if micro % policy.accum == 0:
                    _optimizer_step(model, optimizer, amp, grad_clip, scheduler)
                    steps += 1
                    micro = 0
                if log_every and batches % log_every == 0:
                    log.info("%s: %d/%s samples, loss %.4f", desc, samples, target or "?", loss_sum / max(samples, 1))
        except Exception as exc:  # noqa: BLE001 - re-raised unless it is an OOM
            if not is_oom_error(exc):
                raise
            oom = True
        if oom:
            ooms += 1
            optimizer.zero_grad(set_to_none=True)
            micro = 0
            # an OOM in backward() leaves ``loss`` (and its autograd graph with the saved activations) bound in
            # this frame; drop it and the batch so free_memory() can actually release that memory
            loss = batch = None  # noqa: F841
            del loader
            free_memory()
            policy.on_oom()
            continue
        break
    if micro > 0:  # leftover accumulated gradients
        _optimizer_step(model, optimizer, amp, grad_clip, scheduler)
        steps += 1
    return EpochResult(loss=loss_sum / max(samples, 1), n_samples=samples, n_steps=steps, oom_events=ooms,
                       seconds=time.time() - t0, skipped_nonfinite=skipped,
                       lr=[float(g["lr"]) for g in optimizer.param_groups])


# ============================================================================================ checkpoints
class CheckpointManager:
    """``last.pt`` (full training state, every epoch) and ``best.pt`` (model weights + metadata) in a run dir.

    Writes are atomic (temporary file + ``os.replace``) so an interrupted save never corrupts a checkpoint.
    """

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.last_path = self.run_dir / "last.pt"
        self.best_path = self.run_dir / "best.pt"

    @staticmethod
    def _atomic_save(obj: Any, path: Path) -> None:
        tmp = path.with_name(path.name + f".tmp{os.getpid()}")
        torch.save(obj, tmp)
        os.replace(tmp, path)

    def save_last(self, state: dict[str, Any]) -> Path:
        self._atomic_save(state, self.last_path)
        return self.last_path

    def save_best(self, state: dict[str, Any]) -> Path:
        best = {k: v for k, v in state.items() if k not in ("optimizer", "scheduler", "scaler", "rng")}
        self._atomic_save(best, self.best_path)
        return self.best_path

    def save(self, state: dict[str, Any], is_best: bool) -> None:
        self.save_last(state)
        if is_best:
            self.save_best(state)

    def load(self, which: str = "last", map_location: str | torch.device = "cpu") -> dict[str, Any] | None:
        path = self.last_path if which == "last" else self.best_path
        if not path.exists():
            return None
        return torch.load(path, map_location=map_location, weights_only=False)

    def slim_last(self) -> None:
        """Drop optimizer / scheduler / scaler state from ``last.pt`` once a run is DONE (saves disk)."""
        state = self.load("last")
        if state is None:
            return
        for k in ("optimizer", "scheduler", "scaler"):
            state.pop(k, None)
        state["slim"] = True
        self._atomic_save(state, self.last_path)


def make_checkpoint(model: nn.Module, optimizer: torch.optim.Optimizer | None, scheduler: Any | None, amp: Amp | None,
                    epoch: int, best_metric: float | None, policy: OOMPolicy | None = None,
                    early: EarlyStopping | None = None, model_config: dict[str, Any] | None = None,
                    extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Full training state for :class:`CheckpointManager` (``epoch`` = last completed epoch, 0-based)."""
    return {
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_config": copy.deepcopy(model_config or getattr(model, "config", {})),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": amp.scaler.state_dict() if amp is not None else None,
        "epoch": int(epoch),
        "best_metric": best_metric,
        "policy": policy.state_dict() if policy is not None else None,
        "early_stopping": early.state_dict() if early is not None else None,
        "rng": capture_rng_state(),
        "extra": copy.deepcopy(extra or {}),
        "disclaimer": DISCLAIMER,
        "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def restore_checkpoint(state: Mapping[str, Any], model: nn.Module, optimizer: torch.optim.Optimizer | None = None,
                       scheduler: Any | None = None, amp: Amp | None = None, policy: OOMPolicy | None = None,
                       early: EarlyStopping | None = None) -> dict[str, Any]:
    """Restore a :func:`make_checkpoint` state in place. Returns ``{"epoch", "best_metric", "extra"}``."""
    model.load_state_dict(state["model"])
    if optimizer is not None and state.get("optimizer") is not None:
        optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and state.get("scheduler") is not None:
        scheduler.load_state_dict(state["scheduler"])
    if amp is not None and state.get("scaler"):
        amp.scaler.load_state_dict(state["scaler"])
    if policy is not None and state.get("policy"):
        policy.load_state_dict(state["policy"])
    if early is not None and state.get("early_stopping"):
        early.load_state_dict(state["early_stopping"])
    restore_rng_state(state.get("rng"))
    return {"epoch": int(state.get("epoch", -1)), "best_metric": state.get("best_metric"),
            "extra": dict(state.get("extra") or {})}


# ============================================================================================ GPU temperature
class GpuMonitor:
    """GPU temperature / utilisation via pynvml (nvidia-ml-py). Every method is a no-op without NVML.

    ``reader`` (tests) replaces the NVML temperature query; ``sleep`` / ``clock`` replace ``time``.
    """

    def __init__(self, device_index: int = 0, reader: Callable[[], float | None] | None = None,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> None:
        self.device_index = int(device_index)
        self._reader = reader
        self._sleep = sleep
        self._clock = clock
        self._handle: Any = None
        self._nvml: Any = None
        if reader is None:
            try:
                import pynvml

                pynvml.nvmlInit()
                self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
                self._nvml = pynvml
            except Exception as exc:  # noqa: BLE001
                log.info("GPU monitor unavailable (%s); temperature is not logged", exc)

    @property
    def available(self) -> bool:
        return self._reader is not None or self._handle is not None

    def temperature(self) -> float | None:
        """GPU core temperature in degrees C (None if unknown)."""
        if self._reader is not None:
            return self._reader()
        if self._handle is None:
            return None
        try:
            return float(self._nvml.nvmlDeviceGetTemperature(self._handle, self._nvml.NVML_TEMPERATURE_GPU))
        except Exception:  # noqa: BLE001
            return None

    def stats(self) -> dict[str, float | None]:
        """``gpu_temp_c``, ``gpu_util_pct``, ``gpu_mem_used_mb``, ``gpu_power_w`` (None when unknown)."""
        out: dict[str, float | None] = {"gpu_temp_c": self.temperature(), "gpu_util_pct": None,
                                        "gpu_mem_used_mb": None, "gpu_power_w": None}
        if self._handle is not None:
            nv = self._nvml
            with contextlib.suppress(Exception):
                out["gpu_util_pct"] = float(nv.nvmlDeviceGetUtilizationRates(self._handle).gpu)
            with contextlib.suppress(Exception):
                out["gpu_mem_used_mb"] = float(nv.nvmlDeviceGetMemoryInfo(self._handle).used) / 2**20
            with contextlib.suppress(Exception):
                out["gpu_power_w"] = float(nv.nvmlDeviceGetPowerUsage(self._handle)) / 1000.0
        return out

    def wait_until_cool(self, limit_c: float = 87.0, poll_s: float = 30.0, max_wait_s: float = 1800.0) -> dict[str, Any]:
        """Pause (between epochs) while the temperature is above ``limit_c``; poll every ``poll_s`` seconds, at
        most ``max_wait_s`` seconds. Returns ``{"waited_s", "start_temp", "end_temp", "timed_out", "polls"}``."""
        start = self.temperature()
        t0 = self._clock()
        temp = start
        polls = 0
        timed_out = False
        if temp is not None and temp > limit_c:
            log.warning("GPU at %.0f C > %.0f C: pausing between epochs (poll every %.0f s, max %.0f s)",
                        temp, limit_c, poll_s, max_wait_s)
        while temp is not None and temp > limit_c:
            if self._clock() - t0 >= max_wait_s:
                timed_out = True
                log.warning("GPU still at %.0f C after %.0f s; continuing", temp, max_wait_s)
                break
            self._sleep(poll_s)
            polls += 1
            temp = self.temperature()
        return {"waited_s": float(self._clock() - t0), "start_temp": start, "end_temp": temp,
                "timed_out": timed_out, "polls": polls}


# ============================================================================================ MLflow
def _flatten(d: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, Mapping):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


class MLflowLogger:
    """MLflow tracking that never crashes training (file store under ``mlruns/`` by default).

    Every call is wrapped: the first failure logs one warning and disables the logger for the rest of the run.
    """

    def __init__(self, enabled: bool = True, experiment: str = "ropnet", run_name: str | None = None,
                 tracking_uri: str | Path | None = None) -> None:
        self.enabled = bool(enabled) and os.environ.get("ROPNET_MLFLOW", "1") != "0"
        self.experiment = experiment
        self.run_name = run_name
        self.tracking_uri = tracking_uri
        self.run_id: str | None = None
        self._mlflow: Any = None

    def _fail(self, what: str, exc: BaseException) -> None:
        log.warning("MLflow %s failed (%s: %s); continuing without MLflow", what, type(exc).__name__, exc)
        self.enabled = False

    def start(self, run_id: str | None = None, params: Mapping[str, Any] | None = None,
              tags: Mapping[str, str] | None = None) -> None:
        if not self.enabled:
            return
        try:
            os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
            import mlflow

            # MLflow 3 no longer accepts the plain-folder store, so the default is a SQLite store in mlruns/.
            uri = self.tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or                 f"sqlite:///{(ROOT / 'mlruns').resolve().as_posix()}/mlflow.db"
            if str(uri).startswith("sqlite:///"):
                (ROOT / "mlruns").mkdir(parents=True, exist_ok=True)
            if isinstance(uri, Path) or (isinstance(uri, str) and "://" not in uri and not uri.startswith("file:")):
                p = Path(uri)
                p = p if p.is_absolute() else ROOT / p
                p.mkdir(parents=True, exist_ok=True)
                uri = p.resolve().as_uri()
            mlflow.set_tracking_uri(str(uri))
            mlflow.set_experiment(self.experiment)
            if mlflow.active_run() is not None:
                mlflow.end_run()
            try:
                run = mlflow.start_run(run_id=run_id) if run_id else mlflow.start_run(run_name=self.run_name)
            except Exception:  # noqa: BLE001 - resumed run id unknown in this store
                run = mlflow.start_run(run_name=self.run_name)
            self.run_id = run.info.run_id
            self._mlflow = mlflow
            if params:
                self.log_params(params)
            if tags:
                mlflow.set_tags(dict(tags))
        except Exception as exc:  # noqa: BLE001
            self._fail("start", exc)

    def log_params(self, params: Mapping[str, Any]) -> None:
        if not self.enabled or self._mlflow is None:
            return
        try:
            flat = {k: (str(v)[:490] if not isinstance(v, (int, float, bool)) else v)
                    for k, v in _flatten(params).items()}
            items = list(flat.items())
            for i in range(0, len(items), 90):
                self._mlflow.log_params(dict(items[i:i + 90]))
        except Exception as exc:  # noqa: BLE001
            self._fail("log_params", exc)

    def log_metrics(self, metrics: Mapping[str, Any], step: int | None = None) -> None:
        if not self.enabled or self._mlflow is None:
            return
        try:
            clean = {k: float(v) for k, v in _flatten(metrics).items()
                     if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool)
                     and math.isfinite(float(v))}
            if clean:
                self._mlflow.log_metrics(clean, step=step)
        except Exception as exc:  # noqa: BLE001
            self._fail("log_metrics", exc)

    def log_artifact(self, path: str | Path) -> None:
        if not self.enabled or self._mlflow is None:
            return
        try:
            if Path(path).exists():
                self._mlflow.log_artifact(str(path))
        except Exception as exc:  # noqa: BLE001
            self._fail("log_artifact", exc)

    def end(self, status: str = "FINISHED") -> None:
        if self._mlflow is None:
            return
        try:
            self._mlflow.end_run(status=status)
        except Exception as exc:  # noqa: BLE001
            self._fail("end_run", exc)
        self._mlflow = None


# ============================================================================================ run context
class RunContext:
    """Run directory ``models/runs/<run_name>/`` with config, metrics, model card, logs and a DONE marker.

    ``finish()`` writes ``config.yaml``, ``metrics.json``, ``model_card.json`` (via
    :func:`ropnet.config.save_run_metadata`) and then ``DONE`` (so orchestration can skip finished runs).
    """

    def __init__(self, run_name: str, cfg: dict[str, Any], runs_root: str | Path | None = None,
                 kind: str = "run") -> None:
        if not run_name or any(c in run_name for c in '<>:"|?*\\/'):
            raise ValueError(f"invalid run name {run_name!r}")
        self.run_name = run_name
        self.cfg = cfg
        self.kind = kind
        self.run_dir = Path(runs_root) if runs_root is not None else RUNS
        self.run_dir = self.run_dir / run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt = CheckpointManager(self.run_dir)

    @property
    def done_path(self) -> Path:
        return self.run_dir / "DONE"

    def is_done(self) -> bool:
        return self.done_path.exists()

    def path(self, name: str) -> Path:
        return self.run_dir / name

    def start(self) -> None:
        """Write the resolved config immediately (``config.yaml``) and attach ``train.log``."""
        setup_logging(self.run_dir / "train.log")
        with open(self.run_dir / "config.yaml", "w", encoding="utf-8") as fh:
            yaml.safe_dump(_yaml_safe(self.cfg), fh, sort_keys=False)
        if self.done_path.exists():
            self.done_path.unlink()

    def write_metrics(self, metrics: dict[str, Any]) -> None:
        save_json(self.run_dir / "metrics.json", metrics)

    def finish(self, metrics: dict[str, Any], model_card: dict[str, Any] | None = None,
               slim_last: bool = True) -> None:
        card = {"run_name": self.run_name, "kind": self.kind, "trained": True, **(model_card or {})}
        save_run_metadata(self.run_dir, _yaml_safe(self.cfg), _json_ready(metrics), _json_ready(card))
        if slim_last:
            try:
                self.ckpt.slim_last()
            except Exception as exc:  # noqa: BLE001
                log.warning("could not slim last.pt: %s", exc)
        with open(self.done_path, "w", encoding="utf-8") as fh:
            json.dump({"run_name": self.run_name, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}, fh)
        close_file_logging()


def _yaml_safe(obj: Any) -> Any:
    """Plain python types (tuples -> lists, numpy -> python, Paths -> str) for YAML dumping."""
    if isinstance(obj, Mapping):
        return {str(k): _yaml_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_yaml_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def _json_ready(obj: Any) -> Any:
    from ropnet.eval.metrics import json_safe

    return json_safe(_yaml_safe(obj))


@contextlib.contextmanager
def timer(name: str) -> Iterator[None]:
    t0 = time.time()
    yield
    log.info("%s took %.1f s", name, time.time() - t0)
