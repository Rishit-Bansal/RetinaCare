"""Training infrastructure (CLAUDE.md B0.6, B12): OOM policy, schedule, early stopping, checkpoints / resume,
GPU temperature pause, MLflow wrapper, run context, and the severity multi-task loss / sampler classes."""
from __future__ import annotations

import json
import math
import random

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from ropnet.config import DISCLAIMER
from ropnet.train.common import (
    CheckpointManager,
    EarlyStopping,
    GpuMonitor,
    MLflowLogger,
    OOMPolicy,
    RunContext,
    apply_overrides,
    batch_size_of,
    is_oom_error,
    make_amp,
    make_checkpoint,
    make_scheduler,
    resolve_profile,
    restore_checkpoint,
    train_epoch,
    warmup_cosine_factor,
)

LN2 = math.log(2.0)


# ------------------------------------------------------------------------------------------------ OOM policy
def test_oom_policy_halves_batch_and_keeps_effective_batch() -> None:
    # hand example: 12 x 2 (effective 24) -> 6 x 4 -> 3 x 8 -> 1 x 24 -> RuntimeError
    p = OOMPolicy(12, 2)
    assert p.on_oom() == (6, 4)
    assert p.on_oom() == (3, 8)
    assert p.on_oom() == (1, 24)  # 3 // 2 = 1, ceil(24 / 1) = 24
    with pytest.raises(RuntimeError, match="minimum batch"):
        p.on_oom()
    assert [e["to"] for e in p.events] == [[6, 4], [3, 8], [1, 24]]
    q = OOMPolicy(8, 3)  # medium profile: 8 x 3 -> 4 x 6 (accumulation exactly doubled)
    assert q.on_oom() == (4, 6)
    r = OOMPolicy(4, 1)
    r.load_state_dict(q.state_dict())
    assert (r.batch_size, r.accum, r.effective) == (4, 6, 24)


def test_is_oom_error() -> None:
    assert is_oom_error(torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2 GiB"))
    assert is_oom_error(RuntimeError("CUDA error: out of memory"))
    assert not is_oom_error(RuntimeError("shape mismatch"))
    assert not is_oom_error(ValueError("out of memory"))


class _FakeLoader:
    """Iterable of batches of a given size over a fixed number of samples (records rebuilds)."""

    def __init__(self, bs: int, n: int, built: list[int]) -> None:
        self.bs, self.n = bs, n
        built.append(bs)

    def __iter__(self):
        for start in range(0, self.n, self.bs):
            k = min(self.bs, self.n - start)
            yield {"image": torch.randn(k, 3), "y": torch.randn(k, 1)}


def test_train_epoch_recovers_from_oom_with_fake() -> None:
    torch.manual_seed(0)
    model = nn.Linear(3, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    amp = make_amp(torch.device("cpu"))
    policy = OOMPolicy(8, 1)
    built: list[int] = []
    calls = {"oom": 0}

    def loss_fn(m: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        if batch["image"].shape[0] > 2:  # pretend anything above batch 2 does not fit
            calls["oom"] += 1
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (fake)")
        return ((m(batch["image"]) - batch["y"]) ** 2).mean()

    res = train_epoch(model, lambda bs: _FakeLoader(bs, 16, built), loss_fn, opt, amp, policy, target_samples=16,
                      log_every=0)
    # 8 -> 4 -> 2 (two OOM events), accumulation 1 -> 2 -> 4, loader rebuilt with each new batch size
    assert built == [8, 4, 2]
    assert res.oom_events == 2 and calls["oom"] == 2
    assert (policy.batch_size, policy.accum) == (2, 4)
    assert res.n_samples == 16
    assert res.n_steps == 2  # 8 micro-batches of 2 / accumulation 4
    assert math.isfinite(res.loss)


class _OOMInBackward(torch.autograd.Function):
    """Identity whose backward raises a (fake) CUDA out-of-memory error."""

    @staticmethod
    def forward(ctx, x):  # type: ignore[override]
        return x.clone()

    @staticmethod
    def backward(ctx, g):  # type: ignore[override]
        raise torch.cuda.OutOfMemoryError("CUDA out of memory (fake, in backward)")


def test_train_epoch_releases_failed_step_before_freeing_memory(monkeypatch) -> None:
    """Regression (review): an OOM inside backward() left ``loss`` (with its autograd graph / saved activations)
    referenced by train_epoch while free_memory() ran, so the memory was not released before the retry."""
    import gc
    import weakref

    import ropnet.train.common as common

    model = nn.Linear(3, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    refs: list = []
    alive: list = []

    def fake_free() -> None:
        gc.collect()
        alive.append([r() is not None for r in refs])

    monkeypatch.setattr(common, "free_memory", fake_free)

    def loss_fn(m: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        out = ((m(batch["image"]) - batch["y"]) ** 2).mean()
        if batch["image"].shape[0] > 2:
            out = _OOMInBackward.apply(out)
            refs.append(weakref.ref(out))
        return out

    res = train_epoch(model, lambda bs: _FakeLoader(bs, 8, []), loss_fn, opt, make_amp(torch.device("cpu")),
                      OOMPolicy(4, 1), target_samples=8, log_every=0)
    assert res.oom_events == 1 and res.n_samples == 8
    assert alive == [[False]]  # the failed step's graph was already unreachable when memory was freed


def test_train_epoch_reraises_other_errors() -> None:
    model = nn.Linear(3, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)

    def bad(m: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        raise ValueError("not an OOM")

    with pytest.raises(ValueError):
        train_epoch(model, lambda bs: _FakeLoader(bs, 4, []), bad, opt, make_amp(torch.device("cpu")),
                    OOMPolicy(2, 1), target_samples=4)


def test_pad_batch_keeps_one_shape() -> None:
    from ropnet.train.common import pad_batch

    x = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    padded, n = pad_batch(x, 5)
    # rows 0..2 kept, rows 3..4 repeat the last row [4, 5]
    assert n == 3 and padded.tolist() == [[0, 1], [2, 3], [4, 5], [4, 5], [4, 5]]
    same, n2 = pad_batch(x, 3)
    assert n2 == 3 and same is x
    model = nn.Sequential(nn.Linear(2, 4), nn.BatchNorm1d(4)).eval()
    with torch.no_grad():  # eval mode: padding never changes the real rows' outputs
        torch.testing.assert_close(model(padded)[:n], model(x))


def test_batch_size_of() -> None:
    assert batch_size_of({"image": torch.zeros(5, 3)}) == 5
    assert batch_size_of({"views": [torch.zeros(7, 3), torch.zeros(7, 3)]}) == 7
    assert batch_size_of(torch.zeros(3, 1)) == 3


# ------------------------------------------------------------------------------------------------ schedule
def test_warmup_cosine_factor_hand_values() -> None:
    # warm-up 3 steps, 13 steps total -> cosine span 10 steps
    assert warmup_cosine_factor(0, 3, 13) == pytest.approx(1 / 3)
    assert warmup_cosine_factor(2, 3, 13) == pytest.approx(1.0)
    assert warmup_cosine_factor(3, 3, 13) == pytest.approx(1.0)       # t = 0: 0.5 * (1 + cos 0) = 1
    assert warmup_cosine_factor(8, 3, 13) == pytest.approx(0.5)       # t = 0.5: 0.5 * (1 + cos(pi/2)) = 0.5
    assert warmup_cosine_factor(13, 3, 13) == pytest.approx(0.0)      # t = 1: 0.5 * (1 + cos pi) = 0
    assert warmup_cosine_factor(8, 3, 13, 0.1) == pytest.approx(0.55)  # 0.1 + 0.9 * 0.5
    assert warmup_cosine_factor(99, 3, 13, 0.1) == pytest.approx(0.1)


def test_make_scheduler_sets_group_lrs() -> None:
    p = nn.Parameter(torch.zeros(1))
    q = nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([{"params": [p], "lr": 3e-5}, {"params": [q], "lr": 3e-4}])
    sched = make_scheduler(opt, warmup_steps=2, total_steps=10, min_factor=0.0)
    assert [g["lr"] for g in opt.param_groups] == pytest.approx([1.5e-5, 1.5e-4])  # step 0: 1/2 of the base lr
    opt.step()
    sched.step()
    assert [g["lr"] for g in opt.param_groups] == pytest.approx([3e-5, 3e-4])


def test_early_stopping() -> None:
    es = EarlyStopping(patience=2, mode="max")
    assert es.step(0.5, 0) and es.step(0.6, 1)
    assert not es.step(0.6, 2) and not es.should_stop  # equal is not better
    assert not es.step(float("nan"), 3) and es.should_stop
    assert es.best == 0.6 and es.best_epoch == 1
    es2 = EarlyStopping(patience=2, mode="max")
    es2.load_state_dict(es.state_dict())
    assert es2.should_stop and es2.best == 0.6
    low = EarlyStopping(patience=0, mode="min")
    assert low.step(1.0) and low.step(0.5) and not low.step(0.7) and not low.should_stop  # patience 0: never


# ------------------------------------------------------------------------------------------------ checkpoints
def _tiny() -> tuple[nn.Module, torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    return model, opt, make_scheduler(opt, 2, 20)


def test_checkpoint_save_resume_roundtrip(tmp_path) -> None:
    torch.manual_seed(0)
    model, opt, sched = _tiny()
    amp = make_amp(torch.device("cpu"))
    policy = OOMPolicy(8, 3)
    policy.on_oom()  # current batch / accumulation after an OOM must survive the resume: 4 x 6
    early = EarlyStopping(5, "max")
    early.step(0.7, 0)
    for _ in range(3):
        loss = model(torch.randn(5, 4)).pow(2).mean()
        loss.backward()
        opt.step()
        opt.zero_grad()
        sched.step()
    ckpt = CheckpointManager(tmp_path / "run")
    state = make_checkpoint(model, opt, sched, amp, epoch=4, best_metric=0.7, policy=policy, early=early,
                            model_config={"arch": "tiny"}, extra={"history": [{"epoch": 4}]})
    ckpt.save(state, is_best=True)
    # the RNG state is captured in make_checkpoint: these draws are what a resumed run must reproduce
    expected = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    assert ckpt.last_path.exists() and ckpt.best_path.exists()
    best = ckpt.load("best")
    assert "optimizer" not in best and best["model_config"] == {"arch": "tiny"} and best["disclaimer"] == DISCLAIMER

    model2, opt2, sched2 = _tiny()
    policy2, early2 = OOMPolicy(8, 3), EarlyStopping(5, "max")
    random.seed(1)  # scramble every RNG before the restore
    np.random.seed(1)
    torch.manual_seed(1)
    info = restore_checkpoint(ckpt.load("last"), model2, opt2, sched2, make_amp(torch.device("cpu")), policy2, early2)
    assert (random.random(), float(np.random.rand()), float(torch.rand(1))) == expected
    assert info["epoch"] == 4 and info["best_metric"] == 0.7 and info["extra"]["history"] == [{"epoch": 4}]
    for a, b in zip(model.state_dict().values(), model2.state_dict().values()):
        assert torch.equal(a, b)
    assert sched2.last_epoch == sched.last_epoch == 3
    assert opt2.param_groups[0]["lr"] == pytest.approx(opt.param_groups[0]["lr"])
    assert opt2.state_dict()["state"][0]["step"] == opt.state_dict()["state"][0]["step"]
    assert (policy2.batch_size, policy2.accum) == (4, 6)
    assert early2.best == 0.7

    ckpt.slim_last()
    slim = ckpt.load("last")
    assert slim["slim"] and "optimizer" not in slim and "model" in slim


# ------------------------------------------------------------------------------------------------ GPU monitor
def test_gpu_monitor_pauses_while_hot() -> None:
    temps = iter([90.0, 89.0, 85.0])
    clock = {"t": 0.0}
    sleeps: list[float] = []

    def sleep(s: float) -> None:
        sleeps.append(s)
        clock["t"] += s

    mon = GpuMonitor(reader=lambda: next(temps), sleep=sleep, clock=lambda: clock["t"])
    res = mon.wait_until_cool(limit_c=87, poll_s=30, max_wait_s=600)
    # 90 -> sleep 30 -> 89 -> sleep 30 -> 85 (cool): 2 polls, 60 s
    assert res["polls"] == 2 and sleeps == [30, 30] and res["end_temp"] == 85.0 and not res["timed_out"]
    assert res["waited_s"] == 60


def test_gpu_monitor_max_wait_and_no_nvml() -> None:
    clock = {"t": 0.0}
    mon = GpuMonitor(reader=lambda: 95.0, sleep=lambda s: clock.__setitem__("t", clock["t"] + s),
                     clock=lambda: clock["t"])
    res = mon.wait_until_cool(87, 30, 90)
    assert res["timed_out"] and res["polls"] == 3  # 0, 30, 60 -> sleep; at 90 s the wait ends
    cool = GpuMonitor(reader=lambda: None)
    assert cool.wait_until_cool()["polls"] == 0
    assert set(cool.stats()) == {"gpu_temp_c", "gpu_util_pct", "gpu_mem_used_mb", "gpu_power_w"}


# ------------------------------------------------------------------------------------------------ MLflow / run
def test_mlflow_logger_never_crashes(tmp_path) -> None:
    bad = MLflowLogger(True, "x", "r", tracking_uri="unknownscheme://nowhere")
    bad.start(params={"a": 1})
    bad.log_metrics({"loss": 1.0}, step=0)
    bad.log_artifact(tmp_path / "missing.txt")
    bad.end()
    assert bad.enabled is False
    off = MLflowLogger(False)
    off.start()
    off.log_metrics({"x": 1.0})
    off.end()


def test_run_context_writes_metadata_and_done(tmp_path) -> None:
    cfg = {"seed": 42, "train": {"size": (64, 64)}, "path": tmp_path}
    run = RunContext("unit_run", cfg, runs_root=tmp_path, kind="test")
    assert not run.is_done()
    run.start()
    assert (run.run_dir / "config.yaml").exists() and (run.run_dir / "train.log").exists()
    run.finish({"auc": np.float64(0.5), "nan": float("nan")}, {"task": "unit"}, slim_last=False)
    assert run.is_done()
    card = json.loads((run.run_dir / "model_card.json").read_text(encoding="utf-8"))
    assert card["disclaimer"] == DISCLAIMER and card["trained"] is True and card["task"] == "unit"
    metrics = json.loads((run.run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["auc"] == 0.5 and metrics["nan"] is None
    with pytest.raises(ValueError):
        RunContext("bad/name", cfg, runs_root=tmp_path)


def test_apply_overrides_and_resolve_profile() -> None:
    cfg = apply_overrides({"train": {"size": None}}, ["train.size=64", "data.holdout=[czech]", "loss.w_rop=0.25"])
    assert cfg == {"train": {"size": 64}, "data": {"holdout": ["czech"]}, "loss": {"w_rop": 0.25}}
    with pytest.raises(ValueError):
        apply_overrides({}, ["novalue"])
    got = resolve_profile({"size": None, "batch": 2}, {"size": 448, "batch": 8, "accum": 3}, ("size", "batch", "accum"))
    assert got == {"size": 448, "batch": 2, "accum": 3}


# ------------------------------------------------------------------------------------------------ severity loss
def test_multitask_loss_hand_value_and_masking() -> None:
    from ropnet.train.train_severity import multitask_loss

    # zero logits; row 0: plus soft (1,0,0), rop 1, stage 0; row 1: every label missing (fully masked)
    #   plus : t0 = 1 - p0 = 0 -> BCE(0, 0) = ln 2; w1 = p1 + p2 = 0 -> task1 term 0   => ln 2
    #   rop  : BCE(0, 1) = ln 2
    #   stage: CORN task0 on {y >= 0}: BCE(0, 1[0 > 0] = 0) = ln 2; tasks 1, 2 have no rows => ln 2
    #   total = 1.0 * ln2 + 0.5 * ln2 + 0.5 * ln2 = 2 ln 2 = 1.3863
    out = {"plus_logits": torch.zeros(2, 2), "rop_logit": torch.zeros(2), "stage_logits": torch.zeros(2, 3)}
    batch = {"plus_soft": torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), "plus_mask": torch.tensor([True, False]),
             "rop_label": torch.tensor([1, -1]), "stage_label": torch.tensor([0, -1])}
    total, parts = multitask_loss(out, batch, {"w_plus": 1.0, "w_rop": 0.5, "w_stage": 0.5})
    assert float(total) == pytest.approx(2 * LN2, abs=1e-6)
    assert float(parts["plus"]) == pytest.approx(LN2) and float(parts["rop"]) == pytest.approx(LN2)
    # every label missing -> zero loss with a valid graph
    empty = {"plus_soft": torch.zeros(2, 3), "plus_mask": torch.tensor([False, False]),
             "rop_label": torch.tensor([-1, -1]), "stage_label": torch.tensor([-1, -1])}
    logits = {k: v.clone().requires_grad_(True) for k, v in out.items()}
    t0, _ = multitask_loss(logits, empty, {"w_plus": 1.0, "w_rop": 0.5, "w_stage": 0.5})
    assert float(t0.detach()) == 0.0
    t0.backward()


def test_sampler_classes_and_monitor_choice() -> None:
    from ropnet.train.train_severity import choose_monitor, sampler_classes

    df = pd.DataFrame({"plus_label": [0, -1, 2, -1], "stage_label": [-1, 3, -1, -1], "rop_label": [1, 1, -1, 0]})
    # priority plus (0-2) -> stage (10-13) -> rop (20-21)
    assert sampler_classes(df, ["plus_label", "stage_label", "rop_label"]).tolist() == [0, 13, 2, 20]
    assert choose_monitor(df) == "val_plus_macro_auc"
    assert choose_monitor(df.assign(plus_label=[0, -1, 0, -1])) == "val_rop_auc"
    assert choose_monitor(df.assign(plus_label=-1, rop_label=[1, 1, -1, -1])) == "val_neg_loss"


def test_monitor_request_and_multitask_summary() -> None:
    """``train.monitor`` overrides the automatic choice; ``val_multitask`` = mean of plus macro-AUC, ROP AUC and
    stage QWK (hand-checked: perfectly separated ROP and stage give 1.0 each)."""
    import numpy as np
    from ropnet.train.train_severity import choose_monitor, validation_summary

    df = pd.DataFrame({"plus_label": [0, 2], "stage_label": [-1, -1], "rop_label": [1, 0]})
    assert choose_monitor(df, "val_multitask") == "val_multitask"
    assert choose_monitor(df, "auto") == "val_plus_macro_auc"
    with pytest.raises(ValueError, match="train.monitor"):
        choose_monitor(df, "val_multitsk")  # a typo must not silently keep the epoch-1 checkpoint
    big = 10.0
    o = {
        # plus: class 0, 1, 2, 0 (CORN: logit0 = worse than normal, logit1 = plus given worse)
        "plus_logits": np.array([[-big, 0.0], [big, -big], [big, big], [-big, 0.0]], np.float32),
        "plus_soft": np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]], np.float32),
        "plus_mask": np.array([1, 1, 1, 1], bool),
        "plus_label": np.array([0, 1, 2, 0]),
        "rop_logit": np.array([-big, big, big, -big], np.float32),
        "rop_label": np.array([0, 1, 1, 0]),
        # stage: classes 0, 1, 2, 3 from 3 CORN logits
        "stage_logits": np.array([[-big, -big, -big], [big, -big, -big], [big, big, -big], [big, big, big]],
                                 np.float32),
        "stage_label": np.array([0, 1, 2, 3]),
    }
    res = validation_summary(o, {"w_plus": 1.0, "w_rop": 0.5, "w_stage": 0.5})
    assert res["val_rop_auc"] == pytest.approx(1.0)
    assert res["val_stage_qwk"] == pytest.approx(1.0)
    assert res["val_multitask"] == pytest.approx(np.mean([res["val_plus_macro_auc"], 1.0, 1.0]))
    # a missing part (no stage labels) is left out of the mean, not counted as 0
    o2 = {**o, "stage_label": np.array([-1, -1, -1, -1])}
    res2 = validation_summary(o2, {"w_plus": 1.0, "w_rop": 0.5, "w_stage": 0.5})
    assert np.isnan(res2["val_stage_qwk"])
    assert res2["val_multitask"] == pytest.approx(np.mean([res2["val_plus_macro_auc"], 1.0]))
