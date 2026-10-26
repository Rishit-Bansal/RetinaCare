"""Tests for ropnet.eval.bootstrap (CLAUDE.md B6: patient-level bootstrap, 1,000 resamples, 95% CI)."""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import pytest

from ropnet.eval.bootstrap import patient_bootstrap_ci, patient_bootstrap_cis, resample_indices
from ropnet.eval.metrics import auc


def _frame(n_pat: int = 50, per: int = 4, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pids = np.repeat([f"p{i:03d}" for i in range(n_pat)], per)
    y = np.repeat(rng.integers(0, 2, n_pat), per)
    s = rng.random(n_pat * per) * 0.8 + 0.4 * y
    return pd.DataFrame({"patient_id": pids, "y": y, "s": s, "v": rng.normal(10, 2, n_pat * per)})


def test_resamples_take_whole_patients():
    pids = np.array(["a", "a", "a", "b", "c", "c"])
    sizes = {"a": 3, "b": 1, "c": 2}
    for idx in resample_indices(pids, n_boot=50, seed=1):
        counts = pd.Series(pids[idx]).value_counts()
        for pid, c in counts.items():
            assert c % sizes[pid] == 0  # a drawn patient contributes all of its images (possibly twice)
        # exactly n_patients patients are drawn: sum of multiplicities = 3
        assert sum(c // sizes[p] for p, c in counts.items()) == 3
    a = resample_indices(pids, 5, seed=3)
    b = resample_indices(pids, 5, seed=3)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_point_and_interval_for_mean():
    df = _frame(200, 3)
    r = patient_bootstrap_ci(df, lambda d: float(d["v"].mean()), n_boot=1000, seed=42)
    assert r["point"] == pytest.approx(df["v"].mean())
    assert r["lo"] < r["point"] < r["hi"] and r["n_boot_valid"] == 1000
    assert r["n_patients"] == 200 and r["n_images"] == 600 and r["n_boot"] == 1000
    # sanity against the analytic CI of a mean of patient means: half-width ~ 1.96 * sd(patient means) / sqrt(n)
    pm = df.groupby("patient_id")["v"].mean()
    half = 1.96 * pm.std(ddof=1) / math.sqrt(len(pm))
    assert (r["hi"] - r["lo"]) / 2 == pytest.approx(half, rel=0.2)
    again = patient_bootstrap_ci(df, lambda d: float(d["v"].mean()), n_boot=1000, seed=42)
    assert again == r  # deterministic


def test_degenerate_resamples_are_skipped():
    # 10 patients, only one positive: a resample has no positive with prob (9/10)^10 = 0.349 -> AUC undefined
    df = pd.DataFrame({"patient_id": [f"p{i}" for i in range(10)], "y": [1] + [0] * 9,
                       "s": np.linspace(1, 0, 10)})
    r = patient_bootstrap_ci(df, lambda d: auc(d["y"], d["s"]), n_boot=1000, seed=0)
    assert r["point"] == pytest.approx(1.0)
    assert 550 < r["n_boot_valid"] < 750  # expected 651
    assert r["lo"] == pytest.approx(1.0) and r["hi"] == pytest.approx(1.0)


def test_all_invalid_gives_nan():
    df = pd.DataFrame({"patient_id": ["a", "b"], "y": [0, 0], "s": [0.1, 0.2]})
    r = patient_bootstrap_ci(df, lambda d: auc(d["y"], d["s"]), n_boot=20)
    assert math.isnan(r["point"]) and math.isnan(r["lo"]) and math.isnan(r["hi"]) and r["n_boot_valid"] == 0


def test_multiple_metrics_share_resamples_and_errors():
    df = _frame(40, 2)
    out = patient_bootstrap_cis(df, {"auc": lambda d: auc(d["y"], d["s"]), "mean": lambda d: d["v"].mean()},
                                n_boot=200, seed=5, columns=["y", "s", "v"])
    assert set(out) == {"auc", "mean"}
    single = patient_bootstrap_ci(df, lambda d: d["v"].mean(), n_boot=200, seed=5)
    assert out["mean"]["lo"] == pytest.approx(single["lo"]) and out["mean"]["hi"] == pytest.approx(single["hi"])
    with pytest.raises(ValueError):
        patient_bootstrap_ci(df, lambda d: 0.0, patient_col="baby")
    with pytest.raises(ValueError):
        patient_bootstrap_ci(df, lambda d: 0.0, alpha=1.5)


def test_speed_1000_resamples_on_2000_images():
    df = _frame(400, 5, seed=2)  # 2000 images
    t = time.perf_counter()
    r = patient_bootstrap_ci(df, lambda d: auc(d["y"].to_numpy(), d["s"].to_numpy()), n_boot=1000,
                             columns=["y", "s"])
    elapsed = time.perf_counter() - t
    assert r["n_boot_valid"] == 1000 and r["lo"] < r["point"] < r["hi"]
    assert elapsed < 15.0, f"bootstrap too slow: {elapsed:.1f} s"
