"""Tests for ropnet.eval.calibration (temperature scaling of the CORN plus head, INTERFACES section 3)."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from ropnet.eval.calibration import (
    T_BOUNDS,
    apply_temperature,
    calibration_report,
    fit_temperature,
    soft_corn_nll,
)
from ropnet.eval.metrics import ece
from ropnet.losses.corn_soft import corn_soft_loss, np_corn_probs


def _synthetic(n: int = 4000, scale: float = 1.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """True logits z ~ N(0, 1.5); labels drawn from corn_probs(z); returned logits = scale * z."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.5, size=(n, 2))
    p = np_corn_probs(z)
    u = rng.random(n)
    y = (u > p[:, 0]).astype(int) + (u > p[:, 0] + p[:, 1]).astype(int)
    soft = np.eye(3)[y]
    return z * scale, soft, y


def test_soft_nll_hand_value_and_link_to_loss():
    # logits (0, 0) -> q = (0.5, 0.25, 0.25); soft (0, 0.4, 0.6): NLL = -(0.4 ln 0.25 + 0.6 ln 0.25) = ln 4
    assert soft_corn_nll(np.zeros((1, 2)), np.array([[0.0, 0.4, 0.6]])) == pytest.approx(math.log(4))
    # per row NLL = BCE(l0, 1 - p0) + (p1 + p2) BCE(l1, p2 / (p1 + p2)); with p1 + p2 = 1 it equals the soft loss
    z = np.array([[1.0, -0.5]])
    s = np.array([[0.0, 0.4, 0.6]])
    loss = corn_soft_loss(torch.tensor(z, dtype=torch.float32), torch.tensor(s, dtype=torch.float32)).item()
    assert soft_corn_nll(z, s) == pytest.approx(loss, abs=1e-6)  # = 1.0873387 (see test_losses)
    # temperature divides the logits: NLL(z, T=2) == NLL(z / 2, T=1)
    assert soft_corn_nll(z, s, 2.0) == pytest.approx(soft_corn_nll(z / 2, s))


def test_overconfident_logits_learn_t_above_one_and_ece_drops():
    logits, soft, y = _synthetic(scale=3.0)
    t = fit_temperature(logits, soft)
    assert t > 1.0
    assert 2.4 < t < 3.6  # the true over-confidence factor is 3
    before = ece(np_corn_probs(logits), y)["ece"]
    after = ece(np_corn_probs(logits, t), y)["ece"]
    assert after < before
    assert soft_corn_nll(logits, soft, t) < soft_corn_nll(logits, soft, 1.0)


def test_underconfident_and_calibrated():
    logits, soft, _ = _synthetic(scale=1 / 3, seed=1)
    assert fit_temperature(logits, soft) < 0.5
    logits, soft, _ = _synthetic(scale=1.0, seed=2)
    assert 0.85 < fit_temperature(logits, soft) < 1.15


def test_bounds_masks_and_errors():
    logits, soft, _ = _synthetic(n=500, scale=1000.0, seed=3)
    t = fit_temperature(logits, soft)
    assert T_BOUNDS[0] <= t <= T_BOUNDS[1] == 20.0
    soft_nan = soft.copy()
    soft_nan[:10] = np.nan  # rows without a plus label are ignored
    t2 = fit_temperature(logits, soft_nan)
    assert T_BOUNDS[0] <= t2 <= T_BOUNDS[1]
    with pytest.raises(ValueError):
        fit_temperature(np.zeros((3, 2)), np.full((3, 3), np.nan))
    with pytest.raises(ValueError):
        fit_temperature(np.zeros((3, 3)), np.zeros((3, 3)))


def test_apply_temperature():
    z = np.array([[2.0, -4.0]])
    np.testing.assert_allclose(apply_temperature(z, 2.0), [[1.0, -2.0]])
    zt = torch.tensor([[2.0, -4.0]])
    assert torch.allclose(apply_temperature(zt, 4.0), torch.tensor([[0.5, -1.0]]))
    with pytest.raises(ValueError):
        apply_temperature(z, 0.0)


def test_calibration_report_structure():
    logits, soft, y = _synthetic(n=2000, scale=2.5, seed=4)
    ext_logits, _, ext_y = _synthetic(n=500, scale=2.5, seed=5)
    rep = calibration_report(logits, soft, external={"czech": (ext_logits, ext_y),
                                                     "farfum": {"logits": ext_logits[:100], "labels": ext_y[:100]}})
    for key in ("temperature", "fitted_on", "n_val", "ece_val_before", "ece_val_after", "per_external"):
        assert key in rep
    assert rep["fitted_on"] == "val" and rep["n_val"] == 2000 and rep["temperature"] > 1.0
    assert rep["ece_val_after"] < rep["ece_val_before"]
    assert set(rep["per_external"]) == {"czech", "farfum"}
    assert rep["per_external"]["czech"]["n"] == 500 and rep["per_external"]["farfum"]["n"] == 100
    assert rep["per_external"]["czech"]["ece"] < rep["per_external"]["czech"]["ece_before"]
    json.dumps(rep, allow_nan=False)  # strict JSON (NaN -> null)
    fixed = calibration_report(logits, soft, temperature=1.0)
    assert fixed["temperature"] == 1.0 and fixed["ece_val_after"] == pytest.approx(fixed["ece_val_before"])
