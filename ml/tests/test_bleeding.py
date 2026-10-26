"""Bleeding probe (CLAUDE.md B5.6 "Bleeding"): availability rule, training, numpy == torch forward, JSON files."""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from ropnet.config import load_config
from ropnet.eval.metrics import auc
from ropnet.safety import SAFETY_CONFIG_PATH
from ropnet.safety.bleeding import (
    DEFAULT_MIN_POSITIVE_BABIES,
    BleedingProbe,
    decide_bleeding_availability,
    grouped_split,
    load_bleeding,
    save_unavailable,
)


def _babies(n_pos: int, n_neg: int, imgs: int = 3) -> pd.DataFrame:
    rows = []
    for b in range(n_pos + n_neg):
        for k in range(imgs):
            # a positive baby has haemorrhage on its first image only; one missing label per baby
            lab = (1 if k == 0 else 0) if b < n_pos else 0
            rows.append({"patient_id": f"czech/{b}", "bleeding_label": lab if k < imgs - 1 else -1})
    return pd.DataFrame(rows)


def test_availability_rule_czech_like():
    # Czech: 35 babies with haemorrhage (< 50) -> folded into the OOD flag
    avail, reason, n = decide_bleeding_availability(_babies(35, 153))
    assert (avail, n) == (False, 35)
    assert "35" in reason and "fewer than 50" in reason and "OOD" in reason
    avail, reason, n = decide_bleeding_availability(_babies(50, 10))
    assert (avail, n) == (True, 50)
    # configurable threshold
    assert decide_bleeding_availability(_babies(35, 10), min_positive_babies=30)[0] is True
    # no label column -> 0 positive babies
    avail, _, n = decide_bleeding_availability(pd.DataFrame({"patient_id": ["a"]}))
    assert (avail, n) == (False, 0)


def test_grouped_split_has_no_patient_overlap():
    labels = np.array([1, 1, 0, 0] * 25)
    groups = np.repeat(np.arange(50), 2).astype(str)
    tr, va = grouped_split(labels, groups, 0.2, seed=42)
    assert (tr ^ va).all()
    assert not set(groups[tr]) & set(groups[va])
    assert set(labels[va]) == {0, 1}


def test_numpy_forward_hand_checked():
    p = BleedingProbe(in_dim=2, hidden=2)
    p.input_mean, p.input_std = np.zeros(2), np.ones(2)
    p.W1, p.b1 = np.eye(2), np.array([0.0, -1.0])
    p.W2, p.b2 = np.array([[1.0, 1.0]]), np.array([-1.0])
    # x = (2, 0.5): h = relu((2, 0.5) + (0, -1)) = (2, 0); logit = 2 + 0 - 1 = 1; p = 1 / (1 + e^-1) = 0.7310586
    assert p.logits(np.array([2.0, 0.5]))[0] == pytest.approx(1.0)
    assert p.predict_proba(np.array([[2.0, 0.5]]))[0] == pytest.approx(1.0 / (1.0 + math.exp(-1.0)))
    # large negative logit stays finite: x = (0, 0) -> h = (0, 0), logit -1 -> 0.2689414
    assert p.predict_proba(np.zeros((1, 2)))[0] == pytest.approx(1.0 / (1.0 + math.e))
    np.testing.assert_allclose(p.torch_forward(np.array([[2.0, 0.5], [0.0, 0.0]])),
                               p.predict_proba(np.array([[2.0, 0.5], [0.0, 0.0]])), atol=1e-12)


def _separable(seed: int = 0, n_pat: int = 60, per: int = 4, dim: int = 256):
    rng = np.random.default_rng(seed)
    pat_pos = rng.random(n_pat) < 0.3
    x, y, g = [], [], []
    direction = np.zeros(dim)
    direction[:16] = 1.0  # class separation 3 x sqrt(16) = 12 noise SDs: clearly separable
    for i in range(n_pat):
        for _ in range(per):
            lab = int(pat_pos[i] and rng.random() < 0.8)
            x.append(rng.normal(0, 1, dim) + (3.0 * direction if lab else 0.0))
            y.append(lab)
            g.append(f"p{seed}_{i}")
    return np.asarray(x), np.asarray(y), np.asarray(g)


def test_probe_learns_separable_problem_and_roundtrip(tmp_path):
    x, y, g = _separable(0)
    probe = BleedingProbe(in_dim=256, hidden=64, max_epochs=80, patience=15, seed=42).fit(x, y, groups=g)
    h = probe.history
    assert h["n_patients_train"] + h["n_patients_val"] == len(set(g))
    # class weighting: pos_weight = n_neg / n_pos on the training part
    assert h["pos_weight"] == pytest.approx((h["n_train"] - h["n_pos_train"]) / h["n_pos_train"])
    xt, yt, _ = _separable(1)
    p = probe.predict_proba(xt)
    assert p.shape == (len(xt),) and ((p >= 0) & (p <= 1)).all()
    assert auc(yt, p) > 0.95
    # numpy forward == torch forward with the same weights
    np.testing.assert_allclose(probe.torch_forward(xt[:20]), p[:20], rtol=1e-9, atol=1e-12)
    # JSON save / load
    path = tmp_path / "bleeding.json"
    probe.save(path, available=False, reason="exploratory only", n_pos_babies=35)
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["available"] is False and raw["n_pos_babies"] == 35 and raw["hidden"] == 64
    loaded = BleedingProbe.load(path)
    np.testing.assert_allclose(loaded.predict_proba(xt), p, atol=1e-12)
    # exploratory probe (available false) is not offered at serve time
    served = load_bleeding(path)
    assert served["available"] is False and served["probe"] is None
    probe.save(path, available=True, reason="ok")
    served = load_bleeding(path)
    assert served["available"] is True and served["probe"] is not None


def test_probe_errors_and_unavailable_file(tmp_path):
    with pytest.raises(RuntimeError):
        BleedingProbe(in_dim=4).predict_proba(np.zeros((1, 4)))
    with pytest.raises(ValueError):
        BleedingProbe(in_dim=4).fit(np.zeros((6, 4)), np.zeros(6))  # one class only
    with pytest.raises(ValueError):
        BleedingProbe(in_dim=4).fit(np.zeros((6, 3)), np.array([0, 1] * 3))  # wrong dim
    path = tmp_path / "bleeding.json"
    save_unavailable(path, "Only 35 babies with haemorrhage labels", 35)
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw == {"available": False, "reason": "Only 35 babies with haemorrhage labels", "n_pos_babies": 35,
                   "folded_into": "ood"}
    assert load_bleeding(path)["probe"] is None
    missing = load_bleeding(tmp_path / "none.json")
    assert missing["available"] is False and "not trained yet" in missing["reason"]
    with pytest.raises(ValueError):
        BleedingProbe.load(path)


def test_config_bleeding_defaults():
    cfg = load_config(SAFETY_CONFIG_PATH)["bleeding"]
    assert cfg["min_positive_babies"] == DEFAULT_MIN_POSITIVE_BABIES == 50
    probe = BleedingProbe.from_config(cfg)
    assert probe.hidden == 64 and probe.in_dim == 256
