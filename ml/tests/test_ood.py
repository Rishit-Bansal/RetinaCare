"""Tests for ropnet.safety.ood (Mahalanobis unusual-image detector) with hand-checked values."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from ropnet.config import load_config
from ropnet.safety import SAFETY_CONFIG_PATH
from ropnet.safety.ood import MahalanobisOOD, evaluate_ood, evaluate_ood_sets, percentile_threshold

# Two classes in 2-D with identical "plus"-shaped scatter around their means:
#   class 0: (1,0) (-1,0) (0,1) (0,-1)     -> mean (0, 0)
#   class 1: (11,0) (9,0) (10,1) (10,-1)   -> mean (10, 0)
# Centred deviations are (+-1,0) and (0,+-1) twice -> pooled MLE covariance = (1/8) * diag(4, 4) = 0.5 I,
# precision = 2 I. Ledoit-Wolf / OAS shrink towards (trace/D) I = 0.5 I, which equals S, so shrinkage changes
# nothing here and every method gives the same hand-computed distances.
X = np.array([[1, 0], [-1, 0], [0, 1], [0, -1], [11, 0], [9, 0], [10, 1], [10, -1]], dtype=float)
Y = np.array([0, 0, 0, 0, 1, 1, 1, 1])


@pytest.mark.parametrize("shrinkage", ["none", "ledoit_wolf", "oas"])
def test_mahalanobis_hand_checked(shrinkage):
    det = MahalanobisOOD(shrinkage=shrinkage).fit(X, Y)
    assert np.allclose(det.means, [[0, 0], [10, 0]])
    assert np.allclose(det.precision, 2.0 * np.eye(2))
    d = det.distance(np.array([[0.0, 2.0], [5.0, 0.0], [10.0, 0.5]]))
    # (0,2): d0^2 = 2*(0 + 4) = 8, d1^2 = 2*(100 + 4) = 208 -> min sqrt(8) = 2.8284
    # (5,0): d0^2 = d1^2 = 2*25 = 50 -> sqrt(50) = 7.0711
    # (10,0.5): d1^2 = 2*(0 + 0.25) = 0.5 -> sqrt(0.5) = 0.7071
    assert d == pytest.approx([math.sqrt(8), math.sqrt(50), math.sqrt(0.5)])
    assert det.n_per_class == {"0": 4, "1": 4}


def test_percentile_threshold_hand_checked():
    # numpy linear: rank = 0.95 * (5 - 1) = 3.8 -> 4 + 0.8 * (5 - 4) = 4.8
    assert percentile_threshold([1, 2, 3, 4, 5], 95) == pytest.approx(4.8)
    assert percentile_threshold([3, 1, 2, np.nan], 50) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        percentile_threshold([np.nan], 95)
    with pytest.raises(ValueError):
        percentile_threshold([1, 2], 101)


def test_calibrate_and_flag():
    det = MahalanobisOOD(shrinkage="none").fit(X, Y)
    val = np.array([[0, 0.5], [0, 1.0], [0, 1.5], [0, 2.0], [0, 2.5]])
    # distances to class 0 = sqrt(2) * y = sqrt(2) * [0.5, 1, 1.5, 2, 2.5]; 95th pct -> sqrt(2) * 2.4 = 3.3941
    thr = det.calibrate(val, q=95)
    assert thr == pytest.approx(math.sqrt(2) * 2.4)
    assert det.q == 95 and det.n_val == 5
    assert det.flag(val).tolist() == [False, False, False, False, True]
    s = det.score(np.array([0.0, 2.0]))
    assert s == {"flag": False, "distance": pytest.approx(math.sqrt(8)), "threshold": pytest.approx(thr)}


def test_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(300, 16))
    lab = rng.integers(0, 3, size=300)
    det = MahalanobisOOD().fit(emb, lab, fitted_on="synthetic train")
    det.calibrate(rng.normal(size=(100, 16)), q=95)
    p = tmp_path / "ood.json"
    det.save(p)
    data = json.loads(p.read_text(encoding="utf-8"))
    for key in ("means", "precision", "threshold", "q", "n_per_class", "shrinkage", "n_val"):
        assert key in data
    det2 = MahalanobisOOD.load(p)
    q = rng.normal(size=(20, 16))
    assert np.allclose(det.distance(q), det2.distance(q))
    assert det2.threshold == pytest.approx(det.threshold) and det2.q == 95
    assert det2.fitted_on == "synthetic train" and det2.classes == [0, 1, 2]


def test_detects_shifted_embeddings_and_string_labels():
    rng = np.random.default_rng(1)
    train = rng.normal(size=(600, 32))
    labels = np.array(["normal", "preplus", "plus"])[rng.integers(0, 3, size=600)]
    det = MahalanobisOOD().fit(train, labels)
    det.calibrate(rng.normal(size=(400, 32)), q=95)
    in_flag = det.flag(rng.normal(size=(1000, 32))).mean()
    ood_flag = det.flag(rng.normal(loc=3.0, size=(200, 32))).mean()
    assert 0.0 < in_flag < 0.12
    assert ood_flag > 0.95


def test_errors():
    with pytest.raises(ValueError):
        MahalanobisOOD(shrinkage="bad")
    with pytest.raises(RuntimeError):
        MahalanobisOOD().distance(np.zeros((1, 2)))
    det = MahalanobisOOD().fit(X, Y)
    with pytest.raises(RuntimeError):
        det.flag(X)
    with pytest.raises(ValueError):
        det.distance(np.zeros((1, 3)))


def test_evaluate_ood_hand_checked():
    ind = np.arange(1, 11, dtype=float)  # 1..10
    ood = np.array([8.0, 11.0, 12.0, 13.0])
    r = evaluate_ood(ind, ood)
    # AUROC: OOD 8 beats 7 in-dist values and ties one (8) -> 7.5; 11, 12, 13 beat all 10 -> 37.5 / 40 = 0.9375
    assert r["auroc"] == pytest.approx(0.9375)
    # 95 %-TPR threshold = 95th pct of 1..10 = 1 + 0.95 * 9 = 9.55; OOD <= 9.55: only 8 -> 1/4
    assert r["threshold_95_tpr"] == pytest.approx(9.55)
    assert r["fpr_at_95_tpr"] == pytest.approx(0.25)
    assert r["in_flag_rate"] == pytest.approx(0.1)  # only 10 > 9.55
    assert r["ood_flag_rate"] == pytest.approx(0.75)
    r2 = evaluate_ood(ind, ood, threshold=11.5)
    assert r2["in_flag_rate"] == 0.0 and r2["ood_flag_rate"] == pytest.approx(0.5)
    assert r2["fpr_at_95_tpr"] == pytest.approx(0.25)  # independent of the deployed threshold


def test_evaluate_ood_sets():
    det = MahalanobisOOD(shrinkage="none").fit(X, Y)
    det.calibrate(np.array([[0, 0.5], [0, 1.0], [0, 1.5], [0, 2.0], [0, 2.5]]), q=95)
    res = evaluate_ood_sets(det, X, {"far": np.array([[50.0, 50.0], [-40.0, 3.0]])})
    assert res["far"]["auroc"] == pytest.approx(1.0)
    assert res["far"]["ood_flag_rate"] == 1.0
    assert res["far"]["threshold"] == pytest.approx(det.threshold)


def test_config_ood_defaults():
    cfg = load_config(SAFETY_CONFIG_PATH)
    assert cfg["ood"]["q"] == 95 and cfg["ood"]["shrinkage"] in ("ledoit_wolf", "oas", "none")
