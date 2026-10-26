"""Tests for ropnet.eval.metrics (CLAUDE.md B6). Every expected value is hand-calculated in a comment."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from ropnet.eval.metrics import (
    auc,
    binary_metrics,
    confusion_matrix,
    dice,
    ece,
    ece_binary,
    iou,
    json_safe,
    macro_auc_ovr,
    ordinal_metrics,
    plus_auc,
    preplus_or_worse_auc,
    preplus_recall,
    quadratic_weighted_kappa,
    reliability_bins,
    sens_spec_at_threshold,
    severity_metrics,
    spearman,
)


class TestAuc:
    def test_hand_value(self):
        # positives {0.35, 0.8}, negatives {0.1, 0.4}: pairs won = (0.35>0.1) + (0.8>0.1) + (0.8>0.4) = 3 of 4
        assert auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)

    def test_ties_missing_and_single_class(self):
        assert auc([0, 1], [0.5, 0.5]) == pytest.approx(0.5)  # a tie counts 1/2
        assert auc([0, 1, -1], [0.2, 0.9, 0.0]) == pytest.approx(1.0)  # -1 dropped
        assert auc([0, 1, 1], [0.2, np.nan, 0.9]) == pytest.approx(1.0)  # non-finite score dropped
        assert math.isnan(auc([1, 1, 1], [0.1, 0.2, 0.3]))
        assert math.isnan(auc([], []))

    def test_matches_sklearn(self):
        from sklearn.metrics import roc_auc_score

        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 300)
        s = rng.random(300) + 0.3 * y
        assert auc(y, s) == pytest.approx(roc_auc_score(y, s))

    def test_plus_and_preplus_or_worse(self):
        probs = np.array([[0.8, 0.15, 0.05], [0.3, 0.5, 0.2], [0.1, 0.3, 0.6], [0.2, 0.2, 0.6]])
        labels = np.array([0, 1, 2, 1])
        # plus vs rest, score P2: positive {0.6 (idx 2)}, negatives {0.05, 0.2, 0.6} -> wins 0.6>0.05, 0.6>0.2,
        # tie with 0.6 -> (1 + 1 + 0.5) / 3 = 0.8333333
        assert plus_auc(probs, labels) == pytest.approx(2.5 / 3)
        # >= pre-plus vs normal, score P1 + P2: positives {0.7, 0.9, 0.8} all > negative {0.2} -> 1.0
        assert preplus_or_worse_auc(probs, labels) == pytest.approx(1.0)
        # macro OVR: class0 score P0 (pos 0.8 vs 0.3, 0.1, 0.2) = 1; class1 score P1 (pos .5, .2 vs neg .15, .3):
        # .5>.15, .5>.3, .2>.15, .2<.3 -> 3/4; class2 = 0.8333333 -> mean = (1 + .75 + .8333333) / 3 = 0.8611111
        assert macro_auc_ovr(probs, labels) == pytest.approx((1 + 0.75 + 2.5 / 3) / 3)
        with pytest.raises(ValueError):
            plus_auc(probs[:, :2], labels)


class TestThresholdMetrics:
    def test_sens_spec(self):
        # threshold 0.5: positives scores .9 .6 .2 -> tp 2, fn 1; negatives .7 .1 -> fp 1, tn 1
        r = sens_spec_at_threshold([1, 1, 1, 0, 0], [0.9, 0.6, 0.2, 0.7, 0.1], 0.5)
        assert r["sensitivity"] == pytest.approx(2 / 3) and r["specificity"] == pytest.approx(0.5)
        assert (r["tp"], r["fn"], r["tn"], r["fp"]) == (2, 1, 1, 1)
        assert sens_spec_at_threshold([1], [0.6], 0.6)["sensitivity"] == 1.0  # ">=" is positive
        assert math.isnan(sens_spec_at_threshold([1, 1], [0.2, 0.9], 0.5)["specificity"])

    def test_confusion_matrix_fixed_order(self):
        # pairs (t, p): (0,0) (1,2) (2,2) (2,1) (1,1)
        cm = confusion_matrix([0, 1, 2, 2, 1], [0, 2, 2, 1, 1])
        np.testing.assert_array_equal(cm, [[1, 0, 0], [0, 1, 1], [0, 1, 1]])
        # absent classes still give a 3x3 matrix; -1 rows dropped
        np.testing.assert_array_equal(confusion_matrix([2, 2, -1], [2, 2, 0]), [[0, 0, 0], [0, 0, 0], [0, 0, 2]])

    def test_preplus_recall(self):
        # true pre-plus rows predicted (1, 2, 0) -> exact recall 1/3; pre-plus-or-worse 2/3
        assert preplus_recall([1, 2, 0, 1], [1, 1, 1, 0]) == pytest.approx(1 / 3)
        assert preplus_recall([1, 2, 0, 1], [1, 1, 1, 0], or_worse=True) == pytest.approx(2 / 3)
        probs = np.array([[0.1, 0.8, 0.1], [0.1, 0.2, 0.7], [0.9, 0.05, 0.05]])
        assert preplus_recall(probs, [1, 1, 1]) == pytest.approx(1 / 3)  # argmax of probabilities
        assert math.isnan(preplus_recall([0, 2], [0, 2]))

    def test_qwk_hand_value(self):
        # y = (0,1,2), p = (0,2,2), K = 3. O = [[1,0,0],[0,0,1],[0,0,1]], row sums (1,1,1), col sums (1,0,2)
        # E = outer / 3 = [[1/3,0,2/3]] * 3 rows; w_ij = (i-j)^2 / 4
        # sum(w O) = w12 * 1 = 0.25 ; sum(w E) = (2/3) + (0.25/3 + 0.25*2/3) + (1/3) = 1.25 -> 1 - 0.25/1.25 = 0.8
        assert quadratic_weighted_kappa([0, 1, 2], [0, 2, 2]) == pytest.approx(0.8)
        assert quadratic_weighted_kappa([0, 1, 2, 1], [0, 1, 2, 1]) == pytest.approx(1.0)
        assert math.isnan(quadratic_weighted_kappa([1, 1], [1, 1], n_classes=3))  # sum(w E) = 0
        from sklearn.metrics import cohen_kappa_score

        rng = np.random.default_rng(1)
        y, p = rng.integers(0, 3, 200), rng.integers(0, 3, 200)
        assert quadratic_weighted_kappa(y, p, 3) == pytest.approx(cohen_kappa_score(y, p, weights="quadratic"))

    def test_spearman(self):
        # ranks x (1,2,3,4), y (1,3,2,4): d = (0,1,1,0), rho = 1 - 6*2 / (4*(16-1)) = 0.8
        assert spearman([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(0.8)
        assert spearman([1, 2, np.nan, 3, 4], [1, 3, 5, 2, 4]) == pytest.approx(0.8)  # NaN pair dropped
        assert math.isnan(spearman([1, 1, 1], [1, 2, 3]))
        assert math.isnan(spearman([1.0], [2.0]))
        assert spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)


class TestCalibrationMetrics:
    def test_ece_multiclass_hand_value(self):
        probs = np.array([[0.95, 0.05], [0.95, 0.05], [0.65, 0.35], [0.65, 0.35]])
        labels = np.array([0, 1, 0, 0])
        # confidences 0.95 (bin 14 = (0.933, 1]): accuracy 1/2 -> |0.5 - 0.95| = 0.45, weight 2/4
        #             0.65 (bin 9 = (0.6, 0.667]): accuracy 1   -> |1 - 0.65| = 0.35, weight 2/4
        # ECE = 0.5 * 0.45 + 0.5 * 0.35 = 0.40
        r = ece(probs, labels)
        assert r["ece"] == pytest.approx(0.40)
        assert r["n_bins"] == 15 and r["n"] == 4 and len(r["bins"]["count"]) == 15
        assert r["bins"]["count"][14] == 2 and r["bins"]["count"][9] == 2 and sum(r["bins"]["count"]) == 4
        assert r["bins"]["accuracy"][14] == pytest.approx(0.5) and r["bins"]["confidence"][9] == pytest.approx(0.65)
        assert r["bins"]["accuracy"][0] is None  # empty bin

    def test_ece_binary_hand_value(self):
        # p 0.8 (bin 12): observed rate 1/2 -> |0.5 - 0.8| = 0.3 ; p 0.3 (bin 4): rate 1 -> 0.7 ; weights 1/2
        # ECE = 0.5 * 0.3 + 0.5 * 0.7 = 0.5
        r = ece_binary([1, 0, 1, 1], [0.8, 0.8, 0.3, 0.3])
        assert r["ece"] == pytest.approx(0.5)
        assert reliability_bins([0.0, 1.0], [0, 1])["ece"] == pytest.approx(0.0)  # 0 falls in the first bin

    def test_perfect_calibration_has_low_ece(self):
        rng = np.random.default_rng(0)
        p = rng.random(20000)
        y = (rng.random(20000) < p).astype(int)
        assert ece_binary(y, p)["ece"] < 0.02


class TestSegmentationMetrics:
    def test_dice_iou_hand_values(self):
        pred = np.array([1, 1, 0, 0], bool)
        target = np.array([1, 0, 1, 0], bool)
        # |P & T| = 1, |P| = 2, |T| = 2 -> Dice = 2/4 = 0.5 ; IoU = 1 / 3
        assert dice(pred, target) == pytest.approx(0.5)
        assert iou(pred, target) == pytest.approx(1 / 3)
        # ignoring index 1 (false positive) -> Dice = 2 / (1 + 2) = 2/3 ; IoU = 1/2
        ign = np.array([0, 1, 0, 0], bool)
        assert dice(pred, target, ign) == pytest.approx(2 / 3)
        assert iou(pred, target, ign) == pytest.approx(0.5)
        assert dice(np.zeros(4), np.zeros(4)) == 1.0 and iou(np.zeros(4), np.zeros(4)) == 1.0
        assert dice(np.array([0.7, 0.2]), np.array([1, 0])) == 1.0  # float maps thresholded at 0.5


class TestBundles:
    def test_severity_metrics(self):
        probs = np.array([[0.8, 0.15, 0.05], [0.3, 0.5, 0.2], [0.1, 0.3, 0.6], [0.2, 0.2, 0.6], [0.4, 0.4, 0.2]])
        labels = np.array([0, 1, 2, 1, -1])
        soft = [[1, 0, 0], [0.2, 0.6, 0.2], [0, 0.4, 0.6], None, [0.5, 0.5, 0]]
        m = severity_metrics(probs, labels, soft=soft)
        assert m["n"] == 5 and m["n_labelled"] == 4
        assert m["auc_plus"] == pytest.approx(2.5 / 3)
        assert m["auc_preplus_or_worse"] == pytest.approx(1.0)
        # argmax predictions on labelled rows: (0, 1, 2, 2) vs labels (0, 1, 2, 1)
        assert m["confusion_matrix"] == [[1, 0, 0], [0, 1, 1], [0, 0, 1]]
        assert m["accuracy"] == pytest.approx(0.75)
        assert m["preplus_recall"] == pytest.approx(0.5)
        # plus at 0.5: positives P2 {0.6} -> sens 1; negatives {0.05, 0.2, 0.6} -> 0.6 >= 0.5 is a FP -> spec 2/3
        assert m["plus_sens"] == pytest.approx(1.0) and m["plus_spec"] == pytest.approx(2 / 3)
        # VSI = 1 + 4 (P1 + 2 P2) = (2.0, 4.6, 7.0, 6.6, 4.2); grader mean = p1 + 2 p2 = (0, 1.0, 1.6, -, 0.5)
        # rows with soft: VSI (2.0, 4.6, 7.0, 4.2) vs (0, 1.0, 1.6, 0.5): identical ranks -> rho = 1
        assert m["spearman_vsi_grader_mean"] == pytest.approx(1.0) and m["n_soft"] == 4
        assert m["qwk"] == pytest.approx(quadratic_weighted_kappa([0, 1, 2, 1], [0, 1, 2, 2], 3))
        assert 0.0 <= m["ece"] <= 1.0
        json.dumps(json_safe(m), allow_nan=False)

    def test_severity_metrics_degenerate(self):
        probs = np.array([[0.9, 0.05, 0.05], [0.8, 0.1, 0.1]])
        m = severity_metrics(probs, [0, 0])
        assert math.isnan(m["auc_plus"]) and math.isnan(m["preplus_recall"])
        assert m["spearman_vsi_grader_mean"] != m["spearman_vsi_grader_mean"]  # NaN without soft labels
        safe = json_safe(m)
        assert safe["auc_plus"] is None
        with pytest.raises(ValueError):
            severity_metrics(probs[:, :2], [0, 0])

    def test_binary_and_ordinal(self):
        b = binary_metrics([0, 0, 1, 1, -1], [0.1, 0.4, 0.35, 0.8, 0.5])
        assert b["n"] == 4 and b["n_pos"] == 2 and b["auc"] == pytest.approx(0.75)
        assert b["sens"] == pytest.approx(0.5) and b["spec"] == pytest.approx(1.0)
        o = ordinal_metrics(np.eye(4)[[0, 1, 2, 3]], [0, 1, 2, 3])
        assert o["accuracy"] == 1.0 and o["qwk"] == pytest.approx(1.0) and len(o["confusion_matrix"]) == 4
