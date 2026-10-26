"""Hand-checked tests for ropnet.explain.agreement (RQ3 analysis helpers; synthetic data only)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from ropnet.config import DISCLAIMER
from ropnet.explain import agreement
from ropnet.explain.agreement import (
    _pair_ci,
    _spearman,
    compare_with_deep,
    disagreement_error_analysis,
    feature_score_correlations,
    format_ci,
    markdown_table,
    ordinal_metrics,
    patient_bootstrap,
    vessel_only_classifier,
)

FEATURES = ["tortuosity_top10", "width_top20_px", "density"]


def _synthetic_cohort(n_per_class: int = 20, images: int = 3, seed: int = 0) -> pd.DataFrame:
    """Patients with a constant plus label; vessel features increase with the label (+ noise)."""
    rng = np.random.default_rng(seed)
    rows = []
    pid = 0
    for label in (0, 1, 2):
        for _ in range(n_per_class):
            for k in range(images):
                rows.append(
                    {
                        "image_id": f"syn/{pid}_{k}",
                        "patient_id": f"syn/{pid}",
                        "plus_label": label,
                        "tortuosity_top10": 1.05 + 0.10 * label + rng.normal(0, 0.02),
                        "width_top20_px": 4.0 + 1.0 * label + rng.normal(0, 0.3),
                        "density": 0.08 + rng.normal(0, 0.01),
                        "pid_code": float(pid),
                    }
                )
            pid += 1
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# bootstrap
# ---------------------------------------------------------------------------------------------
def test_patient_bootstrap_keeps_patients_together_hand_checked():
    # Patient A = rows {0, 1}, patient B = row {2}. Each resample draws 2 patients:
    #   AA -> 4 rows (p = 1/4), AB/BA -> 3 rows (p = 1/2), BB -> 2 rows (p = 1/4).
    # With 1000 resamples the 2.5th percentile of len(idx) is 2 and the 97.5th is 4.
    groups = ["A", "A", "B"]

    def n_rows(idx: np.ndarray) -> float:
        assert (0 in idx) == (1 in idx)  # both images of A, or neither
        assert np.sum(idx == 0) == np.sum(idx == 1)
        return float(len(idx))

    lo, hi, n_valid = patient_bootstrap(n_rows, groups, n_boot=1000, seed=42)
    assert (lo[0], hi[0], int(n_valid[0])) == (2.0, 4.0, 1000)
    # deterministic for a fixed seed
    assert patient_bootstrap(n_rows, groups, n_boot=50, seed=7)[0][0] == patient_bootstrap(
        n_rows, groups, n_boot=50, seed=7
    )[0][0]


def test_patient_bootstrap_nan_statistics_are_skipped():
    # The statistic is undefined whenever patient B is missing; valid resamples are counted.
    groups = ["A", "B"]
    lo, hi, n_valid = patient_bootstrap(lambda idx: 1.0 if 1 in idx else math.nan, groups, n_boot=200)
    assert lo[0] == 1.0 and hi[0] == 1.0
    assert 0 < int(n_valid[0]) < 200  # P(B drawn at least once) = 3/4


def test_shared_bootstrap_is_used_and_matches_local():
    # Both bootstraps draw patients with np.random.default_rng(seed).integers over the sorted
    # patient ids, so for an order-invariant statistic (Spearman) the intervals are identical.
    rng = np.random.default_rng(3)
    groups = np.repeat(np.arange(30).astype(str), 2)
    a = rng.normal(size=60)
    b = a + rng.normal(scale=1.0, size=60)
    lo_s, hi_s, method = _pair_ci(_spearman, a, b, groups, n_boot=300, seed=42, ci=0.95)
    lo_l, hi_l, method_l = _pair_ci(_spearman, a, b, groups, n_boot=300, seed=42, ci=0.95, use_shared=False)
    assert method == "ropnet.eval.bootstrap" and method_l == "local"
    assert lo_s == pytest.approx(lo_l, abs=1e-12) and hi_s == pytest.approx(hi_l, abs=1e-12)
    assert lo_s < _spearman(a, b) < hi_s
    assert _pair_ci(_spearman, a, b, groups, n_boot=0, seed=42, ci=0.95) == (
        pytest.approx(math.nan, nan_ok=True),
        pytest.approx(math.nan, nan_ok=True),
        "none",
    )


# ---------------------------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------------------------
def test_ordinal_metrics_hand_checked():
    # y = [0, 0, 1, 2, 2]; argmax = [0, 1, 0, 2, 1]
    probs = np.array(
        [
            [0.70, 0.20, 0.10],
            [0.40, 0.50, 0.10],
            [0.45, 0.20, 0.35],
            [0.20, 0.30, 0.50],
            [0.10, 0.60, 0.30],
        ]
    )
    y = np.array([0, 0, 1, 2, 2])
    m = ordinal_metrics(y, probs)
    # AUC plus: positives p2 = {0.5, 0.3}, negatives p2 = {0.1, 0.1, 0.35}.
    #   0.5 beats all 3; 0.3 beats 0.1, 0.1 but not 0.35 -> 5 / 6.
    assert m["auc_plus"] == pytest.approx(5 / 6)
    # AUC pre-plus-or-worse: score 1 - p0; positives {0.55, 0.8, 0.9}, negatives {0.3, 0.6}.
    #   0.55 beats 0.3 only; 0.8 and 0.9 beat both -> 5 / 6.
    assert m["auc_preplus_or_worse"] == pytest.approx(5 / 6)
    # QWK, K = 3, w_ij = (i - j)^2 / 4. Observed off-diagonal cells (true, pred): (0,1), (1,0),
    # (2,1), each weight 1/4 -> sum w*O = 0.75. Marginals true [2,1,2], pred [2,2,1], N = 5:
    #   E = outer / 5; sum w*E = row0 (0.8*0.25 + 0.4*1) + row1 (0.4*0.25 + 0.2*0.25)
    #                          + row2 (0.8*1 + 0.8*0.25) = 0.6 + 0.15 + 1.0 = 1.75
    #   kappa = 1 - 0.75 / 1.75 = 4 / 7.
    assert m["qwk"] == pytest.approx(4 / 7)


def test_ordinal_metrics_single_class_gives_nan():
    m = ordinal_metrics(np.array([0, 0, 0]), np.array([[0.9, 0.05, 0.05]] * 3))
    assert math.isnan(m["auc_plus"]) and math.isnan(m["auc_preplus_or_worse"])


# ---------------------------------------------------------------------------------------------
# correlations
# ---------------------------------------------------------------------------------------------
def test_feature_score_correlations_hand_checked():
    # x = [1,2,3,4,5], vsi = [1,3,2,5,4]: rank differences d = [0,-1,1,-1,1], sum d^2 = 4,
    #   rho = 1 - 6*4 / (5*(25-1)) = 1 - 24/120 = 0.8.
    # grader_mean = -x -> rho = -1. A NaN row is dropped (n = 5 of 6 rows; patients p1 (2 rows),
    # p2, p3, p4 -> 4 patients; p5 only has the dropped row).
    df = pd.DataFrame(
        {
            "patient_id": ["p1", "p1", "p2", "p3", "p4", "p5"],
            "tortuosity_top10": [1, 2, 3, 4, 5, np.nan],
            "vsi": [1, 3, 2, 5, 4, 9],
            "grader_mean": [-1, -2, -3, -4, -5, 0],
        }
    )
    res = feature_score_correlations(df, ["tortuosity_top10"], n_boot=200)
    assert list(res.columns) == [
        "feature", "target", "rho", "p_value", "n", "n_patients", "ci_low", "ci_high", "ci_method"
    ]
    vsi_row = res[res.target == "vsi"].iloc[0]
    assert vsi_row.rho == pytest.approx(0.8)
    assert vsi_row.p_value == pytest.approx(sps.spearmanr([1, 2, 3, 4, 5], [1, 3, 2, 5, 4]).pvalue)
    assert (vsi_row.n, vsi_row.n_patients) == (5, 4)
    gm_row = res[res.target == "grader_mean"].iloc[0]
    assert gm_row.rho == pytest.approx(-1.0)


def test_feature_score_correlations_missing_target_skipped_and_constant_nan():
    df = pd.DataFrame({"patient_id": list("abcd"), "density": [0.1] * 4, "vsi": [1, 2, 3, 4]})
    res = feature_score_correlations(df, ["density"], n_boot=50)  # no grader_mean column
    assert list(res.target) == ["vsi"]
    assert math.isnan(res.rho[0]) and math.isnan(res.ci_low[0]) and res.ci_method[0] == "none"
    with pytest.raises(KeyError):
        feature_score_correlations(df, ["width_top20_px"])


def test_feature_score_correlations_ci_covers_estimate_on_cohort():
    df = _synthetic_cohort()
    df["vsi"] = 1 + 4 * df["plus_label"] / 2 + np.random.default_rng(1).normal(0, 0.5, len(df))
    res = feature_score_correlations(df, FEATURES, targets=("vsi",), n_boot=200)
    tort = res[res.feature == "tortuosity_top10"].iloc[0]
    assert tort.rho > 0.7
    assert tort.ci_low <= tort.rho <= tort.ci_high
    assert tort.ci_method == "ropnet.eval.bootstrap"
    assert tort.n_patients == 60 and tort.n == 180


# ---------------------------------------------------------------------------------------------
# vessel-only classifier
# ---------------------------------------------------------------------------------------------
def test_vessel_only_classifier_patient_grouped_and_informative(monkeypatch):
    df = _synthetic_cohort()
    df.loc[0, "plus_label"] = -1  # missing label -> dropped
    seen = []
    original = agreement._fit_predict

    def spy(name, seed, x_tr, y_tr, x_te, k):
        # last feature column is the patient code: train and test patients must be disjoint
        assert set(x_tr[:, -1]).isdisjoint(set(x_te[:, -1]))
        seen.append(name)
        return original(name, seed, x_tr[:, :-1], y_tr, x_te[:, :-1], k)

    monkeypatch.setattr(agreement, "_fit_predict", spy)
    res = vessel_only_classifier(df, [*FEATURES, "pid_code"], "plus_label", n_boot=100)
    assert seen.count("logreg") == 5 and seen.count("lgbm") == 5
    assert res["n"] == 179 and res["n_patients"] == 60 and res["n_classes"] == 3
    assert res["disclaimer"] == DISCLAIMER
    oof = res["oof"]
    assert 0 not in oof.index  # the unlabelled row
    for model in ("logreg", "lgbm"):
        p = oof[[f"{model}_p{j}" for j in range(3)]].to_numpy()
        np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-9)
    metrics = res["metrics"].set_index("model")
    # the label is (noisily) encoded in tortuosity and width -> high out-of-fold AUCs
    assert metrics.loc["logreg", "auc_plus"] > 0.9
    assert metrics.loc["logreg", "auc_preplus_or_worse"] > 0.9
    assert metrics.loc["logreg", "auc_plus_lo"] <= metrics.loc["logreg", "auc_plus"] <= metrics.loc[
        "logreg", "auc_plus_hi"
    ]


def test_vessel_only_classifier_deterministic_and_handles_missing_middle_class():
    # Czech-like labels: normal (0) and plus (2) only -> 3 ordinal columns, p1 identically 0.
    df = _synthetic_cohort()
    df = df[df.plus_label != 1].reset_index(drop=True)
    r1 = vessel_only_classifier(df, FEATURES, "plus_label", models=("logreg",), n_boot=0)
    r2 = vessel_only_classifier(df, FEATURES, "plus_label", models=("logreg",), n_boot=0)
    pd.testing.assert_frame_equal(r1["oof"], r2["oof"])
    assert r1["n_classes"] == 3
    assert (r1["oof"]["logreg_p1"] == 0).all()
    m = r1["metrics"].iloc[0]
    assert m.auc_plus == pytest.approx(m.auc_preplus_or_worse)  # same binary split without class 1
    assert math.isnan(m.auc_plus_lo)  # n_boot = 0 -> no CI


def test_vessel_only_classifier_input_errors():
    df = _synthetic_cohort(n_per_class=2, images=1)
    with pytest.raises(KeyError):
        vessel_only_classifier(df, ["nope"], "plus_label")
    one_class = df.assign(plus_label=0)
    with pytest.raises(ValueError):
        vessel_only_classifier(one_class, FEATURES, "plus_label", n_boot=0)


def test_compare_with_deep_hand_checked_deltas():
    df = _synthetic_cohort()
    res = vessel_only_classifier(df, FEATURES, "plus_label", models=("logreg",), n_boot=0)
    # A "deep model" that is exactly right: one-hot of the label -> AUCs 1, QWK 1.
    onehot = np.eye(3)[df["plus_label"].to_numpy()]
    deep = pd.DataFrame(onehot, columns=["p_normal", "p_preplus", "p_plus"], index=df.index)
    deep.iloc[:3] = np.nan  # rows without deep output are excluded from every model
    table = compare_with_deep(res, deep, n_boot=100)
    assert list(table.model) == ["deep", "logreg"]
    d, v = table.iloc[0], table.iloc[1]
    assert (d.auc_plus, d.auc_preplus_or_worse, d.qwk) == (1.0, 1.0, 1.0)
    assert d.n == v.n == 177
    for m in ("auc_plus", "auc_preplus_or_worse", "qwk"):
        assert v[f"delta_{m}"] == pytest.approx(d[m] - v[m])  # delta = deep - vessel model
        assert v[f"delta_{m}_lo"] <= v[f"delta_{m}"] + 1e-12
    with pytest.raises(ValueError):
        compare_with_deep(res, deep, deep_prob_cols=("p_normal", "p_plus"))


# ---------------------------------------------------------------------------------------------
# disagreement vs errors
# ---------------------------------------------------------------------------------------------
def test_disagreement_linear_fit_hand_checked():
    # s = [0,1,2,3,4], vsi = [1,3,5,7,14]. Least squares: mean s 2, mean vsi 6,
    #   Sxy = (-2)(-5) + (-1)(-3) + 0 + (1)(1) + (2)(8) = 30, Sxx = 10 -> slope 3, intercept 0.
    #   fitted = [0,3,6,9,12], residual = [1,0,-1,-2,2] (mean 0), sd (ddof 1) = sqrt(10/4) = 1.5811
    #   |z| = [0.632, 0, 0.632, 1.265, 1.265].
    # errors = [1,0,0,1,0]: positives |z| {0.632, 1.265}, negatives {0, 0.632, 1.265}
    #   0.632: beats 0, ties 0.632 (0.5), loses 1.265 -> 1.5;  1.265: beats 0, 0.632, ties -> 2.5
    #   AUC = 4 / 6.
    df = pd.DataFrame(
        {
            "patient_id": list("abcde"),
            "vessel_score": [0, 1, 2, 3, 4],
            "vsi": [1, 3, 5, 7, 14],
            "error": [1, 0, 0, 1, 0],
        }
    )
    res = disagreement_error_analysis(df, "vessel_score", "vsi", "error", method="linear", n_boot=200)
    np.testing.assert_allclose(res["rows"]["fitted"], [0, 3, 6, 9, 12], atol=1e-9)
    np.testing.assert_allclose(res["rows"]["residual"], [1, 0, -1, -2, 2], atol=1e-9)
    np.testing.assert_allclose(res["rows"]["z"], np.array([1, 0, -1, -2, 2]) / math.sqrt(2.5), atol=1e-9)
    assert res["auc_abs_z"] == pytest.approx(4 / 6)
    assert (res["n"], res["n_patients"], res["n_errors"]) == (5, 5, 2)
    assert res["mean_abs_z_error"] == pytest.approx((1 + 2) / 2 / math.sqrt(2.5))
    assert res["disclaimer"] == DISCLAIMER


def test_disagreement_isotonic_perfect_agreement_gives_auc_half():
    # vsi strictly decreasing in the score: the isotonic fit (direction "auto") is exact, every
    # residual is 0, |z| ties everywhere -> AUC = 0.5 exactly.
    df = pd.DataFrame(
        {
            "patient_id": [f"p{i}" for i in range(8)],
            "s": np.arange(8, dtype=float),
            "vsi": 9.0 - np.arange(8, dtype=float),
            "err": [0, 1, 0, 1, 0, 0, 1, 0],
        }
    )
    res = disagreement_error_analysis(df, "s", "vsi", "err", method="isotonic", n_boot=50)
    np.testing.assert_allclose(res["rows"]["residual"], 0.0, atol=1e-9)
    assert (res["rows"]["z"] == 0).all()
    assert res["auc_abs_z"] == pytest.approx(0.5)


def test_disagreement_flags_injected_errors_cross_fit():
    # Deep VSI tracks the vessel score except on "error" images, where it is pushed away.
    rng = np.random.default_rng(5)
    n = 200
    s = rng.uniform(0, 1, n)
    err = (rng.uniform(size=n) < 0.2).astype(int)
    vsi = 1 + 8 * s + rng.normal(0, 0.3, n) + err * rng.choice([-3.0, 3.0], n)
    df = pd.DataFrame({"patient_id": np.repeat(np.arange(n // 2), 2).astype(str), "s": s, "vsi": vsi, "e": err})
    res = disagreement_error_analysis(df, "s", "vsi", "e", cross_fit=True, n_boot=200)
    assert res["cross_fit"] is True and res["n_patients"] == 100
    assert res["auc_abs_z"] > 0.85
    assert res["auc_ci_low"] <= res["auc_abs_z"] <= res["auc_ci_high"]
    assert res["mannwhitney_p"] < 1e-6
    # no errors at all -> AUC undefined (NaN), not invented
    none = disagreement_error_analysis(df.assign(e=0), "s", "vsi", "e", n_boot=50)
    assert math.isnan(none["auc_abs_z"]) and none["ci_method"] == "none"
    with pytest.raises(ValueError):
        disagreement_error_analysis(df, "s", "vsi", "e", method="spline")


# ---------------------------------------------------------------------------------------------
# formatting
# ---------------------------------------------------------------------------------------------
def test_markdown_table_hand_checked():
    rows = [
        {"feature": "density", "rho": 0.12345, "n": 10, "ok": True},
        {"feature": "a|b", "rho": float("nan"), "n": 3, "ok": False},
    ]
    out = markdown_table(rows, {"feature": "Feature", "rho": "Spearman rho", "n": "n", "ok": "CI"}, digits=2)
    assert out == (
        "| Feature | Spearman rho | n | CI |\n"
        "|---|---|---|---|\n"
        "| density | 0.12 | 10 | yes |\n"
        "| a\\|b | n/a | 3 | no |\n"
    )
    df = pd.DataFrame({"x": [1.5], "y": ["z"]})
    assert markdown_table(df, ["x", "y"], digits=1) == "| x | y |\n|---|---|\n| 1.5 | z |\n"
    assert markdown_table([[1, 2]], ["a", "b"]) == "| a | b |\n|---|---|\n| 1 | 2 |\n"
    with pytest.raises(ValueError):
        markdown_table([[1]], ["a", "b"])


def test_format_ci():
    assert format_ci(0.4213, 0.3101, 0.5249) == "0.42 (0.31 to 0.52)"
    assert format_ci(0.5, float("nan"), 0.6) == "0.50"
    assert format_ci(float("nan"), 0.1, 0.2) == "n/a"


def test_agreement_config_matches_defaults():
    import yaml

    from ropnet.config import CONFIGS
    from ropnet.explain.agreement import AGREEMENT_DEFAULTS, agreement_params

    with open(CONFIGS / "explain.yaml", encoding="utf-8") as fh:
        section = yaml.safe_load(fh)["agreement"]
    assert section == AGREEMENT_DEFAULTS
    params = agreement_params()
    assert params["seed"] == 42 and params["n_boot"] == 1000 and params["n_splits"] == 5
