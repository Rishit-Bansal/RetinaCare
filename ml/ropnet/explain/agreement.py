"""Agreement between measured vessel evidence and the deep severity score (CLAUDE.md B5.4; RQ3, G4).

Building blocks for ``reports/explainability.md``. Every function receives the data as a
DataFrame (one row per image, produced by an evaluation script from real model outputs) and only
computes statistics from it -- nothing here produces or substitutes numbers.

* :func:`feature_score_correlations` -- Spearman rho, p-value and n of each vessel feature against
  the VSI and the grader mean, with patient-level bootstrap 95 % CIs.
* :func:`vessel_only_classifier` -- standardised logistic regression and LightGBM on the vessel
  features alone, patient-grouped cross-validation (``StratifiedGroupKFold``, seed 42), out-of-fold
  probabilities and metrics (AUC plus-vs-rest, AUC pre-plus-or-worse, quadratic weighted kappa).
* :func:`compare_with_deep` -- the deep model's metrics on exactly the same images, with paired
  patient-bootstrap CIs of the differences.
* :func:`disagreement_error_analysis` -- standardised residual of the VSI against a monotone
  (isotonic) or linear fit on the vessel-only score, and the AUC of ``|residual|`` for predicting
  deep-model errors (+ bootstrap CI).
* :func:`markdown_table`, :func:`format_ci` -- report formatting (NaN is printed as ``n/a``).

Patient-level bootstrap: ``ropnet.eval.bootstrap.patient_bootstrap_ci`` (Module 1) is used for
two-array statistics when it is importable and its result can be interpreted; otherwise (and for
multi-output / paired statistics) the local :func:`patient_bootstrap` is used. The ``ci_method``
field of every result says which one produced the interval. Percentile intervals, resampling
patients with replacement and keeping all images of each drawn patient.

Wording rule (CLAUDE.md A3): results are reported as measured associations; no function here
emits verdicts such as "better" or "proves".
"""
from __future__ import annotations

import logging
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sps

from ropnet.config import DISCLAIMER

__all__ = [
    "AGREEMENT_DEFAULTS",
    "agreement_params",
    "patient_bootstrap",
    "ordinal_metrics",
    "feature_score_correlations",
    "vessel_only_classifier",
    "compare_with_deep",
    "disagreement_error_analysis",
    "markdown_table",
    "format_ci",
]

log = logging.getLogger(__name__)

METRIC_NAMES: tuple[str, ...] = ("auc_plus", "auc_preplus_or_worse", "qwk")

#: Defaults of the ``agreement:`` section of ``configs/explain.yaml`` (a unit test keeps them equal).
AGREEMENT_DEFAULTS: dict[str, Any] = {
    "seed": 42,
    "n_splits": 5,
    "n_boot": 1000,
    "ci": 0.95,
    "targets": ["vsi", "grader_mean"],
    "features": ["tortuosity_top10", "tortuosity_median", "width_top20_px", "density", "branches"],
    "disagreement_fit": "isotonic",
}


def agreement_params(path: str | None = None) -> dict[str, Any]:
    """``agreement:`` section of ``configs/explain.yaml`` merged over :data:`AGREEMENT_DEFAULTS`."""
    from pathlib import Path

    from ropnet.config import CONFIGS, load_config

    params = {k: (list(v) if isinstance(v, list) else v) for k, v in AGREEMENT_DEFAULTS.items()}
    cfg_path = Path(path) if path is not None else CONFIGS / "explain.yaml"
    if cfg_path.exists():
        section = load_config(cfg_path).get("agreement") or {}
        params.update({k: v for k, v in section.items() if k in AGREEMENT_DEFAULTS})
    return params


# --------------------------------------------------------------------------------------------
# bootstrap
# --------------------------------------------------------------------------------------------
def _groups_of(df: pd.DataFrame, group_col: str | None) -> np.ndarray:
    if group_col and group_col in df.columns:
        return df[group_col].astype(str).to_numpy()
    log.warning("group column %r missing: every row is treated as its own patient", group_col)
    return np.asarray([f"row{i}" for i in range(len(df))])


def patient_bootstrap(
    stat_fn: Callable[[np.ndarray], Any],
    groups: Sequence[Any] | np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
    ci: float = 0.95,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Patient-level percentile bootstrap of ``stat_fn``.

    ``stat_fn(idx)`` receives an integer array of row positions (patients drawn with replacement,
    all rows of each drawn patient included) and returns a float or a 1-D array of floats.

    Returns ``(lo, hi, n_valid)`` arrays (one entry per statistic); statistics that are undefined
    in a resample (NaN) are skipped and an interval is NaN when fewer than 10 resamples are valid.
    """
    g = np.asarray(groups)
    if g.size == 0:
        return np.array([np.nan]), np.array([np.nan]), np.array([0])
    _, inv = np.unique(g, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    counts = np.bincount(inv)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    rows_by_group = [order[s : s + c] for s, c in zip(starts, counts)]
    n_groups = len(rows_by_group)
    rng = np.random.default_rng(seed)
    boot: list[np.ndarray] = []
    for _ in range(int(n_boot)):
        pick = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([rows_by_group[k] for k in pick])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            boot.append(np.atleast_1d(np.asarray(stat_fn(idx), dtype=np.float64)))
    if not boot:
        return np.array([np.nan]), np.array([np.nan]), np.array([0])
    arr = np.vstack(boot)
    q_lo, q_hi = 100.0 * (1.0 - ci) / 2.0, 100.0 * (1.0 + ci) / 2.0
    lo = np.full(arr.shape[1], np.nan)
    hi = np.full(arr.shape[1], np.nan)
    n_valid = np.isfinite(arr).sum(axis=0)
    for j in range(arr.shape[1]):
        col = arr[np.isfinite(arr[:, j]), j]
        if col.size >= 10:
            lo[j], hi[j] = np.percentile(col, [q_lo, q_hi])
    return lo, hi, n_valid


def _parse_shared_ci(res: Any) -> tuple[float, float] | None:
    """Interpret the result of ``ropnet.eval.bootstrap.patient_bootstrap_ci`` defensively."""
    lo = hi = None
    if isinstance(res, Mapping):
        for a, b in (("lo", "hi"), ("low", "high"), ("ci_low", "ci_high"), ("lower", "upper")):
            if a in res and b in res:
                lo, hi = res[a], res[b]
                break
        if lo is None and "ci" in res and len(res["ci"]) == 2:
            lo, hi = res["ci"]
    elif isinstance(res, (tuple, list)):
        if len(res) == 3 and all(np.isscalar(v) for v in res):
            lo, hi = res[1], res[2]
        elif len(res) == 2 and all(np.isscalar(v) for v in res):
            lo, hi = res
        elif len(res) == 2 and np.isscalar(res[0]) and len(res[1]) == 2:
            lo, hi = res[1]
    try:
        lo_f, hi_f = float(lo), float(hi)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if math.isfinite(lo_f) and math.isfinite(hi_f) and lo_f > hi_f:
        return None
    return lo_f, hi_f


def _pair_ci(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    a: np.ndarray,
    b: np.ndarray,
    groups: np.ndarray,
    n_boot: int,
    seed: int,
    ci: float,
    use_shared: bool = True,
) -> tuple[float, float, str]:
    """CI of ``metric_fn(a, b)``: shared Module-1 bootstrap if usable, else the local one.

    The shared function is ``patient_bootstrap_ci(df, metric_fn(df) -> float, patient_col,
    n_boot, seed, alpha)`` (``ropnet/eval/bootstrap.py``); ``a``/``b`` are passed as columns of a
    small DataFrame. Any import or signature problem falls back to :func:`patient_bootstrap`.
    """
    if n_boot <= 0:
        return math.nan, math.nan, "none"
    if use_shared:
        try:
            from ropnet.eval.bootstrap import patient_bootstrap_ci  # type: ignore[import-not-found]
        except Exception:  # noqa: BLE001 - module may not exist yet
            patient_bootstrap_ci = None
        if patient_bootstrap_ci is not None:
            frame = pd.DataFrame({"a": np.asarray(a), "b": np.asarray(b), "patient_id": np.asarray(groups)})

            def frame_metric(f: pd.DataFrame) -> float:
                return metric_fn(f["a"].to_numpy(), f["b"].to_numpy())

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = patient_bootstrap_ci(
                        frame, frame_metric, patient_col="patient_id", n_boot=int(n_boot), seed=int(seed),
                        alpha=1.0 - float(ci),
                    )
                parsed = _parse_shared_ci(res)
                if parsed is not None:
                    return parsed[0], parsed[1], "ropnet.eval.bootstrap"
            except Exception as exc:  # noqa: BLE001 - incompatible signature -> local bootstrap
                log.debug("shared patient_bootstrap_ci not usable (%s); using local bootstrap", exc)
    lo, hi, _ = patient_bootstrap(lambda idx: metric_fn(a[idx], b[idx]), groups, n_boot, seed, ci)
    return float(lo[0]), float(hi[0]), "local"


# --------------------------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------------------------
def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return math.nan
    return float(sps.spearmanr(a, b).statistic)


def _auc(y_bin: np.ndarray, score: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    y_bin = np.asarray(y_bin).astype(int)
    if y_bin.size == 0 or y_bin.min() == y_bin.max():
        return math.nan
    return float(roc_auc_score(y_bin, score))


def _qwk(y: np.ndarray, pred: np.ndarray, n_classes: int) -> float:
    from sklearn.metrics import cohen_kappa_score

    if len(y) < 2:
        return math.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        k = cohen_kappa_score(y, pred, weights="quadratic", labels=list(range(n_classes)))
    return float(k) if np.isfinite(k) else math.nan


def ordinal_metrics(y: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    """Metrics of ``probs`` [N, K] (ordinal classes 0..K-1, K >= 2) against labels ``y``.

    * ``auc_plus`` -- AUC of ``P(K-1)`` for "highest class (plus) vs rest";
    * ``auc_preplus_or_worse`` -- AUC of ``1 - P(0)`` for "class >= 1 vs class 0";
    * ``qwk`` -- quadratic weighted kappa of ``argmax(probs)`` vs ``y``.

    Undefined values (a single class present) are NaN.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(probs, dtype=np.float64)
    k = p.shape[1]
    return {
        "auc_plus": _auc(y == k - 1, p[:, k - 1]),
        "auc_preplus_or_worse": _auc(y >= 1, 1.0 - p[:, 0]),
        "qwk": _qwk(y, p.argmax(axis=1), k),
    }


def _metrics_vector(y: np.ndarray, probs: np.ndarray) -> np.ndarray:
    m = ordinal_metrics(y, probs)
    return np.array([m[n] for n in METRIC_NAMES])


# --------------------------------------------------------------------------------------------
# correlations
# --------------------------------------------------------------------------------------------
def feature_score_correlations(
    df: pd.DataFrame,
    features: Sequence[str],
    targets: Sequence[str] = ("vsi", "grader_mean"),
    group_col: str = "patient_id",
    n_boot: int = 1000,
    seed: int = 42,
    ci: float = 0.95,
) -> pd.DataFrame:
    """Spearman correlation of every feature with every target, with patient-bootstrap CIs.

    Rows with a missing value in either column of a pair are dropped for that pair. Targets
    absent from ``df`` (e.g. ``grader_mean`` outside FARFUM-RoP) are skipped with a warning;
    missing feature columns raise ``KeyError``.

    Returns a DataFrame with columns ``feature, target, rho, p_value, n, n_patients, ci_low,
    ci_high, ci_method``. ``rho``/``p_value`` are NaN when fewer than 3 rows or a constant column.
    """
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise KeyError(f"feature columns missing from df: {missing}")
    groups_all = _groups_of(df, group_col)
    rows: list[dict[str, Any]] = []
    for target in targets:
        if target not in df.columns:
            log.warning("target column %r not in df: skipped (not computed)", target)
            continue
        for feat in features:
            a = pd.to_numeric(df[feat], errors="coerce").to_numpy(dtype=np.float64)
            b = pd.to_numeric(df[target], errors="coerce").to_numpy(dtype=np.float64)
            ok = np.isfinite(a) & np.isfinite(b)
            a, b, g = a[ok], b[ok], groups_all[ok]
            rho = _spearman(a, b)
            p_value = float(sps.spearmanr(a, b).pvalue) if math.isfinite(rho) else math.nan
            lo = hi = math.nan
            method = "none"
            if math.isfinite(rho):
                lo, hi, method = _pair_ci(_spearman, a, b, g, n_boot, seed, ci)
            rows.append(
                {
                    "feature": feat,
                    "target": target,
                    "rho": rho,
                    "p_value": p_value,
                    "n": int(ok.sum()),
                    "n_patients": int(len(np.unique(g))),
                    "ci_low": lo,
                    "ci_high": hi,
                    "ci_method": method,
                }
            )
    return pd.DataFrame(
        rows,
        columns=["feature", "target", "rho", "p_value", "n", "n_patients", "ci_low", "ci_high", "ci_method"],
    )


# --------------------------------------------------------------------------------------------
# vessel-only classifier
# --------------------------------------------------------------------------------------------
def _make_model(name: str, seed: int):
    if name == "logreg":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=5000, class_weight="balanced", random_state=seed),
        )
    if name == "lgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=10,
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
            deterministic=True,
            force_row_wise=True,
            verbose=-1,
        )
    raise ValueError(f"unknown model {name!r} (use 'logreg' or 'lgbm')")


def _fit_predict(name: str, seed: int, x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros((len(x_te), k), dtype=np.float64)
    present = np.unique(y_tr)
    if present.size < 2:  # a fold with one class only: predict that class
        out[:, int(present[0])] = 1.0
        return out
    model = _make_model(name, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(x_tr, y_tr)
        proba = model.predict_proba(x_te)
    classes = model.classes_ if hasattr(model, "classes_") else model[-1].classes_
    for j, c in enumerate(classes):
        out[:, int(c)] = proba[:, j]
    return out


def vessel_only_classifier(
    df: pd.DataFrame,
    features: Sequence[str],
    label_col: str,
    group_col: str = "patient_id",
    n_splits: int = 5,
    seed: int = 42,
    models: Sequence[str] = ("logreg", "lgbm"),
    n_boot: int = 1000,
    ci: float = 0.95,
) -> dict[str, Any]:
    """Vessel-feature-only classifiers with patient-grouped cross-validation.

    Rows whose label is missing (NaN or < 0, e.g. ``plus_label == -1``) or with a non-finite
    feature are dropped. Labels must be ordinal integers ``0..K-1`` (plus: 0 normal, 1 pre-plus,
    2 plus). Folds: ``StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)`` on
    ``group_col`` (reduced to the number of patients when smaller). Models: ``"logreg"``
    (StandardScaler + LogisticRegression, class-balanced) and ``"lgbm"`` (LightGBM, class-balanced,
    deterministic). Scaling is fitted inside each training fold.

    Returns a dict with ``oof`` (DataFrame indexed like ``df``: ``group_col``, ``label_col`` and
    ``{model}_p{k}`` out-of-fold probabilities), ``metrics`` (DataFrame, one row per model:
    ``auc_plus, auc_preplus_or_worse, qwk`` with ``_lo/_hi`` patient-bootstrap CIs, ``n``,
    ``n_patients``), ``n``, ``n_patients``, ``n_splits``, ``seed``, ``n_classes``, ``features``,
    ``label_col``, ``group_col``, ``ci_method`` and ``disclaimer``.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    missing = [c for c in [*features, label_col] if c not in df.columns]
    if missing:
        raise KeyError(f"columns missing from df: {missing}")
    y_all = pd.to_numeric(df[label_col], errors="coerce").to_numpy(dtype=np.float64)
    x_all = df[list(features)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    keep = np.isfinite(y_all) & (y_all >= 0) & np.isfinite(x_all).all(axis=1)
    sub = df.loc[keep]
    x = x_all[keep]
    y = y_all[keep].astype(int)
    groups = _groups_of(sub, group_col)
    n_groups = len(np.unique(groups))
    if len(y) == 0 or n_groups < 2:
        raise ValueError("vessel_only_classifier needs labelled rows from at least 2 patients")
    if np.unique(y).size < 2:
        raise ValueError("vessel_only_classifier needs at least 2 label classes")
    k = max(int(y.max()) + 1, 2)
    folds = min(int(n_splits), n_groups)
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "least populated class" warnings on small data
        splits = list(splitter.split(x, y, groups))

    oof = pd.DataFrame(index=sub.index)
    oof[group_col] = groups
    oof[label_col] = y
    metric_rows: list[dict[str, Any]] = []
    for name in models:
        probs = np.zeros((len(y), k), dtype=np.float64)
        for tr, te in splits:
            probs[te] = _fit_predict(name, seed, x[tr], y[tr], x[te], k)
        for j in range(k):
            oof[f"{name}_p{j}"] = probs[:, j]
        metric_rows.append(_metric_row(name, y, probs, groups, n_boot, seed, ci))
    return {
        "oof": oof,
        "metrics": pd.DataFrame(metric_rows),
        "n": int(len(y)),
        "n_patients": int(n_groups),
        "n_splits": int(folds),
        "seed": int(seed),
        "n_classes": int(k),
        "features": list(features),
        "label_col": label_col,
        "group_col": group_col,
        "models": list(models),
        "ci_method": "local" if n_boot > 0 else "none",
        "disclaimer": DISCLAIMER,
    }


def _metric_row(
    name: str, y: np.ndarray, probs: np.ndarray, groups: np.ndarray, n_boot: int, seed: int, ci: float
) -> dict[str, Any]:
    point = ordinal_metrics(y, probs)
    row: dict[str, Any] = {"model": name, **point}
    if n_boot > 0:
        lo, hi, _ = patient_bootstrap(lambda idx: _metrics_vector(y[idx], probs[idx]), groups, n_boot, seed, ci)
    else:
        lo = hi = np.full(len(METRIC_NAMES), np.nan)
    for j, m in enumerate(METRIC_NAMES):
        row[f"{m}_lo"] = float(lo[j])
        row[f"{m}_hi"] = float(hi[j])
    row["n"] = int(len(y))
    row["n_patients"] = int(len(np.unique(groups)))
    return row


def compare_with_deep(
    result: Mapping[str, Any],
    df: pd.DataFrame,
    deep_prob_cols: Sequence[str] = ("p_normal", "p_preplus", "p_plus"),
    n_boot: int = 1000,
    seed: int = 42,
    ci: float = 0.95,
) -> pd.DataFrame:
    """Deep-model vs vessel-only metrics on exactly the same images.

    ``result`` is the output of :func:`vessel_only_classifier`; ``df`` holds the deep model's class
    probabilities (``deep_prob_cols``, ordered class 0..K-1) for the same index. Only rows present
    in ``result["oof"]`` with finite deep probabilities are used, and all models (re-)scored on
    that common set. Returns one row per model (``deep`` first) with the metrics and CIs, plus,
    for each vessel model, ``delta_{metric}`` = deep minus vessel model and its paired
    patient-bootstrap ``delta_{metric}_lo/_hi`` (same resampled patients for both models).
    """
    oof: pd.DataFrame = result["oof"]
    label_col, group_col = result["label_col"], result["group_col"]
    k = int(result["n_classes"])
    if len(deep_prob_cols) != k:
        raise ValueError(f"{len(deep_prob_cols)} deep probability columns for {k} classes")
    missing = [c for c in deep_prob_cols if c not in df.columns]
    if missing:
        raise KeyError(f"deep probability columns missing from df: {missing}")
    common = oof.index.intersection(df.index)
    deep = df.loc[common, list(deep_prob_cols)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    ok = np.isfinite(deep).all(axis=1)
    common = common[ok]
    deep = deep[ok]
    if len(common) == 0:
        raise ValueError("no common rows with deep-model probabilities")
    y = oof.loc[common, label_col].to_numpy(dtype=int)
    groups = oof.loc[common, group_col].astype(str).to_numpy()
    rows = [_metric_row("deep", y, deep, groups, n_boot, seed, ci)]
    for name in result["models"]:
        probs = oof.loc[common, [f"{name}_p{j}" for j in range(k)]].to_numpy(dtype=np.float64)
        row = _metric_row(name, y, probs, groups, n_boot, seed, ci)
        d_point = _metrics_vector(y, deep) - _metrics_vector(y, probs)
        if n_boot > 0:
            lo, hi, _ = patient_bootstrap(
                lambda idx: _metrics_vector(y[idx], deep[idx]) - _metrics_vector(y[idx], probs[idx]),
                groups,
                n_boot,
                seed,
                ci,
            )
        else:
            lo = hi = np.full(len(METRIC_NAMES), np.nan)
        for j, m in enumerate(METRIC_NAMES):
            row[f"delta_{m}"] = float(d_point[j])
            row[f"delta_{m}_lo"] = float(lo[j])
            row[f"delta_{m}_hi"] = float(hi[j])
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# disagreement vs errors
# --------------------------------------------------------------------------------------------
def _fit_curve(method: str, x: np.ndarray, y: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
    if method == "isotonic":
        from sklearn.isotonic import IsotonicRegression

        iso = IsotonicRegression(increasing="auto", out_of_bounds="clip")
        iso.fit(x, y)
        return iso.predict(x_eval)
    if method == "linear":
        if np.ptp(x) == 0:
            return np.full(len(x_eval), float(np.mean(y)))
        slope, intercept = np.polyfit(x, y, 1)
        return slope * x_eval + intercept
    raise ValueError(f"method must be 'isotonic' or 'linear', got {method!r}")


def disagreement_error_analysis(
    df: pd.DataFrame,
    feature_score_col: str,
    vsi_col: str,
    error_col: str,
    group_col: str = "patient_id",
    method: str = "isotonic",
    cross_fit: bool = False,
    n_splits: int = 5,
    n_boot: int = 1000,
    seed: int = 42,
    ci: float = 0.95,
) -> dict[str, Any]:
    """Does score-vs-vessel disagreement flag the deep model's errors? (B5.4, RQ3)

    1. Fit ``VSI ~ f(vessel-only score)`` with an isotonic (direction chosen automatically) or a
       linear fit; with ``cross_fit=True`` each patient group is predicted by a fit on the other
       folds (``GroupKFold``), otherwise the fit is in-sample (descriptive).
    2. Residual ``r = VSI - f(score)``; standardised residual ``z = (r - mean r) / sd(r)``
       (ddof 1; zeros when sd is 0).
    3. AUC of ``|z|`` for predicting ``error_col`` (1 = deep-model error, 0 = correct), with a
       patient-bootstrap CI, and the two-sided Mann-Whitney p-value.

    Returns a dict with ``n, n_patients, n_errors, method, cross_fit, auc_abs_z, auc_ci_low,
    auc_ci_high, ci_method, mannwhitney_p, mean_abs_z_error, mean_abs_z_correct, rows``
    (DataFrame: score, vsi, error, fitted, residual, z, abs_z) and ``disclaimer``. The AUC is NaN
    when only one error class is present.
    """
    missing = [c for c in (feature_score_col, vsi_col, error_col) if c not in df.columns]
    if missing:
        raise KeyError(f"columns missing from df: {missing}")
    s = pd.to_numeric(df[feature_score_col], errors="coerce").to_numpy(dtype=np.float64)
    v = pd.to_numeric(df[vsi_col], errors="coerce").to_numpy(dtype=np.float64)
    e = pd.to_numeric(df[error_col], errors="coerce").to_numpy(dtype=np.float64)
    ok = np.isfinite(s) & np.isfinite(v) & np.isfinite(e)
    sub = df.loc[ok]
    s, v, e = s[ok], v[ok], (e[ok] > 0.5).astype(int)
    groups = _groups_of(sub, group_col)
    if len(s) < 3:
        raise ValueError("disagreement_error_analysis needs at least 3 complete rows")

    if cross_fit:
        from sklearn.model_selection import GroupKFold

        n_g = len(np.unique(groups))
        if n_g < 2:
            raise ValueError("cross_fit needs at least 2 patients")
        fitted = np.empty_like(v)
        for tr, te in GroupKFold(n_splits=min(int(n_splits), n_g)).split(s, v, groups):
            fitted[te] = _fit_curve(method, s[tr], v[tr], s[te])
    else:
        fitted = _fit_curve(method, s, v, s)
    resid = v - fitted
    sd = float(np.std(resid, ddof=1)) if len(resid) > 1 else 0.0
    z = (resid - resid.mean()) / sd if sd > 1e-12 else np.zeros_like(resid)
    # rounded so that numerically equal disagreements (e.g. symmetric residuals) tie in the AUC
    # instead of being ordered by floating-point noise of the fit
    abs_z = np.round(np.abs(z), 9)

    auc = _auc(e, abs_z)
    lo = hi = math.nan
    method_ci = "none"
    mw_p = math.nan
    if math.isfinite(auc):
        lo, hi, method_ci = _pair_ci(_auc, e, abs_z, groups, n_boot, seed, ci)
        mw_p = float(sps.mannwhitneyu(abs_z[e == 1], abs_z[e == 0], alternative="two-sided").pvalue)
    rows = pd.DataFrame(
        {
            "score": s,
            "vsi": v,
            "error": e,
            "fitted": fitted,
            "residual": resid,
            "z": z,
            "abs_z": abs_z,
        },
        index=sub.index,
    )
    return {
        "n": int(len(s)),
        "n_patients": int(len(np.unique(groups))),
        "n_errors": int(e.sum()),
        "method": method,
        "cross_fit": bool(cross_fit),
        "auc_abs_z": auc,
        "auc_ci_low": lo,
        "auc_ci_high": hi,
        "ci_method": method_ci,
        "mannwhitney_p": mw_p,
        "mean_abs_z_error": float(abs_z[e == 1].mean()) if e.any() else math.nan,
        "mean_abs_z_correct": float(abs_z[e == 0].mean()) if (e == 0).any() else math.nan,
        "rows": rows,
        "disclaimer": DISCLAIMER,
    }


# --------------------------------------------------------------------------------------------
# formatting
# --------------------------------------------------------------------------------------------
def _fmt(v: Any, digits: int) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return "n/a" if not math.isfinite(float(v)) else f"{float(v):.{digits}f}"
    return str(v).replace("|", "\\|").replace("\n", " ")


def format_ci(est: float, lo: float, hi: float, digits: int = 2) -> str:
    """``"0.42 (0.31 to 0.52)"``; ``"n/a"`` when the estimate is missing, CI omitted if missing."""
    if est is None or not math.isfinite(float(est)):
        return "n/a"
    s = f"{float(est):.{digits}f}"
    if lo is not None and hi is not None and math.isfinite(float(lo)) and math.isfinite(float(hi)):
        s += f" ({float(lo):.{digits}f} to {float(hi):.{digits}f})"
    return s


def markdown_table(
    rows: pd.DataFrame | Sequence[Mapping[str, Any]] | Sequence[Sequence[Any]],
    columns: Sequence[str] | Mapping[str, str],
    digits: int = 3,
) -> str:
    """GitHub-flavoured Markdown table.

    ``rows`` is a DataFrame, a list of dicts (looked up by column key) or a list of sequences
    (positional). ``columns`` is a list of keys/headers or a ``{key: header}`` mapping. Floats are
    printed with ``digits`` decimals, NaN/None as ``n/a``, booleans as yes/no; ``|`` is escaped.
    """
    if isinstance(columns, Mapping):
        keys, headers = list(columns.keys()), [str(h) for h in columns.values()]
    else:
        keys, headers = list(columns), [str(c) for c in columns]
    if isinstance(rows, pd.DataFrame):
        records: list[Any] = rows.to_dict(orient="records")
    else:
        records = list(rows)
    lines = [
        "| " + " | ".join(_fmt(h, digits) for h in headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for rec in records:
        if isinstance(rec, Mapping):
            vals = [rec.get(k) for k in keys]
        else:
            vals = list(rec)
            if len(vals) != len(keys):
                raise ValueError(f"row has {len(vals)} values for {len(keys)} columns")
        lines.append("| " + " | ".join(_fmt(v, digits) for v in vals) + " |")
    return "\n".join(lines) + "\n"
