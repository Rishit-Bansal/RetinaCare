"""Evaluation metrics (CLAUDE.md B6). Every function is unit-tested with hand-checked values.

Conventions
-----------
* Generic binary / label-vs-prediction functions follow scikit-learn order: ``f(y_true, y_score_or_pred)``.
* Functions that take 3-class plus probabilities take ``(probs[N, 3], labels[N])``, like :func:`severity_metrics`.
* Labels ``-1`` mean "missing" and are dropped; rows with non-finite scores are dropped.
* Undefined values (e.g. AUC with a single class present) are ``float('nan')``, never invented.
  Use :func:`json_safe` before writing results to JSON (NaN -> null).
* ECE uses 15 equal-width bins ``(lower, upper]`` (the first bin also contains 0).
"""
from __future__ import annotations

import math
import warnings
from typing import Any, Sequence

import numpy as np

__all__ = [
    "auc",
    "plus_auc",
    "preplus_or_worse_auc",
    "macro_auc_ovr",
    "sens_spec_at_threshold",
    "confusion_matrix",
    "preplus_recall",
    "quadratic_weighted_kappa",
    "spearman",
    "reliability_bins",
    "ece",
    "ece_binary",
    "dice",
    "iou",
    "severity_metrics",
    "binary_metrics",
    "ordinal_metrics",
    "json_safe",
    "NAN",
]

NAN = float("nan")
PLUS_CLASSES = ("normal", "preplus", "plus")


def _np(x: Any, dtype: Any = np.float64) -> np.ndarray:
    if hasattr(x, "detach"):  # torch tensor
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=dtype)


def _labels(y: Any) -> np.ndarray:
    a = _np(y, np.float64)
    a = np.where(np.isfinite(a), a, -1)
    return a.astype(np.int64)


# ----------------------------------------------------------------------------------------------- AUCs
def auc(y_true: Any, score: Any) -> float:
    """ROC AUC of a binary target (``1`` positive, ``0`` negative; other values dropped).

    Returns NaN when fewer than one positive and one negative remain. Ties count 1/2 (Mann-Whitney).
    """
    y = _labels(y_true).ravel()
    s = _np(score).ravel()
    if y.shape != s.shape:
        raise ValueError(f"auc: y_true {y.shape} and score {s.shape} differ")
    keep = ((y == 0) | (y == 1)) & np.isfinite(s)
    y, s = y[keep], s[keep]
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return NAN
    from scipy.stats import rankdata

    ranks = rankdata(s)  # average ranks handle ties
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _probs_labels(probs: Any, labels: Any, k: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    p = _np(probs)
    y = _labels(labels).ravel()
    if p.ndim != 2 or p.shape[0] != y.shape[0]:
        raise ValueError(f"expected probs [N,K] and labels [N], got {p.shape} and {y.shape}")
    if k is not None and p.shape[1] != k:
        raise ValueError(f"expected {k} classes, got probs with {p.shape[1]} columns")
    keep = (y >= 0) & np.isfinite(p).all(axis=1)
    return p[keep], y[keep]


def plus_auc(probs: Any, labels: Any) -> float:
    """AUC of plus (label 2) vs normal / pre-plus, scored by ``P(plus)``."""
    p, y = _probs_labels(probs, labels, 3)
    return auc((y == 2).astype(int), p[:, 2])


def preplus_or_worse_auc(probs: Any, labels: Any) -> float:
    """AUC of pre-plus-or-worse (label >= 1) vs normal, scored by ``P(pre-plus) + P(plus)``."""
    p, y = _probs_labels(probs, labels, 3)
    return auc((y >= 1).astype(int), p[:, 1] + p[:, 2])


def macro_auc_ovr(probs: Any, labels: Any) -> float:
    """Mean one-vs-rest AUC over classes whose AUC is defined (NaN if none is)."""
    p, y = _probs_labels(probs, labels)
    vals = [auc((y == c).astype(int), p[:, c]) for c in range(p.shape[1])]
    vals = [v for v in vals if not math.isnan(v)]
    return float(np.mean(vals)) if vals else NAN


# ----------------------------------------------------------------------------------------------- thresholded
def sens_spec_at_threshold(y_true: Any, score: Any, threshold: float) -> dict[str, float]:
    """Sensitivity and specificity when ``score >= threshold`` is called positive.

    Returns ``{"sensitivity", "specificity", "threshold", "tp", "fn", "tn", "fp"}``; a rate is NaN when its
    denominator is 0.
    """
    y = _labels(y_true).ravel()
    s = _np(score).ravel()
    keep = ((y == 0) | (y == 1)) & np.isfinite(s)
    y, s = y[keep], s[keep]
    pos = s >= threshold
    tp = int(((y == 1) & pos).sum())
    fn = int(((y == 1) & ~pos).sum())
    tn = int(((y == 0) & ~pos).sum())
    fp = int(((y == 0) & pos).sum())
    return {
        "sensitivity": tp / (tp + fn) if tp + fn else NAN,
        "specificity": tn / (tn + fp) if tn + fp else NAN,
        "threshold": float(threshold),
        "tp": tp, "fn": fn, "tn": tn, "fp": fp,
    }


def confusion_matrix(y_true: Any, y_pred: Any, labels: Sequence[int] = (0, 1, 2)) -> np.ndarray:
    """Confusion matrix with a fixed label order: rows = true, columns = predicted.

    Pairs whose true or predicted label is not in ``labels`` (e.g. -1) are dropped.
    """
    y = _labels(y_true).ravel()
    p = _labels(y_pred).ravel()
    if y.shape != p.shape:
        raise ValueError("confusion_matrix: shapes differ")
    index = {int(l): i for i, l in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for t, q in zip(y, p):
        if int(t) in index and int(q) in index:
            cm[index[int(t)], index[int(q)]] += 1
    return cm


def _pred_from(pred_or_probs: Any) -> np.ndarray:
    a = _np(pred_or_probs)
    if a.ndim == 2:
        out = np.argmax(a, axis=1)
        out[~np.isfinite(a).all(axis=1)] = -1
        return out
    return _labels(a).ravel()


def preplus_recall(pred_or_probs: Any, labels: Any, or_worse: bool = False) -> float:
    """Recall of the pre-plus class: among true pre-plus images (label 1), the fraction predicted pre-plus.

    ``pred_or_probs`` is either predicted labels ``[N]`` or probabilities ``[N, 3]`` (argmax). With
    ``or_worse=True`` a prediction of pre-plus *or plus* counts as detected. NaN if there is no pre-plus image.
    """
    pred = _pred_from(pred_or_probs)
    y = _labels(labels).ravel()
    sel = y == 1
    if not sel.any():
        return NAN
    hit = pred[sel] >= 1 if or_worse else pred[sel] == 1
    return float(hit.mean())


def quadratic_weighted_kappa(y_true: Any, y_pred: Any, n_classes: int | None = None) -> float:
    """Cohen's kappa with quadratic weights ``w_ij = (i - j)^2 / (K - 1)^2``.

    ``kappa = 1 - sum(w * O) / sum(w * E)`` with ``O`` the observed confusion matrix and ``E`` the outer product of
    its marginals divided by N. NaN when undefined (no pairs, or ``sum(w * E) == 0``).
    """
    y = _labels(y_true).ravel()
    p = _labels(y_pred).ravel()
    keep = (y >= 0) & (p >= 0)
    y, p = y[keep], p[keep]
    if y.size == 0:
        return NAN
    k = int(n_classes) if n_classes is not None else int(max(y.max(), p.max())) + 1
    if k < 2:
        return NAN
    o = confusion_matrix(y, p, labels=tuple(range(k))).astype(np.float64)
    n = o.sum()
    e = np.outer(o.sum(axis=1), o.sum(axis=0)) / n
    idx = np.arange(k)
    w = (idx[:, None] - idx[None, :]) ** 2 / float((k - 1) ** 2)
    den = float((w * e).sum())
    if den == 0.0:
        return NAN
    return float(1.0 - (w * o).sum() / den)


def spearman(x: Any, y: Any) -> float:
    """Spearman rank correlation, NaN-safe: pairs with a non-finite value are dropped; NaN if fewer than 2 pairs
    remain or either variable is constant."""
    a = _np(x).ravel()
    b = _np(y).ravel()
    if a.shape != b.shape:
        raise ValueError("spearman: shapes differ")
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    if a.size < 2 or np.all(a == a[0]) or np.all(b == b[0]):
        return NAN
    from scipy.stats import rankdata

    ra, rb = rankdata(a), rankdata(b)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = np.corrcoef(ra, rb)[0, 1]
    return float(r) if np.isfinite(r) else NAN


# ----------------------------------------------------------------------------------------------- calibration
def reliability_bins(confidence: Any, correct: Any, n_bins: int = 15) -> dict[str, Any]:
    """Equal-width reliability diagram data and ECE.

    Args:
        confidence: predicted confidence per sample in [0, 1].
        correct: 1 if the prediction was right (top-label) / the event happened (binary), else 0.
        n_bins: number of bins (15).

    Returns:
        ``{"ece", "n", "n_bins", "bins": {"lower", "upper", "confidence", "accuracy", "count"}}`` where empty bins
        have ``None`` confidence / accuracy and ``ece = sum_b n_b / N * |accuracy_b - confidence_b|``.
    """
    c = _np(confidence).ravel()
    t = _np(correct).ravel()
    keep = np.isfinite(c) & np.isfinite(t)
    c, t = np.clip(c[keep], 0.0, 1.0), t[keep]
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(c, edges[1:-1], right=True)  # bins (lower, upper]; 0 falls in the first bin
    n = int(c.size)
    conf_b: list[float | None] = []
    acc_b: list[float | None] = []
    cnt_b: list[int] = []
    total = 0.0
    for b in range(n_bins):
        sel = idx == b
        k = int(sel.sum())
        cnt_b.append(k)
        if k == 0:
            conf_b.append(None)
            acc_b.append(None)
            continue
        mc, ma = float(c[sel].mean()), float(t[sel].mean())
        conf_b.append(mc)
        acc_b.append(ma)
        total += k / n * abs(ma - mc)
    return {
        "ece": float(total) if n else NAN,
        "n": n,
        "n_bins": int(n_bins),
        "bins": {"lower": edges[:-1].tolist(), "upper": edges[1:].tolist(), "confidence": conf_b,
                 "accuracy": acc_b, "count": cnt_b},
    }


def ece(probs: Any, labels: Any, n_bins: int = 15) -> dict[str, Any]:
    """Multiclass top-label ECE: confidence = max probability, correct = (argmax == label).

    Returns the :func:`reliability_bins` dict (``result["ece"]`` is the value).
    """
    p, y = _probs_labels(probs, labels)
    return reliability_bins(p.max(axis=1), (p.argmax(axis=1) == y).astype(np.float64), n_bins)


def ece_binary(y_true: Any, prob: Any, n_bins: int = 15) -> dict[str, Any]:
    """Binary ECE on the positive-class probability: per bin, mean predicted probability vs observed positive
    rate (classic reliability diagram). Returns the :func:`reliability_bins` dict."""
    y = _labels(y_true).ravel()
    s = _np(prob).ravel()
    keep = (y == 0) | (y == 1)
    return reliability_bins(s[keep], y[keep].astype(np.float64), n_bins)


# ----------------------------------------------------------------------------------------------- segmentation
def _binary_mask(a: Any) -> np.ndarray:
    m = np.asarray(a.detach().cpu().numpy() if hasattr(a, "detach") else a)
    if m.dtype == np.bool_:
        return m
    if np.issubdtype(m.dtype, np.floating):
        return m > 0.5
    return m != 0


def _overlap(pred: Any, target: Any, ignore: Any | None) -> tuple[int, int, int]:
    p = _binary_mask(pred)
    t = _binary_mask(target)
    if p.shape != t.shape:
        raise ValueError(f"pred {p.shape} and target {t.shape} differ")
    if ignore is not None:
        v = ~_binary_mask(ignore)
        p, t = p & v, t & v
    return int((p & t).sum()), int(p.sum()), int(t.sum())


def dice(pred: Any, target: Any, ignore: Any | None = None) -> float:
    """Dice ``2|P & T| / (|P| + |T|)`` of binary masks (float arrays thresholded at 0.5, integer arrays: non-zero);
    ignored pixels are excluded. Both masks empty -> 1.0."""
    inter, sp, st = _overlap(pred, target, ignore)
    return 1.0 if sp + st == 0 else 2.0 * inter / (sp + st)


def iou(pred: Any, target: Any, ignore: Any | None = None) -> float:
    """IoU ``|P & T| / |P | T|`` of binary masks; both empty -> 1.0."""
    inter, sp, st = _overlap(pred, target, ignore)
    union = sp + st - inter
    return 1.0 if union == 0 else inter / union


# ----------------------------------------------------------------------------------------------- bundles
def severity_metrics(probs: Any, labels: Any, soft: Any | None = None, vsi: Any | None = None,
                     thresholds: dict[str, float] | None = None, n_bins: int = 15) -> dict[str, Any]:
    """All plus-status metrics as a flat dict.

    Args:
        probs: ``[N, 3]`` (calibrated) class probabilities.
        labels: ``[N]`` hard plus labels (0/1/2, -1 missing).
        soft: optional ``[N, 3]`` grader shares (rows may be NaN / None when missing); the grader mean is
            ``p1 + 2 * p2`` (0..2) and is correlated with the VSI.
        vsi: optional ``[N]`` VSI; default ``1 + 4 * (P1 + 2 P2)`` from ``probs``.
        thresholds: ``{"plus": t, "preplus_or_worse": t}`` (default 0.5 each) for sensitivity / specificity.

    Returns keys: ``n, n_labelled, auc_plus, auc_preplus_or_worse, macro_auc_ovr, plus_threshold, plus_sens,
    plus_spec, preplus_or_worse_threshold, preplus_or_worse_sens, preplus_or_worse_spec, accuracy, preplus_recall,
    qwk, spearman_vsi_label, spearman_vsi_grader_mean, n_soft, ece, ece_plus, confusion_matrix`` (nested list,
    rows = true normal / pre-plus / plus).
    """
    p_all = _np(probs)
    y_all = _labels(labels).ravel()
    if p_all.ndim != 2 or p_all.shape[1] != 3 or p_all.shape[0] != y_all.shape[0]:
        raise ValueError(f"severity_metrics expects probs [N,3] and labels [N], got {p_all.shape}, {y_all.shape}")
    n = int(y_all.size)
    v_all = (1.0 + 4.0 * (p_all[:, 1] + 2.0 * p_all[:, 2])) if vsi is None else _np(vsi).ravel()
    th = {"plus": 0.5, "preplus_or_worse": 0.5, **(thresholds or {})}
    keep = (y_all >= 0) & np.isfinite(p_all).all(axis=1)
    p, y, v = p_all[keep], y_all[keep], v_all[keep]
    pred = p.argmax(axis=1) if len(p) else np.zeros(0, dtype=np.int64)
    ss_plus = sens_spec_at_threshold((y == 2).astype(int), p[:, 2], th["plus"])
    ss_pw = sens_spec_at_threshold((y >= 1).astype(int), p[:, 1] + p[:, 2], th["preplus_or_worse"])
    out: dict[str, Any] = {
        "n": n,
        "n_labelled": int(keep.sum()),
        "auc_plus": plus_auc(p, y),
        "auc_preplus_or_worse": preplus_or_worse_auc(p, y),
        "macro_auc_ovr": macro_auc_ovr(p, y),
        "plus_threshold": float(th["plus"]),
        "plus_sens": ss_plus["sensitivity"],
        "plus_spec": ss_plus["specificity"],
        "preplus_or_worse_threshold": float(th["preplus_or_worse"]),
        "preplus_or_worse_sens": ss_pw["sensitivity"],
        "preplus_or_worse_spec": ss_pw["specificity"],
        "accuracy": float((pred == y).mean()) if len(y) else NAN,
        "preplus_recall": preplus_recall(pred, y),
        "qwk": quadratic_weighted_kappa(y, pred, n_classes=3),
        "spearman_vsi_label": spearman(v, y),
        "spearman_vsi_grader_mean": NAN,
        "n_soft": 0,
        "ece": ece(p, y, n_bins)["ece"] if len(y) else NAN,
        "ece_plus": ece_binary((y == 2).astype(int), p[:, 2], n_bins)["ece"] if len(y) else NAN,
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
    }
    if soft is not None:
        s = _soft_array(soft, n)
        ok = np.isfinite(s).all(axis=1) & np.isfinite(v_all)
        grader_mean = s[:, 1] + 2.0 * s[:, 2]
        out["spearman_vsi_grader_mean"] = spearman(v_all[ok], grader_mean[ok])
        out["n_soft"] = int(ok.sum())
    return out


def _soft_array(soft: Any, n: int) -> np.ndarray:
    """``[N, 3]`` float array from an array or a sequence of ``[3]`` / None entries (None -> NaN row)."""
    if isinstance(soft, np.ndarray) and soft.dtype != object and soft.ndim == 2:
        s = soft.astype(np.float64)
    elif hasattr(soft, "detach"):
        s = _np(soft)
    else:
        rows = []
        for r in list(soft):
            if r is None or (isinstance(r, float) and math.isnan(r)):
                rows.append([NAN, NAN, NAN])
            else:
                rows.append([float(v) for v in r])
        s = np.asarray(rows, dtype=np.float64).reshape(-1, 3)
    if s.shape != (n, 3):
        raise ValueError(f"soft must be [N,3] with N={n}, got {s.shape}")
    return s


def binary_metrics(y_true: Any, prob: Any, threshold: float = 0.5, n_bins: int = 15) -> dict[str, Any]:
    """Binary head metrics (e.g. ROP vs no ROP): ``n, n_pos, auc, sens, spec, threshold, ece``."""
    y = _labels(y_true).ravel()
    s = _np(prob).ravel()
    keep = ((y == 0) | (y == 1)) & np.isfinite(s)
    y, s = y[keep], s[keep]
    ss = sens_spec_at_threshold(y, s, threshold)
    return {
        "n": int(y.size),
        "n_pos": int((y == 1).sum()),
        "auc": auc(y, s),
        "sens": ss["sensitivity"],
        "spec": ss["specificity"],
        "threshold": float(threshold),
        "ece": ece_binary(y, s, n_bins)["ece"] if y.size else NAN,
    }


def ordinal_metrics(probs: Any, labels: Any) -> dict[str, Any]:
    """Ordinal head metrics (e.g. stage 0..3): ``n, accuracy, qwk, macro_auc_ovr, confusion_matrix``."""
    p, y = _probs_labels(probs, labels)
    k = p.shape[1]
    pred = p.argmax(axis=1) if len(p) else np.zeros(0, dtype=np.int64)
    return {
        "n": int(y.size),
        "accuracy": float((pred == y).mean()) if y.size else NAN,
        "qwk": quadratic_weighted_kappa(y, pred, n_classes=k),
        "macro_auc_ovr": macro_auc_ovr(p, y),
        "confusion_matrix": confusion_matrix(y, pred, labels=tuple(range(k))).tolist(),
    }


def json_safe(obj: Any) -> Any:
    """Recursively convert numpy types to Python and NaN / inf to ``None`` so the result is strict JSON."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    return obj
