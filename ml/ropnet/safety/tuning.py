"""Threshold tuning and policy evaluation for the safety layer (CLAUDE.md B5.6; RQ5).

Every number returned here is computed from the data passed in -- nothing is hard-coded or invented.

Quality thresholds (:func:`tune_quality_thresholds`)
    For each failure type with enough hand-marked examples, the threshold on its score that maximises balanced
    accuracy (equivalently Youden J = sensitivity + specificity - 1 = 2 x balanced accuracy - 1) between the
    images marked with that failure and the images marked ``good``. Candidates are the midpoints between
    consecutive distinct observed scores plus one value beyond each end. Optionally each rule may reject at most
    ``1 - min_specificity`` of the good images. Ties: highest sensitivity, then the middle candidate.

Policy thresholds (:func:`tune_policy`, validation data only)
    1. ``t_plus`` / ``v_urg``: joint grid search; among pairs with plus sensitivity of the urgent rule
       (``P(plus) >= t_plus or VSI >= v_urg``) >= ``target_plus_sensitivity`` choose the lowest urgent-referral
       rate (ties: higher sensitivity, then larger thresholds).
    2. ``t_review``: the largest threshold on ``P(preplus) + P(plus)`` such that urgent-or-review catches
       >= ``target_review_sensitivity`` of pre-plus-or-worse images (lowest referral rate).
    3. ``tau_conf``: grid search maximising top-label accuracy of kept cases (``max prob >= tau_conf``) subject to
       coverage >= ``min_coverage`` (ties: smaller ``tau_conf``).
    4. ``t_bleed``: Youden-optimal threshold on ``bleeding_prob`` when bleeding labels and probabilities exist
       (or the largest threshold reaching ``target_bleed_sensitivity`` when given).
    5. end-to-end check: with the B5.6 rule order (quality, OOD and confidence gates first), at least
       ``target_plus_sensitivity`` of gradable validation plus images (not RETAKE) must end in REFER_URGENT,
       REFER_REVIEW or NOT_SURE; otherwise ``t_plus`` / ``v_urg`` are lowered jointly until it holds.
    6. ``t_rop`` (ROP-signs rule): the largest threshold on ``rop_prob`` such that at least ``target_rop_sensitivity``
       of gradable validation images with ROP (``rop_label == 1``) end in REFER_URGENT, REFER_REVIEW or NOT_SURE with
       the full rule order (lowest extra referral of images without ROP). Since 2026-10-29 a not-confident image
       whose ROP rule fires is REFER_REVIEW instead of NOT_SURE; both count as sent onward, so this step (and the
       ROP-off check in step 5) chooses the same thresholds as before -- only the NOT_SURE / REFER_REVIEW split
       changes (coverage and kept error count confident plus outputs only; see :func:`evaluate_policy`).
    A threshold whose data are missing (e.g. no plus cases) keeps its base value and the step says why.

Policy evaluation (:func:`evaluate_policy`)
    Coverage, referral rate, error rate among kept cases, serious-error rate (pre-plus/plus sent to
    NO_REFERRAL), plus sensitivity, decision counts and ECE -- overall and per dataset when a ``dataset`` column
    exists.

Validation frame columns: ``p_normal, p_preplus, p_plus`` (calibrated probabilities, required), ``plus_label``
(0/1/2, -1 missing; required for tuning), optional ``vsi``, ``bleeding_prob``, ``bleeding_label``, ``quality_ok``,
``ood_flag``, ``dataset``, ``split``.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ropnet.eval.metrics import ece as _ece
from ropnet.eval.metrics import json_safe
from ropnet.safety import policy as _policy
from ropnet.safety.quality import (
    DEFAULT_THRESHOLDS,
    QUALITY_LABELS,
    REASON_ORDER,
    quality_check_scores,
    validate_thresholds,
)

__all__ = [
    "PROB_COLUMNS",
    "QUALITY_RULES",
    "best_threshold",
    "binary_counts",
    "decisions_for_frame",
    "evaluate_policy",
    "evaluate_quality_rules",
    "tune_policy",
    "tune_quality_modes",
    "tune_quality_thresholds",
]

NAN = float("nan")
PROB_COLUMNS: tuple[str, str, str] = ("p_normal", "p_preplus", "p_plus")
KEPT_CODES: tuple[str, ...] = ("REFER_URGENT", "REFER_REVIEW", "NO_REFERRAL")
REFERRED_CODES: tuple[str, ...] = ("REFER_URGENT", "REFER_REVIEW")
SENT_ONWARD_CODES: tuple[str, ...] = ("REFER_URGENT", "REFER_REVIEW", "NOT_SURE")
ROP_RULE_OFF = 2.0  # a t_rop above any probability: the ROP-signs rule never fires

#: failure label -> (score column, rule direction, threshold key). "below": flag if score < t; "above": score > t.
QUALITY_RULES: dict[str, tuple[str, str, str]] = {
    "blurry": ("blur", "below", "blur_min"),
    "dark": ("brightness", "below", "brightness_min"),
    "bright": ("brightness", "above", "brightness_max"),
    "glare": ("glare", "above", "glare_max"),
    "no_fundus": ("fov_fraction", "below", "fov_fraction_min"),
}
QUALITY_RULES_KEYS: tuple[str, ...] = tuple(v[2] for v in QUALITY_RULES.values())


# ----------------------------------------------------------------------------------------------- binary metrics
def binary_counts(y_true: Any, y_pred: Any) -> dict[str, Any]:
    """Confusion counts and rates of a binary decision (positive = 1/True).

    ``confusion = [[tn, fp], [fn, tp]]`` (rows: true negative / positive; columns: predicted negative / positive).
    Rates with an empty denominator are NaN; balanced accuracy = (sensitivity + specificity) / 2.
    """
    y = np.asarray(y_true, dtype=bool).ravel()
    p = np.asarray(y_pred, dtype=bool).ravel()
    if y.shape != p.shape:
        raise ValueError("binary_counts: y_true and y_pred differ in length")
    tp, fn = int((y & p).sum()), int((y & ~p).sum())
    tn, fp = int((~y & ~p).sum()), int((~y & p).sum())
    sens = tp / (tp + fn) if tp + fn else NAN
    spec = tn / (tn + fp) if tn + fp else NAN
    ba = (sens + spec) / 2.0 if not (math.isnan(sens) or math.isnan(spec)) else NAN
    n = tp + tn + fp + fn
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn, "n": n, "n_pos": tp + fn, "n_neg": tn + fp,
        "sensitivity": sens, "specificity": spec, "balanced_accuracy": ba,
        "youden": sens + spec - 1.0 if not math.isnan(ba) else NAN,
        "accuracy": (tp + tn) / n if n else NAN,
        "confusion": [[tn, fp], [fn, tp]],
    }


def _flag(scores: np.ndarray, t: Any, direction: str) -> np.ndarray:
    if direction == "below":
        return scores < t
    if direction == "above":
        return scores > t
    raise ValueError(f"direction must be 'below' or 'above', got {direction!r}")


def best_threshold(scores: Any, positive: Any, direction: str, objective: str = "balanced_accuracy",
                   min_specificity: float | None = None) -> dict[str, Any]:
    """Threshold on ``scores`` that best separates ``positive`` (True) from negative rows.

    Args:
        scores: score per row (non-finite rows are dropped).
        positive: bool per row.
        direction: ``"below"`` (flag ``score < t``) or ``"above"`` (flag ``score > t``).
        objective: ``"balanced_accuracy"`` or ``"youden"`` (same argmax).
        min_specificity: optional constraint -- at most ``1 - min_specificity`` of negatives may be flagged.

    Returns:
        ``{"threshold", "balanced_accuracy", "youden", "sensitivity", "specificity", "n_pos", "n_neg",
        "n_candidates"}``. Raises ``ValueError`` without both classes.
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(positive, dtype=bool).ravel()
    keep = np.isfinite(s)
    s, y = s[keep], y[keep]
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("best_threshold needs positive and negative rows")
    if objective not in ("balanced_accuracy", "youden"):
        raise ValueError(f"objective must be 'balanced_accuracy' or 'youden', got {objective!r}")
    u = np.unique(s)
    span = float(u[-1] - u[0])
    eps = max(1e-6, 0.01 * span)
    cands = np.concatenate([[u[0] - eps], (u[:-1] + u[1:]) / 2.0, [u[-1] + eps]])
    flags = _flag(s[None, :], cands[:, None], direction)  # [C, n]
    sens = (flags & y[None, :]).sum(axis=1) / n_pos
    spec = (~flags & ~y[None, :]).sum(axis=1) / n_neg
    obj = (sens + spec) / 2.0 if objective == "balanced_accuracy" else sens + spec - 1.0
    if min_specificity is not None:
        obj = np.where(spec >= float(min_specificity) - 1e-12, obj, -np.inf)
    best = float(obj.max())
    tied = np.flatnonzero(obj >= best - 1e-12)
    tied = tied[sens[tied] >= sens[tied].max() - 1e-12]
    i = int(tied[len(tied) // 2])
    return {
        "threshold": float(cands[i]),
        "balanced_accuracy": float((sens[i] + spec[i]) / 2.0),
        "youden": float(sens[i] + spec[i] - 1.0),
        "sensitivity": float(sens[i]),
        "specificity": float(spec[i]),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_candidates": int(len(cands)),
    }


# ----------------------------------------------------------------------------------------------- quality tuning
def _merge_marks(scores_df: pd.DataFrame, marks: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    if "image_id" not in marks.columns or "label" not in marks.columns:
        raise ValueError("marks need columns image_id, label")
    m = marks[["image_id", "label"]].copy()
    m["label"] = m["label"].astype(str).str.strip().str.lower()
    bad = sorted(set(m["label"]) - set(QUALITY_LABELS))
    if bad:
        raise ValueError(f"unknown quality labels {bad}; allowed {QUALITY_LABELS}")
    if m["image_id"].duplicated().any():
        raise ValueError("marks contain duplicate image_id rows")
    need = {"image_id", "blur", "brightness", "glare", "fov_fraction"}
    missing_cols = need - set(scores_df.columns)
    if missing_cols:
        raise ValueError(f"scores_df is missing columns {sorted(missing_cols)}")
    merged = m.merge(scores_df, on="image_id", how="left")
    missing = merged.loc[merged["blur"].isna(), "image_id"].astype(str).tolist()
    merged = merged.loc[merged["blur"].notna()].reset_index(drop=True)
    if "fov_found" not in merged.columns:
        merged["fov_found"] = merged["fov_fraction"] > 0
    return merged, missing


def evaluate_quality_rules(merged: pd.DataFrame, thresholds: Mapping[str, Any]) -> dict[str, Any]:
    """Apply the full rule set to marked rows (``label`` + score columns).

    Returns ``{"binary": binary_counts(marked bad, rules fail), "confusion": {"labels", "predicted", "matrix"},
    "per_image": [{"image_id", "label", "ok", "codes"}]}`` where the confusion matrix counts true label (rows,
    :data:`QUALITY_LABELS`) against the primary failure code (columns: ``pass`` + :data:`REASON_ORDER`).
    """
    th = validate_thresholds(thresholds)
    cols = ["pass", *REASON_ORDER]
    mat = np.zeros((len(QUALITY_LABELS), len(cols)), dtype=np.int64)
    per_image: list[dict[str, Any]] = []
    y_bad, p_bad = [], []
    for r in merged.to_dict("records"):
        res = quality_check_scores(r, th)
        primary = res["codes"][0] if res["codes"] else "pass"
        mat[QUALITY_LABELS.index(r["label"]), cols.index(primary)] += 1
        y_bad.append(r["label"] != "good")
        p_bad.append(not res["ok"])
        per_image.append({"image_id": r["image_id"], "label": r["label"], "ok": res["ok"], "codes": res["codes"]})
    return {
        "binary": binary_counts(y_bad, p_bad),
        "confusion": {"labels": list(QUALITY_LABELS), "predicted": cols, "matrix": mat.tolist()},
        "per_image": per_image,
    }


def tune_quality_thresholds(scores_df: pd.DataFrame, marks: pd.DataFrame,
                            base_thresholds: Mapping[str, Any] | None = None, min_positives: int = 3,
                            objective: str = "balanced_accuracy", min_specificity: float | None = None,
                            negative_label: str = "good") -> dict[str, Any]:
    """Tune the quality-rule thresholds on hand-marked images.

    Args:
        scores_df: one row per image with ``image_id, blur, brightness, glare, fov_fraction`` (and optionally
            ``fov_found``), from :func:`ropnet.safety.quality.quality_scores`.
        marks: ``image_id, label`` with labels in :data:`QUALITY_LABELS` (``good, blurry, dark, bright, glare,
            no_fundus``).
        base_thresholds: thresholds kept for failure types that cannot be tuned (default: provisional defaults).
        min_positives: a failure type needs at least this many marked images to be tuned.
        objective: ``"balanced_accuracy"`` or ``"youden"`` (identical thresholds).
        min_specificity: optional per-rule cap on rejected good images (``None`` = pure balanced accuracy).
        negative_label: the label of acceptable images.

    Returns:
        ``{"thresholds", "per_reason", "overall", "overall_base", "confusion", "confusion_base", "per_image",
        "n_marked", "n_scored", "missing_scores", "label_counts", "objective", "min_positives",
        "min_specificity"}`` (JSON-safe; NaN -> null).
    """
    base = validate_thresholds(base_thresholds if base_thresholds is not None else DEFAULT_THRESHOLDS)
    merged, missing = _merge_marks(scores_df, marks)
    thresholds = dict(base)
    per_reason: dict[str, Any] = {}
    neg = (merged["label"] == negative_label).to_numpy()
    for reason, (col, direction, key) in QUALITY_RULES.items():
        pos = (merged["label"] == reason).to_numpy()
        n_pos, n_neg = int(pos.sum()), int(neg.sum())
        sel = pos | neg
        info: dict[str, Any] = {"score": col, "direction": direction, "key": key, "n_pos": n_pos, "n_neg": n_neg,
                                "base_threshold": base[key]}
        s = merged[col].to_numpy(dtype=np.float64)
        if n_pos >= max(1, int(min_positives)) and n_neg > 0:
            best = best_threshold(s[sel], pos[sel], direction, objective, min_specificity)
            if best["balanced_accuracy"] > 0.5 + 1e-12:
                thresholds[key] = best["threshold"]
                info.update(status="tuned", threshold=best["threshold"], metrics=best)
            else:
                info.update(status="default_kept", threshold=base[key], metrics=best,
                            note=(f"score '{col}' did not separate '{reason}' from '{negative_label}' images "
                                  f"(best balanced accuracy {best['balanced_accuracy']:.3f})"))
        else:
            info.update(status="default_kept", threshold=base[key],
                        note=f"only {n_pos} image(s) marked '{reason}' (fewer than {min_positives})")
        if n_pos > 0 and n_neg > 0:
            info["metrics_at_threshold"] = binary_counts(pos[sel], _flag(s[sel], info["threshold"], direction))
        per_reason[reason] = info
    final = validate_thresholds(thresholds)
    ev = evaluate_quality_rules(merged, final)
    ev_base = evaluate_quality_rules(merged, base)
    return json_safe({
        "thresholds": {k: final[k] for k in QUALITY_RULES_KEYS},
        "per_reason": per_reason,
        "overall": ev["binary"],
        "overall_base": ev_base["binary"],
        "confusion": ev["confusion"],
        "confusion_base": ev_base["confusion"],
        "per_image": ev["per_image"],
        "n_marked": int(len(marks)),
        "n_scored": int(len(merged)),
        "missing_scores": missing,
        "label_counts": {k: int(v) for k, v in merged["label"].value_counts().sort_index().items()},
        "objective": objective,
        "min_positives": int(min_positives),
        "min_specificity": min_specificity,
    })



def tune_quality_modes(scores_df: pd.DataFrame, marks: pd.DataFrame,
                       base_thresholds: Mapping[str, Any] | None = None, *,
                       glare_modes: Sequence[str] = ("any", "white"), brightness_modes: Sequence[str] = ("l", "v"),
                       blur_modes: Sequence[str] = ("raw", "normalized"),
                       min_mode_gain: float = 0.02, **kwargs: Any) -> dict[str, Any]:
    """Run :func:`tune_quality_thresholds` for each glare / brightness score definition and pick the best.

    ``scores_df`` must carry ``glare_any, glare_white, brightness_l, brightness_v``. The first combination
    (contract default: ``glare_mode="any"``, ``brightness_mode="l"``) is kept unless another combination improves
    the overall balanced accuracy on the marked images by more than ``min_mode_gain``.

    Returns ``{"selected": {"glare_mode", "brightness_mode"}, "result": <tuning result>, "candidates": [...]}``.
    """
    base = validate_thresholds(base_thresholds if base_thresholds is not None else DEFAULT_THRESHOLDS)
    candidates: list[dict[str, Any]] = []
    if "blur_raw" not in scores_df.columns:
        blur_modes = ("raw",)
    for blm in blur_modes:
        for gm in glare_modes:
            for bm in brightness_modes:
                df = scores_df.copy()
                df["glare"] = df[f"glare_{gm}"]
                df["brightness"] = df[f"brightness_{bm}"]
                if f"blur_{blm}" in df.columns:
                    df["blur"] = df[f"blur_{blm}"]
                res = tune_quality_thresholds(df, marks, {**base, "glare_mode": gm, "brightness_mode": bm,
                                                          "blur_mode": blm}, **kwargs)
                ba = res["overall"]["balanced_accuracy"]
                candidates.append({"glare_mode": gm, "brightness_mode": bm, "blur_mode": blm,
                                   "balanced_accuracy": ba, "result": res})
    def _ba(c: Mapping[str, Any]) -> float:
        return -math.inf if c["balanced_accuracy"] is None else float(c["balanced_accuracy"])

    default = candidates[0]
    best = default
    for c in candidates[1:]:
        if _ba(c) > _ba(default) + min_mode_gain and _ba(c) > _ba(best):
            best = c
    return {
        "selected": {"glare_mode": best["glare_mode"], "brightness_mode": best["brightness_mode"],
                     "blur_mode": best["blur_mode"]},
        "result": best["result"],
        "candidates": [{k: c[k] for k in ("glare_mode", "brightness_mode", "blur_mode", "balanced_accuracy")}
                       for c in candidates],
        "min_mode_gain": float(min_mode_gain),
    }


# ----------------------------------------------------------------------------------------------- policy helpers
def _probs(df: pd.DataFrame) -> np.ndarray:
    missing = [c for c in PROB_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"frame is missing probability columns {missing}")
    return df[list(PROB_COLUMNS)].to_numpy(dtype=np.float64)


def _vsi(df: pd.DataFrame, p: np.ndarray) -> np.ndarray:
    computed = 1.0 + 4.0 * (p[:, 1] + 2.0 * p[:, 2])
    if "vsi" in df.columns:
        v = pd.to_numeric(df["vsi"], errors="coerce").to_numpy(dtype=np.float64)
        return np.where(np.isfinite(v), v, computed)
    return computed


def _labels(df: pd.DataFrame, col: str = "plus_label") -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), -1, dtype=np.int64)
    v = pd.to_numeric(df[col], errors="coerce").fillna(-1).to_numpy()
    return v.astype(np.int64)


def _opt_col(df: pd.DataFrame, col: str) -> list[Any]:
    if col not in df.columns:
        return [None] * len(df)
    out: list[Any] = []
    for v in df[col].tolist():
        if v is None or (isinstance(v, float) and math.isnan(v)):
            out.append(None)
        else:
            out.append(v)
    return out


def decisions_for_frame(df: pd.DataFrame, th: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Run :func:`ropnet.safety.policy.decide` on every row (optional ``quality_ok``, ``ood_flag``,
    ``bleeding_prob`` columns are honoured; absent = check not run)."""
    p = _probs(df)
    v = _vsi(df, p)
    q = _opt_col(df, "quality_ok")
    o = _opt_col(df, "ood_flag")
    b = _opt_col(df, "bleeding_prob")
    r = _opt_col(df, "rop_prob")
    t = _policy.validate_policy(th)
    out = []
    for i in range(len(df)):
        quality = None if q[i] is None else {"ok": bool(q[i]), "reasons": []}
        ood = None if o[i] is None else {"flag": bool(o[i])}
        bp = None if b[i] is None else float(b[i])
        rp = None if r[i] is None else float(r[i])
        out.append(_policy.decide(quality, ood, p[i].tolist(), float(v[i]), bp, t, rop_prob=rp))
    return out


def _candidates(values: np.ndarray, max_n: int) -> np.ndarray:
    """Observed distinct values (thinned to ``max_n`` quantiles) plus one value just above the maximum."""
    u = np.unique(values[np.isfinite(values)])
    if u.size == 0:
        return np.array([], dtype=np.float64)
    if u.size > max_n:
        u = np.unique(np.quantile(u, np.linspace(0.0, 1.0, max_n), method="nearest"))
    return np.concatenate([u, [np.nextafter(u[-1], np.inf)]])


def _rate(mask: np.ndarray, sel: np.ndarray | None = None) -> float:
    m = mask if sel is None else mask[sel]
    return float(m.mean()) if m.size else NAN


def _group_metrics(df: pd.DataFrame, codes: np.ndarray, n_bins: int, tau_conf: float = 0.0) -> dict[str, Any]:
    p = _probs(df)
    y = _labels(df)
    n = len(df)
    # kept = an automatic plus decision: a referral / no-referral code AND a confident plus output. Not-confident
    # images sent to REFER_REVIEW by the ROP-signs rule are counted separately (their plus label is not decided).
    decided = np.isin(codes, KEPT_CODES)
    confident = p.max(axis=1) >= float(tau_conf)
    kept = decided & confident
    lab = (y >= 0) & (y <= 2)
    pred = p.argmax(axis=1)
    kl = kept & lab
    pp = lab & (y >= 1)
    plus = lab & (y == 2)
    serious = pp & (codes == "NO_REFERRAL")
    rop_lab = df["rop_label"].to_numpy() if "rop_label" in df.columns else np.full(n, -1)
    rop_pos, rop_neg = rop_lab == 1, rop_lab == 0
    out: dict[str, Any] = {
        "n": int(n),
        "n_labeled": int(lab.sum()),
        "decision_counts": _policy.decisions_summary(codes.tolist()),
        "coverage": _rate(kept),
        "rop_review_plus_uncertain_rate": _rate(decided & ~confident),
        "referral_rate": _rate(np.isin(codes, REFERRED_CODES)),
        "urgent_rate": _rate(codes == "REFER_URGENT"),
        "not_sure_rate": _rate(codes == "NOT_SURE"),
        "retake_rate": _rate(codes == "RETAKE"),
        "refer_or_not_sure_rate": _rate(np.isin(codes, SENT_ONWARD_CODES)),
        "n_kept_labeled": int(kl.sum()),
        "kept_error_rate": _rate(pred != y, kl),
        "kept_accuracy": _rate(pred == y, kl),
        "error_rate_all": _rate(pred != y, lab),
        "n_preplus_or_plus": int(pp.sum()),
        "serious_errors": int(serious.sum()),
        "serious_error_rate": _rate(codes == "NO_REFERRAL", pp),
        "n_plus": int(plus.sum()),
        "plus_sensitivity_urgent": _rate(codes == "REFER_URGENT", plus),
        "plus_sent_onward": _rate(np.isin(codes, SENT_ONWARD_CODES), plus),
        "preplus_or_worse_sent_onward": _rate(np.isin(codes, SENT_ONWARD_CODES), pp),
        # A RETAKE is not a final decision (the photo is retaken and re-analysed), so the policy's sensitivity target
        # is defined on gradable photos: plus images that end in a "refer" decision (urgent / review / not sure).
        "plus_retake_rate": _rate(codes == "RETAKE", plus),
        "n_plus_gradable": int((plus & (codes != "RETAKE")).sum()),
        "plus_referred_gradable": _rate(np.isin(codes, SENT_ONWARD_CODES), plus & (codes != "RETAKE")),
        "preplus_or_worse_referred_gradable": _rate(np.isin(codes, SENT_ONWARD_CODES), pp & (codes != "RETAKE")),
        # ROP-signs rule: images labelled ROP (any stage) / no ROP that end in a "refer" decision (gradable only)
        "n_rop": int(rop_pos.sum()),
        "rop_referred_gradable": _rate(np.isin(codes, SENT_ONWARD_CODES), rop_pos & (codes != "RETAKE")),
        "n_no_rop": int(rop_neg.sum()),
        "no_rop_sent_onward_gradable": _rate(np.isin(codes, SENT_ONWARD_CODES), rop_neg & (codes != "RETAKE")),
        "ece": NAN,
        "ece_kept": NAN,
        "ece_bins": n_bins,
    }
    if lab.any():
        out["ece"] = _ece(p[lab], y[lab], n_bins)["ece"]
    if kl.any():
        out["ece_kept"] = _ece(p[kl], y[kl], n_bins)["ece"]
    return out


def evaluate_policy(df: pd.DataFrame, th: Mapping[str, Any], n_bins: int = 15,
                    dataset_col: str = "dataset") -> dict[str, Any]:
    """Operating point of the policy ``th`` on ``df`` (all numbers computed from ``df``).

    Metrics (per group):

    - ``coverage``: share of images with an automatic plus decision (REFER_URGENT, REFER_REVIEW or NO_REFERRAL with
      a confident plus output, max prob >= ``tau_conf``); ``rop_review_plus_uncertain_rate``: share sent to a
      referral by the ROP-signs rule although the plus output was not confident (not counted as kept);
    - ``referral_rate`` (urgent + review), ``urgent_rate``, ``not_sure_rate``, ``retake_rate``,
      ``refer_or_not_sure_rate``;
    - ``kept_error_rate``: top-label error (argmax of the probabilities != ``plus_label``) among kept labelled
      images; ``error_rate_all``: the same over all labelled images (for comparison);
    - ``serious_error_rate``: share of pre-plus/plus images sent to NO_REFERRAL (``serious_errors`` = count);
    - ``plus_sensitivity_urgent``, ``plus_sent_onward``, ``preplus_or_worse_sent_onward``;
    - ``ece`` (15-bin top-label ECE over labelled images) and ``ece_kept``.

    Returns ``{"overall": {...}, "per_dataset": {name: {...}}}`` (``per_dataset`` empty without ``dataset_col``),
    JSON-safe.
    """
    decisions = decisions_for_frame(df, th)
    codes = np.array([d["code"] for d in decisions], dtype=object)
    tau = float(_policy.validate_policy(th)["tau_conf"])
    out: dict[str, Any] = {"overall": _group_metrics(df, codes, n_bins, tau), "per_dataset": {}}
    if dataset_col in df.columns:
        ds = df[dataset_col].astype(str).to_numpy()
        for name in sorted(set(ds)):
            sel = ds == name
            out["per_dataset"][name] = _group_metrics(df.loc[sel], codes[sel], n_bins, tau)
    return json_safe(out)


# ----------------------------------------------------------------------------------------------- policy tuning
def tune_policy(val_df: pd.DataFrame, target_plus_sensitivity: float = 0.95, min_coverage: float = 0.8,
                target_review_sensitivity: float = 0.90, target_bleed_sensitivity: float | None = None,
                base: Mapping[str, Any] | None = None, max_candidates: int = 120,
                tuned_on: str | None = None, target_rop_sensitivity: float = 0.95) -> dict[str, Any]:
    """Choose ``t_plus, v_urg, t_review, tau_conf, t_bleed, t_rop`` on validation data (see module docstring).

    Raises ``ValueError`` when a ``split`` column contains anything other than ``"val"`` (thresholds are set on
    validation data only).

    Returns ``{"thresholds": policy.json dict, "operating_point": evaluate_policy(val_df, thresholds),
    "steps": {step: details}}`` (JSON-safe).
    """
    if "split" in val_df.columns:
        bad = sorted(set(val_df["split"].astype(str)) - {"val"})
        if bad:
            raise ValueError(f"tune_policy must only see validation rows; found split values {bad}")
    th = _policy.validate_policy(base or {})
    p = _probs(val_df)
    finite = np.isfinite(p).all(axis=1)
    df = val_df.loc[finite].reset_index(drop=True)
    p = p[finite]
    y = _labels(df)
    v = _vsi(df, p)
    lab = (y >= 0) & (y <= 2)
    steps: dict[str, Any] = {}
    n = len(df)

    # 1. urgent rule ---------------------------------------------------------------------------------------
    plus = lab & (y == 2)
    urgent = (p[:, 2] >= th["t_plus"]) | (v >= th["v_urg"])
    if plus.sum() == 0 or n == 0:
        steps["urgent"] = {"status": "not_tuned", "note": "no plus cases in the validation data",
                           "t_plus": th["t_plus"], "v_urg": th["v_urg"]}
    else:
        a_c = _candidates(p[:, 2], max_candidates)
        b_c = _candidates(v, max_candidates)
        flag_b = v[None, :] >= b_c[:, None]  # [B, n]
        best: tuple[float, float, float, float] | None = None
        for a in a_c:
            fa = p[:, 2] >= a
            u = fa[None, :] | flag_b  # [B, n]
            sens = u[:, plus].mean(axis=1)
            rate = u.mean(axis=1)
            ok = sens >= target_plus_sensitivity - 1e-12
            for j in np.flatnonzero(ok):
                key = (float(rate[j]), -float(sens[j]), -float(a), -float(b_c[j]))
                if best is None or key < best:
                    best = key
        assert best is not None  # a = min(p_plus) flags everything, so the target is always reachable
        th["t_plus"], th["v_urg"] = -best[2], -best[3]
        urgent = (p[:, 2] >= th["t_plus"]) | (v >= th["v_urg"])
        steps["urgent"] = {"status": "tuned", "t_plus": th["t_plus"], "v_urg": th["v_urg"],
                           "plus_sensitivity": float(urgent[plus].mean()), "urgent_rate": float(urgent.mean()),
                           "n_plus": int(plus.sum()), "n": int(n), "target": float(target_plus_sensitivity),
                           "n_candidates": [int(len(a_c)), int(len(b_c))]}

    # 2. review rule ---------------------------------------------------------------------------------------
    pp = lab & (y >= 1)
    s_rev = p[:, 1] + p[:, 2]
    if pp.sum() == 0:
        steps["review"] = {"status": "not_tuned", "note": "no pre-plus or plus cases in the validation data",
                           "t_review": th["t_review"]}
    else:
        chosen = None
        for t in _candidates(s_rev, max_candidates)[::-1]:  # largest first = lowest referral rate
            referred = urgent | (s_rev >= t)
            if referred[pp].mean() >= target_review_sensitivity - 1e-12:
                chosen = float(t)
                break
        assert chosen is not None  # t = min(s_rev) refers everything
        th["t_review"] = chosen
        referred = urgent | (s_rev >= chosen)
        steps["review"] = {"status": "tuned", "t_review": chosen,
                           "preplus_or_worse_sensitivity": float(referred[pp].mean()),
                           "referral_rate": float(referred.mean()), "n_preplus_or_plus": int(pp.sum()),
                           "target": float(target_review_sensitivity)}

    # 3. confidence gate -----------------------------------------------------------------------------------
    maxp = p.max(axis=1)
    pred = p.argmax(axis=1)
    if lab.sum() == 0:
        steps["confidence"] = {"status": "not_tuned", "note": "no plus-status labels in the validation data",
                               "tau_conf": th["tau_conf"]}
    else:
        ml, correct = maxp[lab], (pred == y)[lab]
        best_c: tuple[float, float] | None = None
        for t in np.concatenate([[0.0], _candidates(ml, max_candidates)[:-1]]):
            kept = ml >= t
            cov = float(kept.mean())
            if cov < min_coverage - 1e-12 or not kept.any():
                continue
            acc = float(correct[kept].mean())
            if best_c is None or (acc, -t) > (best_c[0], -best_c[1]):
                best_c = (acc, float(t))
        assert best_c is not None  # tau = 0 keeps everything
        th["tau_conf"] = best_c[1]
        kept = ml >= th["tau_conf"]
        steps["confidence"] = {"status": "tuned", "tau_conf": th["tau_conf"], "kept_accuracy": best_c[0],
                               "coverage": float(kept.mean()), "accuracy_all": float(correct.mean()),
                               "min_coverage": float(min_coverage), "n_labeled": int(lab.sum())}

    # 4. bleeding ------------------------------------------------------------------------------------------
    if "bleeding_prob" in df.columns and "bleeding_label" in df.columns:
        bp = pd.to_numeric(df["bleeding_prob"], errors="coerce").to_numpy(dtype=np.float64)
        bl = _labels(df, "bleeding_label")
        sel = np.isfinite(bp) & ((bl == 0) | (bl == 1))
        if sel.any() and len(np.unique(bl[sel])) == 2:
            if target_bleed_sensitivity is None:
                r = best_threshold(bp[sel], bl[sel] == 1, "above", "youden")
                th["t_bleed"] = r["threshold"]
                steps["bleeding"] = {"status": "tuned", "method": "youden", **r}
            else:
                chosen_b = None
                for t in _candidates(bp[sel], max_candidates)[::-1]:
                    if ((bp[sel] >= t) & (bl[sel] == 1)).sum() / max(int((bl[sel] == 1).sum()), 1) \
                            >= target_bleed_sensitivity - 1e-12:
                        chosen_b = float(t)
                        break
                assert chosen_b is not None
                th["t_bleed"] = chosen_b
                steps["bleeding"] = {"status": "tuned", "method": "target_sensitivity", "t_bleed": chosen_b,
                                     "target": float(target_bleed_sensitivity)}
        else:
            steps["bleeding"] = {"status": "not_tuned", "t_bleed": th["t_bleed"],
                                 "note": "bleeding labels/probabilities lack both classes"}
    else:
        steps["bleeding"] = {"status": "not_tuned", "t_bleed": th["t_bleed"],
                             "note": "no bleeding probabilities/labels (probe unavailable or folded into OOD)"}

    # 5. end-to-end check (rule order of B5.6) -----------------------------------------------------------------
    # Steps 1-3 tune each rule on its own; in the deployed policy the quality, OOD and confidence gates fire first.
    # The target is enforced on the full decide() output: among gradable validation plus images (not RETAKE), at
    # least `target_plus_sensitivity` must end in a "refer" decision (REFER_URGENT / REFER_REVIEW / NOT_SURE). If
    # not, t_plus / v_urg are lowered jointly (smallest increase in the overall refer-or-not-sure rate).
    # The ROP-signs rule is switched off here (t_rop above any probability) so the plus rules meet their target on
    # their own; t_rop is tuned afterwards in step 6.
    def _e2e(t_plus: float, v_urg: float) -> tuple[float, float, float]:
        trial = dict(th, t_plus=float(t_plus), v_urg=float(v_urg), t_rop=ROP_RULE_OFF)
        c = np.array([d["code"] for d in decisions_for_frame(df, trial)], dtype=object)
        grad_plus = plus & (c != "RETAKE")
        sens = float(np.isin(c[grad_plus], SENT_ONWARD_CODES).mean()) if grad_plus.any() else float("nan")
        return sens, float(np.isin(c, SENT_ONWARD_CODES).mean()), float((c[grad_plus] == "REFER_URGENT").mean())             if grad_plus.any() else float("nan")

    if plus.sum() and n:
        sens0, rate0, urg0 = _e2e(th["t_plus"], th["v_urg"])
        adjusted = False
        if np.isfinite(sens0) and sens0 < target_plus_sensitivity - 1e-12:
            best_e: tuple[float, float, float, float] | None = None
            for a in _candidates(p[:, 2], 40):
                for b in _candidates(v, 40):
                    if a > th["t_plus"] or b > th["v_urg"]:
                        continue  # only make the urgent rule more inclusive
                    s_, r_, _ = _e2e(a, b)
                    if s_ >= target_plus_sensitivity - 1e-12:
                        key = (r_, -s_, -float(a), -float(b))
                        if best_e is None or key < best_e:
                            best_e = key
            if best_e is not None:
                th["t_plus"], th["v_urg"] = -best_e[2], -best_e[3]
                adjusted = True
        sens1, rate1, urg1 = _e2e(th["t_plus"], th["v_urg"])
        steps["end_to_end"] = {"status": "adjusted" if adjusted else "target met without adjustment",
                               "definition": "gradable plus images (not RETAKE) ending in REFER_URGENT, REFER_REVIEW "
                                             "or NOT_SURE",
                               "plus_referred_gradable_before": sens0, "plus_referred_gradable": sens1,
                               "plus_urgent_gradable": urg1, "refer_or_not_sure_rate": rate1,
                               "target": float(target_plus_sensitivity), "t_plus": th["t_plus"], "v_urg": th["v_urg"]}
    else:
        steps["end_to_end"] = {"status": "not_checked", "note": "no plus cases in the validation data"}

    # 6. ROP-signs rule (t_rop), checked end to end with every other threshold fixed ---------------------------------
    rop_lab = df["rop_label"].to_numpy() if "rop_label" in df.columns else np.full(n, -1)
    has_rop_prob = "rop_prob" in df.columns and df["rop_prob"].notna().any()
    if has_rop_prob and (rop_lab == 1).any():
        rp = df["rop_prob"].to_numpy(dtype=float)

        def _rop_e2e(t_rop: float) -> tuple[float, float]:
            c = np.array([d["code"] for d in decisions_for_frame(df, dict(th, t_rop=float(t_rop)))], dtype=object)
            pos = (rop_lab == 1) & (c != "RETAKE")
            neg = (rop_lab == 0) & (c != "RETAKE")
            sens = float(np.isin(c[pos], SENT_ONWARD_CODES).mean()) if pos.any() else float("nan")
            fpr = float(np.isin(c[neg], SENT_ONWARD_CODES).mean()) if neg.any() else float("nan")
            return sens, fpr

        cands = sorted(set(_candidates(rp[np.isfinite(rp) & (rop_lab == 1)], max_candidates).tolist()), reverse=True)
        chosen = None
        for c_ in cands:  # largest threshold first: the first that reaches the target has the fewest extra referrals
            s_, f_ = _rop_e2e(c_)
            if np.isfinite(s_) and s_ >= target_rop_sensitivity - 1e-12:
                chosen = (float(c_), s_, f_)
                break
        if chosen is None:
            lowest = float(np.nanmin(rp))
            s_, f_ = _rop_e2e(lowest)
            chosen = (lowest, s_, f_)
            status = "target not reached; lowest threshold used"
        else:
            status = "tuned"
        th["t_rop"] = chosen[0]
        steps["rop_signs"] = {"status": status, "t_rop": chosen[0], "target": float(target_rop_sensitivity),
                              "definition": "gradable images with ROP (rop_label 1) ending in REFER_URGENT, REFER_REVIEW "
                                            "or NOT_SURE",
                              "rop_referred_gradable": chosen[1], "no_rop_sent_onward_gradable": chosen[2]}
    else:
        steps["rop_signs"] = {"status": "not_tuned", "t_rop": th["t_rop"],
                              "note": "no ROP-signs probabilities or ROP labels in the validation data"}

    th["target_plus_sensitivity"] = float(target_plus_sensitivity)
    th["target_rop_sensitivity"] = float(target_rop_sensitivity)
    th["tuned_on"] = tuned_on or f"validation data ({n} images)"
    th = _policy.validate_policy(th)
    return json_safe({
        "thresholds": {k: th[k] for k in _policy.POLICY_KEYS},
        "operating_point": evaluate_policy(df, th),
        "steps": steps,
        "settings": {"target_plus_sensitivity": target_plus_sensitivity, "min_coverage": min_coverage,
                     "target_review_sensitivity": target_review_sensitivity,
                     "target_bleed_sensitivity": target_bleed_sensitivity,
                     "target_rop_sensitivity": target_rop_sensitivity, "max_candidates": max_candidates},
    })
