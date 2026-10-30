"""Decision policy (CLAUDE.md B5.6; docs/INTERFACES.md section 5).

Rules, applied **in exactly this order** (the first matching rule decides the code)::

    quality fail                                  -> RETAKE (with the quality reasons)
    OOD flag                                      -> NOT_SURE ("unusual image, please refer")
    max prob < tau_conf and P(ROP signs) >= t_rop -> REFER_URGENT if the plus rules below fire, else REFER_REVIEW
                                                     (ROP reason + "plus status uncertain")
    max calibrated prob < tau_conf                -> NOT_SURE
    P(plus) >= t_plus or VSI >= v_urg             -> REFER_URGENT
    P(preplus)+P(plus) >= t_review                -> REFER_REVIEW
    P(ROP signs) >= t_rop                         -> REFER_REVIEW   (added 2026-10-29 at the project owner's request)
    bleeding_prob >= t_bleed                      -> REFER_REVIEW
    otherwise                                     -> NO_REFERRAL

The ROP-signs rule uses the severity model's ROP head (ridge / demarcation line present), so a baby with stage
1-3 ROP but no plus signs is sent for specialist review instead of "no referral". When the ROP head is not available
(``rop_prob`` is ``None``) the rule is skipped. When the plus output is not confident but the ROP head fired, the
image goes to REFER_REVIEW (ROP reason first, then a "plus status uncertain" note) instead of NOT_SURE (2026-10-29, at
the project owner's request): both send the baby onward, but REFER_REVIEW tells the specialist what the model saw.
If the urgent plus rules (``P(plus) >= t_plus`` or ``VSI >= v_urg``) also fire, the code is REFER_URGENT with their
reasons first, so an uncertain plus output never lowers the urgency. A bleeding reason is appended as in the other
referral decisions.

Thresholds come from ``policy.json`` (``tune_policy`` on validation data only). :data:`DEFAULT_POLICY` is
**provisional** (``tuned_on: "defaults — not tuned"``). A screening's summary decision is the highest-priority
decision among its images (:func:`worst_decision`): REFER_URGENT > REFER_REVIEW > NOT_SURE > RETAKE > NO_REFERRAL.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from ropnet.config import RELEASE

__all__ = [
    "DECISION_CODES",
    "DECISION_PRIORITY",
    "DEFAULT_POLICY",
    "NOT_TUNED",
    "POLICY_KEYS",
    "REASONS",
    "decide",
    "decisions_summary",
    "is_provisional",
    "load_policy",
    "probs_tuple",
    "save_policy",
    "validate_policy",
    "vsi_from_probs",
    "worst_decision",
]

DECISION_CODES: tuple[str, ...] = ("RETAKE", "NOT_SURE", "REFER_URGENT", "REFER_REVIEW", "NO_REFERRAL")

#: Higher = more serious; used for the screening summary decision.
DECISION_PRIORITY: dict[str, int] = {"REFER_URGENT": 4, "REFER_REVIEW": 3, "NOT_SURE": 2, "RETAKE": 1,
                                     "NO_REFERRAL": 0}

NOT_TUNED = "defaults — not tuned"

POLICY_KEYS: tuple[str, ...] = ("tau_conf", "t_plus", "v_urg", "t_review", "t_rop", "t_bleed",
                                "target_plus_sensitivity", "target_rop_sensitivity", "tuned_on")

#: PROVISIONAL thresholds (VSI = 1 + 4 (P(preplus) + 2 P(plus)) ranges 1-9).
DEFAULT_POLICY: dict[str, Any] = {
    "tau_conf": 0.5,
    "t_plus": 0.5,
    "v_urg": 7.0,
    "t_review": 0.5,
    "t_rop": 0.5,
    "t_bleed": 0.5,
    "target_plus_sensitivity": 0.95,
    "target_rop_sensitivity": 0.95,
    "tuned_on": NOT_TUNED,
}

#: Reasons shown to the health worker (wording: screening support, never a diagnosis).
REASONS: dict[str, str] = {
    "quality": "Photo quality too low — please retake",
    "ood": "Unusual image — please refer",
    "invalid": "Model output could not be read — please refer",
    "not_confident": "Model not confident — please refer",
    "plus_prob": "Probability of plus disease is high",
    "vsi_high": "Vascular severity score is high",
    "review": "Pre-plus or plus signs — specialist review advised",
    "rop": "Signs of ROP (ridge or demarcation line) — specialist review advised",
    "plus_uncertain": "Plus status uncertain — the specialist should also check the vessels",
    "bleeding": "Possible bleeding — specialist review advised",
    "none": "No pre-plus or plus signs identified by the model",
}

_PROB_KEYS = ("normal", "preplus", "plus")


def vsi_from_probs(probs: Any) -> float:
    """Vascular Severity Index ``1 + 4 (p1 + 2 p2)`` (CLAUDE.md B5.1), 1-9."""
    _, p1, p2 = probs_tuple(probs)
    return 1.0 + 4.0 * (p1 + 2.0 * p2)


def probs_tuple(probs: Any) -> tuple[float, float, float]:
    """``(p_normal, p_preplus, p_plus)`` from a ``{"normal","preplus","plus"}`` mapping or a length-3 sequence."""
    if isinstance(probs, Mapping):
        vals = [probs[k] for k in _PROB_KEYS]
    else:
        vals = list(probs)
        if len(vals) != 3:
            raise ValueError(f"probs must have 3 entries (normal, preplus, plus), got {len(vals)}")
    p0, p1, p2 = (float(v) for v in vals)
    return p0, p1, p2


def _valid_probs(p: tuple[float, float, float]) -> bool:
    return all(math.isfinite(v) and -1e-6 <= v <= 1.0 + 1e-6 for v in p) and abs(sum(p) - 1.0) <= 1e-3


def _quality_failed(quality: Any) -> tuple[bool, list[str]]:
    if quality is None:
        return False, []
    if isinstance(quality, Mapping):
        ok = bool(quality.get("ok", True))
        reasons = [str(r) for r in quality.get("reasons", []) or []]
    else:
        ok, reasons = bool(quality), []
    return (not ok), reasons


def _ood_flagged(ood: Any) -> bool:
    if ood is None:
        return False
    if isinstance(ood, Mapping):
        return bool(ood.get("flag", False))
    return bool(ood)


def decide(quality: Any, ood: Any, probs: Any, vsi: float | None = None, bleeding_prob: float | None = None,
           th: Mapping[str, Any] | None = None, rop_prob: float | None = None) -> dict[str, Any]:
    """Apply the B5.6 decision policy to one image.

    Args:
        quality: :func:`ropnet.safety.quality.quality_check` result (``{"ok", "reasons", ...}``), a bool, or
            ``None`` (check not run).
        ood: ``{"flag": bool, ...}``, a bool, or ``None`` (detector not available).
        probs: calibrated plus-status probabilities ``{"normal","preplus","plus"}`` or ``[p0, p1, p2]``.
        vsi: Vascular Severity Index; computed from ``probs`` when ``None``.
        bleeding_prob: haemorrhage probability, or ``None`` when the probe is unavailable (rule skipped).
        th: ``policy.json`` thresholds (missing keys use the provisional :data:`DEFAULT_POLICY`).
        rop_prob: probability of ROP signs from the severity model's ROP head, or ``None`` (rule skipped).

    Returns:
        ``{"code": one of DECISION_CODES, "reasons": [str]}``.
    """
    t = validate_policy(th or {})

    failed, q_reasons = _quality_failed(quality)
    if failed:
        return {"code": "RETAKE", "reasons": q_reasons or [REASONS["quality"]]}

    if _ood_flagged(ood):
        return {"code": "NOT_SURE", "reasons": [REASONS["ood"]]}

    try:
        p = probs_tuple(probs)
    except (KeyError, TypeError, ValueError):
        return {"code": "NOT_SURE", "reasons": [REASONS["invalid"]]}
    if not _valid_probs(p):
        return {"code": "NOT_SURE", "reasons": [REASONS["invalid"]]}
    p0, p1, p2 = p
    v = vsi_from_probs(p) if vsi is None or not math.isfinite(float(vsi)) else float(vsi)

    rop = rop_prob is not None and math.isfinite(float(rop_prob)) and float(rop_prob) >= t["t_rop"]
    rop_note = [REASONS["rop"]] if rop else []
    bleed = bleeding_prob is not None and math.isfinite(float(bleeding_prob)) and float(bleeding_prob) >= t["t_bleed"]

    urgent: list[str] = []
    if p2 >= t["t_plus"]:
        urgent.append(REASONS["plus_prob"])
    if v >= t["v_urg"]:
        urgent.append(REASONS["vsi_high"])

    if max(p) < t["tau_conf"]:
        if rop:  # the ROP head fired: refer (urgently when the plus rules fire), flagging the uncertain plus status
            return {"code": "REFER_URGENT" if urgent else "REFER_REVIEW",
                    "reasons": urgent + rop_note + [REASONS["plus_uncertain"]] + ([REASONS["bleeding"]] if bleed else [])}
        return {"code": "NOT_SURE", "reasons": [REASONS["not_confident"]]}

    if urgent:
        return {"code": "REFER_URGENT", "reasons": urgent + rop_note + ([REASONS["bleeding"]] if bleed else [])}

    if p1 + p2 >= t["t_review"]:
        return {"code": "REFER_REVIEW",
                "reasons": [REASONS["review"]] + rop_note + ([REASONS["bleeding"]] if bleed else [])}

    if rop:
        return {"code": "REFER_REVIEW", "reasons": rop_note + ([REASONS["bleeding"]] if bleed else [])}

    if bleed:
        return {"code": "REFER_REVIEW", "reasons": [REASONS["bleeding"]]}

    return {"code": "NO_REFERRAL", "reasons": [REASONS["none"]]}


def worst_decision(decisions: Iterable[Any]) -> str:
    """Highest-priority code among ``decisions`` (codes or ``{"code": ...}`` dicts); raises on an empty list."""
    codes: list[str] = []
    for d in decisions:
        c = d.get("code") if isinstance(d, Mapping) else d
        if c not in DECISION_PRIORITY:
            raise ValueError(f"unknown decision code {c!r}")
        codes.append(str(c))
    if not codes:
        raise ValueError("worst_decision needs at least one decision")
    return max(codes, key=lambda c: DECISION_PRIORITY[c])


# ----------------------------------------------------------------------------------------------- files
def validate_policy(th: Mapping[str, Any]) -> dict[str, Any]:
    """Merge ``th`` over :data:`DEFAULT_POLICY` and check that every threshold is a finite number."""
    out = copy.deepcopy(DEFAULT_POLICY)
    out.update({k: v for k, v in dict(th).items() if v is not None})
    for k in POLICY_KEYS:
        if k == "tuned_on":
            continue
        try:
            out[k] = float(out[k])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"policy threshold {k!r} must be a number, got {out[k]!r}") from exc
        if not math.isfinite(out[k]):
            raise ValueError(f"policy threshold {k!r} must be finite")
    out["tuned_on"] = str(out.get("tuned_on", ""))
    return out


def load_policy(path: str | Path | None = None) -> dict[str, Any]:
    """Read ``policy.json`` (default ``models/release/policy.json``); a missing file gives the provisional defaults
    (``tuned_on == "defaults — not tuned"``). Missing keys fall back to the defaults."""
    p = Path(path) if path is not None else RELEASE / "policy.json"
    if not p.exists():
        return copy.deepcopy(DEFAULT_POLICY)
    with open(p, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{p}: expected a JSON object")
    return validate_policy(data)


def save_policy(path: str | Path, th: Mapping[str, Any], **extra: Any) -> None:
    """Write ``policy.json`` (validated thresholds plus optional extra keys such as the operating point)."""
    from ropnet.eval.metrics import json_safe

    out = {**validate_policy(th), **extra}
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(json_safe(out), fh, indent=2)


def is_provisional(th: Mapping[str, Any]) -> bool:
    """True when the policy thresholds were never tuned on validation data."""
    t = str(th.get("tuned_on", "")).strip().lower()
    return (not t) or t.startswith("defaults")


def decisions_summary(codes: Sequence[str]) -> dict[str, int]:
    """Count of each decision code (all codes present, zeros included)."""
    return {c: int(sum(1 for x in codes if x == c)) for c in DECISION_CODES}
