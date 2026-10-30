"""Decision policy (CLAUDE.md B5.6): every branch, the exact rule order, priorities and policy files."""
from __future__ import annotations

import json
import math

import pytest

from ropnet.config import load_config
from ropnet.safety import NOT_TUNED, SAFETY_CONFIG_PATH
from ropnet.safety.policy import (
    DECISION_CODES,
    DECISION_PRIORITY,
    DEFAULT_POLICY,
    REASONS,
    decide,
    decisions_summary,
    is_provisional,
    load_policy,
    probs_tuple,
    save_policy,
    validate_policy,
    vsi_from_probs,
    worst_decision,
)

TH = {"tau_conf": 0.5, "t_plus": 0.5, "v_urg": 7.0, "t_review": 0.5, "t_bleed": 0.5}
GOOD_Q = {"ok": True, "reasons": []}
BAD_Q = {"ok": False, "reasons": ["Photo is blurry — hold the camera steady and refocus"]}
NO_OOD = {"flag": False, "distance": 1.0, "threshold": 2.0}
OOD = {"flag": True, "distance": 3.0, "threshold": 2.0}
PLUS = [0.1, 0.3, 0.6]       # VSI = 1 + 4 (0.3 + 2 x 0.6) = 1 + 4 x 1.5 = 7.0 (CLAUDE.md B5.1 example)
NORMAL = [0.8, 0.15, 0.05]   # VSI = 1 + 4 (0.15 + 0.10) = 2.0; P(pre+plus) = 0.20


def test_vsi_hand_checked():
    assert vsi_from_probs(PLUS) == pytest.approx(7.0)
    assert vsi_from_probs({"normal": 0.8, "preplus": 0.15, "plus": 0.05}) == pytest.approx(2.0)
    assert vsi_from_probs([1.0, 0.0, 0.0]) == pytest.approx(1.0)   # all normal -> 1
    assert vsi_from_probs([0.0, 0.0, 1.0]) == pytest.approx(9.0)   # all plus -> 1 + 4 x 2 = 9
    assert probs_tuple({"normal": 0.2, "preplus": 0.3, "plus": 0.5}) == (0.2, 0.3, 0.5)
    with pytest.raises(ValueError):
        probs_tuple([0.5, 0.5])


# ----------------------------------------------------------------------------------------------- each branch
def test_quality_fail_beats_everything():
    # urgent probabilities, OOD flag and bleeding present -> the quality rule is first, so RETAKE
    d = decide(BAD_Q, OOD, PLUS, 9.0, 0.99, TH)
    assert d == {"code": "RETAKE", "reasons": BAD_Q["reasons"]}
    # a failed check without reasons still gets a human-readable reason
    assert decide({"ok": False, "reasons": []}, None, PLUS, None, None, TH)["reasons"] == [REASONS["quality"]]
    assert decide(False, None, PLUS, None, None, TH)["code"] == "RETAKE"


def test_ood_beats_confidence_and_urgent():
    d = decide(GOOD_Q, OOD, PLUS, None, 0.99, TH)
    assert d == {"code": "NOT_SURE", "reasons": [REASONS["ood"]]}
    assert "Unusual image" in d["reasons"][0]
    # also beats the confidence gate
    assert decide(GOOD_Q, True, [0.4, 0.35, 0.25], None, None, TH)["reasons"] == [REASONS["ood"]]


def test_low_confidence_beats_review_and_bleeding():
    # max prob 0.40 < tau_conf 0.5 although P(pre)+P(plus) = 0.60 >= t_review and bleeding 0.9 >= t_bleed
    d = decide(GOOD_Q, NO_OOD, [0.4, 0.35, 0.25], None, 0.9, TH)
    assert d == {"code": "NOT_SURE", "reasons": [REASONS["not_confident"]]}
    assert "not confident" in d["reasons"][0]


def test_urgent_by_plus_probability_and_vsi():
    # p_plus 0.6 >= 0.5 and VSI 7.0 >= 7.0 -> both reasons
    d = decide(GOOD_Q, NO_OOD, PLUS, None, None, TH)
    assert d == {"code": "REFER_URGENT", "reasons": [REASONS["plus_prob"], REASONS["vsi_high"]]}
    # boundary: p_plus exactly t_plus counts (>=); VSI = 1 + 4 (0.2 + 1.0) = 5.8 < 7
    d = decide(GOOD_Q, NO_OOD, [0.3, 0.2, 0.5], None, None, TH)
    assert d == {"code": "REFER_URGENT", "reasons": [REASONS["plus_prob"]]}


def test_urgent_by_vsi_only_and_bleeding_added():
    # p_plus 0.2 < t_plus, but the supplied VSI 8.0 >= v_urg 7.0; bleeding 0.6 >= 0.5 is reported too
    d = decide(GOOD_Q, NO_OOD, [0.5, 0.3, 0.2], 8.0, 0.6, TH)
    assert d == {"code": "REFER_URGENT", "reasons": [REASONS["vsi_high"], REASONS["bleeding"]]}


def test_review_rule():
    th = {**TH, "tau_conf": 0.4}
    # max 0.45 >= 0.4; p_plus 0.15 < 0.5; VSI = 1 + 4 (0.4 + 0.3) = 3.8 < 7; P(pre)+P(plus) = 0.55 >= 0.5
    d = decide(GOOD_Q, NO_OOD, [0.45, 0.4, 0.15], None, None, th)
    assert d == {"code": "REFER_REVIEW", "reasons": [REASONS["review"]]}
    d = decide(GOOD_Q, NO_OOD, [0.45, 0.4, 0.15], None, 0.7, th)
    assert d["code"] == "REFER_REVIEW" and d["reasons"] == [REASONS["review"], REASONS["bleeding"]]


def test_bleeding_rule_and_no_referral():
    d = decide(GOOD_Q, NO_OOD, NORMAL, None, 0.7, TH)  # 0.7 >= t_bleed 0.5, everything else negative
    assert d == {"code": "REFER_REVIEW", "reasons": [REASONS["bleeding"]]}
    assert decide(GOOD_Q, NO_OOD, NORMAL, None, 0.5, TH)["code"] == "REFER_REVIEW"  # boundary >=
    assert decide(GOOD_Q, NO_OOD, NORMAL, None, 0.49, TH)["code"] == "NO_REFERRAL"
    # bleeding probe unavailable (None) -> rule skipped
    d = decide(GOOD_Q, NO_OOD, NORMAL, None, None, TH)
    assert d == {"code": "NO_REFERRAL", "reasons": [REASONS["none"]]}
    assert "identified" in d["reasons"][0]  # wording rule: "not identified", never "does not exist"
    # quality / OOD not run (None) do not block a decision
    assert decide(None, None, NORMAL, None, None, TH)["code"] == "NO_REFERRAL"


def test_invalid_probabilities_are_not_sure():
    for bad in ([0.5, 0.5, 0.5], [math.nan, 0.5, 0.5], [0.5, 0.5], "x", {"normal": 1.0}):
        assert decide(GOOD_Q, NO_OOD, bad, None, None, TH) == {"code": "NOT_SURE", "reasons": [REASONS["invalid"]]}


def test_default_thresholds_used_when_missing():
    # th=None -> provisional defaults (t_plus 0.5) -> urgent
    assert decide(GOOD_Q, NO_OOD, PLUS)["code"] == "REFER_URGENT"


# ----------------------------------------------------------------------------------------------- priorities
def test_priority_order_and_worst_decision():
    assert sorted(DECISION_PRIORITY, key=DECISION_PRIORITY.get, reverse=True) == [
        "REFER_URGENT", "REFER_REVIEW", "NOT_SURE", "RETAKE", "NO_REFERRAL"]
    assert set(DECISION_CODES) == set(DECISION_PRIORITY)
    assert worst_decision(["NO_REFERRAL", "RETAKE", "NOT_SURE"]) == "NOT_SURE"
    assert worst_decision(["NO_REFERRAL", "RETAKE"]) == "RETAKE"
    assert worst_decision([{"code": "REFER_REVIEW"}, {"code": "REFER_URGENT"}, "NOT_SURE"]) == "REFER_URGENT"
    assert worst_decision(["NO_REFERRAL"]) == "NO_REFERRAL"
    with pytest.raises(ValueError):
        worst_decision([])
    with pytest.raises(ValueError):
        worst_decision(["MAYBE"])
    assert decisions_summary(["RETAKE", "RETAKE", "NO_REFERRAL"]) == {
        "RETAKE": 2, "NOT_SURE": 0, "REFER_URGENT": 0, "REFER_REVIEW": 0, "NO_REFERRAL": 1}


# ----------------------------------------------------------------------------------------------- files
def test_load_policy_defaults_are_provisional(tmp_path):
    th = load_policy(tmp_path / "missing.json")
    assert th == DEFAULT_POLICY
    assert th["tuned_on"] == NOT_TUNED == "defaults — not tuned"
    assert is_provisional(th)


def test_save_load_roundtrip(tmp_path):
    p = tmp_path / "policy.json"
    save_policy(p, {**TH, "tuned_on": "validation data (10 images)"}, operating_point={"coverage": 0.9})
    raw = json.loads(p.read_text(encoding="utf-8"))
    assert {"tau_conf", "t_plus", "v_urg", "t_review", "t_bleed", "target_plus_sensitivity", "tuned_on"} <= set(raw)
    assert raw["operating_point"] == {"coverage": 0.9}
    th = load_policy(p)
    assert th["t_plus"] == 0.5 and th["tuned_on"] == "validation data (10 images)"
    assert not is_provisional(th)
    with pytest.raises(ValueError):
        validate_policy({"t_plus": "high"})
    with pytest.raises(ValueError):
        validate_policy({"tau_conf": math.inf})


def test_config_matches_defaults():
    cfg = load_config(SAFETY_CONFIG_PATH)["policy"]
    assert cfg["defaults"] == DEFAULT_POLICY
    assert cfg["tuning"]["target_plus_sensitivity"] == 0.95
    assert 0.0 < cfg["tuning"]["min_coverage"] <= 1.0


# ------------------------------------------------------------------ ROP-signs rule (added 2026-10-29)
TH_ROP = {**TH, "t_rop": 0.5}


def test_rop_signs_rule_refers_confident_normal_plus_status_for_review():
    # plus status looks normal (max p 0.8 >= tau 0.5, P(pre+plus) 0.20 < t_review) but ROP signs 0.9 >= t_rop 0.5
    d = decide(GOOD_Q, NO_OOD, NORMAL, None, None, TH_ROP, rop_prob=0.9)
    assert d == {"code": "REFER_REVIEW", "reasons": [REASONS["rop"]]}
    assert decide(GOOD_Q, NO_OOD, NORMAL, None, None, TH_ROP, rop_prob=0.2)["code"] == "NO_REFERRAL"
    # no ROP head available -> rule skipped
    assert decide(GOOD_Q, NO_OOD, NORMAL, None, None, TH_ROP, rop_prob=None)["code"] == "NO_REFERRAL"
    # exactly at the threshold counts (>=)
    assert decide(GOOD_Q, NO_OOD, NORMAL, None, None, TH_ROP, rop_prob=0.5)["code"] == "REFER_REVIEW"


def test_rop_signs_rule_keeps_the_rule_order():
    # quality and unusual image still come first
    assert decide(BAD_Q, NO_OOD, NORMAL, None, None, TH_ROP, rop_prob=0.99)["code"] == "RETAKE"
    assert decide(GOOD_Q, OOD, NORMAL, None, None, TH_ROP, rop_prob=0.99)["code"] == "NOT_SURE"
    # not confident but ROP signs: specialist review (rule order changed 2026-10-29, see the tests below)
    d = decide(GOOD_Q, NO_OOD, [0.4, 0.35, 0.25], None, None, TH_ROP, rop_prob=0.9)
    assert d == {"code": "REFER_REVIEW", "reasons": [REASONS["rop"], REASONS["plus_uncertain"]]}
    # plus signs keep their (more urgent) decision; the ROP note is added
    u = decide(GOOD_Q, NO_OOD, PLUS, None, None, {**TH_ROP, "tau_conf": 0.5}, rop_prob=0.9)
    assert u["code"] == "REFER_URGENT" and REASONS["rop"] in u["reasons"]
    # bleeding reason is kept next to the ROP reason
    b = decide(GOOD_Q, NO_OOD, NORMAL, None, 0.9, TH_ROP, rop_prob=0.9)
    assert b == {"code": "REFER_REVIEW", "reasons": [REASONS["rop"], REASONS["bleeding"]]}


def test_policy_keys_include_the_rop_rule():
    th = validate_policy({})
    assert th["t_rop"] == 0.5 and th["target_rop_sensitivity"] == 0.95


# ------------------------------------------------------- not confident + ROP signs -> REFER_REVIEW (2026-10-29)
UNSURE = [0.4, 0.35, 0.25]   # max prob 0.40 < tau_conf 0.5 -> plus output not confident


def test_not_confident_with_rop_signs_is_review_with_both_reasons():
    # rop_prob 0.7 >= t_rop 0.5: the ROP reason comes first, then the plus-uncertain note
    d = decide(GOOD_Q, NO_OOD, UNSURE, None, None, TH_ROP, rop_prob=0.7)
    assert d == {"code": "REFER_REVIEW", "reasons": [REASONS["rop"], REASONS["plus_uncertain"]]}
    assert "Plus status uncertain" in d["reasons"][1]
    # exactly at the threshold the rule fires (>=)
    assert decide(GOOD_Q, NO_OOD, UNSURE, None, None, TH_ROP, rop_prob=0.5)["code"] == "REFER_REVIEW"


def test_not_confident_without_rop_signs_is_still_not_sure():
    for rp in (0.49, 0.0, None, float("nan")):   # below t_rop 0.5, no ROP head, unreadable value
        d = decide(GOOD_Q, NO_OOD, UNSURE, None, None, TH_ROP, rop_prob=rp)
        assert d == {"code": "NOT_SURE", "reasons": [REASONS["not_confident"]]}
    # bleeding alone does not lift the confidence gate (unchanged)
    assert decide(GOOD_Q, NO_OOD, UNSURE, None, 0.9, TH_ROP, rop_prob=0.1)["code"] == "NOT_SURE"


def test_not_confident_with_rop_signs_and_bleeding_keeps_the_bleeding_reason():
    # bleeding 0.9 >= t_bleed 0.5 is appended last, as in the other referral decisions
    d = decide(GOOD_Q, NO_OOD, UNSURE, None, 0.9, TH_ROP, rop_prob=0.9)
    assert d == {"code": "REFER_REVIEW",
                 "reasons": [REASONS["rop"], REASONS["plus_uncertain"], REASONS["bleeding"]]}
    # bleeding below t_bleed: no bleeding reason
    d2 = decide(GOOD_Q, NO_OOD, UNSURE, None, 0.4, TH_ROP, rop_prob=0.9)
    assert d2["reasons"] == [REASONS["rop"], REASONS["plus_uncertain"]]


def test_not_confident_with_rop_signs_stays_urgent_when_the_plus_rules_fire():
    # review finding: an uncertain plus output must not lower the urgency. max prob 0.45 < tau_conf 0.5, ROP signs,
    # and P(plus) 0.35 >= t_plus 0.3 -> REFER_URGENT: plus reason first, then ROP, then the plus-uncertain note
    th = {**TH_ROP, "t_plus": 0.3}
    d = decide(GOOD_Q, NO_OOD, [0.45, 0.20, 0.35], None, None, th, rop_prob=0.9)
    assert d == {"code": "REFER_URGENT",
                 "reasons": [REASONS["plus_prob"], REASONS["rop"], REASONS["plus_uncertain"]]}
    # the same photo without ROP signs is still NOT_SURE (the confidence gate is unchanged)
    assert decide(GOOD_Q, NO_OOD, [0.45, 0.20, 0.35], None, None, th, rop_prob=0.1)["code"] == "NOT_SURE"


def test_ood_and_quality_still_beat_the_rop_signs_on_unconfident_images():
    # OOD flag first: NOT_SURE with only the OOD reason, even with ROP signs and bleeding
    d = decide(GOOD_Q, OOD, UNSURE, None, 0.9, TH_ROP, rop_prob=0.99)
    assert d == {"code": "NOT_SURE", "reasons": [REASONS["ood"]]}
    # quality failure is still first of all
    r = decide(BAD_Q, OOD, UNSURE, None, 0.9, TH_ROP, rop_prob=0.99)
    assert r == {"code": "RETAKE", "reasons": BAD_Q["reasons"]}
    assert decide(BAD_Q, NO_OOD, UNSURE, None, None, TH_ROP, rop_prob=0.99)["code"] == "RETAKE"
