"""reports/safety.md per-visit / per-baby policy: coverage counts the deciding photo only when it is decided AND
confident, consistent with ropnet.safety.tuning.evaluate_policy (hand-built frames, hand-checked counts)."""
from __future__ import annotations

import pandas as pd
import pytest

from ropnet.eval.safety_report import grouped_policy
from ropnet.safety.tuning import evaluate_policy

TH = {"tau_conf": 0.6, "t_plus": 0.5, "v_urg": 9.0, "t_review": 0.5, "t_rop": 0.5, "t_bleed": 0.5}


def _frame() -> pd.DataFrame:
    # baby A: one confident normal photo                        -> NO_REFERRAL, confident   (covered)
    # baby B: one unsure plus output with ROP signs              -> REFER_REVIEW, not confident (ROP review, plus uncertain)
    # baby C: a confident pre-plus photo + the same unsure photo -> both REFER_REVIEW; the confident one decides (covered)
    rows = [("a1", "A", 0.90, 0.07, 0.03, 0.1, 0), ("b1", "B", 0.40, 0.35, 0.25, 0.9, 1),
            ("c1", "C", 0.10, 0.80, 0.10, 0.1, 1), ("c2", "C", 0.40, 0.35, 0.25, 0.9, 1)]
    df = pd.DataFrame(rows, columns=["image_id", "patient_id", "p_normal", "p_preplus", "p_plus", "rop_prob",
                                     "plus_label"])
    return df.assign(dataset="farfum", extra="{}", rop_label=-1, quality_ok=True, ood_flag=False)


def test_grouped_coverage_needs_a_confident_deciding_photo() -> None:
    g = grouped_policy(_frame(), TH, "baby")
    assert g["n"] == 3
    assert g["coverage"] == pytest.approx(2 / 3)
    assert g["rop_review_plus_uncertain_rate"] == pytest.approx(1 / 3)
    assert g["referral_rate"] == pytest.approx(2 / 3)
    assert g["serious_errors"] == 0


def test_grouped_matches_image_level_definition() -> None:
    df = _frame()
    img = evaluate_policy(df, TH)["overall"]
    assert img["coverage"] == pytest.approx(2 / 4)  # a1, c1
    assert img["rop_review_plus_uncertain_rate"] == pytest.approx(2 / 4)  # b1, c2
    # each photo its own unit (no visit ids in "extra"): visit level == image level
    v = grouped_policy(df, TH, "visit")
    assert v["coverage"] == pytest.approx(img["coverage"])
    assert v["rop_review_plus_uncertain_rate"] == pytest.approx(img["rop_review_plus_uncertain_rate"])


def test_without_confidence_rule_every_decision_is_covered() -> None:
    g = grouped_policy(_frame(), dict(TH, tau_conf=0.0), "baby")
    assert g["coverage"] == pytest.approx(1.0)
    assert g["rop_review_plus_uncertain_rate"] == 0.0
