"""Threshold tuning and policy evaluation (ropnet.safety.tuning) plus the quality tuning / marking-sheet scripts.

All data are synthetic and generated here; expected values are worked out by hand in the comments.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ropnet.config import ROOT
from ropnet.eval.metrics import ece
from ropnet.safety import degrade as D
from ropnet.safety.tuning import (
    best_threshold,
    binary_counts,
    evaluate_policy,
    tune_policy,
    tune_quality_modes,
    tune_quality_thresholds,
)


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"_script_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------------------------- binary metrics
def test_binary_counts_hand_checked():
    # y = 1 1 1 0 0, p = 1 0 1 1 0 -> tp 2, fn 1, fp 1, tn 1; sens 2/3, spec 1/2, BA 7/12, Youden 1/6
    r = binary_counts([1, 1, 1, 0, 0], [1, 0, 1, 1, 0])
    assert (r["tp"], r["fn"], r["fp"], r["tn"]) == (2, 1, 1, 1)
    assert r["sensitivity"] == pytest.approx(2 / 3) and r["specificity"] == pytest.approx(0.5)
    assert r["balanced_accuracy"] == pytest.approx(7 / 12) and r["youden"] == pytest.approx(1 / 6)
    assert r["accuracy"] == pytest.approx(3 / 5) and r["confusion"] == [[1, 1], [1, 2]]
    assert np.isnan(binary_counts([0, 0], [0, 1])["sensitivity"])


def test_best_threshold_hand_checked():
    # positives (blurry) 1, 2, 3; negatives (good) 10, 11, 12; flag score < t.
    # candidates: 1-eps, 1.5, 2.5, 6.5, 10.5, 11.5, 12+eps -> only t = 6.5 gives sens 1, spec 1 (BA 1).
    r = best_threshold([1, 2, 3, 10, 11, 12], [1, 1, 1, 0, 0, 0], "below")
    assert r["threshold"] == pytest.approx(6.5) and r["balanced_accuracy"] == 1.0 and r["n_candidates"] == 7
    # overlapping: positives 1, 2, 5; negatives 4, 8, 9. Candidates 1.5, 3, 4.5, 6.5, 8.5 (+ ends):
    #   t=3: flags {1,2} -> sens 2/3, spec 1 -> BA 0.8333;  t=6.5: flags {1,2,4,5} -> sens 1, spec 2/3 -> BA 0.8333
    #   tie -> higher sensitivity wins -> 6.5
    r = best_threshold([1, 2, 5, 4, 8, 9], [1, 1, 1, 0, 0, 0], "below")
    assert r["threshold"] == pytest.approx(6.5) and r["balanced_accuracy"] == pytest.approx(5 / 6)
    assert r["sensitivity"] == 1.0 and r["specificity"] == pytest.approx(2 / 3)
    # with min_specificity 1.0 only t=3 (spec 1) is allowed
    assert best_threshold([1, 2, 5, 4, 8, 9], [1, 1, 1, 0, 0, 0], "below", min_specificity=1.0)["threshold"] == 3.0
    # "above": glare positives 0.5, 0.6 vs negatives 0.0, 0.1 -> t = (0.1 + 0.5) / 2 = 0.3
    assert best_threshold([0.5, 0.6, 0.0, 0.1], [1, 1, 0, 0], "above")["threshold"] == pytest.approx(0.3)
    with pytest.raises(ValueError):
        best_threshold([1, 2], [1, 1], "below")


# ----------------------------------------------------------------------------------------------- quality tuning
def _quality_frame():
    rows, marks = [], []
    for i, b in enumerate([40, 50, 60, 70]):  # good
        rows.append({"image_id": f"g{i}", "blur": b, "brightness": 120, "glare": 0.01, "fov_fraction": 0.6})
        marks.append({"image_id": f"g{i}", "label": "good"})
    for i, b in enumerate([5, 10, 15]):  # blurry
        rows.append({"image_id": f"b{i}", "blur": b, "brightness": 120, "glare": 0.01, "fov_fraction": 0.6})
        marks.append({"image_id": f"b{i}", "label": "blurry"})
    for i in range(2):  # dark (only 2 marked -> default brightness_min 40 kept)
        rows.append({"image_id": f"d{i}", "blur": 50, "brightness": 20, "glare": 0.0, "fov_fraction": 0.6})
        marks.append({"image_id": f"d{i}", "label": "dark"})
    return pd.DataFrame(rows), pd.DataFrame(marks)


def test_tune_quality_thresholds_hand_checked():
    scores, marks = _quality_frame()
    res = tune_quality_thresholds(scores, marks, min_positives=3)
    # blur_min = midpoint between the sharpest blurry image (15) and the blurriest good image (40) = 27.5
    assert res["thresholds"]["blur_min"] == pytest.approx(27.5)
    assert res["per_reason"]["blurry"]["status"] == "tuned"
    assert res["per_reason"]["dark"]["status"] == "default_kept"
    assert res["thresholds"]["brightness_min"] == 40.0
    assert res["per_reason"]["glare"]["status"] == "default_kept" and "only 0" in res["per_reason"]["glare"]["note"]
    # after tuning every bad image fails and every good one passes: tp 5, tn 4
    o = res["overall"]
    assert (o["tp"], o["tn"], o["fp"], o["fn"]) == (5, 4, 0, 0) and o["balanced_accuracy"] == 1.0
    # with the provisional blur_min 20 the blurry images (5, 10, 15 < 20) are also all caught: tp 5
    assert res["overall_base"]["tp"] == 5
    m = np.array(res["confusion"]["matrix"])
    labels, cols = res["confusion"]["labels"], res["confusion"]["predicted"]
    assert m.sum() == 9
    assert m[labels.index("good"), cols.index("pass")] == 4
    assert m[labels.index("blurry"), cols.index("blurry")] == 3
    assert m[labels.index("dark"), cols.index("dark")] == 2
    assert res["label_counts"] == {"blurry": 3, "dark": 2, "good": 4}
    assert res["missing_scores"] == []


def test_tune_quality_input_errors_and_missing_scores():
    scores, marks = _quality_frame()
    with pytest.raises(ValueError):
        tune_quality_thresholds(scores, pd.DataFrame({"image_id": ["g0"], "label": ["smudge"]}))
    with pytest.raises(ValueError):
        tune_quality_thresholds(scores.drop(columns=["glare"]), marks)
    extra = pd.concat([marks, pd.DataFrame({"image_id": ["zz"], "label": ["good"]})])
    res = tune_quality_thresholds(scores, extra)
    assert res["missing_scores"] == ["zz"] and res["n_scored"] == 9 and res["n_marked"] == 10


def test_tune_quality_modes_keeps_contract_default_without_gain():
    scores, marks = _quality_frame()
    scores = scores.assign(glare_any=scores["glare"], glare_white=scores["glare"],
                           brightness_l=scores["brightness"], brightness_v=scores["brightness"])
    out = tune_quality_modes(scores, marks)
    assert out["selected"] == {"glare_mode": "any", "brightness_mode": "l", "blur_mode": "raw"}
    assert len(out["candidates"]) == 4


# ----------------------------------------------------------------------------------------------- policy evaluation
def _eval_frame():
    # th = defaults (tau 0.5, t_plus 0.5, v_urg 7, t_review 0.5, t_bleed 0.5); decisions worked out by hand:
    rows = [
        ([0.1, 0.3, 0.6], 2, True, "a"),    # p_plus 0.6 >= 0.5                      -> REFER_URGENT (pred 2 ok)
        ([0.2, 0.6, 0.2], 1, True, "a"),    # VSI 5 < 7, P(pre+plus) 0.8 >= 0.5       -> REFER_REVIEW (pred 1 ok)
        ([0.9, 0.05, 0.05], 0, True, "a"),  #                                          -> NO_REFERRAL  (pred 0 ok)
        ([0.6, 0.3, 0.1], 1, True, "b"),    # P(pre+plus) 0.4 < 0.5                   -> NO_REFERRAL  (pred 0 WRONG,
                                            #                                             serious error)
        ([0.4, 0.35, 0.25], 0, True, "b"),  # max 0.4 < tau 0.5                       -> NOT_SURE
        ([0.9, 0.05, 0.05], 0, False, "b"),  # quality failed                          -> RETAKE
    ]
    return pd.DataFrame({
        "p_normal": [r[0][0] for r in rows], "p_preplus": [r[0][1] for r in rows], "p_plus": [r[0][2] for r in rows],
        "plus_label": [r[1] for r in rows], "quality_ok": [r[2] for r in rows], "dataset": [r[3] for r in rows]})


def test_evaluate_policy_hand_checked():
    df = _eval_frame()
    res = evaluate_policy(df, {})
    o = res["overall"]
    assert o["decision_counts"] == {"RETAKE": 1, "NOT_SURE": 1, "REFER_URGENT": 1, "REFER_REVIEW": 1,
                                    "NO_REFERRAL": 2}
    assert o["coverage"] == pytest.approx(4 / 6)          # urgent + review + 2 no-referral
    assert o["referral_rate"] == pytest.approx(2 / 6)
    assert o["kept_error_rate"] == pytest.approx(1 / 4)   # only row 3 wrong among the 4 kept
    assert o["error_rate_all"] == pytest.approx(1 / 6)
    assert o["serious_errors"] == 1 and o["n_preplus_or_plus"] == 3
    assert o["serious_error_rate"] == pytest.approx(1 / 3)
    assert o["plus_sensitivity_urgent"] == 1.0
    p = df[["p_normal", "p_preplus", "p_plus"]].to_numpy()
    assert o["ece"] == pytest.approx(ece(p, df["plus_label"].to_numpy(), 15)["ece"])
    a, b = res["per_dataset"]["a"], res["per_dataset"]["b"]
    assert a["coverage"] == 1.0 and a["kept_error_rate"] == 0.0 and a["serious_errors"] == 0
    assert b["coverage"] == pytest.approx(1 / 3) and b["kept_error_rate"] == 1.0 and b["serious_error_rate"] == 1.0
    assert evaluate_policy(df.drop(columns=["dataset"]), {})["per_dataset"] == {}


# ----------------------------------------------------------------------------------------------- policy tuning
def test_tune_policy_urgent_hand_checked():
    # p_plus 0.9, 0.6 (both plus) and 0.3, 0.1 (normal); VSI column fixed at 1.0 so only P(plus) matters.
    # Catching both plus cases (sensitivity 1.0 >= 0.95) needs t_plus <= 0.6; t_plus = 0.6 refers 2/4 = the lowest
    # urgent rate, with v_urg just above 1.0 (VSI rule flags nothing).
    df = pd.DataFrame({"p_normal": [0.05, 0.1, 0.6, 0.8], "p_preplus": [0.05, 0.3, 0.1, 0.1],
                       "p_plus": [0.9, 0.6, 0.3, 0.1], "plus_label": [2, 2, 0, 0], "vsi": [1.0] * 4})
    res = tune_policy(df, target_plus_sensitivity=0.95, min_coverage=0.5)
    th = res["thresholds"]
    assert th["t_plus"] == pytest.approx(0.6)
    assert th["v_urg"] > 1.0
    s = res["steps"]["urgent"]
    assert s["plus_sensitivity"] == 1.0 and s["urgent_rate"] == 0.5
    # urgent already catches every pre-plus-or-worse case -> the review rule can sit above every observed score
    assert th["t_review"] > 0.95
    assert th["tuned_on"] == "validation data (4 images)" and th["target_plus_sensitivity"] == 0.95
    assert res["steps"]["bleeding"]["status"] == "not_tuned"


def test_tune_policy_confidence_hand_checked():
    # max prob / correct: 0.9 ok, 0.8 ok, 0.7 ok, 0.45 WRONG (pred 0, label 1), 0.4 ok (pred 1, label 1).
    # min_coverage 0.6: tau 0 -> acc 4/5; tau 0.45 -> 3/4; tau 0.7 -> 3/3 with coverage 3/5 = 0.6 (allowed);
    # tau 0.8 -> coverage 0.4 < 0.6 (not allowed)  =>  tau_conf = 0.7, kept accuracy 1.0.
    df = pd.DataFrame({"p_normal": [0.9, 0.8, 0.7, 0.45, 0.3], "p_preplus": [0.05, 0.1, 0.2, 0.35, 0.4],
                       "p_plus": [0.05, 0.1, 0.1, 0.2, 0.3], "plus_label": [0, 0, 0, 1, 1]})
    res = tune_policy(df, min_coverage=0.6)
    assert res["thresholds"]["tau_conf"] == pytest.approx(0.7)
    c = res["steps"]["confidence"]
    assert c["kept_accuracy"] == 1.0 and c["coverage"] == pytest.approx(0.6) and c["accuracy_all"] == 0.8
    assert res["steps"]["urgent"]["status"] == "not_tuned"  # no plus cases


def _synthetic_val(n: int = 900, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = rng.choice([0, 1, 2], size=n, p=[0.6, 0.25, 0.15])
    logits = rng.normal(0, 1.0, size=(n, 3))
    logits[np.arange(n), y] += 1.8
    p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    bl = (rng.random(n) < 0.1).astype(int)
    bp = np.clip(0.25 + 0.4 * bl + rng.normal(0, 0.12, n), 0, 1)
    return pd.DataFrame({"p_normal": p[:, 0], "p_preplus": p[:, 1], "p_plus": p[:, 2], "plus_label": y,
                         "bleeding_prob": bp, "bleeding_label": bl,
                         "dataset": np.where(np.arange(n) % 2 == 0, "farfum", "czech")})


def test_tune_policy_reaches_target_sensitivity():
    df = _synthetic_val()
    res = tune_policy(df, target_plus_sensitivity=0.95, min_coverage=0.8, target_review_sensitivity=0.9)
    th = res["thresholds"]
    y, p2 = df["plus_label"].to_numpy(), df["p_plus"].to_numpy()
    vsi = 1 + 4 * (df["p_preplus"].to_numpy() + 2 * p2)
    urgent = (p2 >= th["t_plus"]) | (vsi >= th["v_urg"])
    sens = urgent[y == 2].mean()
    assert sens >= 0.95 and res["steps"]["urgent"]["plus_sensitivity"] == pytest.approx(sens)
    # lowest referral: a stricter t_plus alone (same v_urg) can no longer reach the target or refers no fewer
    stricter = (p2 >= th["t_plus"] + 0.02) | (vsi >= th["v_urg"])
    assert stricter[y == 2].mean() < 0.95 or stricter.mean() >= urgent.mean()
    # confidence gate keeps at least the minimum coverage of the validation images
    assert res["steps"]["confidence"]["coverage"] >= 0.8
    # bleeding threshold tuned (Youden) between the two synthetic clusters (0.25 vs 0.65)
    assert res["steps"]["bleeding"]["status"] == "tuned" and 0.3 < th["t_bleed"] < 0.6
    op = res["operating_point"]
    assert set(op["per_dataset"]) == {"czech", "farfum"}
    assert 0.0 < op["overall"]["coverage"] <= 1.0
    # plus cases are always sent onward (urgent or "not sure") at least as often as the urgent rule alone
    assert op["overall"]["plus_sent_onward"] >= op["overall"]["plus_sensitivity_urgent"]


def test_tune_policy_only_validation_rows():
    df = _synthetic_val(60).assign(split=["val"] * 59 + ["test"])
    with pytest.raises(ValueError, match="validation"):
        tune_policy(df)
    tune_policy(df.iloc[:59])  # all "val" rows -> fine


# ----------------------------------------------------------------------------------------------- scripts
def _write(path: Path, rgb: np.ndarray) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert ok
    buf.tofile(str(path))


def test_tune_quality_script_on_synthetic_marks(tmp_path, make_fundus):
    rows, marks = [], []
    for i in range(6):
        img = make_fundus(seed=i)
        label = "good"
        if i >= 3:
            img, label = D.apply_degradation(img, "gaussian_blur", -1)
        p = tmp_path / "img" / f"{i}.png"
        _write(p, img)
        rows.append({"image_id": f"syn/{i}", "path": str(p)})
        marks.append({"image_id": f"syn/{i}", "label": label, "marker": "test-marker", "tile": i + 1,
                      "note": "synthetic"})
    pd.DataFrame(rows).to_csv(tmp_path / "sample.csv", index=False)
    pd.DataFrame(marks).to_csv(tmp_path / "marks.csv", index=False)
    mod = _load_script("tune_quality")
    out = mod.main(["--marks", str(tmp_path / "marks.csv"), "--manifest", str(tmp_path / "no_manifest.parquet"),
                    "--sample", str(tmp_path / "sample.csv"), "--out", str(tmp_path / "quality.json"),
                    "--report", str(tmp_path / "quality_tuning.json")])
    q = json.loads((tmp_path / "quality.json").read_text(encoding="utf-8"))
    rep = json.loads((tmp_path / "quality_tuning.json").read_text(encoding="utf-8"))
    assert q["method"] == "rules" and "test-marker" in q["tuned_on"] and q["markers"] == {"test-marker": 6}
    assert q["pending_human_verification"] is False and q["disclaimer"] == "Screening support only. Not a diagnosis."
    blur = {r["image_id"]: r["blur"] for r in rep["scores"]}
    good_min = min(blur[f"syn/{i}"] for i in range(3))
    bad_max = max(blur[f"syn/{i}"] for i in range(3, 6))
    assert bad_max < q["blur_min"] < good_min  # threshold placed between the two marked groups
    assert q["metrics_on_marked"]["balanced_accuracy"] == 1.0
    assert rep["inputs"]["path_sources"] == {"sample_csv": 6}
    assert out["quality"]["blur_min"] == q["blur_min"]
    # the thresholds file is readable by the serving loader
    from ropnet.safety.quality import is_provisional, load_thresholds

    th = load_thresholds(tmp_path / "quality.json")
    assert th["blur_min"] == pytest.approx(q["blur_min"]) and not is_provisional(th)


def test_marking_sheet_script(tmp_path, make_fundus):
    mod = _load_script("quality_marking_sheet")
    # allocation hand check (see docstring): {a: 2, b: 50, c: 50}, n = 10 -> {a: 2, b: 4, c: 4}
    assert mod.allocate({"a": 2, "b": 50, "c": 50}, 10) == {"a": 2, "b": 4, "c": 4}
    assert mod.allocate({"a": 1, "b": 1}, 10) == {"a": 1, "b": 1}
    rows = []
    for k, (ds, cam) in enumerate([("farfum", "retcam_shuttle"), ("czech", "retcam3"), ("hvdropdb", "neo")]):
        for i in range(4):
            p = tmp_path / "img" / f"{ds}_{i}.png"
            _write(p, make_fundus(h=240, w=320, seed=10 * k + i))
            rows.append({"image_id": f"{ds}/{i}", "path": str(p), "dataset": ds, "camera": cam, "domain": "baby"})
    rows.append({"image_id": "drive/0", "path": str(p), "dataset": "drive", "camera": "unknown", "domain": "adult"})
    pd.DataFrame(rows).to_parquet(tmp_path / "manifest.parquet")
    out_dir = tmp_path / "qm"
    res = mod.main(["--manifest", str(tmp_path / "manifest.parquet"), "--n", "6", "--out-dir", str(out_dir),
                    "--thumb", "120"])
    sample = pd.read_csv(res["sample_csv"])
    assert len(sample) == 6 and sample["tile"].tolist() == [1, 2, 3, 4, 5, 6]
    assert sample.groupby("dataset").size().to_dict() == {"czech": 2, "farfum": 2, "hvdropdb": 2}  # stratified
    assert "drive" not in set(sample["dataset"])  # infant images only
    html = res["sheet"].read_text(encoding="utf-8")
    for lab in ("good", "blurry", "dark", "bright", "glare", "no_fundus"):
        assert f'value="{lab}"' in html
    assert "Export CSV" in html and "Screening support only. Not a diagnosis." in html
    assert [p.name for p in res["contact_sheets"]] == ["contact_01.png"]
    # deterministic: a second run reuses the sample file unchanged
    res2 = mod.main(["--manifest", str(tmp_path / "manifest.parquet"), "--n", "6", "--out-dir", str(out_dir),
                     "--thumb", "120"])
    assert pd.read_csv(res2["sample_csv"])["image_id"].tolist() == sample["image_id"].tolist()


def test_tune_policy_enforces_target_end_to_end() -> None:
    """Regression (final audit): tuning the urgent rule on its own can meet the target while the deployed policy
    (quality / OOD / confidence gates first) misses it. Here 19 of 20 plus images are caught by the urgent rule but
    are RETAKE (bad photos); the one gradable plus image has a low P(plus). Step 5 must lower the urgent thresholds so
    that the gradable plus image is referred."""
    import numpy as np
    import pandas as pd

    from ropnet.safety.tuning import evaluate_policy, tune_policy

    rows = []
    for i in range(19):  # plus, caught by the urgent rule, but bad photos
        rows.append({"p_normal": 0.05, "p_preplus": 0.05, "p_plus": 0.90, "plus_label": 2, "quality_ok": False})
    # the one gradable plus image looks confidently normal to the model (passes the confidence gate)
    rows.append({"p_normal": 0.98, "p_preplus": 0.01, "p_plus": 0.01, "plus_label": 2, "quality_ok": True})
    for i in range(60):  # confident normals
        rows.append({"p_normal": 0.97, "p_preplus": 0.02, "p_plus": 0.01, "plus_label": 0, "quality_ok": True})
    df = pd.DataFrame(rows).assign(ood_flag=False, split="val")
    out = tune_policy(df, target_plus_sensitivity=0.95, min_coverage=0.5)
    e2e = out["steps"]["end_to_end"]
    assert e2e["plus_referred_gradable_before"] < 0.95 and e2e["status"] == "adjusted"
    assert e2e["plus_referred_gradable"] >= 0.95
    op = evaluate_policy(df, out["thresholds"])["overall"]
    assert op["plus_referred_gradable"] >= 0.95 and op["n_plus_gradable"] == 1
    assert np.isclose(op["plus_retake_rate"], 19 / 20)


def test_tune_policy_sets_t_rop_end_to_end() -> None:
    """Step 6: the largest ROP-signs threshold that sends >= 95% of gradable validation ROP photos onward."""
    import numpy as np
    import pandas as pd

    from ropnet.safety.tuning import evaluate_policy, tune_policy

    rng = np.random.default_rng(3)
    rows = []
    for i in range(40):  # ROP (e.g. stage 2) with normal-looking plus status: only the ROP rule can refer them
        rows.append({"p_normal": 0.95, "p_preplus": 0.04, "p_plus": 0.01, "plus_label": 0, "rop_label": 1,
                     "rop_prob": float(0.30 + 0.70 * i / 39)})
    for i in range(60):  # no ROP
        rows.append({"p_normal": 0.97, "p_preplus": 0.02, "p_plus": 0.01, "plus_label": 0, "rop_label": 0,
                     "rop_prob": float(rng.uniform(0.0, 0.5))})
    df = pd.DataFrame(rows).assign(quality_ok=True, ood_flag=False, split="val")
    out = tune_policy(df, target_plus_sensitivity=0.95, min_coverage=0.5, target_rop_sensitivity=0.95)
    step = out["steps"]["rop_signs"]
    t = out["thresholds"]["t_rop"]
    assert step["status"] == "tuned" and step["t_rop"] == t
    # ROP probabilities are 0.30 .. 1.00 in 40 even steps: >= 95% of 40 means >= 38 photos, i.e. t <= the 3rd lowest
    third_lowest = 0.30 + 0.70 * 2 / 39
    assert t == pytest.approx(third_lowest, abs=1e-9)
    op = evaluate_policy(df, out["thresholds"])["overall"]
    assert op["n_rop"] == 40 and op["rop_referred_gradable"] >= 0.95
    assert op["no_rop_sent_onward_gradable"] < 1.0


def test_plus_thresholds_do_not_lean_on_the_rop_rule() -> None:
    """Steps 1-5 run with the ROP-signs rule off: adding ROP probabilities leaves t_plus / v_urg / t_review / tau_conf
    unchanged. Here the end-to-end step must lower t_plus (the clear plus photos are retakes, so the gradable plus
    photos fall short of the target); with the ROP rule on during that step it would not, because every plus photo
    also has clear ROP signs."""
    import numpy as np
    import pandas as pd

    from ropnet.safety.tuning import tune_policy

    rng = np.random.default_rng(5)
    rows = []
    for i in range(20):  # gradable plus photos with weak plus probabilities but clear ROP signs
        pp = float(0.05 + 0.45 * i / 19)
        rows.append({"p_normal": 1.0 - 1.5 * pp, "p_preplus": 0.5 * pp, "p_plus": pp, "plus_label": 2, "rop_label": 1,
                     "rop_prob": 0.99, "quality_ok": True})
    for _ in range(20):  # clear plus photos, sent back for a retake
        rows.append({"p_normal": 0.02, "p_preplus": 0.08, "p_plus": 0.9, "plus_label": 2, "rop_label": 1,
                     "rop_prob": 0.99, "quality_ok": False})
    for _ in range(70):
        p = rng.dirichlet([8, 1, 0.3])
        rows.append({"p_normal": p[0], "p_preplus": p[1], "p_plus": p[2], "plus_label": 0, "rop_label": 0,
                     "rop_prob": float(rng.uniform(0.0, 0.3)), "quality_ok": True})
    df = pd.DataFrame(rows).assign(ood_flag=False, split="val")
    out = tune_policy(df, min_coverage=0.5)
    assert out["steps"]["end_to_end"]["status"] == "adjusted"
    without = tune_policy(df.drop(columns=["rop_prob"]), min_coverage=0.5)["thresholds"]
    for k in ("t_plus", "v_urg", "t_review", "tau_conf"):
        assert out["thresholds"][k] == pytest.approx(without[k]), k


def test_evaluate_policy_does_not_count_rop_rescued_unconfident_images_as_kept():
    """Review finding (2026-10-29): a not-confident image sent to REFER_REVIEW by the ROP-signs rule has no decided plus
    label, so it is reported in ``rop_review_plus_uncertain_rate`` and left out of coverage / kept error."""
    import pandas as pd

    from ropnet.safety.tuning import evaluate_policy

    df = pd.DataFrame({
        "p_normal": [0.40, 0.95], "p_preplus": [0.35, 0.04], "p_plus": [0.25, 0.01],
        "plus_label": [0, 0], "rop_label": [1, 0], "rop_prob": [0.9, 0.01], "vsi": [None, None],
        "quality_ok": [True, True], "ood_flag": [False, False], "dataset": ["a", "a"],
    })
    th = {"tau_conf": 0.5, "t_plus": 0.5, "v_urg": 7.0, "t_review": 0.5, "t_rop": 0.5, "t_bleed": 0.5}
    o = evaluate_policy(df, th)["overall"]
    assert o["decision_counts"]["REFER_REVIEW"] == 1 and o["decision_counts"]["NO_REFERRAL"] == 1
    assert o["coverage"] == 0.5                      # only the confident image is kept
    assert o["rop_review_plus_uncertain_rate"] == 0.5
    assert o["n_kept_labeled"] == 1 and o["kept_error_rate"] == 0.0


def test_graded_floor_ignores_test_photos_and_never_tightens(tmp_path, make_fundus):
    """scripts/tune_quality.py graded_floor (2026-10-29): thresholds are relaxed from expert-graded TRAIN/VAL photos
    only (test-split photos never move them) and are never tightened."""
    from ropnet.safety.quality import DEFAULT_SCORE_PARAMS, validate_thresholds

    mod = _load_script("tune_quality")
    rows, splits = [], []
    for i in range(6):
        img = make_fundus(seed=i)
        split = "train" if i < 4 else "test"
        if i == 3 or split == "test":   # one blurred train photo; the test photos are blurred much more
            img, _ = D.apply_degradation(img, "gaussian_blur", -1)
            if split == "test":
                img, _ = D.apply_degradation(img, "gaussian_blur", -1)
        p = tmp_path / "img" / f"{i}.png"
        _write(p, img)
        rows.append({"image_id": f"g/{i}", "path": str(p), "dataset": "d", "camera": "c", "domain": "baby"})
        splits.append({"image_id": f"g/{i}", "split": split})
    pd.DataFrame(splits).to_parquet(tmp_path / "splits.parquet")
    strict = validate_thresholds({"blur_min": 1e9})
    params = dict(DEFAULT_SCORE_PARAMS)

    def floor(manifest_rows, th):
        man = tmp_path / f"m{len(manifest_rows)}.parquet"
        pd.DataFrame(manifest_rows).to_parquet(man)
        return mod.graded_floor(th, man, params, 0.3, 50, 0, splits_path=tmp_path / "splits.parquet")

    with_test, rec = floor(rows, strict)
    without_test, _ = floor(rows[:4], strict)
    assert rec["applied"] and "blur_min" in rec["relaxed"]
    assert with_test["blur_min"] == without_test["blur_min"] < 1e9   # test photos do not move the threshold
    loose = validate_thresholds({"blur_min": 0.0, "brightness_min": 0.0, "brightness_max": 255.0, "glare_max": 1.0})
    kept, rec2 = floor(rows, loose)
    assert rec2["relaxed"] == [] and all(kept[k] == loose[k] for k in rec2["before"])  # never tightened
