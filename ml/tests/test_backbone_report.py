"""Backbone benchmark (reports/backbone_benchmark.md): validation-only selection, generated reasons, Swin features."""
from __future__ import annotations

import math

import pytest
import torch

from ropnet.eval import backbone_report as B

DISCLAIMER = "Screening support only. Not a diagnosis."


def test_run_names_follow_the_benchmark_rule() -> None:
    assert B.run_name("convnext", {"s42": "sev_mt_convnext_s42"}, 42) == "sev_mt_convnext_s42"
    assert B.run_name("convnext", {"s42": "sev_mt_convnext_s42"}, 1) == "sev_bb_convnext_s1"
    assert B.run_name("resnet50", {}, 42) == "sev_bb_resnet50_s42"


def test_screening_order_puts_untrained_last() -> None:
    assert B.screening_order({"a": 0.90, "b": None, "c": 0.95, "d": 0.90}) == ["c", "a", "d", "b"]


def test_choose_uses_mean_validation_score() -> None:
    best, summary = B.choose({"a": [0.95, 0.90, 0.91], "b": [0.93, 0.93, 0.94]})
    assert best == "b"  # higher mean (0.9333 vs 0.92) even though "a" had the best single seed
    assert summary["a"]["mean"] == pytest.approx(0.92) and summary["a"]["n_seeds"] == 3
    assert summary["b"]["sd"] == pytest.approx(math.sqrt(((0.93 - 0.9333333) ** 2 * 2 + (0.94 - 0.9333333) ** 2) / 2),
                                               rel=1e-4)
    assert B.choose({}) == (None, {})


def _res(conf: dict, release_key: str = "convnext") -> dict:
    def entry(k, v):
        return {"run": f"sev_bb_{k}_s42", "backbone": k, "val_multitask": v, "val_parts": {}, "best_epoch_1_based": 5,
                "epochs_run": 13, "train_minutes": 10.0, "params_m": 20.0, "cpu_ms": 100.0, "ece_farfum_test": 0.1,
                "test": {lab: {"point": v, "lo": v - 0.05, "hi": min(1.0, v + 0.05)} for lab, *_ in B.TEST_METRICS},
                "macretina_rop": {"point": v, "lo": v - 0.02, "hi": v + 0.02}}
    cands = {k: {"config": f"configs/severity_{k}.yaml", "runs": {42: entry(k, vals[0])}} for k, vals in conf.items()}
    best, summary = B.choose(conf)
    return {"release_run": "sev_mt_convnext_s42", "screen_seed": 42, "confirm_seeds": [1, 2], "top_k": 3,
            "candidates": cands, "missing": [], "screening_order": B.screening_order({k: v[0] for k, v in conf.items()}),
            "top_k_screened": list(conf), "confirmation_pending": [], "confirmation": summary, "recommended": best,
            "release_key": release_key, "selection": {}}


def test_reasons_flag_a_margin_inside_seed_noise() -> None:
    res = _res({"convnext": [0.950, 0.940, 0.960], "resnet50": [0.945, 0.930, 0.955]})
    text = "\n".join(B.reasons(res))
    assert res["recommended"] == "convnext"
    assert "Highest mean validation score among the confirmed candidates: 0.950" in text
    assert "so the two are close and the choice is not clear-cut" in text
    assert "already released (`sev_mt_convnext_s42`), so the release does not change" in text
    assert "Plus AUC Czech 1/2" in text  # test ranks are reported, not used


def test_reasons_for_a_new_backbone_require_a_go_ahead() -> None:
    res = _res({"convnext": [0.90, 0.90, 0.91], "swint": [0.96, 0.96, 0.97]})
    text = "\n".join(B.reasons(res))
    assert res["recommended"] == "swint"
    assert "larger than the largest seed SD" in text
    assert "differs from the released backbone `convnext`" in text and "go-ahead" in text


def test_render_is_a_valid_report() -> None:
    from test_eval_reports import _check_markdown  # ml/tests is on sys.path (pytest rootdir import, no __init__.py)

    res = _res({"convnext": [0.95, 0.94, 0.96], "effb0": [0.93, 0.92, 0.94]})
    res["candidates"]["vitb16"] = {"config": "configs/severity_vitb16.yaml", "runs": {}}
    res["screening_order"].append("vitb16")
    md = _check_markdown(B.render(res))
    assert "**Keep `convnext`**" in md and "| 3 | vitb16 | not trained yet |" in md
    res.update(recommended=None, confirmation={}, confirmation_pending=["effb0"])
    md = _check_markdown(B.render(res))
    assert "Not decided yet" in md and "Confirmation runs not finished for: effb0." in md


def test_swin_channels_last_features_are_permuted() -> None:
    from ropnet.models.severity import build_severity

    m = build_severity({"backbone": "swin_tiny_patch4_window7_224", "pretrained": False,
                        "backbone_kwargs": {"img_size": 224}}).eval()
    with torch.no_grad():
        out = m(torch.randn(1, 3, 224, 224), return_features=True)
    assert list(out["features"].shape) == [1, 768, 7, 7]  # [B, C, h, w], not [B, h, w, C]
    assert list(out["plus_logits"].shape) == [1, 2] and m.cam_weights().shape[0] == 768


def test_no_recommendation_while_a_top_k_candidate_is_unconfirmed(monkeypatch) -> None:
    vals = {"sev_bb_a_s42": 0.96, "sev_bb_a_s1": 0.96, "sev_bb_b_s42": 0.95, "sev_bb_b_s1": 0.95, "sev_bb_c_s42": 0.90}
    monkeypatch.setattr(B, "benchmark_config", lambda: {"screen_seed": 42, "confirm_seeds": [1], "top_k": 2,
                                                        "candidates": {"a": {}, "b": {}, "c": {}}})
    monkeypatch.setattr(B, "run_entry", lambda name, n_boot, full, points=False: (
        {"run": name, "val_multitask": vals[name], "runs": {}} if name in vals else None))
    monkeypatch.setattr(B, "release_severity_run", lambda: "sev_bb_b_s42")
    monkeypatch.setattr(B, "selection_recipe", lambda names: {})
    monkeypatch.setattr(B, "paired_vs", lambda *a: {})
    res = B.compute(n_boot=10)
    assert res["top_k_screened"] == ["a", "b"] and res["recommended"] == "a"
    del vals["sev_bb_a_s1"]  # the screening leader is still missing a seed: no decision, not "keep b"
    res = B.compute(n_boot=10)
    assert res["confirmation_pending"] == ["a"] and res["recommended"] is None


def test_reasons_show_ties_release_cost_and_clear_test_losses() -> None:
    res = _res({"convnext": [0.90, 0.90, 0.91], "swint": [0.96, 0.96, 0.97]})
    for k in ("convnext", "swint"):
        res["candidates"][k]["runs"][42]["test"]["ROP AUC SZEH"] = {"point": 1.0, "lo": 1.0, "hi": 1.0}
    res["candidates"]["convnext"]["runs"][42].update(params_m=28.0, cpu_ms=90.0)
    res["paired_vs_release"] = {"Plus AUC czech": {"point": -0.09, "lo": -0.11, "hi": -0.07},
                                "ROP AUC czech": {"point": -0.01, "lo": -0.03, "hi": 0.06},
                                "ECE FARFUM": {"point": 0.08, "lo": 0.02, "hi": 0.12, "higher_is_better": False},
                                "Macretina ROP AUC": {"point": 0.02, "lo": 0.01, "hi": 0.03, "higher_is_better": True}}
    res["candidates"]["swint"]["runs"][42].update(farfum_pred_counts={"0": 199, "1": 36, "2": 3},
                                                  farfum_true_counts={"0": 120, "1": 50, "2": 68})
    text = "\n".join(B.reasons(res))
    assert "ROP AUC SZEH 1/2 (tied with 1 other)" in text
    assert "released `convnext`: 28.0 M, 90 ms" in text
    assert "seed 42 is worse than the released model on Plus AUC czech" in text and "ROP AUC czech:" not in text
    assert "is worse than the released model on ECE FARFUM" in text  # lower ECE is better
    assert "is better than the released model on Macretina ROP AUC" in text
    assert "plus for 199 / 36 / 3 images (graders' consensus: 120 / 50 / 68)" in text
    md = "\n".join(B.render(res))
    assert "**Best on validation: `swint`**" in md and "Not adopted" in md and "**Keep" not in md


def test_param_count_excludes_batchnorm_buffers() -> None:
    m = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1), torch.nn.BatchNorm2d(4))
    assert B.param_count_m(m) * 1e6 == pytest.approx(3 * 4 + 4 + 4 + 4)  # conv weight+bias, BN weight+bias
    assert sum(v.numel() for v in m.state_dict().values()) == 33  # + running mean/var and the batch counter


def test_pretraining_data_from_timm_tags() -> None:
    assert B.pretraining_data("convnext_tiny.in12k_ft_in1k") == "ImageNet-12k"
    assert B.pretraining_data("deit3_base_patch16_224.fb_in22k_ft_in1k") == "ImageNet-22k"
    assert B.pretraining_data("resnet50.a1_in1k") == "ImageNet-1k"
    assert B.pretraining_data(None) is None


def test_headline_when_the_release_is_not_a_candidate() -> None:
    res = _res({"convnext": [0.95, 0.94, 0.96], "effb0": [0.93, 0.92, 0.94]}, release_key=None)
    res["release_run"] = "sev_final_release"
    md = "\n".join(B.render(res))
    assert "**Keep" not in md and "`sev_final_release`, which is not one of the benchmark candidates" in md


def test_seed_spread_of_test_points() -> None:
    res = _res({"convnext": [0.95, 0.94, 0.96], "effb0": [0.93, 0.92, 0.94]})
    for k, vals in (("convnext", (0.9, 0.8, 0.7)), ("effb0", (0.6, 0.6, 0.6))):
        for seed, v in zip((42, 1, 2), vals):
            res["candidates"][k]["runs"].setdefault(seed, {})["test_points"] = {"Plus QWK FARFUM": v}
    sp = B.seed_spread(res)
    assert sp["convnext"]["Plus QWK FARFUM"]["mean"] == pytest.approx(0.8)
    assert sp["convnext"]["Plus QWK FARFUM"]["sd"] == pytest.approx(0.1) and sp["effb0"]["Plus QWK FARFUM"]["n"] == 3
    text = "\n".join(B.seed_spread_section(res))
    assert "the largest seed SD above is 0.100 (Plus QWK FARFUM, `convnext`)" in text


def test_owner_decision_is_shown() -> None:
    res = _res({"convnext": [0.90, 0.90, 0.91], "swint": [0.96, 0.96, 0.97]})
    res["owner_decision"] = {"date": "2026-10-31", "keep": "convnext", "reason": "Close on validation."}
    md = "\n".join(B.render(res))
    assert "(project owner's decision below)" in md and "until the project owner decides" not in md
    assert "2026-10-31: keep `convnext`, the released backbone (`sev_mt_convnext_s42`). Reason: Close on validation." in md
