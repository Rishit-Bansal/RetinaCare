"""reports/backbone_benchmark.md — which severity backbone to keep (CLAUDE.md B5.1, O1; benchmark of 2026-10-30).

Design (``backbone_benchmark`` in configs/experiments.yaml):
* Every candidate is the same multi-task severity model, data, splits, sampler, schedule, budget and checkpoint
  selection (``val_multitask``); only the timm backbone changes.
* **Selection uses validation only (B0.3).** Screening: every candidate with seed 42, ranked by the best validation
  ``val_multitask``. Confirmation: the ``top_k`` screened candidates are trained again with ``confirm_seeds``; the
  recommended backbone is the confirmed candidate with the highest mean validation score over its seeds.
* Test-split metrics, the never-trained-on Macretina set, size and CPU latency are **reported, never used to choose**.
  Paired patient-bootstrap differences against the released model put the test differences in context.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from ropnet.config import CONFIGS, REPORTS, RUNS, load_config, save_json
from ropnet.eval import metrics as M
from ropnet.eval.report_utils import fmt, fmt_ci, md_table, report_header, write_report
from ropnet.eval.runs import load_run, recipe_sentence, release_severity_run, selection_recipe
from ropnet.eval.task_metrics import plus_task, rop_task, stage_task

#: Home-test metrics per candidate: (label, task, dataset, metric key).
TEST_METRICS = (
    ("Plus AUC FARFUM", "plus", "farfum", "auc_plus"),
    ("Plus AUC Czech", "plus", "czech", "auc_plus"),
    ("Plus QWK FARFUM", "plus", "farfum", "qwk"),
    ("ROP AUC Czech", "rop", "czech", "auc"),
    ("ROP AUC HVDROPDB", "rop", "hvdropdb", "auc"),
    ("ROP AUC SZEH", "rop", "szeh", "auc"),
    ("Stage QWK Czech", "stage", "czech", "qwk"),
    ("Stage QWK SZEH", "stage", "szeh", "qwk"),
)
VAL_PARTS = ("val_plus_macro_auc", "val_rop_auc", "val_stage_qwk")
TASK_FN = {"plus": plus_task, "rop": rop_task, "stage": stage_task}


def benchmark_config() -> dict[str, Any]:
    p = CONFIGS / "experiments.yaml"
    return dict((load_config(p) if p.exists() else {}).get("backbone_benchmark") or {})


def run_name(key: str, cand: dict, seed: int, screen_seed: int = 42) -> str:
    """Run of candidate ``key`` with ``seed``: its explicit ``s42`` name for the screening seed, else sev_bb_<key>_s<seed>."""
    if seed == screen_seed and cand.get("s42"):
        return str(cand["s42"])
    return f"sev_bb_{key}_s{seed}"


def screening_order(scores: dict[str, float | None]) -> list[str]:
    """Candidates by validation score, best first; candidates without a score last (stable)."""
    return sorted(scores, key=lambda k: (scores[k] is None, -(scores[k] or 0.0)))


def choose(confirmed: dict[str, list[float]]) -> tuple[str | None, dict[str, dict]]:
    """Recommended candidate = highest mean validation score among candidates with every confirmation seed."""
    summary = {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"),
                   "n_seeds": len(v)} for k, v in confirmed.items() if v}
    if not summary:
        return None, summary
    best = max(summary, key=lambda k: summary[k]["mean"])
    return best, summary


def param_count_m(model) -> float:
    """Trainable-or-not parameters (millions); BatchNorm running statistics are buffers and are not counted."""
    return float(sum(p.numel() for p in model.parameters()) / 1e6)


def pretrained_weights(model) -> str | None:
    """timm pretrained weights the backbone was initialised from (e.g. ``convnext_tiny.in12k_ft_in1k``)."""
    pc = dict(getattr(model.backbone, "pretrained_cfg", None) or {})
    if pc.get("architecture") and pc.get("tag"):
        return f"{pc['architecture']}.{pc['tag']}"
    return pc.get("hf_hub_id") or pc.get("architecture")


def pretraining_data(weights: str | None) -> str | None:
    """Pretraining image set named by a timm weight tag (``in12k_ft_in1k`` -> ImageNet-12k)."""
    tag = str(weights or "").rsplit(".", 1)[-1]
    for key, name in (("in22k", "ImageNet-22k"), ("in21k", "ImageNet-21k"), ("in12k", "ImageNet-12k"),
                      ("in1k", "ImageNet-1k")):
        if key in tag:
            return name
    return None


def model_info(name: str, size: int, reps: int = 5) -> dict[str, Any]:
    """Size, pretrained weights, stochastic depth and median PyTorch CPU forward time (ms, one image at the training
    size, on this machine) of a run's model, rebuilt from its saved config."""
    import torch

    from ropnet.models.severity import build_severity

    if load_run(name) is None:
        return {}
    cfg = load_config(RUNS / name / "config.yaml").get("model") or {}
    m = build_severity(cfg, pretrained=False).eval()
    drop_path = max([float(mod.drop_prob) for mod in m.modules() if type(mod).__name__ == "DropPath"] or [0.0])
    x = torch.randn(1, 3, size, size)
    times = []
    with torch.no_grad():
        m(x)
        for _ in range(reps):
            t = time.perf_counter()
            m(x)
            times.append((time.perf_counter() - t) * 1000)
    return {"params_m": param_count_m(m), "weights": pretrained_weights(m), "drop_path_max": drop_path,
            "cpu_ms": float(np.median(times))}


def run_entry(name: str, n_boot: int, full: bool, points: bool = False) -> dict[str, Any] | None:
    """Validation summary of a run; with ``points`` also its test / Macretina point estimates (for the
    seed-to-seed spread), with ``full`` also their bootstrap CIs, size and CPU latency."""
    r = load_run(name)
    if r is None:
        return None
    m = r.metrics
    hist = m.get("history") or []
    be = m.get("best_epoch")
    best_row = hist[be] if isinstance(be, int) and 0 <= be < len(hist) else {}
    entry = {"run": name, "backbone": m.get("backbone"), "seed": m.get("seed"), "val_multitask": m.get("best_val_metric"),
             "val_parts": {k: best_row.get(k) for k in VAL_PARTS}, "best_epoch_1_based": (be + 1) if isinstance(be, int)
             else None, "epochs_run": m.get("epochs_run"), "early_stopped": m.get("early_stopped"),
             "train_minutes": round(sum(float(h.get("epoch_seconds") or 0) for h in hist) / 60, 1)}
    if not (full or points):
        return entry
    tests, extra = _test_eval(r, name, n_boot if full else 1)
    entry["test_points"] = {**{lab: (v or {}).get("point") for lab, v in tests.items()},
                            "ECE FARFUM": extra["ece_farfum_test"],
                            "Macretina ROP AUC": (extra.get("macretina_rop") or {}).get("point")}
    if full:
        entry.update(test=tests, **extra, **model_info(name, int(m.get("size") or 448)))
    return entry


def _test_eval(r, name: str, n_boot: int) -> tuple[dict, dict]:
    """Seed-level test metrics (TEST_METRICS with CIs), FARFUM ECE and predicted-class counts, Macretina ROP AUC."""
    from ropnet.eval import external as X
    from ropnet.eval.lodo_report import _dedupe

    test = _dedupe(r.preds.get("test", pd.DataFrame()))
    tests, extra = {}, {"ece_farfum_test": None}
    for label, task, ds, key in TEST_METRICS:
        res = TASK_FN[task](test[test.dataset == ds], n_boot) if len(test) else {"n": 0}
        ci = (res.get("ci") or {}).get(key)
        tests[label] = ci if ci else ({"point": res.get(key)} if res.get("n") else None)
        if (task, ds) == ("plus", "farfum"):
            y = test[(test.dataset == ds) & (test.plus_label >= 0)].plus_label.astype(int)
            extra.update(ece_farfum_test=res.get("ece"), farfum_pred_counts=res.get("pred_class_counts"),
                         farfum_true_counts={str(k): int(v) for k, v in y.value_counts().sort_index().items()})
    if X.available():
        extra["macretina_rop"] = (rop_task(X.severity_preds(name), n_boot).get("ci") or {}).get("auc")
    return tests, extra


def _plus_p(m: pd.DataFrame, s: str) -> np.ndarray:
    return m[[f"p_normal_cal{s}", f"p_preplus_cal{s}", f"p_plus_cal{s}"]].to_numpy(np.float64)


def _qwk(y, pred, k: int) -> float:
    y = np.asarray(y, int)
    return M.quadratic_weighted_kappa(y, pred, n_classes=k) if np.unique(y).size > 1 else float("nan")


def _stage_p(m: pd.DataFrame, s: str) -> np.ndarray:
    cols = sorted([c for c in m.columns if c.startswith("stage_p") and c.endswith(s)], key=lambda c: int(c[7:-len(s)]))
    return m[cols].to_numpy(np.float64)


PLUS_COLS = ["p_normal_cal", "p_preplus_cal", "p_plus_cal"]
#: Paired test comparisons with the release: label -> (dataset, label column, metric(merged, suffix), higher is better).
PAIRED = {
    "Plus AUC FARFUM": ("farfum", "plus_label", lambda m, s: M.auc((m.plus_label == 2).astype(int), m[f"p_plus_cal{s}"]), True),
    "Plus AUC Czech": ("czech", "plus_label", lambda m, s: M.auc((m.plus_label == 2).astype(int), m[f"p_plus_cal{s}"]), True),
    "Plus QWK FARFUM": ("farfum", "plus_label", lambda m, s: _qwk(m.plus_label, _plus_p(m, s).argmax(1), 3), True),
    "ECE FARFUM": ("farfum", "plus_label", lambda m, s: M.ece(_plus_p(m, s), m.plus_label.to_numpy(int))["ece"], False),
    "ROP AUC Czech": ("czech", "rop_label", lambda m, s: M.auc(m.rop_label, m[f"rop_prob{s}"]), True),
    "ROP AUC SZEH": ("szeh", "rop_label", lambda m, s: M.auc(m.rop_label, m[f"rop_prob{s}"]), True),
    "Stage QWK Czech": ("czech", "stage_label", lambda m, s: _qwk(m.stage_label, _stage_p(m, s).argmax(1),
                                                                  _stage_p(m, s).shape[1]), True),
    "Stage QWK SZEH": ("szeh", "stage_label", lambda m, s: _qwk(m.stage_label, _stage_p(m, s).argmax(1),
                                                                _stage_p(m, s).shape[1]), True),
}


def paired_vs(release: str, other: str, n_boot: int) -> dict[str, Any]:
    """Paired patient-bootstrap test differences other − release on the same images (context, not selection)."""
    from ropnet.eval import external as X
    from ropnet.eval.adult_report import paired_diff
    from ropnet.eval.lodo_report import _dedupe

    ra, rb = load_run(release), load_run(other)
    if ra is None or rb is None:
        return {}
    ta, tb = _dedupe(ra.preds["test"]), _dedupe(rb.preds["test"])
    out = {}
    for label, (ds, ycol, fn, higher) in PAIRED.items():
        pred = {"plus_label": PLUS_COLS, "rop_label": ["rop_prob"],
                "stage_label": [c for c in ta.columns if c.startswith("stage_p")]}[ycol]
        a = ta[(ta.dataset == ds) & (ta[ycol] >= 0)][["image_id", "patient_id", ycol, *pred]]
        b = tb[(tb.dataset == ds) & (tb[ycol] >= 0)][["image_id", "patient_id", *pred]]
        out[label] = {**paired_diff(a, b, fn, n_boot), "higher_is_better": higher}
    if X.available():
        a, b = X.severity_preds(release), X.severity_preds(other)
        a = a[a.rop_label >= 0][["image_id", "patient_id", "rop_label", "rop_prob"]]
        b = b[b.rop_label >= 0][["image_id", "patient_id", "rop_prob"]]
        out["Macretina ROP AUC"] = {**paired_diff(a, b, PAIRED["ROP AUC SZEH"][2], n_boot), "higher_is_better": True}
    return {k: {**v, "n_boot": n_boot} for k, v in out.items()}  # n_boot lets fmt_ci flag sparse resamples


def compute(n_boot: int = 1000) -> dict[str, Any]:
    cfg = benchmark_config()
    cands: dict[str, dict] = dict(cfg.get("candidates") or {})
    screen = int(cfg.get("screen_seed", 42))
    confirm = [int(s) for s in cfg.get("confirm_seeds") or []]
    top_k = int(cfg.get("top_k", 3))
    release = release_severity_run()
    out: dict[str, Any] = {"release_run": release, "screen_seed": screen, "confirm_seeds": confirm, "top_k": top_k,
                           "candidates": {}, "missing": []}
    for key, cand in cands.items():
        runs = {}
        for seed in [screen, *confirm]:
            name = run_name(key, cand, seed, screen)
            e = run_entry(name, n_boot, full=seed == screen, points=True)
            if e is None:
                if seed == screen:
                    out["missing"].append(name)
                continue
            runs[seed] = e
        out["candidates"][key] = {"config": cand.get("config"), "runs": runs}
    scores = {k: (c["runs"].get(screen) or {}).get("val_multitask") for k, c in out["candidates"].items()}
    order = screening_order(scores)
    out["screening_order"] = order
    top = [k for k in order if scores[k] is not None][:top_k]
    out["top_k_screened"] = top
    confirmed = {k: [e["val_multitask"] for e in out["candidates"][k]["runs"].values() if e.get("val_multitask") is not None]
                 for k in top}
    complete = {k: v for k, v in confirmed.items() if len(v) == 1 + len(confirm)}
    out["confirmation_pending"] = sorted(set(top) - set(complete))
    best, summary = choose(complete)
    if out["confirmation_pending"]:  # no decision until every top-k candidate has all its seeds
        best = None
    out["confirmation"] = summary
    out["recommended"] = best
    rel_key = next((k for k, c in cands.items() if run_name(k, c, screen, screen) == release), None)
    out["release_key"] = rel_key
    if best and rel_key and best != rel_key:
        out["paired_vs_release"] = paired_vs(release, run_name(best, cands[best], screen, screen), n_boot)
    out["owner_decision"] = {k: str(v) for k, v in (cfg.get("owner_decision") or {}).items()}
    out["selection"] = selection_recipe([e["run"] for c in out["candidates"].values() for e in c["runs"].values()])
    return out


def _test_rank(res: dict, key: str, label: str) -> tuple[int, int, int]:
    """Rank (1 = best), number of candidates and number of others tied (to 3 decimals, as printed) with candidate
    ``key`` on a seed-42 test metric."""
    vals = {k: ((c["runs"].get(res["screen_seed"]) or {}).get("test") or {}).get(label) for k, c in res["candidates"].items()}
    pts = {k: round(float(v["point"]), 3) for k, v in vals.items()
           if v and v.get("point") is not None and np.isfinite(v["point"])}
    if key not in pts:
        return 0, len(pts), 0
    return (1 + sum(1 for v in pts.values() if v > pts[key]), len(pts),
            sum(1 for k, v in pts.items() if k != key and v == pts[key]))


def _rank_text(label: str, r: int, n: int, tied: int) -> str:
    return f"{label} {r}/{n}" + (f" (tied with {tied} other{'s' if tied > 1 else ''})" if tied else "")


def _release_entry(res: dict) -> dict:
    rel = res.get("release_key")
    return ((res["candidates"].get(rel) or {}).get("runs") or {}).get(res["screen_seed"]) or {} if rel else {}


def reasons(res: dict) -> list[str]:
    """Generated reasons for the recommendation (every number read from ``res``)."""
    best, conf = res.get("recommended"), res.get("confirmation") or {}
    if not best:
        return []
    s = conf[best]
    others = sorted(((k, v) for k, v in conf.items() if k != best), key=lambda kv: -kv[1]["mean"])
    sd = max([v["sd"] for v in conf.values() if np.isfinite(v["sd"])] or [float("nan")])
    L = [f"Highest mean validation score among the confirmed candidates: {fmt(s['mean'])} ± {fmt(s['sd'])} over "
         f"{s['n_seeds']} seeds (val_multitask; validation data only)."]
    if others:
        k2, v2 = others[0]
        margin = s["mean"] - v2["mean"]
        L.append(f"Margin over the runner-up `{k2}` ({fmt(s['mean'], 4)} vs {fmt(v2['mean'], 4)}): {fmt(margin, 4)}"
                 + (", smaller than the largest seed SD among the confirmed candidates "
                    f"({fmt(sd, 4)}), so the two are close and the choice is not clear-cut." if np.isfinite(sd) and margin < sd
                    else (f", larger than the largest seed SD ({fmt(sd, 4)})." if np.isfinite(sd) else ".")))
    ranks = []
    for label, *_ in TEST_METRICS:
        r, n, tied = _test_rank(res, best, label)
        if r:
            ranks.append(_rank_text(label, r, n, tied))
    if ranks:
        L.append("Seed-42 test ranks (reported, not used to choose): " + ", ".join(ranks) + ".")
    e = (res["candidates"][best]["runs"].get(res["screen_seed"]) or {})
    rel, re_ = res.get("release_key"), _release_entry(res)
    if e.get("params_m") is not None:
        L.append(f"Size and speed: {fmt(e['params_m'], 1)} M parameters, {fmt(e.get('cpu_ms'), 0)} ms per image on "
                 "this laptop's CPU (PyTorch, batch 1)"
                 + (f"; released `{rel}`: {fmt(re_['params_m'], 1)} M, {fmt(re_.get('cpu_ms'), 0)} ms."
                    if rel and rel != best and re_.get("params_m") is not None else "."))
    for metric, d in (res.get("paired_vs_release") or {}).items():
        lo, hi = d.get("lo"), d.get("hi")
        if lo is None or hi is None or not (np.isfinite(lo) and np.isfinite(hi)) or lo <= 0 <= hi:
            continue
        better = (lo > 0) == bool(d.get("higher_is_better", True))
        L.append(f"On the test split (reported, not used to choose) `{best}` seed {res.get('screen_seed')} is "
                 f"{'better' if better else 'worse'} than the released model on {metric}: paired difference {fmt_ci(d)} "
                 "(95% CI excludes 0; it covers patient sampling for this one seed, not training-seed variation).")
    for k in [best] + ([rel] if rel and rel != best else []):
        ek = (res["candidates"][k]["runs"].get(res["screen_seed"]) or {})
        pc, tc = ek.get("farfum_pred_counts"), ek.get("farfum_true_counts")
        if pc and tc:
            L.append(f"FARFUM test split, `{k}` seed {res.get('screen_seed')}: calibrated top class normal / pre-plus / "
                     f"plus for {' / '.join(str(pc.get(c, 0)) for c in '012')} images (graders' consensus: "
                     f"{' / '.join(str(tc.get(c, 0)) for c in '012')}).")
    if rel and best == rel:
        L.append(f"It is the backbone already released (`{res.get('release_run')}`), so the release does not change.")
    elif rel:
        L.append(f"It differs from the released backbone `{rel}` (`{res.get('release_run')}`); switching needs a new "
                 "ONNX export and safety thresholds re-tuned on validation, and is done only on the project owner's "
                 "go-ahead.")
    return L


SPREAD_METRICS = (*[lab for lab, *_ in TEST_METRICS], "ECE FARFUM", "Macretina ROP AUC")


def seed_spread(res: dict) -> dict[str, dict[str, dict]]:
    """Test point estimates of the confirmed candidates over all their seeds: candidate -> metric -> mean/sd/n."""
    out = {}
    for k in res.get("top_k_screened") or []:
        runs = res["candidates"][k]["runs"]
        for lab in SPREAD_METRICS:
            v = [float(e["test_points"][lab]) for e in runs.values()
                 if (e.get("test_points") or {}).get(lab) is not None and np.isfinite(e["test_points"][lab])]
            if v:
                out.setdefault(k, {})[lab] = {"mean": float(np.mean(v)), "n": len(v),
                                              "sd": float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")}
    return out


def seed_spread_section(res: dict) -> list[str]:
    sp = seed_spread(res)
    if not sp:
        return []
    rows = [[k, *[(f"{fmt(d['mean'])} ± {fmt(d['sd'])}" if np.isfinite(d["sd"]) else fmt(d["mean"]))
                  if (d := sp[k].get(lab)) else "n/a" for lab in SPREAD_METRICS],
             max(d["n"] for d in sp[k].values())] for k in sp]
    L = ["## Test split across training seeds (top screened candidates; reported, not used to choose)", "",
         "Mean ± SD of the test point estimates over each candidate's seeds (" + ", ".join(
             f"s{s}" for s in [res.get("screen_seed"), *(res.get("confirm_seeds") or [])]) + "). ECE: lower is better.",
         "", md_table(rows, ["Candidate", *SPREAD_METRICS, "Seeds"]), ""]
    sds = [(d["sd"], lab, k) for k, m in sp.items() for lab, d in m.items() if np.isfinite(d["sd"])]
    if sds:
        sd, lab, k = max(sds)
        L += [f"Test results move with the training seed: the largest seed SD above is {fmt(sd)} ({lab}, `{k}`). "
              "Single-seed test differences between backbones, including the paired intervals below (which cover "
              "patient sampling only), should be read against this spread.", ""]
    return L


def render(res: dict) -> list[str]:
    L = report_header("Severity backbone benchmark", "backbone",
                      ["configs/experiments.yaml (backbone_benchmark)", "models/runs/sev_bb_*/", "models/runs/sev_mt_*/",
                       "reports/backbone_benchmark.json"])
    if res.get("missing"):
        L += [f"**Runs not available yet:** {', '.join(res['missing'])}.", ""]
    L += ["## Protocol", "",
          "Every candidate is the same multi-task severity model (plus, ROP and stage heads), data, patient-level "
          "splits, sampler, schedule and budget, with no stochastic depth; only the backbone and its ImageNet "
          "pretrained weights (Weights column) change. "
          + recipe_sentence(res.get("selection") or {}, "the benchmark runs") +
          f" Screening ranks every candidate by its seed-{res.get('screen_seed')} validation score; the top "
          f"{res.get('top_k')} are retrained with seeds {', '.join(map(str, res.get('confirm_seeds') or []))} and the "
          "recommendation is the highest mean validation score. Test, Macretina, size and speed columns are reported "
          "only and were never used to choose.", ""]
    rows = []
    for rank, key in enumerate(res.get("screening_order") or [], 1):
        e = res["candidates"][key]["runs"].get(res["screen_seed"])
        if not e:
            rows.append([rank, key, "not trained yet", "", "", "", "", "", "", ""])
            continue
        vp = e.get("val_parts") or {}
        rows.append([rank, key, f"`{e.get('weights') or e['backbone']}`", fmt(e["val_multitask"]),
                     fmt(vp.get("val_plus_macro_auc")), fmt(vp.get("val_rop_auc")), fmt(vp.get("val_stage_qwk")),
                     f"{e.get('best_epoch_1_based')} of {e.get('epochs_run')}", fmt(e.get("train_minutes"), 1),
                     fmt(e.get("drop_path_max"), 1)])
    L += [f"## Screening (seed {res.get('screen_seed')}, validation only)", "",
          md_table(rows, ["Rank", "Candidate", "Weights", "Val score", "Val plus macro-AUC", "Val ROP AUC",
                          "Val stage QWK", "Best epoch (of epochs run)", "Train min", "Stochastic depth"]), ""]
    conf = res.get("confirmation") or {}
    if res.get("top_k_screened"):
        rows = []
        for k in res["top_k_screened"]:
            seeds = res["candidates"][k]["runs"]
            c = conf.get(k)
            rows.append([k, ", ".join(f"s{s} {fmt(e['val_multitask'])}" for s, e in seeds.items()),
                         f"{fmt(c['mean'])} ± {fmt(c['sd'])}" if c else "pending"])
        L += ["## Confirmation (top screened candidates, all seeds, validation only)", "",
              md_table(rows, ["Candidate", "Validation score per seed", "Mean ± SD"]), ""]
        if res.get("confirmation_pending"):
            L += [f"Confirmation runs not finished for: {', '.join(res['confirmation_pending'])}.", ""]
    rows = []
    for key in res.get("screening_order") or []:
        e = res["candidates"][key]["runs"].get(res["screen_seed"])
        if not e:
            continue
        rows.append([key, *[fmt_ci(e["test"].get(label)) if e["test"].get(label) else "n/a" for label, *_ in TEST_METRICS],
                     fmt_ci(e.get("macretina_rop")) if e.get("macretina_rop") else "n/a", fmt(e.get("ece_farfum_test")),
                     fmt(e.get("params_m"), 1), fmt(e.get("cpu_ms"), 0)])
    L += [f"## Test split and unseen Macretina (seed {res.get('screen_seed')}; reported, not used to choose)", "",
          "Patient-level bootstrap 95% CIs. \"[k/1000 valid resamples]\" marks an interval where fewer than 90% of the "
          "resamples contained both classes; it is built from those k. HVDROPDB and Macretina duplicates counted once (as in reports/lodo_results.md). "
          "Macretina was never used for training or tuning by any model.", "",
          md_table(rows, ["Candidate", *[lab for lab, *_ in TEST_METRICS], "Macretina ROP AUC", "ECE FARFUM",
                          "Params (M)", "CPU ms/image"]), ""]
    L += seed_spread_section(res)
    best = res.get("recommended")
    L += ["## Recommendation", ""]
    if best:
        bb = (res["candidates"][best]["runs"].get(res["screen_seed"]) or {}).get("backbone")
        rel = res.get("release_key")
        head = (f"**Keep `{best}`** (`{bb}`), the released backbone." if rel and best == rel else
                f"**Best on validation: `{best}`** (`{bb}`). Not adopted: the app keeps serving "
                + (f"`{rel}` (`{res.get('release_run')}`)" if rel else
                   f"`{res.get('release_run')}`, which is not one of the benchmark candidates,")
                + (" (project owner's decision below)." if res.get("owner_decision") else
                   " until the project owner decides."))
        L += [head, "", *[f"- {r}" for r in reasons(res)], ""]
        pv = res.get("paired_vs_release") or {}
        if pv:
            L += [f"Paired test differences `{best}` − released `{res.get('release_run')}` (seed "
                  f"{res.get('screen_seed')}, same images, patient bootstrap 95% CI; an interval containing 0 means no "
                  "clear difference):", "",
                  md_table([[k, fmt_ci(v), "higher" if v.get("higher_is_better", True) else "lower"]
                            for k, v in pv.items()], ["Metric", "Difference", "Better is"]), ""]
        dec = res.get("owner_decision") or {}
        if dec.get("keep"):
            rel = res.get("release_key")
            L += ["### Project owner's decision", "",
                  f"{dec.get('date', '')}: keep `{dec['keep']}`"
                  + (f", the released backbone (`{res.get('release_run')}`)." if dec["keep"] == rel else
                     f"; the released backbone is still `{rel or res.get('release_run')}`, so the release has not been "
                     "switched yet.")
                  + (f" Reason: {dec['reason']}" if dec.get("reason") else ""), ""]
    else:
        L += ["Not decided yet: the confirmation runs of the top screened candidates are not all finished.", ""]
    L += ["## Limitations", "",
          "- One training budget and recipe for every backbone (tuned for EfficientNet-B3); a backbone might do better "
          "with its own learning rate or input size.",
          "- Validation and test sets are small (few plus babies), so close scores are within noise; the seed SD is "
          "shown for the confirmed candidates.",
          "- CPU latency is a PyTorch measurement on this laptop, not the ONNX Runtime service."]
    data = {k: pretraining_data(e.get("weights")) for k, c in res.get("candidates", {}).items()
            for e in [c["runs"].get(res.get("screen_seed"))] if e and e.get("weights")}
    other = {k: v for k, v in data.items() if v and v != "ImageNet-1k"}
    if data:
        L.append("- The pretrained weights come from different timm training recipes (Weights column)"
                 + (", and " + ", ".join(f"{k} was pretrained on {v} before ImageNet-1k fine-tuning"
                                         for k, v in other.items()) + " (the others on ImageNet-1k only)" if other else "")
                 + ", so the comparison is of backbone plus pretraining, not of architecture alone.")
    dp = {k: e.get("drop_path_max") for k, c in res.get("candidates", {}).items()
          for e in [c["runs"].get(res.get("screen_seed"))] if e}
    if any(dp.values()):
        L.append("- Stochastic depth is not the same for every candidate: "
                 + ", ".join(f"{k} {fmt(v, 1)}" for k, v in dp.items() if v) + " (Stochastic depth column).")
    elif "swint" in dp:
        L.append("- Swin-T's timm default adds stochastic depth (drop_path_rate 0.1); it is set to 0 here like every "
                 "other candidate. The first Swin-T runs, trained with the default, are kept in models/runs/_superseded/.")
    return L + [""]


def main(n_boot: int = 1000) -> dict:
    res = compute(n_boot)
    save_json(REPORTS / "backbone_benchmark.json", M.json_safe(res))
    write_report(REPORTS / "backbone_benchmark.md", render(res))
    return res


if __name__ == "__main__":
    main()
