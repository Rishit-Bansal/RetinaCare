"""reports/softlabel_ablation.md — RQ1 / G3 / O2: soft-label ordinal training vs majority-vote training.

Arms (identical model, data and budget; only the plus targets change), three seeds each:
* soft: plus_soft = shares of the FARFUM-RoP graders' votes (one-hot elsewhere) with the soft-label CORN loss;
* hard: one-hot majority vote of the same graders (ties -> consensus), standard CORN.
Evaluated on the FARFUM-RoP TEST split (the only dataset with individual grader labels; consensus label as ground
truth) and, for transfer, on the other datasets' test splits. Metrics (B5.1): pre-plus recall, ECE on images where
graders disagree, Spearman of VSI with the grader mean, and whether model uncertainty is highest where graders disagree.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ropnet.config import REPORTS, load_config, save_json
from ropnet.eval import metrics as M
from ropnet.eval.bootstrap import patient_bootstrap_cis
from ropnet.eval.report_utils import fmt, fmt_ci, md_table, report_header, write_report
from ropnet.eval.runs import RESEARCH_HOME, grader_mean, load_run, probs_cal, recipe_sentence, selection_recipe
from ropnet.eval.task_metrics import plus_task

SEEDS = (42, 1, 2)


def arm_run(arm: str, seed: int) -> str:
    """Run of one arm and seed. The soft arm with seed 42 is the research home model (same config as sev_soft_s42 had,
    trained with the current recipe), so it is not trained twice."""
    return RESEARCH_HOME if (arm, seed) == ("soft", 42) else f"sev_{arm}_s{seed}"


def _entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=1)


def farfum_metrics(df: pd.DataFrame, n_boot: int) -> dict[str, Any]:
    d = df[(df.dataset == "farfum") & (df.plus_label >= 0)].reset_index(drop=True)
    if len(d) == 0:
        return {"n": 0}
    P = probs_cal(d)
    y = d.plus_label.to_numpy(int)
    soft = np.stack([np.asarray(s, float) for s in d.plus_soft])
    gm = grader_mean(d)
    disagree = soft.max(axis=1) < 0.999
    model_unc = _entropy(P)
    grader_unc = _entropy(soft)
    res = plus_task(d, n_boot)
    res.update({
        "n_disagree": int(disagree.sum()), "n_agree": int((~disagree).sum()),
        "ece_disagree": M.ece(P[disagree], y[disagree])["ece"] if disagree.any() else float("nan"),
        "ece_agree": M.ece(P[~disagree], y[~disagree])["ece"] if (~disagree).any() else float("nan"),
        "soft_nll": float(-(soft * np.log(np.clip(P, 1e-12, 1))).sum(1).mean()),
        "spearman_unc_grader_disagreement": M.spearman(model_unc, grader_unc),
        "auc_unc_detects_disagreement": M.auc(disagree.astype(int), model_unc),
        "mean_entropy_disagree": float(model_unc[disagree].mean()) if disagree.any() else float("nan"),
        "mean_entropy_agree": float(model_unc[~disagree].mean()) if (~disagree).any() else float("nan"),
    })
    d2 = d.assign(_y=y, _p0=P[:, 0], _p1=P[:, 1], _p2=P[:, 2], _gm=gm, _vsi=d.vsi.to_numpy(),
                  _dis=disagree.astype(int), _unc=model_unc)[["patient_id", "_y", "_p0", "_p1", "_p2", "_gm", "_vsi",
                                                              "_dis", "_unc"]]
    res["ci_extra"] = patient_bootstrap_cis(d2, {
        "auc_unc_detects_disagreement": lambda x: M.auc(x._dis, x._unc),
        "ece_disagree": lambda x: M.ece(np.stack([x._p0, x._p1, x._p2], 1)[x._dis == 1], x._y[x._dis == 1])["ece"],
    }, n_boot=n_boot)
    return res


def compute(n_boot: int = 1000) -> dict[str, Any]:
    out: dict[str, Any] = {"arms": {}, "missing": []}
    for arm in ("soft", "hard"):
        for seed in SEEDS:
            name = arm_run(arm, seed)
            r = load_run(name)
            if r is None:
                out["missing"].append(name)
                continue
            test = r.preds.get("test", pd.DataFrame())
            other = {ds: plus_task(test[test.dataset == ds], n_boot=200) for ds in ("czech",)}
            out["arms"].setdefault(arm, {})[seed] = {"run": name, "temperature": r.temperature,
                                                    "farfum_test": farfum_metrics(test, n_boot), "other_test": other}
    keys = ["auc_plus", "auc_preplus_or_worse", "qwk", "preplus_recall", "spearman_vsi_grader_mean", "ece",
            "ece_disagree", "ece_agree", "soft_nll", "spearman_unc_grader_disagreement", "auc_unc_detects_disagreement"]
    agg = {}
    for arm, seeds in out["arms"].items():
        agg[arm] = {}
        for k in keys:
            vals = [s["farfum_test"].get(k) for s in seeds.values() if s["farfum_test"].get("n", 0)]
            vals = [float(v) for v in vals if v is not None and np.isfinite(v)]
            agg[arm][k] = {"mean": float(np.mean(vals)) if vals else float("nan"),
                           "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan"), "n_seeds": len(vals)}
    out["aggregate"] = agg
    out["selection"] = selection_recipe([arm_run(a, s) for a in ("soft", "hard") for s in SEEDS])
    return out


def render(res: dict) -> list[str]:
    L = report_header("Soft labels vs majority vote (FARFUM-RoP graders)", "softlabel",
                      [f"models/runs/{arm_run('soft', 42)}/test_preds.parquet", "models/runs/sev_soft_s{1,2}/test_preds.parquet",
                       "models/runs/sev_hard_s{42,1,2}/test_preds.parquet", "reports/softlabel_ablation.json"])
    if res.get("missing"):
        L += [f"**Runs not available yet:** {', '.join(res['missing'])}.", ""]
    L += ["## Setup", "",
          "Both arms use the same EfficientNet-B3 multi-task model, data, sampler, schedule and budget; only the plus "
          "targets differ. *Soft*: vote shares of the FARFUM-RoP graders who graded the image (1–3 of the 5 graders "
          "per image in the public release) with the soft-label CORN loss. *Hard*: the majority vote of the same "
          "graders (ties broken by the official consensus). Evaluation uses the FARFUM-RoP test split with the "
          "official consensus label as ground truth, calibrated probabilities (temperature fitted on validation) and "
          f"three seeds per arm (soft seed 42 is the research home model `{arm_run('soft', 42)}`).", "",
          recipe_sentence(res.get("selection") or {}, "the soft-label and majority-vote runs"), ""]
    agg = res.get("aggregate", {})
    rows = []
    labels = {"auc_plus": "AUC plus vs rest", "auc_preplus_or_worse": "AUC pre-plus or worse", "qwk": "QWK",
              "preplus_recall": "Pre-plus recall", "spearman_vsi_grader_mean": "Spearman VSI vs grader mean",
              "ece": "ECE (all)", "ece_disagree": "ECE where graders disagree", "ece_agree": "ECE where graders agree",
              "soft_nll": "NLL against grader shares",
              "spearman_unc_grader_disagreement": "Spearman model entropy vs grader entropy",
              "auc_unc_detects_disagreement": "AUC: model entropy flags grader disagreement"}
    for k, lab in labels.items():
        cells = []
        for arm in ("soft", "hard"):
            a = agg.get(arm, {}).get(k)
            cells.append("n/a" if not a or not np.isfinite(a["mean"]) else
                         f"{a['mean']:.3f} ± {a['sd']:.3f}" if np.isfinite(a["sd"]) else f"{a['mean']:.3f}")
        rows.append([lab, *cells])
    L += ["## Mean ± SD over seeds (FARFUM-RoP test split)", "", md_table(rows, ["Metric", "Soft labels", "Majority vote"]), ""]
    rows = []
    for arm, seeds in res.get("arms", {}).items():
        for seed, s in seeds.items():
            f = s["farfum_test"]
            if not f.get("n"):
                continue
            ci = f.get("ci", {})
            rows.append([arm, seed, f"{f['n']} ({f.get('n_patients')})", fmt_ci(ci.get("auc_plus")),
                         fmt_ci(ci.get("preplus_recall")), fmt_ci(ci.get("spearman_vsi_grader_mean")),
                         fmt_ci(f.get("ci_extra", {}).get("ece_disagree")),
                         fmt_ci(f.get("ci_extra", {}).get("auc_unc_detects_disagreement")),
                         f"{fmt(f.get('mean_entropy_disagree'))} / {fmt(f.get('mean_entropy_agree'))}"])
    L += ["## Per run with patient-level bootstrap 95% CIs", "",
          md_table(rows, ["Arm", "Seed", "Images (babies)", "AUC plus", "Pre-plus recall", "Spearman VSI vs grader mean",
                          "ECE on disagreement images", "AUC entropy→disagreement", "Mean entropy disagree / agree"]), ""]
    rows = []
    for arm, seeds in res.get("arms", {}).items():
        for seed, s in seeds.items():
            c = s["other_test"].get("czech", {})
            rows.append([arm, seed, fmt(c.get("auc_plus")), fmt(c.get("ece")), c.get("n", 0)])
    L += ["## Transfer check: Czech test split (plus vs normal only; no pre-plus in this dataset)", "",
          md_table(rows, ["Arm", "Seed", "AUC plus", "ECE", "Images"]), ""]
    s, h = agg.get("soft", {}), agg.get("hard", {})
    if s and h:
        def diff(k):
            a, b = s.get(k, {}).get("mean"), h.get(k, {}).get("mean")
            return a - b if a is not None and b is not None and np.isfinite(a) and np.isfinite(b) else float("nan")
        L += ["## Reading (computed from the table above)", "",
              f"- Pre-plus recall difference (soft − hard): {fmt(diff('preplus_recall'))}.",
              f"- Spearman VSI vs grader mean difference: {fmt(diff('spearman_vsi_grader_mean'))}.",
              f"- ECE on disagreement images difference: {fmt(diff('ece_disagree'))} (negative = soft better calibrated).",
              f"- Entropy→disagreement AUC difference: {fmt(diff('auc_unc_detects_disagreement'))}.",
              "- Differences smaller than the seed SD or inside overlapping bootstrap intervals should be read as "
              "\"no clear difference\". No superiority is claimed.", ""]
    L += ["## Limitations", "",
          "- Each FARFUM-RoP image was graded by 1–3 of the 5 graders, so soft targets are coarser than five-vote shares.",
          "- Only FARFUM-RoP has individual grader labels; the other datasets contribute one-hot targets in both arms.",
          "- The i-ROP style comparison (score vs experts' mean, 0.89 in prior work) used a different score and data.", ""]
    return L


def main(n_boot: int = 1000) -> dict:
    res = compute(n_boot)
    save_json(REPORTS / "softlabel_ablation.json", M.json_safe(res))
    write_report(REPORTS / "softlabel_ablation.md", render(res))
    return res


if __name__ == "__main__":
    main()
