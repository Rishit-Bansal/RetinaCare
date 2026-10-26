"""Tune the image-quality thresholds on hand-marked images (CLAUDE.md B5.6 "Thresholds tuned on 100 hand-marked
images"; docs/INTERFACES.md section 5).

Inputs
    ``data/interim/quality_marks.csv``  columns ``image_id, label`` (labels: good, blurry, dark, bright, glare,
                                        no_fundus) plus optional ``marker`` (who marked it), ``tile``, ``dataset``,
                                        ``camera``, ``note``.
    image paths                          looked up in ``data/interim/manifest.parquet`` when it exists, otherwise
                                        (or for ids missing from it) in the ``path`` column of
                                        ``data/interim/quality_marking/sample_100.csv``.

Outputs (every number is computed from the marked images; nothing is invented)
    ``models/release/quality.json``      the thresholds used by the app + ``method`` ("rules" or "cnn") +
                                        ``tuned_on`` (with the marker provenance, e.g. an AI visual review that is
                                        pending human verification) + summary metrics on the marked images.
    ``reports/quality_tuning.json``      full tuning record: per-reason thresholds and metrics, overall confusion
                                        matrix before/after tuning, score-definition candidates, per-image scores,
                                        and (with ``--cnn``) the CNN-vs-rules comparison.

Optional CNN (``--cnn``): a small CNN (``ropnet.safety.quality_cnn``) is trained on synthetic degradations of
infant photos that are NOT in the marked set and pass the tuned rules; it replaces the rules only if its balanced
accuracy on the marked images beats the rules by more than ``quality.cnn.min_gain`` (configs/safety.yaml).

Usage::

    python scripts/tune_quality.py [--marks CSV] [--manifest PARQUET] [--sample CSV] [--out JSON] [--report JSON]
                                   [--cnn] [--cnn-sources N] [--device cpu|cuda]
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ropnet.config import DISCLAIMER, INTERIM, MANIFEST_PATH, RELEASE, REPORTS, set_seed  # noqa: E402
from ropnet.eval.metrics import json_safe  # noqa: E402
from ropnet.preprocess.pipeline import load_image  # noqa: E402
from ropnet.safety import load_safety_config  # noqa: E402
from ropnet.safety.quality import (  # noqa: E402
    DEFAULT_SCORE_PARAMS,
    DEFAULT_THRESHOLDS,
    QUALITY_LABELS,
    THRESHOLD_KEYS,
    quality_check_scores,
    quality_scores,
    validate_thresholds,
)
from ropnet.safety.tuning import tune_quality_modes  # noqa: E402

DEFAULT_MARKS = INTERIM / "quality_marks.csv"
DEFAULT_SAMPLE = INTERIM / "quality_marking" / "sample_100.csv"
SCORE_COLUMNS = ("blur", "brightness_l", "brightness_v", "glare_any", "glare_white", "fov_found", "fov_fraction", "blur_raw", "blur_normalized")


def log(msg: str) -> None:
    print(f"[tune_quality] {msg}", flush=True)


# ----------------------------------------------------------------------------------------------- inputs
def read_marks(path: Path) -> pd.DataFrame:
    """Read and validate the marks CSV (``image_id, label`` required; labels lower-cased and stripped)."""
    if not path.exists():
        raise FileNotFoundError(f"marks file not found: {path} (mark images with scripts/quality_marking_sheet.py)")
    marks = pd.read_csv(path, dtype={"image_id": str, "label": str})
    missing = {"image_id", "label"} - set(marks.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    marks = marks.dropna(subset=["image_id", "label"]).copy()
    marks["image_id"] = marks["image_id"].astype(str).str.strip()
    marks["label"] = marks["label"].astype(str).str.strip().str.lower().str.replace("-", "_")
    bad = sorted(set(marks["label"]) - set(QUALITY_LABELS))
    if bad:
        raise ValueError(f"{path}: unknown labels {bad}; allowed {list(QUALITY_LABELS)}")
    if marks["image_id"].duplicated().any():
        dup = marks.loc[marks["image_id"].duplicated(), "image_id"].tolist()[:5]
        raise ValueError(f"{path}: duplicate image_id rows, e.g. {dup}")
    if "marker" not in marks.columns:
        marks["marker"] = "unknown"
    marks["marker"] = marks["marker"].fillna("unknown").astype(str)
    return marks.reset_index(drop=True)


def resolve_paths(ids: Sequence[str], manifest_path: Path, sample_path: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Map image_id -> repo-relative path, from the manifest first and the sample CSV second.

    Returns ``(paths, source_per_id)`` where ``source_per_id`` says which file provided each path.
    """
    want = set(ids)
    paths: dict[str, str] = {}
    source: dict[str, str] = {}
    if manifest_path.exists():
        man = pd.read_parquet(manifest_path, columns=["image_id", "path"])
        man = man[man["image_id"].isin(want)]
        for iid, p in zip(man["image_id"].astype(str), man["path"].astype(str)):
            paths[iid], source[iid] = p, "manifest"
        log(f"manifest {manifest_path}: {len(paths)}/{len(want)} marked images found")
    rest = want - set(paths)
    if rest and sample_path.exists():
        smp = pd.read_csv(sample_path, dtype={"image_id": str, "path": str})
        if {"image_id", "path"} <= set(smp.columns):
            smp = smp[smp["image_id"].isin(rest)]
            for iid, p in zip(smp["image_id"].astype(str), smp["path"].astype(str)):
                paths[iid], source[iid] = p, "sample_csv"
            log(f"sample sheet {sample_path}: {sum(v == 'sample_csv' for v in source.values())} more paths")
    return paths, source


def _abs(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else ROOT / q


def score_images(paths: dict[str, str], params: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, str]]:
    """Quality scores (all score definitions) for each image; returns ``(scores_df, errors)``."""
    rows: list[dict[str, Any]] = []
    errors: dict[str, str] = {}
    for i, (iid, p) in enumerate(sorted(paths.items())):
        try:
            rgb = load_image(_abs(p))
        except (FileNotFoundError, ValueError, OSError) as exc:
            errors[iid] = f"{type(exc).__name__}: {exc}"
            continue
        s = quality_scores(rgb, params=params)
        rows.append({"image_id": iid, "path": p, "height": int(rgb.shape[0]), "width": int(rgb.shape[1]),
                     **{k: s[k] for k in SCORE_COLUMNS}})
        if (i + 1) % 25 == 0:
            log(f"scored {i + 1}/{len(paths)} images")
    cols = ["image_id", "path", "height", "width", *SCORE_COLUMNS]
    return pd.DataFrame(rows, columns=cols), errors


# ----------------------------------------------------------------------------------------------- provenance
def provenance(marks: pd.DataFrame, marks_path: Path) -> dict[str, Any]:
    """Who marked the images, so ``tuned_on`` never hides that marks are unverified."""
    counts = {str(k): int(v) for k, v in marks["marker"].value_counts().sort_index().items()}
    notes: list[str] = []
    if "note" in marks.columns:
        notes = sorted({str(n) for n in marks["note"].dropna().astype(str) if n.strip()})
    pending = any("pending human verification" in n.lower() for n in notes) or any(
        m.lower().startswith("claude") for m in counts)
    try:
        rel = marks_path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        rel = marks_path.as_posix()
    marker_txt = ", ".join(f"{m} x{c}" for m, c in counts.items())
    tuned_on = f"{len(marks)} hand-marked images ({rel}; marker: {marker_txt}"
    tuned_on += "; AI visual review pending human verification)" if pending else ")"
    return {"tuned_on": tuned_on, "markers": counts, "marks_file": rel, "pending_human_verification": pending,
            "marker_notes": notes}


# ----------------------------------------------------------------------------------------------- optional CNN
def run_cnn(marked: pd.DataFrame, rule_ok: list[bool], thresholds: dict[str, Any], manifest_path: Path,
            n_sources: int, cfg: dict[str, Any], params: dict[str, Any], device: str | None,
            seed: int) -> dict[str, Any]:
    """Train the optional CNN on unmarked infant photos that pass the tuned rules and compare on the marked set."""
    from ropnet.safety.quality_cnn import compare_with_rules, predict, save_quality_cnn, train_quality_cnn

    if not manifest_path.exists():
        return {"evaluated": False, "reason": "manifest not found: no unmarked source images for the CNN"}
    man = pd.read_parquet(manifest_path, columns=["image_id", "path", "domain"])
    pool = man[(man["domain"] == "baby") & ~man["image_id"].isin(set(marked["image_id"]))]
    pool = pool.sample(n=min(len(pool), 3 * n_sources), random_state=seed)
    sources: list[np.ndarray] = []
    for p in pool["path"].astype(str):
        try:
            rgb = load_image(_abs(p))
        except (FileNotFoundError, ValueError, OSError):
            continue
        if quality_check_scores(quality_scores(rgb, glare_mode=thresholds["glare_mode"],
                                               brightness_mode=thresholds["brightness_mode"], params=params,
                                               blur_mode=thresholds.get("blur_mode", "raw")),
                                thresholds)["ok"]:
            sources.append(rgb)
        if len(sources) >= n_sources:
            break
    if len(sources) < 10:
        return {"evaluated": False, "reason": f"only {len(sources)} unmarked source photos passed the rules"}
    log(f"training the optional quality CNN on synthetic degradations of {len(sources)} unmarked photos")
    model, history = train_quality_cnn(sources, cfg=cfg, device=device, log=log)
    images = [load_image(_abs(p)) for p in marked["path"].astype(str)]
    preds = predict(model, images, size=int(cfg.get("size", 160)), device=device)
    cmp = compare_with_rules(marked["label"].tolist(), rule_ok, [d["ok"] for d in preds],
                             min_gain=float(cfg.get("min_gain", 0.0)))
    out: dict[str, Any] = {"evaluated": True, "n_sources": len(sources), "history": history, "comparison": cmp,
                           "per_image": [{"image_id": i, "cnn_label": d["label"], "cnn_ok": d["ok"]}
                                         for i, d in zip(marked["image_id"], preds)]}
    if cmp["better"] == "cnn":
        path = RELEASE / "quality_cnn.pt"
        save_quality_cnn(model, path, {"trained_on": f"synthetic degradations of {len(sources)} unmarked photos"})
        out["model_path"] = path.relative_to(ROOT).as_posix()
    return out


# ----------------------------------------------------------------------------------------------- main
def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--marks", type=Path, default=DEFAULT_MARKS)
    ap.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    ap.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    ap.add_argument("--out", type=Path, default=RELEASE / "quality.json")
    ap.add_argument("--report", type=Path, default=REPORTS / "quality_tuning.json")
    ap.add_argument("--config", type=Path, default=None, help="safety config (default configs/safety.yaml)")
    ap.add_argument("--cnn", action="store_true", help="also train/evaluate the optional quality CNN")
    ap.add_argument("--cnn-sources", type=int, default=200)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    cfg = load_safety_config(args.config)
    qcfg = cfg.get("quality", {}) or {}
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    params = {**DEFAULT_SCORE_PARAMS, **(qcfg.get("scoring") or {})}
    base = validate_thresholds({**DEFAULT_THRESHOLDS, **(qcfg.get("thresholds") or {})})
    tcfg = qcfg.get("tuning") or {}

    marks = read_marks(args.marks)
    # Thresholds are tuned on train/val images only: marked images from the TEST split of the base patient-level
    # split are excluded so that test-split evaluations never depend on them (final audit).
    splits_p = ROOT / "data" / "interim" / "splits_base.parquet"
    n_test_marks = 0
    if splits_p.exists():
        test_ids = set(pd.read_parquet(splits_p).query("split == 'test'")["image_id"])
        n_test_marks = int(marks["image_id"].isin(test_ids).sum())
        marks = marks[~marks["image_id"].isin(test_ids)].reset_index(drop=True)
        log(f"excluded {n_test_marks} marked image(s) from the test split; tuning on {len(marks)} train/val marks")
    log(f"{len(marks)} marks: {marks['label'].value_counts().to_dict()}")
    paths, path_source = resolve_paths(marks["image_id"].tolist(), args.manifest, args.sample)
    unresolved = sorted(set(marks["image_id"]) - set(paths))
    if unresolved:
        log(f"WARNING: no path for {len(unresolved)} marked image(s), e.g. {unresolved[:3]}")
    scores, errors = score_images(paths, params)
    if errors:
        log(f"WARNING: {len(errors)} image(s) could not be read, e.g. {list(errors.items())[:2]}")
    if scores.empty:
        raise SystemExit("no marked image could be scored; nothing to tune")

    tuned = tune_quality_modes(scores, marks, base, min_positives=int(tcfg.get("min_positives_per_reason", 3)),
                               objective=str(tcfg.get("objective", "balanced_accuracy")),
                               min_specificity=tcfg.get("min_specificity"))
    res = tuned["result"]
    sel = tuned["selected"]
    thresholds = validate_thresholds({**base, **res["thresholds"], **sel})
    prov = provenance(marks, args.marks)

    marked = marks.merge(scores, on="image_id", how="inner")
    marked["glare"] = marked[f"glare_{sel['glare_mode']}"]
    marked["brightness"] = marked[f"brightness_{sel['brightness_mode']}"]
    if f"blur_{sel.get('blur_mode', 'raw')}" in marked.columns:
        marked["blur"] = marked[f"blur_{sel.get('blur_mode', 'raw')}"]
    rule_ok = [bool(quality_check_scores(r, thresholds)["ok"]) for r in marked.to_dict("records")]

    method = "rules"
    cnn_info: dict[str, Any] = {"evaluated": False, "reason": "not requested (run with --cnn)"}
    if args.cnn:
        cnn_cfg = {"seed": seed, **(qcfg.get("cnn") or {})}
        cnn_info = run_cnn(marked, rule_ok, thresholds, args.manifest, args.cnn_sources, cnn_cfg, params,
                           args.device, seed)
        if cnn_info.get("evaluated") and cnn_info["comparison"]["better"] == "cnn":
            method = "cnn"
        log(f"CNN: {cnn_info.get('comparison', {}).get('better', cnn_info.get('reason'))}")

    overall, overall_base = res["overall"], res["overall_base"]
    created = _dt.datetime.now().isoformat(timespec="seconds")
    quality_json: dict[str, Any] = {
        **{k: thresholds[k] for k in THRESHOLD_KEYS},
        "glare_mode": thresholds["glare_mode"],
        "brightness_mode": thresholds["brightness_mode"],
        "blur_mode": thresholds.get("blur_mode", "raw"),
        "method": method,
        "tuned_on": prov["tuned_on"] + f" (train/val only; {n_test_marks} test-split marks excluded)",
        "excluded_test_split_marks": n_test_marks,
        "markers": prov["markers"],
        "pending_human_verification": prov["pending_human_verification"],
        "n_marked": int(len(marks)),
        "n_scored": int(len(scores)),
        "label_counts": res["label_counts"],
        "threshold_status": {r: info["status"] for r, info in res["per_reason"].items()},
        "metrics_on_marked": {k: overall.get(k) for k in ("balanced_accuracy", "sensitivity", "specificity",
                                                         "accuracy", "confusion")},
        "objective": res["objective"],
        "scoring": params,
        "cnn_model": cnn_info.get("model_path") if method == "cnn" else None,
        "report": "reports/quality_tuning.json",
        "created": created,
        "disclaimer": DISCLAIMER,
    }
    report: dict[str, Any] = {
        "created": created,
        "disclaimer": DISCLAIMER,
        "provenance": prov,
        "inputs": {"marks": str(args.marks), "manifest": str(args.manifest), "sample": str(args.sample),
                   "path_sources": {s: sum(v == s for v in path_source.values()) for s in set(path_source.values())},
                   "unresolved_ids": unresolved, "unreadable": errors},
        "base_thresholds": {k: base[k] for k in THRESHOLD_KEYS},
        "selected_thresholds": quality_json,
        "score_definitions": {"selected": sel, "candidates": tuned["candidates"],
                              "min_mode_gain": tuned["min_mode_gain"]},
        "tuning": res,
        "improvement": {"balanced_accuracy_base": overall_base.get("balanced_accuracy"),
                        "balanced_accuracy_tuned": overall.get("balanced_accuracy")},
        "method": method,
        "cnn": cnn_info,
        "scores": scores.to_dict("records"),
        "notes": [
            "Positive class = image marked bad (any label other than 'good'); metrics are on the marked images "
            "themselves (no held-out set: 100 images), so they are optimistic.",
            "Failure types with fewer than min_positives marked images keep the provisional default threshold.",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(json_safe(quality_json), indent=2, ensure_ascii=False), encoding="utf-8")
    args.report.write_text(json.dumps(json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"thresholds: { {k: round(float(thresholds[k]), 4) for k in THRESHOLD_KEYS} } "
        f"glare_mode={thresholds['glare_mode']} brightness_mode={thresholds['brightness_mode']} method={method}")
    log(f"balanced accuracy on marked images: base {overall_base.get('balanced_accuracy')} -> "
        f"tuned {overall.get('balanced_accuracy')}")
    log(f"wrote {args.out} and {args.report}")
    return json_safe({"quality": quality_json, "report": report})


if __name__ == "__main__":
    main()
