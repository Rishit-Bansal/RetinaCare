"""Export trained runs to the ONNX release bundle (CLAUDE.md B8, B11 ``make export``; docs/INTERFACES.md section 6).

    python scripts/export_onnx.py --severity models/runs/sev_mt_convnext_s42 --vessel models/runs/vessel_pseudo_r1 \
        --disc models/runs/disc --ridge models/runs/ridge --out models/release

Each ``--<component>`` takes a run directory (``best.pt`` preferred) or a checkpoint file; components left out are
not exported (the ML service runs them in stub mode). Writes ``severity.onnx``, ``vessel.onnx``, ``disc.onnx``,
``ridge.onnx`` (opset 17, dynamic batch), ``<name>.verify.json`` (onnxruntime vs PyTorch, max abs diff < 1e-3),
``calibration.json`` (copied from the severity run) and ``release.json`` (model version, input sizes, SHA-256
hashes). Exit code 1 if any verification fails. Screening support only. Not a diagnosis.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

from ropnet.config import RELEASE, ROOT, RUNS, load_config, load_json
from ropnet.train.export import build_release


def default_runs() -> dict[str, str | None]:
    """Release components from configs/experiments.yaml (`release:`); used when no --component is given.

    The vessel model is the candidate with the best infant VALIDATION Dice (never the held-out test Dice)."""
    rel = load_config(ROOT / "configs" / "experiments.yaml").get("release", {})
    out: dict[str, str | None] = {}
    for comp in ("severity", "disc", "ridge"):
        name = rel.get(comp)
        out[comp] = str(RUNS / name) if name and (RUNS / name / "DONE").exists() else None
    spec = str(rel.get("vessel", ""))
    cands = [c.strip() for c in spec.split("[", 1)[-1].rstrip("]").split(",")] if "[" in spec else [spec]
    best, best_dice = None, -1.0
    for c in cands:
        m = RUNS / c / "metrics.json"
        if not (RUNS / c / "DONE").exists() or not m.exists():
            continue
        met = load_json(m)
        if met.get("skipped"):
            continue
        d = (met.get("val") or {}).get("dice_mean")
        if d is not None and d > best_dice:
            best, best_dice = c, d
    out["vessel"] = str(RUNS / best) if best else None
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Export severity + U-Net runs to ONNX (models/release).")
    p.add_argument("--severity", default=None, help="severity run dir or checkpoint")
    p.add_argument("--vessel", default=None, help="vessel U-Net run dir or checkpoint")
    p.add_argument("--disc", default=None, help="optic-disc U-Net run dir or checkpoint")
    p.add_argument("--ridge", default=None, help="ridge U-Net run dir or checkpoint")
    p.add_argument("--out", default=str(RELEASE), help="release directory (default models/release)")
    p.add_argument("--date", default=None, help="YYYY.MM.DD for model_version (default today)")
    p.add_argument("--no-verify", action="store_true", help="skip the onnxruntime equivalence check")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if not any((args.severity, args.vessel, args.disc, args.ridge)):
        d = default_runs()
        args.severity, args.vessel, args.disc, args.ridge = d["severity"], d["vessel"], d["disc"], d["ridge"]
        print(f"[export_onnx] using release runs from configs/experiments.yaml: {d}")
    if not any((args.severity, args.vessel, args.disc, args.ridge)):
        p.error("no trained runs found; give at least one of --severity / --vessel / --disc / --ridge")
    try:
        rel = build_release(args.out, severity=args.severity, vessel=args.vessel, disc=args.disc, ridge=args.ridge,
                            verify=not args.no_verify, date=args.date)
    except RuntimeError as exc:
        print(f"[export_onnx] FAILED: {exc}", file=sys.stderr)
        return 1
    summary = {k: rel[k] for k in ("model_version", "severity_size", "seg_size", "disc_ridge_size")}
    summary["files"] = sorted(rel["files"])
    summary["verified"] = {k: (v or {}).get("ok") for k, v in rel["verification"].items()}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
