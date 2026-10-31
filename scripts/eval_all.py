"""Generate every evaluation report from trained runs (CLAUDE.md B6, `make eval`).

Order: explainability (also feeds S3 into the adult study) -> LODO -> backbone benchmark -> soft-label ablation ->
adult-data study -> safety (writes ood/bleeding/policy into models/release/) -> model card.
A report whose runs are missing is still written, with "n/a" cells and a list of missing runs.

Usage: python scripts/eval_all.py [--only lodo,softlabel,...] [--n-boot 1000] [--no-tta]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

STEPS = ["explainability", "lodo", "backbone", "softlabel", "adult", "safety", "model_card"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--resume", action="store_true", help="accepted for symmetry with train_all (no effect)")
    args, _ = ap.parse_known_args()
    steps = [s for s in STEPS if not args.only or s in args.only.split(",")]
    failed = []
    for step in steps:
        t0 = time.time()
        print(f"[eval_all] {step} ...", flush=True)
        try:
            if step == "explainability":
                from ropnet.eval import explain_report as m
                m.main(args.n_boot)
            elif step == "lodo":
                from ropnet.eval import lodo_report as m
                m.main(args.n_boot, tta=not args.no_tta)
            elif step == "backbone":
                from ropnet.eval import backbone_report as m
                m.main(args.n_boot)
            elif step == "softlabel":
                from ropnet.eval import softlabel_report as m
                m.main(args.n_boot)
            elif step == "adult":
                from ropnet.eval import adult_report as m
                m.main(args.n_boot)
            elif step == "safety":
                from ropnet.eval import safety_report as m
                m.main(args.n_boot)
            elif step == "model_card":
                from ropnet.eval import model_card as m
                m.main(args.n_boot)
            print(f"[eval_all] {step} done in {time.time() - t0:.0f}s", flush=True)
        except Exception:  # noqa: BLE001 - keep going, report at the end
            traceback.print_exc()
            failed.append(step)
    if failed:
        print(f"[eval_all] FAILED steps: {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main()
