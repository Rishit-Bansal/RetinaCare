"""Measure the running app's AI on the held-out test photos (data/test_images, from export_test_images.py).

Every photo is sent to the ML service exactly as the app does (POST /v1/analyze), and the script prints:
  * for each dataset and true label: how often the app said Refer urgently / Review / Not sure / Retake / No referral;
  * plus disease (farfum, czech): AUC of P(plus) and of P(pre-plus or worse) against the true plus status;
  * ROP signs (all datasets with ROP labels): AUC of the ROP probability, and sensitivity / specificity at 0.5 and
    at the release ROP-signs threshold t_rop (models/release/policy.json), the cut-off the referral rule uses.
The reports in reports/*.md hold the full evaluation with confidence intervals; this is a quick check of the live app.

Usage:  python scripts/evaluate_app.py [--per-folder 40] [--dataset szeh] [--ml http://127.0.0.1:8000]
        (--per-folder 0 = every photo; the ML service must be running: python scripts/run.py serve)
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

import pandas as pd  # noqa: E402

from ropnet.eval.metrics import auc  # noqa: E402
from ropnet.safety.policy import load_policy  # noqa: E402

CODES = ["REFER_URGENT", "REFER_REVIEW", "NOT_SURE", "RETAKE", "NO_REFERRAL"]


def analyze(ml: str, path: Path) -> dict:
    boundary = uuid.uuid4().hex
    ctype = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{path.name}"\r\n'
            f"Content-Type: {ctype}\r\n\r\n").encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(f"{ml}/v1/analyze", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.load(r)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=str(ROOT / "data" / "test_images"))
    ap.add_argument("--per-folder", type=int, default=40, help="photos per dataset/label folder (0 = all)")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--ml", default="http://127.0.0.1:8000")
    args = ap.parse_args()
    base = Path(args.images)
    labels_csv = base / "labels.csv"
    if not labels_csv.exists():
        sys.exit(f"{labels_csv} not found: run `python scripts/export_test_images.py` first")
    lab = pd.read_csv(labels_csv)
    if args.dataset:
        lab = lab[lab.dataset == args.dataset]
    if args.per_folder > 0:
        lab = lab.sample(frac=1.0, random_state=42).groupby(["dataset", "folder"]).head(args.per_folder)
        lab = lab.sort_values(["dataset", "folder", "file"])
    rows = []
    for i, r in enumerate(lab.itertuples(), 1):
        res = analyze(args.ml, base / r.file)
        sev = res["severity"]
        rows.append({**r._asdict(), "decision": res["decision"]["code"], "p_plus": sev["probs"]["plus"],
                     "p_sick": sev["probs"]["preplus"] + sev["probs"]["plus"], "vsi": sev["vsi"],
                     "rop_prob": sev.get("rop_prob", res.get("rop_prob"))})
        if i % 50 == 0:
            print(f"  {i}/{len(lab)} photos analysed", flush=True)
    d = pd.DataFrame(rows)
    print(f"\nModel version: {res.get('model_version')}   photos: {len(d)}\n")
    print("Decision share per true label (rows sum to 100%):")
    t = pd.crosstab([d.dataset, d.folder], d.decision, normalize="index").reindex(columns=CODES, fill_value=0.0)
    t = t.apply(lambda col: col.map(lambda v: f"{v:.0%}"))
    t.insert(0, "photos", d.groupby(["dataset", "folder"]).size())
    print(t.to_string())
    p = d[d.plus_label >= 0]
    if len(p) and p.plus_label.nunique() > 1:
        print("\nPlus disease (farfum, czech):")
        print(f"  AUC P(plus) for plus vs rest:            {auc((p.plus_label == 2).astype(int), p.p_plus):.3f}")
        if (p.plus_label >= 1).any() and (p.plus_label == 0).any():
            print(f"  AUC P(pre-plus or worse) vs normal:      {auc((p.plus_label >= 1).astype(int), p.p_sick):.3f}")
    q = d[(d.rop_label >= 0) & d.rop_prob.notna()]
    if len(q) and q.rop_label.nunique() > 1:
        y, s = q.rop_label.astype(int), q.rop_prob.astype(float)
        print(f"\nROP signs (all datasets with ROP labels): AUC {auc(y, s):.3f}")
        t_rop = float(load_policy()["t_rop"])
        for name, cut in (("0.5", 0.5), (f"t_rop = {t_rop:.3f} (referral rule)", t_rop)):
            sens = float(((s >= cut) & (y == 1)).sum() / max(1, (y == 1).sum()))
            spec = float(((s < cut) & (y == 0)).sum() / max(1, (y == 0).sum()))
            print(f"  at {name}: sensitivity {sens:.0%}, specificity {spec:.0%}")
    print("\nScreening support only. Not a diagnosis.")


if __name__ == "__main__":
    main()
