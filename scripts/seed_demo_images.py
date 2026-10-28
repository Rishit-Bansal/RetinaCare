"""Choose demo images for the app seed (CLAUDE.md B9: "demo users and patients that use external-test images only").

Only images from the TEST split of the base patient-level split are eligible - the production model never
trained or tuned on them. Writes data/interim/demo_images.json in the format read by api/scripts/seed.js:
    [{"path", "babyCode", "eye", "pmaWeeks", "camera", "gaWeeks", "bwGrams", "source"}]
Several visits per demo baby are kept (when the dataset has them) so the VSI trend screen has data.
Images are not copied into git; the seed reads them from data/ at run time.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ropnet.config import INTERIM  # noqa: E402
from ropnet.data.manifest import load_manifest  # noqa: E402

CAMERA_UI = {"retcam3": "retcam3", "retcam_envision": "retcam_envision", "retcam_shuttle": "retcam_shuttle",
             "phoenix_icon": "phoenix_icon", "neo": "neo", "retcam": "other", "unknown": "other"}  # HVDROPDB does not name the RetCam model


def _num(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


def main(per_dataset: dict[str, int] | None = None) -> None:
    per_dataset = per_dataset or {"hvdropdb": 3, "czech": 3, "farfum": 3, "szeh": 2}
    df = load_manifest().merge(pd.read_parquet(INTERIM / "splits_base.parquet"), on="image_id")
    df = df[(df.domain == "baby") & (df.split == "test")]
    out = []
    for ds, n_babies in per_dataset.items():
        g = df[df.dataset == ds]
        if ds == "hvdropdb":
            g = g[g.subset == "cls"]
        if g.empty:
            continue
        # prefer babies with labelled disease variety; deterministic choice
        label_col = "plus_label" if (g.plus_label >= 0).any() else "rop_label"
        babies = (g.groupby("patient_id")[label_col].max().sort_values(ascending=False))
        chosen = list(babies.index[: max(1, n_babies // 2)]) + list(babies.index[::-1][: n_babies - n_babies // 2])
        for i, pid in enumerate(dict.fromkeys(chosen)):
            imgs = g[g.patient_id == pid].sort_values(["pma_weeks", "image_id"])
            visits = imgs.groupby(imgs.pma_weeks.fillna(-1)).head(1).head(3) if ds == "czech" else imgs.head(2)
            for _, r in visits.iterrows():
                out.append({
                    "path": r.path, "babyCode": f"DEMO-{ds.upper()}-{i + 1:02d}",
                    "eye": r.eye if r.eye in ("OD", "OS") else "UNKNOWN",
                    "pmaWeeks": _num(r.pma_weeks), "camera": CAMERA_UI.get(r.camera, "other"),
                    "gaWeeks": _num(r.ga_weeks), "bwGrams": _num(r.bw_grams),
                    "source": f"{ds} test split (never used for training or tuning)", "imageId": r.image_id,
                })
    path = INTERIM / "demo_images.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {len(out)} demo images for {len({o['babyCode'] for o in out})} demo babies -> {path}")


if __name__ == "__main__":
    main()
