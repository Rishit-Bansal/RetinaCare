"""Write models/model_card.json and reports/model_card.md from evaluation outputs (`make export`)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

from ropnet.eval.model_card import main  # noqa: E402

if __name__ == "__main__":
    card = main()
    print("model card:", "trained" if card.get("trained") else card.get("message"))
