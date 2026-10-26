"""Safety layer (CLAUDE.md B5.6; O5, G5, RQ5; docs/INTERFACES.md section 5).

Modules (all light: numpy / OpenCV / scikit-learn; torch only inside training functions):

- :mod:`ropnet.safety.quality`     -- rule-based image-quality check with human-readable reasons.
- :mod:`ropnet.safety.degrade`     -- synthetic degradations (tests, optional CNN training).
- :mod:`ropnet.safety.quality_cnn` -- OPTIONAL small CNN quality classifier (imports torch; not loaded here).
- :mod:`ropnet.safety.ood`         -- Mahalanobis unusual-image (OOD) detector on the severity embedding.
- :mod:`ropnet.safety.bleeding`    -- MLP probe for haemorrhage on frozen embeddings (numpy forward at serve time).
- :mod:`ropnet.safety.policy`      -- the B5.6 decision policy and decision priorities.
- :mod:`ropnet.safety.tuning`      -- threshold tuning (quality on hand-marked images, policy on validation) and
  policy evaluation (coverage, referral rate, kept-case error, serious errors, ECE).

Every default threshold is provisional (``tuned_on: "defaults — not tuned"``) until the tuning scripts write
``models/release/quality.json`` / ``policy.json``. Results shown to users always carry
``ropnet.config.DISCLAIMER`` ("Screening support only. Not a diagnosis.").
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ropnet.config import CONFIGS, DISCLAIMER, load_config

__all__ = ["DISCLAIMER", "NOT_TUNED", "SAFETY_CONFIG_PATH", "load_safety_config"]

#: Marker stored in ``tuned_on`` for thresholds that were never tuned on data.
NOT_TUNED = "defaults — not tuned"

SAFETY_CONFIG_PATH = CONFIGS / "safety.yaml"


def load_safety_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load ``configs/safety.yaml`` (or ``path``); returns ``{}`` when the file does not exist."""
    p = Path(path) if path is not None else SAFETY_CONFIG_PATH
    if not p.exists():
        return {}
    return load_config(p)
