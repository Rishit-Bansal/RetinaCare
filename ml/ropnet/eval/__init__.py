"""Evaluation: metrics (``ropnet.eval.metrics``), patient-level bootstrap CIs (``ropnet.eval.bootstrap``) and
temperature scaling (``ropnet.eval.calibration``).

Nothing user-facing may show a number unless it was written by an evaluation script using these functions
(CLAUDE.md B0.2). Submodules are imported explicitly, e.g. ``from ropnet.eval.metrics import severity_metrics``.
"""

__all__ = ["metrics", "bootstrap", "calibration"]
