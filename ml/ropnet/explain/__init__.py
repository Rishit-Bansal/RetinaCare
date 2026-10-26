"""Module 3 explainability library (CLAUDE.md B5.3, B5.4; O3, G4, RQ3).

Submodules:

* :mod:`ropnet.explain.vessel_features` -- posterior-pole ROI, disc from probability, tortuosity,
  thickness, density and branch counts (numpy / scikit-image / skan; no torch).
* :mod:`ropnet.explain.overlays` -- PNG overlays (vessels, ridge, Grad-CAM, disc marker) and base64.
* :mod:`ropnet.explain.gradcam` -- self-contained Grad-CAM (PyTorch) and linear-head CAM.
* :mod:`ropnet.explain.agreement` -- feature/score agreement analysis for reports/explainability.md.

Attributes and submodules are loaded lazily so that, e.g., the ONNX-based ML service can import the overlays
without importing torch. Every result shown to a user must carry :data:`DISCLAIMER`.
"""
from __future__ import annotations

import importlib
from typing import Any

from ropnet.config import DISCLAIMER

_EXPORTS: dict[str, str] = {
    # vessel_features
    "FEATURE_KEYS": "vessel_features",
    "posterior_pole_roi": "vessel_features",
    "radius_sensitivity": "vessel_features",
    "disc_from_prob": "vessel_features",
    "load_params": "vessel_features",
    # overlays
    "vessel_overlay_png": "overlays",
    "ridge_overlay_png": "overlays",
    "cam_overlay_png": "overlays",
    "disc_marker": "overlays",
    "b64": "overlays",
    "decode_png": "overlays",
    "overlay_params": "overlays",
    # gradcam
    "grad_cam": "gradcam",
    "cam_from_features": "gradcam",
    "find_target_layer": "gradcam",
    "plus_logit_sum": "gradcam",
    "linear_head_cam_weights": "gradcam",
    # agreement
    "feature_score_correlations": "agreement",
    "vessel_only_classifier": "agreement",
    "compare_with_deep": "agreement",
    "disagreement_error_analysis": "agreement",
    "markdown_table": "agreement",
    "format_ci": "agreement",
    "agreement_params": "agreement",
}

_SUBMODULES = ("vessel_features", "overlays", "gradcam", "agreement")

# Note: ``ropnet.explain.vessel_features`` is the *submodule* (Python binds submodules as package
# attributes on import); use ``from ropnet.explain.vessel_features import vessel_features``.
__all__ = ["DISCLAIMER", *sorted(_EXPORTS)]


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module = importlib.import_module(f"{__name__}.{_EXPORTS[name]}")
        return getattr(module, name)
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
