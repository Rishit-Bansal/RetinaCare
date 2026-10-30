"""Pydantic v2 models of the ML-service responses (CLAUDE.md B8; docs/INTERFACES.md section 6).

Every key of the B8 response is required. Numbers are finite floats (``allow_inf_nan=False``); a value that is
truly unavailable (e.g. the OOD distance when no detector is loaded) is ``null``. Extra keys are allowed only
where the contract allows them (``severity.stage_probs`` / ``rop_prob`` / ``rop_threshold`` / ``rop_flag``,
top-level ``rop_prob``, ``timing_ms``, ``stub_components``) and for small explanatory fields inside sub-objects
(``bleeding.reason``, ``evidence.disc.found``, ...).
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ropnet.config import DISCLAIMER

__all__ = [
    "AnalyzeResponse",
    "Bleeding",
    "Components",
    "Decision",
    "Disc",
    "ErrorBody",
    "ErrorResponse",
    "Evidence",
    "HealthResponse",
    "ModelCardFallback",
    "Ood",
    "Overlays",
    "PlusProbs",
    "Quality",
    "QualityScores",
    "Severity",
    "StageProbs",
    "VesselFeatures",
]

DecisionCode = Literal["RETAKE", "NOT_SURE", "REFER_URGENT", "REFER_REVIEW", "NO_REFERRAL"]
PlusLabel = Literal["normal", "preplus", "plus"]


class _Strict(BaseModel):
    """Finite floats only; extra keys forbidden."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class _Open(BaseModel):
    """Finite floats only; extra keys allowed (informational fields)."""

    model_config = ConfigDict(extra="allow", allow_inf_nan=False)


class QualityScores(_Open):
    blur: float
    brightness: float
    glare: float


class Quality(_Open):
    ok: bool
    reasons: list[str]
    scores: QualityScores


class Ood(_Open):
    flag: bool
    distance: float | None = Field(..., description="Mahalanobis distance; null when no detector is loaded")
    threshold: float | None = Field(..., description="95th-percentile validation threshold; null when unavailable")


class PlusProbs(_Strict):
    normal: float = Field(..., ge=0.0, le=1.0)
    preplus: float = Field(..., ge=0.0, le=1.0)
    plus: float = Field(..., ge=0.0, le=1.0)


class StageProbs(_Strict):
    none: float = Field(..., ge=0.0, le=1.0)
    stage1: float = Field(..., ge=0.0, le=1.0)
    stage2: float = Field(..., ge=0.0, le=1.0)
    stage3: float = Field(..., ge=0.0, le=1.0, description="stage 3 or worse")


class Severity(_Open):
    vsi: float = Field(..., ge=1.0, le=9.0)
    probs: PlusProbs
    label: PlusLabel
    confidence: float = Field(..., ge=0.0, le=1.0)
    calibrated: bool
    stage_probs: StageProbs | None = None
    temperature: float | None = None
    # "ROP signs" (ridge / demarcation line) head; null in stub mode or when the release has no ROP head
    rop_prob: float | None = Field(None, ge=0.0, le=1.0)
    rop_threshold: float | None = Field(None, ge=0.0, le=1.0,
                                        description="release policy t_rop used by the ROP-signs decision rule")
    rop_flag: bool | None = Field(None, description="rop_prob >= rop_threshold; null when either is null")


class Bleeding(_Open):
    prob: float | None = Field(..., description="null when the probe is not available")
    available: bool
    reason: str = ""


class Decision(_Strict):
    code: DecisionCode
    reasons: list[str]


class VesselFeatures(_Open):
    tortuosity_top10: float
    tortuosity_median: float
    width_top20_px: float
    density: float
    branches: int


class Overlays(_Strict):
    vessels_png: str
    ridge_png: str
    gradcam_png: str


class Disc(_Open):
    x: float
    y: float
    diameter_px: float


class Evidence(_Open):
    vessel_features: VesselFeatures
    overlays: Overlays
    disc: Disc


class AnalyzeResponse(_Strict):
    """``POST /v1/analyze`` response (CLAUDE.md B8) with the allowed extras."""

    model_version: str
    quality: Quality
    ood: Ood
    severity: Severity
    bleeding: Bleeding
    decision: Decision
    evidence: Evidence
    disclaimer: Literal["Screening support only. Not a diagnosis."] = DISCLAIMER
    # allowed extras (docs/INTERFACES.md section 6)
    rop_prob: float | None = Field(None, ge=0.0, le=1.0)
    timing_ms: dict[str, float] | None = None
    stub_components: list[str] | None = None


class Components(_Strict):
    """Which components run a real (released) model; ``false`` = stub / unavailable."""

    severity: bool
    vessel: bool
    disc: bool
    ridge: bool
    ood: bool
    bleeding: bool


class HealthResponse(_Open):
    """``GET /health``."""

    status: Literal["ok"]
    mode: Literal["real", "stub"]
    model_version: str
    providers: list[str]
    components: Components


class ModelCardFallback(_Open):
    """``GET /model-card`` when ``models/model_card.json`` does not exist."""

    trained: Literal[False]
    message: Literal["not trained yet"]


class ErrorBody(_Strict):
    code: str
    message: str


class ErrorResponse(_Open):
    """JSON error body (400 / 413 / 415 / 500)."""

    error: ErrorBody
