"""ONNX Runtime inference pipeline of the ML service (CLAUDE.md B8; docs/INTERFACES.md sections 2-6).

Per image (:meth:`Analyzer.analyze`)::

    decode -> quality check on the raw photo
           -> preprocess_image(severity_size) -> severity.onnx -> temperature (calibration.json) -> CORN probs, VSI,
              label, confidence -> OOD distance / flag (ood.json) -> bleeding probe (bleeding.json)
           -> preprocess_image(seg_size, vessel=True) -> vessel.onnx
           -> preprocess_image(disc_ridge_size) -> disc.onnx / ridge.onnx (disc rescaled to the seg image)
           -> vessel_features in the posterior-pole ROI -> overlays (vessels, ridge, CAM) as base64 PNG
           -> policy.decide -> response dict (exactly CLAUDE.md B8 + allowed extras)

Every component missing from the release runs in stub mode individually (:mod:`ropnet.serve.stub`) and is listed
in ``stub_components``; without ``severity.onnx`` the response has ``model_version == "STUB"``. Sessions are created
once and shared: :meth:`Analyzer.analyze` is thread-safe (ONNX Runtime sessions support concurrent ``run`` calls;
all other state is read-only after start-up). Every response carries the disclaimer.
"""
from __future__ import annotations

import logging
import math
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# NOTE: ropnet.losses.corn_soft imports torch. On Windows importing torch before onnxruntime also makes the CUDA /
# cuDNN DLLs bundled with torch resolvable for the CUDAExecutionProvider.
from ropnet.losses.corn_soft import np_corn_probs, np_corn_probs_k, np_sigmoid, np_vsi

import onnxruntime as ort  # noqa: E402  (must come after torch on Windows)

from ropnet.config import DISCLAIMER  # noqa: E402
from ropnet.explain import overlays as ov  # noqa: E402
from ropnet.explain.vessel_features import disc_from_prob, load_params, vessel_features  # noqa: E402
from ropnet.preprocess import load_image, preprocess_image  # noqa: E402
from ropnet.safety.bleeding import BleedingProbe  # noqa: E402
from ropnet.safety.ood import MahalanobisOOD  # noqa: E402
from ropnet.safety.policy import decide, validate_policy  # noqa: E402
from ropnet.safety.quality import quality_check, validate_thresholds  # noqa: E402
from ropnet.serve import stub  # noqa: E402
from ropnet.serve.artifacts import (  # noqa: E402
    BLEEDING_UNAVAILABLE_REASON,
    MODEL_COMPONENTS,
    STUB_VERSION,
    ReleaseBundle,
    load_release,
    load_serve_config,
)

__all__ = [
    "Analyzer",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "ImageDecodeError",
    "OnnxModel",
    "clean_json",
    "rescale_disc",
    "select_providers",
    "severity_from_logits",
    "to_input",
]

log = logging.getLogger("ropnet.serve")

#: ImageNet normalisation (identical to ``ropnet.preprocess.augment``; a test checks this).
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"

#: Expected ONNX interface per component: (input channels, required outputs, optional outputs).
ONNX_SPECS: dict[str, tuple[int, tuple[str, ...], tuple[str, ...]]] = {
    "severity": (3, ("plus_logits", "embedding"), ("rop_logit", "stage_logits", "cam")),
    "vessel": (4, ("prob",), ()),
    "disc": (3, ("prob",), ()),
    "ridge": (3, ("prob",), ()),
}

TIMING_KEYS: tuple[str, ...] = ("decode", "quality", "severity", "ood", "bleeding", "segmentation", "disc_ridge",
                                "features", "overlays", "policy", "total")


class ImageDecodeError(ValueError):
    """The upload could not be decoded as an image (HTTP 400)."""


# ----------------------------------------------------------------------------------------------- helpers
def to_input(rgb: np.ndarray) -> np.ndarray:
    """uint8 ``HxWx3`` RGB -> float32 ``3xHxW`` ImageNet-normalised (as ``ropnet.preprocess.augment.to_tensor``)."""
    x = (np.asarray(rgb, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32)


def severity_from_logits(plus_logits: np.ndarray, temperature: float | None) -> dict[str, Any]:
    """Calibrated plus-status output from the two CORN logits.

    ``probs = np_corn_probs(logits, T)`` with ``T = temperature`` (1.0 when ``None``), ``vsi = np_vsi(probs)``,
    ``label = argmax``, ``confidence = max(probs)``; ``calibrated`` is True only when a temperature was given.
    """
    t = 1.0 if temperature is None else float(temperature)
    p = np_corn_probs(np.asarray(plus_logits, dtype=np.float64).reshape(2), t)
    p = np.clip(p, 0.0, 1.0)
    k = int(np.argmax(p))
    return {
        "vsi": float(np.clip(np_vsi(p), 1.0, 9.0)),
        "probs": {name: float(p[i]) for i, name in enumerate(stub.PLUS_CLASSES)},
        "label": stub.PLUS_CLASSES[k],
        "confidence": float(p[k]),
        "calibrated": temperature is not None,
    }


def rescale_disc(disc: Mapping[str, Any], src_size: int, dst_size: int) -> dict[str, Any]:
    """Map a disc ``{"x","y","diameter_px","found"}`` from a ``src_size`` square image to a ``dst_size`` one.

    Both images are the same FOV-cropped, square-padded photo at different resolutions, so with pixel-centre
    coordinates ``x' = (x + 0.5) * s - 0.5`` and ``d' = d * s`` where ``s = dst_size / src_size``.
    """
    s = float(dst_size) / float(src_size)
    return {
        "x": (float(disc["x"]) + 0.5) * s - 0.5,
        "y": (float(disc["y"]) + 0.5) * s - 0.5,
        "diameter_px": float(disc["diameter_px"]) * s,
        "found": bool(disc.get("found", False)),
    }


def clean_json(obj: Any) -> Any:
    """Recursively convert numpy types to Python and non-finite floats to ``None`` (NaN is never serialised)."""
    if isinstance(obj, Mapping):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean_json(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    return obj


_CUDA_PREPARED = False


def _prepare_cuda_dlls() -> None:
    """Make the CUDA / cuDNN DLLs resolvable for ONNX Runtime's CUDAExecutionProvider (mainly Windows).

    ``onnxruntime.preload_dlls()`` (ORT >= 1.21) loads the CUDA / cuDNN DLLs of the ``nvidia-*`` wheels installed by
    ``onnxruntime-gpu[cuda,cudnn]`` (ORT 1.31 needs CUDA 13 + cuDNN 9; torch cu128 only ships CUDA 12 DLLs). torch is
    imported first (via ``ropnet.losses.corn_soft``) so its DLL directory is registered as well. Failures are
    logged; session creation then falls back to CPU.
    """
    global _CUDA_PREPARED
    if _CUDA_PREPARED:
        return
    _CUDA_PREPARED = True
    if "torch" not in sys.modules:
        try:
            import torch  # noqa: F401
        except Exception:  # noqa: BLE001
            pass
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception as exc:  # noqa: BLE001
            log.warning("onnxruntime.preload_dlls() failed: %s", exc)


def select_providers(device: str) -> list[Any]:
    """Execution providers for ``device`` (``auto`` | ``cuda`` | ``gpu`` | ``cpu``).

    CUDA is used when requested (or ``auto``) and ``CUDAExecutionProvider`` is available; CPU is always the fallback.
    """
    device = str(device or "auto").lower()
    if device == "cpu":
        return [CPU]
    available = ort.get_available_providers()
    if CUDA not in available:
        if device in ("cuda", "gpu"):
            log.warning("device=%s requested but CUDAExecutionProvider is not available; using CPU", device)
        return [CPU]
    _prepare_cuda_dlls()
    return [(CUDA, {"device_id": 0, "cudnn_conv_algo_search": "HEURISTIC"}), CPU]


def _provider_names(providers: list[Any]) -> list[str]:
    return [p[0] if isinstance(p, tuple) else str(p) for p in providers]


class OnnxModel:
    """One ONNX Runtime session with its interface validated against docs/INTERFACES.md sections 3-4."""

    def __init__(self, name: str, path: str | Path, providers: list[Any], options: ort.SessionOptions) -> None:
        if name not in ONNX_SPECS:
            raise ValueError(f"unknown model component {name!r}")
        channels, required, optional = ONNX_SPECS[name]
        self.name = name
        self.path = Path(path)
        try:
            self.session = ort.InferenceSession(str(self.path), sess_options=options, providers=providers)
        except Exception as exc:  # noqa: BLE001
            if CUDA in _provider_names(providers):
                log.warning("%s: CUDA session failed (%s); falling back to CPU", name, exc)
                self.session = ort.InferenceSession(str(self.path), sess_options=options, providers=[CPU])
            else:
                raise
        inputs = {i.name: i for i in self.session.get_inputs()}
        if "image" not in inputs:
            raise ValueError(f"{self.path.name}: input 'image' not found (inputs: {sorted(inputs)})")
        inp = inputs["image"]
        if len(inp.shape) != 4:
            raise ValueError(f"{self.path.name}: input 'image' must be 4-D [N,C,S,S], got {inp.shape}")
        c, h, w = inp.shape[1], inp.shape[2], inp.shape[3]
        if isinstance(c, int) and c != channels:
            raise ValueError(f"{self.path.name}: expected {channels} input channels, got {c}")
        self.size: int | None = int(h) if isinstance(h, int) and isinstance(w, int) and h == w else None
        self.input_dtype = np.float16 if inp.type == "tensor(float16)" else np.float32
        outputs = [o.name for o in self.session.get_outputs()]
        missing = [o for o in required if o not in outputs]
        if missing:
            raise ValueError(f"{self.path.name}: missing outputs {missing} (outputs: {outputs})")
        self.output_names = [o for o in (*required, *optional) if o in outputs]
        self.missing_optional = [o for o in optional if o not in outputs]

    @property
    def providers(self) -> list[str]:
        return list(self.session.get_providers())

    def run(self, x: np.ndarray) -> dict[str, np.ndarray]:
        """Run on a ``[N,C,S,S]`` batch; returns ``{output_name: float32 array}``."""
        res = self.session.run(self.output_names, {"image": np.ascontiguousarray(x, dtype=self.input_dtype)})
        return {k: np.asarray(v, dtype=np.float32) for k, v in zip(self.output_names, res)}


def _synthetic_fundus(size: int = 512, seed: int = 0) -> np.ndarray:
    """Synthetic fundus-like RGB image (warm-up only; never shown to users)."""
    rng = np.random.default_rng(seed)
    h = w = size
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    cy, cx, r = h / 2.0, w / 2.0, 0.46 * size
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    inside = dist <= r
    shade = 1.0 - 0.35 * dist / r
    img = np.zeros((h, w, 3), np.uint8)
    for ch, base in enumerate((190, 90, 40)):
        img[..., ch] = np.where(inside, np.clip(base * shade + rng.normal(0, 3, (h, w)), 0, 255), 0).astype(np.uint8)
    for k in range(10):
        ang = 2 * np.pi * k / 10 + rng.uniform(-0.2, 0.2)
        pts = []
        for t in np.linspace(0.05, 0.9, 30):
            wob = 0.04 * r * np.sin(6 * t + k)
            pts.append((int(cx + t * r * np.cos(ang) - wob * np.sin(ang)), int(cy + t * r * np.sin(ang) + wob * np.cos(ang))))
        cv2.polylines(img, [np.array(pts, np.int32)], False, (110, 30, 20), thickness=max(2, size // 150))
    img[~inside] = 0
    return img


# ----------------------------------------------------------------------------------------------- analyzer
class Analyzer:
    """Loads the release bundle once and analyses images (thread-safe, sessions reused).

    Args:
        release_dir: release directory (default: ``ROP_RELEASE_DIR`` / ``configs/serve.yaml`` / ``models/release``).
        device: ``auto`` | ``cuda`` | ``cpu`` (default: ``ROP_DEVICE`` / ``configs/serve.yaml``).
        cfg: serve configuration (default :func:`ropnet.serve.artifacts.load_serve_config`).
        warmup: run one synthetic image through every stage now (default: config ``warmup``).
    """

    def __init__(self, release_dir: str | Path | None = None, device: str | None = None,
                 cfg: dict[str, Any] | None = None, warmup: bool | None = None) -> None:
        self.cfg = cfg if cfg is not None else load_serve_config()
        self.bundle: ReleaseBundle = load_release(release_dir, self.cfg)
        self.problems: list[str] = list(self.bundle.problems)
        self.device = str(device or self.cfg.get("device") or "auto").lower()
        self.sizes = dict(self.bundle.sizes)
        stub_cfg = dict(self.cfg.get("stub") or {})
        self.frangi_sigmas = [float(s) for s in stub_cfg.get("frangi_sigmas", [1, 2, 3, 4])]
        self.frangi_quantile = float(stub_cfg.get("frangi_quantile", 0.90))
        self.min_component_px = int(stub_cfg.get("min_component_px", 30))
        self.label_overlays = bool(stub_cfg.get("label_overlays", True))
        self.features_max_side = int(self.cfg.get("features_max_side", 768))
        self.explain = load_params()
        self.overlay = ov.overlay_params()

        # thresholds (provisional defaults when the files are missing)
        try:
            self.quality_th = validate_thresholds(self.bundle.quality or {})
        except ValueError as exc:
            self._problem(f"quality.json invalid ({exc}); using provisional defaults")
            self.quality_th = validate_thresholds({})
            self.bundle.paths.pop("quality", None)
        try:
            self.policy_th = validate_policy(self.bundle.policy or {})
        except ValueError as exc:
            self._problem(f"policy.json invalid ({exc}); using provisional defaults")
            self.policy_th = validate_policy({})
            self.bundle.paths.pop("policy", None)
        self.temperature: float | None = self.bundle.temperature

        # ONNX sessions
        self.models: dict[str, OnnxModel] = {}
        present = [c for c in MODEL_COMPONENTS if self.bundle.has(c)]
        self._providers: list[Any] = select_providers(self.device) if present else []
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3
        threads = int(self.cfg.get("intra_op_threads", 0) or 0)
        if threads > 0:
            options.intra_op_num_threads = threads
        for comp in present:
            try:
                model = OnnxModel(comp, self.bundle.paths[comp], self._providers, options)
            except Exception as exc:  # noqa: BLE001
                self._problem(f"{comp}.onnx could not be loaded ({exc}); running {comp} in stub mode")
                continue
            self.models[comp] = model
            if CUDA in _provider_names(self._providers) and CUDA not in model.providers:
                log.warning("%s: CUDA unavailable at runtime; running on CPU", comp)
        size_key = {"severity": "severity_size", "vessel": "seg_size", "disc": "disc_ridge_size",
                    "ridge": "disc_ridge_size"}
        for comp, model in self.models.items():
            if model.size is not None and model.size != self.sizes[size_key[comp]]:
                self._problem(f"{comp}.onnx has a fixed input size {model.size} != release.json "
                              f"{size_key[comp]}={self.sizes[size_key[comp]]}; using {model.size}")
                self.sizes[size_key[comp]] = model.size
        if "disc" in self.models and "ridge" in self.models:
            if self.models["disc"].size and self.models["ridge"].size and \
                    self.models["disc"].size != self.models["ridge"].size:
                self._problem("disc.onnx and ridge.onnx have different fixed input sizes; ridge runs in stub mode")
                self.models.pop("ridge")

        # OOD detector and bleeding probe (they need the real severity embedding)
        self.ood: MahalanobisOOD | None = None
        if self.bundle.ood is not None:
            try:
                self.ood = MahalanobisOOD.from_dict(self.bundle.ood)
            except Exception as exc:  # noqa: BLE001
                self._problem(f"ood.json invalid ({exc}); OOD runs in stub mode")
        self.bleeding_probe: BleedingProbe | None = None
        self.bleeding_reason = BLEEDING_UNAVAILABLE_REASON
        if self.bundle.bleeding is not None:
            data = self.bundle.bleeding
            if bool(data.get("available", False)) and "W1" in data:
                try:
                    self.bleeding_probe = BleedingProbe.from_dict(data)
                    self.bleeding_reason = ""
                except Exception as exc:  # noqa: BLE001
                    self._problem(f"bleeding.json invalid ({exc}); bleeding probe unavailable")
            else:
                self.bleeding_reason = str(data.get("reason") or "bleeding is folded into the unusual-image flag")
        if "severity" not in self.models:
            if self.ood is not None or self.bleeding_probe is not None:
                self._problem("severity model unavailable: OOD detector and bleeding probe cannot run")
            self.ood = None
            self.bleeding_probe = None
            self.bleeding_reason = "severity model not trained yet (demo mode)"

        self._sem = threading.BoundedSemaphore(max(1, int(self.cfg.get("max_concurrency", 2) or 2)))
        self.warmup_ms: float | None = None
        self.warmup_error: str | None = None
        log.info("release bundle: %s", {**self.bundle.summary(), "mode": self.mode, "providers": self.providers,
                                         "stub_components": self.stub_components})
        if self.cfg.get("warmup", True) if warmup is None else warmup:
            self.warmup()

    # ------------------------------------------------------------------------------------------- status
    def _problem(self, msg: str) -> None:
        self.problems.append(msg)
        log.warning("%s", msg)

    @property
    def mode(self) -> str:
        """``"real"`` when the severity model is loaded, else ``"stub"``."""
        return "real" if "severity" in self.models else "stub"

    @property
    def model_version(self) -> str:
        return self.bundle.model_version if "severity" in self.models else STUB_VERSION

    @property
    def providers(self) -> list[str]:
        """Execution providers actually active (union over the sessions; ``[]`` when no ONNX model is loaded)."""
        out: list[str] = []
        for model in self.models.values():
            for p in model.providers:
                if p not in out:
                    out.append(p)
        return out

    @property
    def components(self) -> dict[str, bool]:
        """Health ``components``: True when the component runs a released model."""
        return {
            "severity": "severity" in self.models,
            "vessel": "vessel" in self.models,
            "disc": "disc" in self.models,
            "ridge": "ridge" in self.models,
            "ood": self.ood is not None,
            "bleeding": self.bleeding_probe is not None,
        }

    @property
    def stub_components(self) -> list[str]:
        """Components running in stub mode / with provisional defaults (listed in every response)."""
        out = [c for c in MODEL_COMPONENTS if c not in self.models]
        if "severity" in self.models and "cam" in self.models["severity"].missing_optional:
            out.append("gradcam")
        if self.temperature is None or "severity" not in self.models:
            out.append("calibration")
        if self.ood is None:
            out.append("ood")
        if self.bleeding_probe is None and (self.bundle.bleeding is None or "severity" not in self.models):
            out.append("bleeding")
        if not self.bundle.has("quality"):
            out.append("quality_thresholds")
        if not self.bundle.has("policy"):
            out.append("policy_thresholds")
        return out

    def health(self) -> dict[str, Any]:
        """``GET /health`` body (docs/INTERFACES.md section 6) plus diagnostics."""
        return {
            "status": "ok",
            "mode": self.mode,
            "model_version": self.model_version,
            "providers": self.providers,
            "components": self.components,
            "stub_components": self.stub_components,
            "sizes": dict(self.sizes),
            "calibrated": self.temperature is not None and "severity" in self.models,
            "thresholds": {"quality_tuned_on": self.quality_th.get("tuned_on", ""),
                           "policy_tuned_on": self.policy_th.get("tuned_on", "")},
            "problems": list(self.problems),
            "warmup_ms": self.warmup_ms,
            "warmup_error": self.warmup_error,
            "disclaimer": DISCLAIMER,
        }

    # ------------------------------------------------------------------------------------------- warm-up
    def warmup(self) -> None:
        """Run one synthetic image through every stage (CUDA kernels, numba JIT in skan); errors are logged."""
        t0 = time.perf_counter()
        try:
            ok, buf = cv2.imencode(".png", cv2.cvtColor(_synthetic_fundus(512), cv2.COLOR_RGB2BGR))
            if not ok:
                raise RuntimeError("could not encode the warm-up image")
            self.analyze(buf.tobytes())
            self.warmup_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            log.info("warm-up done in %.0f ms", self.warmup_ms)
        except Exception as exc:  # noqa: BLE001
            self.warmup_error = f"{type(exc).__name__}: {exc}"
            log.exception("warm-up failed")

    # ------------------------------------------------------------------------------------------- stages
    def _severity(self, rgb: np.ndarray, seed: int) -> tuple[dict[str, Any], np.ndarray | None, np.ndarray,
                                                             float | None]:
        """Returns ``(severity dict, embedding or None, cam, rop_prob)``."""
        model = self.models.get("severity")
        if model is None:
            sp = stub.stub_probs(seed)
            sev = severity_from_logits(stub.stub_severity_logits(seed)["plus_logits"], None)
            sev["stage_probs"] = {n: float(v) for n, v in zip(stub.STAGE_CLASSES, sp["stage_probs"])}
            sev["temperature"] = None
            sev["rop_prob"] = float(sp["rop_prob"])
            return sev, None, stub.stub_cam(seed), sp["rop_prob"]
        pre = preprocess_image(rgb, size=self.sizes["severity_size"])
        out = model.run(to_input(pre.image)[None])
        sev = severity_from_logits(out["plus_logits"][0], self.temperature)
        sev["temperature"] = self.temperature
        sev["stage_probs"] = None
        if "stage_logits" in out:
            sp = np.clip(np_corn_probs_k(out["stage_logits"][0].astype(np.float64), 1.0), 0.0, 1.0)
            sev["stage_probs"] = {n: float(v) for n, v in zip(stub.STAGE_CLASSES, sp)}
        rop_prob = float(np_sigmoid(out["rop_logit"].reshape(-1)[0])) if "rop_logit" in out else None
        sev["rop_prob"] = rop_prob  # "ROP signs" (ridge / demarcation line) head, also kept inside severity for the app
        cam = out["cam"][0] if "cam" in out else stub.stub_cam(seed)
        return sev, out["embedding"][0].astype(np.float64), cam, rop_prob

    def _rop_signs(self, rop_prob: float | None) -> dict[str, Any]:
        """``{"rop_threshold", "rop_flag"}`` for the severity block: the release policy ``t_rop`` the decision rule
        uses and whether ``rop_prob`` reaches it. Both are ``None`` in stub mode, without the ROP head, or when the
        policy switches the rule off (``t_rop`` above 1, so no probability can reach it)."""
        if "severity" not in self.models or rop_prob is None or not math.isfinite(float(rop_prob)):
            return {"rop_threshold": None, "rop_flag": None}
        t_rop = self.policy_th.get("t_rop")
        if t_rop is None or not math.isfinite(float(t_rop)) or not 0.0 <= float(t_rop) <= 1.0:
            return {"rop_threshold": None, "rop_flag": None}
        return {"rop_threshold": float(t_rop), "rop_flag": bool(float(rop_prob) >= float(t_rop))}

    def _ood(self, emb: np.ndarray | None) -> dict[str, Any]:
        if self.ood is None or emb is None:
            return {"flag": False, "distance": None, "threshold": None}
        try:
            return self.ood.score(emb)
        except Exception as exc:  # noqa: BLE001
            log.warning("OOD scoring failed: %s", exc)
            return {"flag": False, "distance": None, "threshold": None}

    def _bleeding(self, emb: np.ndarray | None) -> dict[str, Any]:
        if self.bleeding_probe is None or emb is None:
            return {"prob": None, "available": False, "reason": self.bleeding_reason}
        try:
            return {"prob": float(self.bleeding_probe.predict_proba(emb)[0]), "available": True, "reason": ""}
        except Exception as exc:  # noqa: BLE001
            log.warning("bleeding probe failed: %s", exc)
            return {"prob": None, "available": False, "reason": "bleeding probe failed on this image"}

    def _vessels(self, seg: Any) -> np.ndarray:
        model = self.models.get("vessel")
        size = self.sizes["seg_size"]
        if model is None:
            return stub.frangi_vessel_map(seg.green, seg.fov, self.frangi_sigmas, self.frangi_quantile,
                                          self.min_component_px)
        green = (seg.green.astype(np.float32) / 255.0)[None]
        x = np.concatenate([to_input(seg.image), green], axis=0)[None]
        prob = model.run(x)["prob"][0, 0]
        if prob.shape != (size, size):
            prob = cv2.resize(prob, (size, size), interpolation=cv2.INTER_LINEAR)
        # outside the field of view (black padding) the network output is meaningless: mask it like evaluation does
        return np.clip(prob, 0.0, 1.0) * seg.fov.astype(np.float32)

    def _disc_ridge(self, rgb: np.ndarray, seg: Any) -> tuple[dict[str, Any], np.ndarray]:
        """Disc (seg-image coordinates) and ridge probability (seg size)."""
        seg_size = self.sizes["seg_size"]
        p = self.explain
        disc_kw = {"threshold": float(p["disc_threshold"]), "min_area_px": int(p["disc_min_area_px"]),
                   "fallback_diameter_frac": float(p["disc_fallback_diameter_frac"])}
        disc_model, ridge_model = self.models.get("disc"), self.models.get("ridge")
        ridge = np.zeros((seg_size, seg_size), np.float32)
        if disc_model is None and ridge_model is None:
            return disc_from_prob(np.zeros((seg_size, seg_size), np.float32), seg.fov, **disc_kw), ridge
        dr_size = self.sizes["disc_ridge_size"]
        dr = preprocess_image(rgb, size=dr_size)
        x = to_input(dr.image)[None]
        if disc_model is not None:
            dprob = disc_model.run(x)["prob"][0, 0]
            if dprob.shape != dr.fov.shape:
                dprob = cv2.resize(dprob, dr.fov.shape[::-1], interpolation=cv2.INTER_LINEAR)
            disc = rescale_disc(disc_from_prob(dprob, dr.fov, **disc_kw), dr_size, seg_size)
        else:
            disc = disc_from_prob(np.zeros((seg_size, seg_size), np.float32), seg.fov, **disc_kw)
        if ridge_model is not None:
            rprob = ridge_model.run(x)["prob"][0, 0]
            ridge = np.clip(cv2.resize(rprob, (seg_size, seg_size), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
            if seg.fov.shape == ridge.shape:
                ridge = ridge * seg.fov.astype(np.float32)
        return disc, ridge

    def _features(self, prob: np.ndarray, disc: Mapping[str, Any], fov: np.ndarray) -> dict[str, Any]:
        """``vessel_features`` at the seg size (downscaled first when larger than ``features_max_side``)."""
        p = self.explain
        h, w = prob.shape
        scale = min(1.0, float(self.features_max_side) / float(max(h, w)))
        d = dict(disc)
        if scale < 1.0:
            nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
            prob = cv2.resize(prob.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA)
            fov = cv2.resize(fov.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST).astype(bool)
            d = rescale_disc(disc, max(h, w), max(nh, nw))
        feats = vessel_features(None, prob, d, radius_factor=float(p["radius_factor"]), fov=fov,
                                threshold=float(p["threshold"]), min_branch_px=float(p["min_branch_px"]) * scale,
                                top_k=int(p["top_k"]), width_top_frac=float(p["width_top_frac"]),
                                path_length=str(p["path_length"]), smooth_sigma=float(p["smooth_sigma"]))
        if scale < 1.0:
            feats["width_top20_px"] = float(feats["width_top20_px"]) / scale
        return {
            "tortuosity_top10": float(feats["tortuosity_top10"]),
            "tortuosity_median": float(feats["tortuosity_median"]),
            "width_top20_px": float(feats["width_top20_px"]),
            "density": float(feats["density"]),
            "branches": int(feats["branches"]),
            "roi_px": int(feats["roi_px"]),
            "disc_found": bool(feats["disc_found"]),
        }

    def _stamp(self, png: bytes, text: str) -> bytes:
        if not self.label_overlays:
            return png
        return ov.encode_png(stub.stamp_label(ov.decode_png(png), text))

    def _overlays(self, base: np.ndarray, vessels: np.ndarray, ridge: np.ndarray, cam: np.ndarray,
                  disc: Mapping[str, Any], fov: np.ndarray | None = None) -> dict[str, str]:
        o = self.overlay
        rf = float(self.explain["radius_factor"])
        v_png = ov.vessel_overlay_png(base, vessels, threshold=float(o["vessel_threshold"]), alpha=float(o["alpha"]),
                                      disc=disc, radius_factor=rf)
        r_png = ov.ridge_overlay_png(base, ridge, threshold=float(o["ridge_threshold"]), alpha=float(o["alpha"]))
        c_png = ov.cam_overlay_png(base, cam, threshold=float(o["cam_threshold"]), alpha=float(o["cam_alpha"]),
                                   colormap=str(o["colormap"]), fov=fov)
        if "vessel" not in self.models:
            v_png = self._stamp(v_png, stub.CLASSICAL_LABEL)
        if "ridge" not in self.models:
            r_png = self._stamp(r_png, stub.DEMO_LABEL)
        if "severity" not in self.models or "cam" in self.models["severity"].missing_optional:
            c_png = self._stamp(c_png, stub.DEMO_LABEL)
        return {"vessels_png": ov.b64(v_png), "ridge_png": ov.b64(r_png), "gradcam_png": ov.b64(c_png)}

    # ------------------------------------------------------------------------------------------- main entry
    def analyze(self, image_bytes: bytes, ga_weeks: float | None = None, bw_grams: float | None = None,
                pma_weeks: float | None = None, camera: str | None = None) -> dict[str, Any]:
        """Analyse one uploaded photo; returns the CLAUDE.md B8 response (every key present, JSON-safe).

        ``ga_weeks``, ``bw_grams``, ``pma_weeks`` and ``camera`` are accepted for the record (validated by the API
        layer); the released models do not use them.

        Raises:
            ImageDecodeError: the bytes are not a decodable image (or the image is smaller than 32 px).
        """
        timing: dict[str, float] = {}
        t_all = time.perf_counter()

        def lap(key: str, t: float) -> float:
            now = time.perf_counter()
            timing[key] = round((now - t) * 1000.0, 2)
            return now

        with self._sem:
            t = time.perf_counter()
            try:
                rgb = load_image(bytes(image_bytes))
            except (ValueError, TypeError) as exc:
                raise ImageDecodeError(f"could not decode the image: {exc}") from exc
            if min(rgb.shape[:2]) < 32:
                raise ImageDecodeError(f"image too small ({rgb.shape[1]}x{rgb.shape[0]} px; need at least 32 px)")
            seed = stub.image_seed(image_bytes)
            t = lap("decode", t)

            q = quality_check(rgb, self.quality_th)
            quality = {"ok": bool(q["ok"]), "reasons": list(q["reasons"]), "codes": list(q.get("codes", [])),
                       "scores": {k: float(q["scores"][k]) for k in ("blur", "brightness", "glare")}}
            t = lap("quality", t)

            severity, emb, cam, rop_prob = self._severity(rgb, seed)
            severity.update(self._rop_signs(rop_prob))
            t = lap("severity", t)
            ood = self._ood(emb)
            t = lap("ood", t)
            bleeding = self._bleeding(emb)
            t = lap("bleeding", t)

            seg = preprocess_image(rgb, size=self.sizes["seg_size"], vessel=True)
            vessels = self._vessels(seg)
            t = lap("segmentation", t)
            disc, ridge = self._disc_ridge(rgb, seg)
            t = lap("disc_ridge", t)
            feats = self._features(vessels, disc, seg.fov)
            t = lap("features", t)
            overlays = self._overlays(seg.raw_resized, vessels, ridge, cam, disc, fov=seg.fov)
            t = lap("overlays", t)

            decision = decide(quality, ood if self.ood is not None else None, severity["probs"], severity["vsi"],
                              bleeding["prob"] if bleeding["available"] else None, self.policy_th,
                              rop_prob=rop_prob if "severity" in self.models else None)
            decision = {"code": decision["code"], "reasons": list(decision["reasons"])}
            if "severity" not in self.models:
                decision["reasons"] = [stub.DEMO_REASON] + decision["reasons"]
            t = lap("policy", t)
            timing["total"] = round((time.perf_counter() - t_all) * 1000.0, 2)

        response = {
            "model_version": self.model_version,
            "quality": quality,
            "ood": ood,
            "severity": severity,
            "bleeding": bleeding,
            "decision": decision,
            "evidence": {
                "vessel_features": feats,
                "overlays": overlays,
                "disc": {"x": float(disc["x"]), "y": float(disc["y"]), "diameter_px": float(disc["diameter_px"]),
                         "found": bool(disc.get("found", False))},
                "overlay_size": int(self.sizes["seg_size"]),
            },
            "rop_prob": rop_prob,
            "timing_ms": timing,
            "stub_components": self.stub_components,
            "disclaimer": DISCLAIMER,
        }
        return clean_json(response)
