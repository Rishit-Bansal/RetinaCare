"""Synthetic fixtures for the ML-service tests (no real dataset or trained model is ever used).

* Tiny ONNX models with the exact input / output names and shapes of docs/INTERFACES.md sections 3-4, exported
  with torch (simple conv nets, fixed seeds). The severity fixture has a zero-weight plus head, so its
  ``plus_logits`` are the constant bias for every image -- that makes the calibration test hand-checkable.
* Fixture calibration / quality / ood / bleeding / policy JSON files and a ``release.json`` with SHA-256 hashes.
* Synthetic fundus-like photos (PNG / JPEG bytes) and a dark photo that fails the quality check.

The numbers written into the fixture JSON files are test values only; they are never shown to users.
"""
from __future__ import annotations

import atexit
import functools
import hashlib
import json
import shutil
import tempfile
import warnings
from pathlib import Path
from typing import Any

import cv2
import numpy as np

#: Small sizes keep the tests fast (the real release uses 448 / 640 / 512).
FIXTURE_SIZES: dict[str, int] = {"severity_size": 96, "seg_size": 128, "disc_ridge_size": 96}
#: Constant plus logits of the fixture severity model (zero weights, this bias).
PLUS_BIAS: tuple[float, float] = (2.0, -1.0)
FIXTURE_VERSION = "severity-fixture-2026.10.26"
EMB_DIM = 256


# ----------------------------------------------------------------------------------------------- images
def synthetic_fundus(h: int = 240, w: int = 320, seed: int = 0, brightness: float = 1.0) -> np.ndarray:
    """RGB uint8: black background, orange circular retina with shading, a bright disc and dark curved vessels."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    cy, cx = h / 2.0, w / 2.0
    r = 0.46 * min(h, w)
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    inside = dist <= r
    shade = 1.0 - 0.35 * dist / r
    img = np.zeros((h, w, 3), np.uint8)
    for c, base in enumerate((190, 90, 40)):
        ch = np.clip(base * brightness * shade + rng.normal(0, 3, (h, w)), 0, 255)
        img[..., c] = np.where(inside, ch, 0).astype(np.uint8)
    dx, dy = int(cx + 0.35 * r), int(cy)
    for k in range(9):
        ang = 2 * np.pi * k / 9 + rng.uniform(-0.2, 0.2)
        pts = []
        for t in np.linspace(0.0, 1.0, 25):
            wob = 0.06 * r * np.sin(7 * t + k)
            px = dx + t * 1.3 * r * np.cos(ang) - wob * np.sin(ang)
            py = dy + t * 1.3 * r * np.sin(ang) + wob * np.cos(ang)
            pts.append((int(px), int(py)))
        cv2.polylines(img, [np.array(pts, np.int32)], False, (int(110 * brightness), int(30 * brightness),
                                                               int(20 * brightness)), thickness=2)
    cv2.circle(img, (dx, dy), max(3, int(0.08 * r)), (int(min(255, 245 * brightness)),
                                                      int(min(255, 215 * brightness)),
                                                      int(min(255, 150 * brightness))), -1)
    img[~inside] = 0
    return img


def encode(rgb: np.ndarray, ext: str = ".png") -> bytes:
    ok, buf = cv2.imencode(ext, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert ok
    return buf.tobytes()


def fundus_png(seed: int = 0) -> bytes:
    return encode(synthetic_fundus(seed=seed), ".png")


def fundus_jpg(seed: int = 0) -> bytes:
    return encode(synthetic_fundus(seed=seed), ".jpg")


def dark_png(seed: int = 0) -> bytes:
    """A photo far too dark for the quality rules (brightness < brightness_min) -> RETAKE."""
    return encode(synthetic_fundus(seed=seed, brightness=0.08), ".png")


# ----------------------------------------------------------------------------------------------- tiny ONNX models
def _torch_models() -> dict[str, Any]:
    import torch
    from torch import nn
    from torch.nn import functional as F

    class TinySeverity(nn.Module):
        """Outputs exactly as INTERFACES section 3; plus head has zero weights (constant logits = bias)."""

        def __init__(self) -> None:
            super().__init__()
            g = torch.Generator().manual_seed(0)
            self.f = nn.Sequential(nn.Conv2d(3, 8, 3, stride=4, padding=1), nn.ReLU(),
                                   nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU())
            self.emb = nn.Linear(16, EMB_DIM)
            self.plus = nn.Linear(EMB_DIM, 2)
            self.rop = nn.Linear(EMB_DIM, 1)
            self.stage = nn.Linear(EMB_DIM, 3)
            with torch.no_grad():
                for m in self.modules():
                    if isinstance(m, (nn.Conv2d, nn.Linear)):
                        m.weight.copy_(torch.randn(m.weight.shape, generator=g) * 0.3)
                        m.bias.copy_(torch.randn(m.bias.shape, generator=g) * 0.1)
                self.plus.weight.zero_()
                self.plus.bias.copy_(torch.tensor(PLUS_BIAS))
            self.register_buffer("u", torch.randn(16, generator=g).abs())

        def forward(self, image: torch.Tensor):  # noqa: ANN201
            feat = self.f(image)
            e = self.emb(feat.mean(dim=(2, 3)))
            cam = torch.relu((feat * self.u.view(1, -1, 1, 1)).sum(dim=1))
            return self.plus(e), self.rop(e), self.stage(e), e, cam

    class TinyVessel(nn.Module):
        """prob = sigmoid(40 * (local mean - green) - 2): pixels darker than their neighbourhood are vessels."""

        def forward(self, image: torch.Tensor) -> torch.Tensor:
            g = image[:, 3:4]
            local = F.avg_pool2d(g, 7, stride=1, padding=3, count_include_pad=False)
            return torch.sigmoid(40.0 * (local - g) - 2.0)

    class TinyBright(nn.Module):
        """3-channel input; prob = sigmoid(k * (mean channel - t)) (bright blobs: disc / 'ridge')."""

        def __init__(self, k: float, t: float) -> None:
            super().__init__()
            self.k, self.t = k, t

        def forward(self, image: torch.Tensor) -> torch.Tensor:
            return torch.sigmoid(self.k * (image.mean(dim=1, keepdim=True) - self.t))

    return {"severity": TinySeverity().eval(), "vessel": TinyVessel().eval(),
            "disc": TinyBright(6.0, 1.6).eval(), "ridge": TinyBright(6.0, 2.2).eval()}


def _export(model: Any, channels: int, size: int, outputs: list[str], path: Path) -> None:
    import torch

    dummy = torch.zeros(1, channels, size, size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(model, (dummy,), str(path), input_names=["image"], output_names=outputs,
                          dynamic_axes={"image": {0: "N"}, **{o: {0: "N"} for o in outputs}},
                          opset_version=17, dynamo=False)


@functools.lru_cache(maxsize=None)
def exported_models(severity_size: int = 96, seg_size: int = 128, disc_ridge_size: int = 96) -> Path:
    """Export the four tiny ONNX models once per process (cached temp dir, removed at exit)."""
    out = Path(tempfile.mkdtemp(prefix="rop_serve_onnx_"))
    atexit.register(shutil.rmtree, out, True)
    m = _torch_models()
    _export(m["severity"], 3, severity_size, ["plus_logits", "rop_logit", "stage_logits", "embedding", "cam"],
            out / "severity.onnx")
    _export(m["vessel"], 4, seg_size, ["prob"], out / "vessel.onnx")
    _export(m["disc"], 3, disc_ridge_size, ["prob"], out / "disc.onnx")
    _export(m["ridge"], 3, disc_ridge_size, ["prob"], out / "ridge.onnx")
    return out


# ----------------------------------------------------------------------------------------------- JSON fixtures
def _write(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def ood_json(threshold: float) -> dict[str, Any]:
    """Mahalanobis detector fitted on random 256-d embeddings with a chosen threshold (0 -> everything flagged)."""
    from ropnet.safety.ood import MahalanobisOOD

    rng = np.random.default_rng(0)
    emb = rng.normal(size=(120, EMB_DIM))
    labels = np.repeat([0, 1, 2], 40)
    det = MahalanobisOOD()
    det.fit(emb, labels)
    det.calibrate(emb, q=95)
    det.threshold = float(threshold)
    return det.to_dict()


def bleeding_json(available: bool = True) -> dict[str, Any]:
    """Probe weights in the BleedingProbe.from_dict format, or the documented ``available: false`` file."""
    if not available:
        return {"available": False, "reason": "fewer than 50 positive babies; folded into the OOD flag",
                "n_pos_babies": 35, "folded_into": "ood"}
    rng = np.random.default_rng(1)
    hidden = 8
    return {
        "available": True, "reason": "", "model": "mlp", "in_dim": EMB_DIM, "hidden": hidden,
        "input_mean": np.zeros(EMB_DIM).tolist(), "input_std": np.ones(EMB_DIM).tolist(),
        "W1": (rng.normal(size=(hidden, EMB_DIM)) * 0.05).tolist(), "b1": np.zeros(hidden).tolist(),
        "W2": (rng.normal(size=(1, hidden)) * 0.1).tolist(), "b2": [-3.0], "history": {},
    }


QUALITY_FIXTURE: dict[str, Any] = {"blur_min": 1.0, "brightness_min": 30.0, "brightness_max": 250.0,
                                   "glare_max": 0.5, "fov_fraction_min": 0.05, "tuned_on": "test fixture"}
# t_rop 0.999: the fixture model's ROP head stays below it, so the plus-rule expectations of the serve tests hold;
# the ROP-signs rule itself is tested in test_policy.py / test_tuning.py and by test_rop_signs_rule_refers_for_review.
POLICY_FIXTURE: dict[str, Any] = {"tau_conf": 0.4, "t_plus": 0.5, "v_urg": 7.0, "t_review": 0.5, "t_bleed": 0.5,
                                  "t_rop": 0.999, "target_plus_sensitivity": 0.95, "tuned_on": "test fixture"}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_release(root: Path, *, severity: bool = True, vessel: bool = True, disc: bool = True,
                  ridge: bool = True, temperature: float | None = 2.0, ood: str | None = "pass",
                  bleeding: str | None = "available", quality: bool = True, policy: bool = True,
                  release_json: bool = True, sizes: dict[str, int] | None = None) -> Path:
    """Write a fixture release bundle into ``root`` (created) and return it.

    Args:
        ood: ``"pass"`` (huge threshold, never flags), ``"flag"`` (threshold 0, always flags) or ``None``.
        bleeding: ``"available"``, ``"unavailable"`` (documented fold-into-OOD file) or ``None`` (no file).
        temperature: calibration temperature, or ``None`` for no ``calibration.json``.
    """
    sz = dict(FIXTURE_SIZES if sizes is None else sizes)
    root.mkdir(parents=True, exist_ok=True)
    src = exported_models(sz["severity_size"], sz["seg_size"], sz["disc_ridge_size"])
    for name, on in (("severity", severity), ("vessel", vessel), ("disc", disc), ("ridge", ridge)):
        if on:
            shutil.copyfile(src / f"{name}.onnx", root / f"{name}.onnx")
    if temperature is not None:
        _write(root / "calibration.json", {"temperature": temperature, "fitted_on": "val", "n_val": 10,
                                           "per_external": {}})
    if ood is not None:
        _write(root / "ood.json", ood_json(1e9 if ood == "pass" else 0.0))
    if bleeding is not None:
        _write(root / "bleeding.json", bleeding_json(bleeding == "available"))
    if quality:
        _write(root / "quality.json", QUALITY_FIXTURE)
    if policy:
        _write(root / "policy.json", POLICY_FIXTURE)
    if release_json:
        files = {p.name: {"sha256": _sha256(p)} for p in sorted(root.iterdir())
                 if p.suffix in (".onnx", ".json") and p.name != "release.json"}
        _write(root / "release.json", {"model_version": FIXTURE_VERSION, **sz, "files": files,
                                       "created": "2026-10-26T00:00:00Z"})
    return root


def serve_cfg(release_dir: Path, model_card: Path | None = None, **overrides: Any) -> dict[str, Any]:
    """Serve config for tests: CPU, no warm-up (tests call the pipeline directly), given release dir."""
    from ropnet.serve.artifacts import load_serve_config

    cfg = load_serve_config(env=False)
    cfg.update({"release_dir": str(release_dir), "device": "cpu", "warmup": False,
                "model_card": str(model_card if model_card is not None else release_dir / "model_card.json")})
    cfg["default_sizes"] = dict(FIXTURE_SIZES)
    cfg.update(overrides)
    return cfg
