"""OPTIONAL small CNN quality classifier (CLAUDE.md B5.6: "an optional small CNN on synthetic degradations, used
only if it beats the rules").

- :class:`QualityCNN`: a MobileNet-style network far smaller than MobileNet (stem + 4 depthwise-separable blocks,
  global average pooling, linear head; ~40 k parameters at ``width=16``) classifying a letterboxed 160 px photo into
  :data:`ropnet.safety.quality.QUALITY_LABELS`.
- :func:`train_quality_cnn`: trains it in a few minutes on synthetic degradations of good photos
  (:func:`ropnet.safety.degrade.random_degradation`), validating on a fixed synthetic set from held-out photos.
- :func:`compare_with_rules`: good/bad balanced accuracy of the rules vs the CNN on the hand-marked images; the
  CNN is selected (``quality.json: "method": "cnn"``) only if it beats the rules by more than ``min_gain``.
- :func:`export_onnx` / :class:`OnnxQualityCNN`: ONNX export and an onnxruntime runner so serving needs no torch.

This module imports torch at import time; it is never imported by ``ropnet.safety.__init__``.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import torch
from torch import nn

from ropnet.safety.degrade import random_degradation
from ropnet.safety.quality import QUALITY_LABELS
from ropnet.safety.tuning import binary_counts

__all__ = ["DEFAULT_CNN_CONFIG", "OnnxQualityCNN", "QualityCNN", "compare_with_rules", "export_onnx",
           "load_quality_cnn", "predict", "prepare_input", "save_quality_cnn", "train_quality_cnn"]

DEFAULT_CNN_CONFIG: dict[str, Any] = {"size": 160, "width": 16, "epochs": 8, "steps_per_epoch": 120, "batch": 32,
                                      "lr": 2e-3, "p_good": 0.4, "seed": 42, "min_gain": 0.0}
_MEAN, _STD = 0.5, 0.25


# ----------------------------------------------------------------------------------------------- model
def _dw_block(cin: int, cout: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False), nn.BatchNorm2d(cin), nn.ReLU(inplace=True),
        nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class QualityCNN(nn.Module):
    """Tiny depthwise-separable CNN: ``[N,3,S,S]`` float (see :func:`prepare_input`) -> ``[N, n_classes]`` logits."""

    def __init__(self, n_classes: int = len(QUALITY_LABELS), width: int = 16, drop: float = 0.2) -> None:
        super().__init__()
        w = int(width)
        self.features = nn.Sequential(
            nn.Conv2d(3, w, 3, 2, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
            _dw_block(w, 2 * w, 2), _dw_block(2 * w, 4 * w, 2), _dw_block(4 * w, 8 * w, 2), _dw_block(8 * w, 8 * w, 2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(drop), nn.Linear(8 * w, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.features(x)))


def prepare_input(rgb: np.ndarray, size: int = 160) -> np.ndarray:
    """Letterbox (pad to square with black, keep the whole photo -- no FOV crop, so "no retina" stays visible),
    resize to ``size`` and normalise ``(x / 255 - 0.5) / 0.25``. Returns float32 ``[3, size, size]``."""
    a = np.asarray(rgb)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)
    a = a[..., :3].astype(np.uint8)
    h, w = a.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    sq = np.zeros((side, side, 3), np.uint8)
    sq[top:top + h, left:left + w] = a
    interp = cv2.INTER_AREA if side > size else cv2.INTER_LINEAR
    r = cv2.resize(sq, (size, size), interpolation=interp).astype(np.float32)
    return np.ascontiguousarray(((r / 255.0 - _MEAN) / _STD).transpose(2, 0, 1))


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _decode(probs: np.ndarray, labels: Sequence[str]) -> list[dict[str, Any]]:
    out = []
    for row in probs:
        k = int(row.argmax())
        out.append({"label": labels[k], "ok": labels[k] == "good",
                    "probs": {lab: float(row[i]) for i, lab in enumerate(labels)}})
    return out


@torch.no_grad()
def predict(model: QualityCNN, images: Sequence[np.ndarray], size: int = 160, device: str | None = None,
            labels: Sequence[str] = QUALITY_LABELS, batch: int = 32) -> list[dict[str, Any]]:
    """Classify RGB photos: ``[{"label", "ok", "probs": {label: p}}]``."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(dev).eval()
    out: list[dict[str, Any]] = []
    for s in range(0, len(images), batch):
        x = torch.from_numpy(np.stack([prepare_input(im, size) for im in images[s:s + batch]])).to(dev)
        out.extend(_decode(_softmax(model(x).float().cpu().numpy()), labels))
    return out


# ----------------------------------------------------------------------------------------------- training
def _prep_source(img: np.ndarray, side: int = 512) -> np.ndarray:
    h, w = img.shape[:2]
    s = side / max(h, w)
    if s >= 1.0:
        return np.ascontiguousarray(img[..., :3])
    return cv2.resize(img[..., :3], (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)


def _synthetic_batch(sources: Sequence[np.ndarray], n: int, size: int, rng: np.random.Generator,
                     p_good: float) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for _ in range(n):
        im = sources[int(rng.integers(0, len(sources)))]
        deg, lab = random_degradation(im, rng, p_good=p_good)
        xs.append(prepare_input(deg, size))
        ys.append(QUALITY_LABELS.index(lab))
    return np.stack(xs), np.asarray(ys, dtype=np.int64)


def train_quality_cnn(good_images: Sequence[np.ndarray], val_images: Sequence[np.ndarray] | None = None,
                      cfg: Mapping[str, Any] | None = None, device: str | None = None,
                      log: Any = None) -> tuple[QualityCNN, dict[str, Any]]:
    """Train :class:`QualityCNN` on synthetic degradations of ``good_images`` (hand-marked or curated good photos).

    Validation: a fixed (seeded) synthetic set built from ``val_images`` (default: the last 20 % of
    ``good_images``, which are then not used for training). The best epoch by validation accuracy is kept.

    Returns ``(model, history)`` with per-epoch train loss and validation accuracy (computed on the synthetic set).
    """
    c = {**DEFAULT_CNN_CONFIG, **(dict(cfg) if cfg else {})}
    if len(good_images) < 2 and not val_images:
        raise ValueError("train_quality_cnn needs at least 2 good images")
    srcs = [_prep_source(im) for im in good_images]
    if val_images:
        tr_src, va_src = srcs, [_prep_source(im) for im in val_images]
    else:
        k = max(1, int(round(0.2 * len(srcs))))
        tr_src, va_src = srcs[:-k], srcs[-k:]
    torch.manual_seed(int(c["seed"]))
    rng = np.random.default_rng(int(c["seed"]))
    size = int(c["size"])
    xv, yv = _synthetic_batch(va_src, max(64, 4 * int(c["batch"])), size, np.random.default_rng(int(c["seed"]) + 1),
                              float(c["p_good"]))
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = QualityCNN(width=int(c["width"])).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(c["lr"]), weight_decay=1e-4)
    total = int(c["epochs"]) * int(c["steps_per_epoch"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(c["lr"]), total_steps=max(total, 1))
    loss_fn = nn.CrossEntropyLoss()
    history: dict[str, Any] = {"train_loss": [], "val_accuracy": [], "config": c}
    best_acc, best_state = -1.0, copy.deepcopy(model.state_dict())
    xv_t, yv_t = torch.from_numpy(xv).to(dev), torch.from_numpy(yv).to(dev)
    for epoch in range(int(c["epochs"])):
        model.train()
        losses = []
        for _ in range(int(c["steps_per_epoch"])):
            xb, yb = _synthetic_batch(tr_src, int(c["batch"]), size, rng, float(c["p_good"]))
            xb_t, yb_t = torch.from_numpy(xb).to(dev), torch.from_numpy(yb).to(dev)
            opt.zero_grad()
            loss = loss_fn(model(xb_t), yb_t)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            acc = float((model(xv_t).argmax(1) == yv_t).float().mean())
        history["train_loss"].append(float(np.mean(losses)))
        history["val_accuracy"].append(acc)
        if log is not None:
            log(f"epoch {epoch + 1}: loss {np.mean(losses):.4f} synthetic val acc {acc:.4f}")
        if acc > best_acc:
            best_acc, best_state = acc, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    history["best_val_accuracy"] = best_acc
    history["n_train_sources"], history["n_val_sources"] = len(tr_src), len(va_src)
    return model.eval(), history


# ----------------------------------------------------------------------------------------------- comparison
def compare_with_rules(labels: Sequence[str], rule_ok: Sequence[bool], cnn_ok: Sequence[bool],
                       min_gain: float = 0.0) -> dict[str, Any]:
    """Which quality method is better on the hand-marked images (good vs any failure)?

    Args:
        labels: marked labels (``good`` = acceptable, anything else = should be retaken).
        rule_ok / cnn_ok: whether each method passed the image.
        min_gain: the CNN must exceed the rules' balanced accuracy by more than this to be selected.

    Returns:
        ``{"better": "rules" | "cnn", "rules": binary_counts, "cnn": binary_counts, "n": int, "min_gain": float}``
        (positive class = marked bad / method fails the image). Ties keep the rules.
    """
    y_bad = np.asarray([str(lab).strip().lower() != "good" for lab in labels], dtype=bool)
    r = binary_counts(y_bad, ~np.asarray(rule_ok, dtype=bool))
    c = binary_counts(y_bad, ~np.asarray(cnn_ok, dtype=bool))

    def _ba(m: Mapping[str, Any]) -> float:
        v = m["balanced_accuracy"]
        return -np.inf if v is None or not np.isfinite(v) else float(v)

    better = "cnn" if _ba(c) > _ba(r) + float(min_gain) else "rules"
    return {"better": better, "rules": r, "cnn": c, "n": int(len(y_bad)), "min_gain": float(min_gain)}


# ----------------------------------------------------------------------------------------------- files
def save_quality_cnn(model: QualityCNN, path: str | Path, meta: Mapping[str, Any] | None = None) -> None:
    """Save the state dict plus ``{"labels", "width", "size", ...meta}`` (``.pt``)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    width = int(model.features[0].out_channels)
    torch.save({"state_dict": model.state_dict(), "labels": list(QUALITY_LABELS), "width": width,
                "meta": dict(meta or {})}, p)


def load_quality_cnn(path: str | Path) -> tuple[QualityCNN, dict[str, Any]]:
    ck = torch.load(Path(path), map_location="cpu", weights_only=False)
    model = QualityCNN(n_classes=len(ck["labels"]), width=int(ck["width"]))
    model.load_state_dict(ck["state_dict"])
    return model.eval(), {"labels": ck["labels"], "width": ck["width"], **ck.get("meta", {})}


def export_onnx(model: QualityCNN, path: str | Path, size: int = 160) -> None:
    """Export to ONNX (opset 17, dynamic batch): input ``image`` [N,3,S,S] -> output ``logits`` [N,C]."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    m = copy.deepcopy(model).cpu().eval()
    torch.onnx.export(m, torch.zeros(1, 3, size, size), str(p), input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "n"}, "logits": {0: "n"}}, opset_version=17, dynamo=False)
    with open(p.with_suffix(".json"), "w", encoding="utf-8") as fh:
        json.dump({"labels": list(QUALITY_LABELS), "size": int(size)}, fh)


class OnnxQualityCNN:
    """onnxruntime runner for the exported CNN (serving without torch)."""

    def __init__(self, path: str | Path, providers: Sequence[str] | None = None) -> None:
        import onnxruntime as ort

        p = Path(path)
        self.session = ort.InferenceSession(str(p), providers=list(providers or ["CPUExecutionProvider"]))
        meta_path = p.with_suffix(".json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.labels: list[str] = list(meta.get("labels", QUALITY_LABELS))
        self.size = int(meta.get("size", 160))

    def predict(self, images: Sequence[np.ndarray]) -> list[dict[str, Any]]:
        x = np.stack([prepare_input(im, self.size) for im in images]).astype(np.float32)
        logits = self.session.run(["logits"], {"image": x})[0]
        return _decode(_softmax(np.asarray(logits, dtype=np.float64)), self.labels)
