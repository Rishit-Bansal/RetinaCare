"""Grad-CAM and linear-head CAM (CLAUDE.md B5.4 "Grad-CAM overlays are secondary evidence").

* :func:`grad_cam` -- a small self-contained Grad-CAM (Selvaraju et al. 2017) for PyTorch models
  whose forward may return a dict (``SeverityNet`` returns ``plus_logits``, ``rop_logit``, ...).
  ``target_fn(out)`` maps the model output to one scalar per sample, e.g. :func:`plus_logit_sum`
  (sum of the two CORN plus logits). The target layer is the last module that produces a spatial
  4-D feature map (``h*w > 1``) during the forward pass -- for timm backbones this is the final
  feature block (e.g. EfficientNet's ``bn2``), for custom nets the last conv stage -- unless one
  is given explicitly (module or dotted name).
* :func:`cam_from_features` -- class activation map ``relu(sum_c w_c F_c)`` used by the ONNX graph
  (docs/INTERFACES.md section 3: ``cam = relu(sum_c (v0+v1)_c F_c)``, un-normalised), and
  :func:`linear_head_cam_weights` for ``v = W_emb^T (w_plus_0 + w_plus_1)``.

For a GAP + linear head (no non-linearity between the feature map and the logits, as pinned for
SeverityNet) Grad-CAM equals CAM up to a constant factor: with ``y = sum_c v_c mean_ij F_cij``,
``dy/dF_cij = v_c / (h w)``, so the Grad-CAM channel weights are ``alpha_c = v_c / (h w)`` and
``Grad-CAM = CAM / (h w)``. ``ml/tests/test_gradcam.py`` checks this numerically.

Call the model in ``eval()`` mode: in training mode batch-norm couples the samples of a batch.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

__all__ = [
    "plus_logit_sum",
    "find_target_layer",
    "grad_cam",
    "cam_from_features",
    "linear_head_cam_weights",
    "normalize_cam_max",
]

TargetFn = Callable[[Any], torch.Tensor]


def plus_logit_sum(out: Any) -> torch.Tensor:
    """Default severity target: sum of the two CORN plus logits per sample (``[B]``)."""
    logits = out["plus_logits"] if isinstance(out, dict) else out
    return logits.float().sum(dim=1)


def _is_spatial_map(t: Any) -> bool:
    return isinstance(t, torch.Tensor) and t.ndim == 4 and t.shape[-1] * t.shape[-2] > 1


def _resolve_layer(model: nn.Module, target_layer: nn.Module | str) -> nn.Module:
    if isinstance(target_layer, str):
        return model.get_submodule(target_layer)
    if isinstance(target_layer, nn.Module):
        return target_layer
    raise TypeError(f"target_layer must be an nn.Module, a dotted name or None, got {type(target_layer)}")


class _LastSpatialOutput:
    """Forward hooks recording the last spatial 4-D tensor produced by the watched modules."""

    def __init__(self, modules: Sequence[tuple[str, nn.Module]]):
        self.name: str | None = None
        self.tensor: torch.Tensor | None = None
        self._handles = [m.register_forward_hook(self._make_hook(n)) for n, m in modules]

    def _make_hook(self, name: str):
        def hook(_module: nn.Module, _inp: Any, output: Any) -> None:
            if _is_spatial_map(output):
                self.name, self.tensor = name, output

        return hook

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def find_target_layer(model: nn.Module, x: torch.Tensor) -> str:
    """Dotted name of the module :func:`grad_cam` would use automatically (``""`` = the model).

    Runs one forward pass without gradients and returns the last module whose output is a
    spatial 4-D tensor (``h*w > 1``; global-pooled ``[B,C,1,1]`` outputs are skipped).
    """
    rec = _LastSpatialOutput(list(model.named_modules()))
    try:
        with torch.no_grad():
            model(x)
    finally:
        rec.remove()
    if rec.name is None:
        raise ValueError("the model produced no spatial 4-D feature map; pass target_layer explicitly")
    return rec.name


def normalize_cam_max(cam: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Divide each map of ``cam`` [B,h,w] by its maximum (all-zero maps stay zero)."""
    peak = cam.flatten(1).amax(dim=1).clamp_min(0.0).view(-1, 1, 1)
    return torch.where(peak > eps, cam / peak.clamp_min(eps), torch.zeros_like(cam))


def grad_cam(
    model: nn.Module,
    x: torch.Tensor,
    target_fn: TargetFn = plus_logit_sum,
    target_layer: nn.Module | str | None = None,
    upsample: bool = True,
    normalize: bool = True,
) -> np.ndarray:
    """Grad-CAM maps for a batch.

    Args:
        model: any ``nn.Module``; its output is passed to ``target_fn`` unchanged (dict allowed).
        x: input batch ``[B, C, H, W]`` on the model's device (not modified).
        target_fn: ``out -> [B]`` tensor (one scalar per sample); default :func:`plus_logit_sum`.
        target_layer: module or dotted module name; ``None`` selects the last spatial feature map.
            If the module runs several times in one forward pass its last output is used.
        upsample: resize the maps bilinearly to ``H x W`` (else feature-map resolution ``h x w``).
        normalize: divide each map by its maximum so values lie in [0, 1].

    Returns:
        float32 numpy array ``[B, H, W]`` (or ``[B, h, w]``): ``relu(sum_c alpha_c A_c)`` with
        ``alpha_c`` the spatial mean of ``d target / d A_c``.

    Gradients are computed with ``torch.autograd.grad`` (parameter ``.grad`` is left untouched)
    and work under an outer ``torch.no_grad()`` and with frozen parameters.
    """
    if x.ndim != 4:
        raise ValueError(f"x must be [B, C, H, W], got shape {tuple(x.shape)}")
    if target_layer is None:
        watched = list(model.named_modules())
    else:
        layer = _resolve_layer(model, target_layer)
        watched = [("target", layer)]
    rec = _LastSpatialOutput(watched)
    try:
        with torch.enable_grad():
            xin = x.detach().clone().requires_grad_(True)
            out = model(xin)
            rec.remove()  # no hooks during backward (gradient checkpointing re-runs forwards)
            if rec.tensor is None:
                raise ValueError("target layer produced no spatial 4-D feature map")
            act = rec.tensor
            scores = target_fn(out)
            if not isinstance(scores, torch.Tensor):
                raise TypeError("target_fn must return a torch.Tensor")
            if scores.ndim > 1:
                raise ValueError(f"target_fn must return one scalar per sample, got {tuple(scores.shape)}")
            (grads,) = torch.autograd.grad(scores.float().sum(), act, allow_unused=True)
    finally:
        rec.remove()
    act_f = act.detach().float()
    grads_f = torch.zeros_like(act_f) if grads is None else grads.detach().float()
    weights = grads_f.mean(dim=(2, 3), keepdim=True)  # alpha_c, [B, C, 1, 1]
    cam = F.relu((weights * act_f).sum(dim=1))  # [B, h, w]
    if upsample and cam.shape[-2:] != x.shape[-2:]:
        cam = F.interpolate(cam[:, None], size=tuple(x.shape[-2:]), mode="bilinear", align_corners=False)[:, 0]
        cam = cam.clamp_min(0.0)
    if normalize:
        cam = normalize_cam_max(cam)
    return cam.cpu().numpy().astype(np.float32)


def _to_numpy(a: Any) -> np.ndarray:
    if isinstance(a, torch.Tensor):
        return a.detach().float().cpu().numpy()
    return np.asarray(a, dtype=np.float32)


def cam_from_features(features: Any, weights: Any, relu: bool = True) -> np.ndarray:
    """Linear-head class activation map ``relu(sum_c weights_c * features_c)`` (un-normalised).

    Args:
        features: ``[C, h, w]`` or ``[B, C, h, w]`` (numpy or torch).
        weights: ``[C]`` channel weights, e.g. :func:`linear_head_cam_weights`.
        relu: apply ReLU (as in the ONNX ``cam`` output).

    Returns:
        float32 ``[h, w]`` or ``[B, h, w]``.
    """
    f = _to_numpy(features)
    w = _to_numpy(weights).reshape(-1)
    if f.ndim not in (3, 4):
        raise ValueError(f"features must be [C,h,w] or [B,C,h,w], got shape {f.shape}")
    c_axis = f.ndim - 3
    if f.shape[c_axis] != w.shape[0]:
        raise ValueError(f"{w.shape[0]} weights for {f.shape[c_axis]} channels")
    cam = np.tensordot(w, f, axes=([0], [c_axis])) if f.ndim == 3 else np.einsum("c,bchw->bhw", w, f)
    if relu:
        cam = np.maximum(cam, 0.0)
    return cam.astype(np.float32)


def linear_head_cam_weights(emb_weight: Any, head_weight: Any, rows: Sequence[int] = (0, 1)) -> np.ndarray:
    """Channel weights ``v = W_emb^T sum_{k in rows} w_k`` for a GAP -> Linear -> Linear head.

    ``emb_weight`` is the embedding ``nn.Linear(C, E).weight`` (``[E, C]``) and ``head_weight`` the
    head ``nn.Linear(E, K).weight`` (``[K, E]``). With the default ``rows=(0, 1)`` on the CORN plus
    head this is ``v0 + v1`` of docs/INTERFACES.md section 3. Biases add a constant to the logit
    and do not change the map.
    """
    we = _to_numpy(emb_weight)
    wh = _to_numpy(head_weight)
    if we.ndim != 2 or wh.ndim != 2 or wh.shape[1] != we.shape[0]:
        raise ValueError(f"incompatible shapes emb {we.shape} and head {wh.shape}")
    return (we.T @ wh[list(rows)].sum(axis=0)).astype(np.float32)
