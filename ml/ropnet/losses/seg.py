"""Segmentation loss: Dice + BCE with ignore masks (CLAUDE.md B5.2, B5.3).

Ignored pixels (Frangi pseudo-label "uncertain" band, outside the FOV) contribute to neither term::

    v    = 1 - ignore
    bce  = sum(v * BCE(logits, target)) / max(sum(v), 1)
    dice = 1 - (2 * sum(v * sigmoid(logits) * target) + s) / (sum(v * sigmoid(logits)) + sum(v * target) + s)
    loss = dice_weight * dice + (1 - dice_weight) * bce

The Dice term is computed over the whole batch (``per_image=False``, like segmentation_models_pytorch) or per
image and averaged (``per_image=True``); ``s`` is the smoothing constant (default 1).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = ["dice_bce_loss", "soft_dice_loss", "masked_bce"]


def _valid(target: torch.Tensor, ignore: torch.Tensor | None) -> torch.Tensor:
    if ignore is None:
        return torch.ones_like(target)
    return 1.0 - ignore.to(target.device).float().clamp(0.0, 1.0)


def masked_bce(logits: torch.Tensor, target: torch.Tensor, ignore: torch.Tensor | None = None) -> torch.Tensor:
    """Mean BCE-with-logits over non-ignored pixels (0 if every pixel is ignored)."""
    logits = logits.float()
    target = target.to(logits.device).float()
    v = _valid(target, ignore)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (bce * v).sum() / v.sum().clamp_min(1.0)


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, ignore: torch.Tensor | None = None,
                   smooth: float = 1.0, per_image: bool = False) -> torch.Tensor:
    """``1 - soft Dice`` over non-ignored pixels."""
    logits = logits.float()
    target = target.to(logits.device).float()
    v = _valid(target, ignore)
    p = torch.sigmoid(logits) * v
    t = target * v
    if per_image:
        dims = tuple(range(1, p.ndim))
        inter = (p * t).sum(dim=dims)
        denom = p.sum(dim=dims) + t.sum(dim=dims)
        return (1.0 - (2.0 * inter + smooth) / (denom + smooth)).mean()
    inter = (p * t).sum()
    return 1.0 - (2.0 * inter + smooth) / (p.sum() + t.sum() + smooth)


def dice_bce_loss(logits: torch.Tensor, target: torch.Tensor, ignore: torch.Tensor | None = None,
                  dice_weight: float = 0.5, smooth: float = 1.0, per_image: bool = False) -> torch.Tensor:
    """Dice + BCE loss with an optional ignore mask.

    Args:
        logits: ``[B, 1, H, W]`` raw logits.
        target: same shape, values in {0, 1} (or soft in [0, 1]).
        ignore: same shape, 1 = ignore this pixel (float or bool), or None.
        dice_weight: weight of the Dice term (BCE gets ``1 - dice_weight``).
        smooth: Dice smoothing constant.
        per_image: Dice per image then averaged instead of over the whole batch.
    """
    if logits.shape != target.shape:
        raise ValueError(f"logits {tuple(logits.shape)} and target {tuple(target.shape)} differ")
    if ignore is not None and ignore.shape != target.shape:
        raise ValueError(f"ignore {tuple(ignore.shape)} and target {tuple(target.shape)} differ")
    if not 0.0 <= dice_weight <= 1.0:
        raise ValueError("dice_weight must be in [0, 1]")
    d = soft_dice_loss(logits, target, ignore, smooth=smooth, per_image=per_image)
    b = masked_bce(logits, target, ignore)
    return dice_weight * d + (1.0 - dice_weight) * b
