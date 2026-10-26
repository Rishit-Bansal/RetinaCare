"""Segmentation U-Nets (CLAUDE.md B5.2, B5.3; docs/INTERFACES.md section 4; O3, G4).

* vessel: ``segmentation_models_pytorch.Unet`` with an EfficientNet-B3 encoder, 4 input channels
  (ImageNet-normalised preprocessed RGB + CLAHE'd green / 255), Dice + BCE loss.
* disc / ridge: small U-Nets (ResNet-18 encoder by default, configurable), 3 input channels.

ONNX: ``vessel.onnx`` / ``disc.onnx`` / ``ridge.onnx``, input ``image`` ``[N,C,S,S]``, output ``prob`` ``[N,1,S,S]``
(sigmoid applied by :class:`UNetExportWrapper`). ``S`` must be divisible by 32 (five encoder down-samplings).
"""
from __future__ import annotations

from typing import Any

import segmentation_models_pytorch as smp
import torch
from torch import nn

__all__ = ["UNET_OUTPUT_NAMES", "build_unet", "build_unet_from_config", "UNetExportWrapper", "TASK_CHANNELS"]

UNET_OUTPUT_NAMES: tuple[str, ...] = ("prob",)
#: input channels per segmentation task (docs/INTERFACES.md section 4)
TASK_CHANNELS: dict[str, int] = {"vessel": 4, "disc": 3, "ridge": 3}


def build_unet(encoder: str = "efficientnet-b3", in_channels: int = 4, classes: int = 1,
               encoder_weights: str | None = "imagenet", decoder_attention_type: str | None = None) -> smp.Unet:
    """U-Net from segmentation_models_pytorch.

    Args:
        encoder: smp encoder name (``efficientnet-b3`` for vessels; ``resnet18`` / ``efficientnet-b0`` for disc
            and ridge).
        in_channels: 4 for vessels (RGB + green), 3 for disc / ridge. With ImageNet weights smp adapts the first
            convolution to extra channels.
        classes: output channels (1, raw logits).
        encoder_weights: ``"imagenet"`` or ``None`` (random init, used in tests / when offline).
        decoder_attention_type: optional smp decoder attention (``"scse"``).
    """
    if encoder_weights in ("none", "None", ""):
        encoder_weights = None
    return smp.Unet(encoder_name=encoder, encoder_weights=encoder_weights, in_channels=int(in_channels),
                    classes=int(classes), decoder_attention_type=decoder_attention_type)


def build_unet_from_config(cfg: dict[str, Any], encoder_weights: str | None | bool = True) -> smp.Unet:
    """Build from a ``model`` config section (``encoder``, ``in_channels``, ``classes``, ``encoder_weights``,
    ``decoder_attention_type``). ``encoder_weights=False`` forces random init (loading a checkpoint next)."""
    weights = cfg.get("encoder_weights", "imagenet") if encoder_weights is True else (
        None if encoder_weights is False else encoder_weights)
    return build_unet(encoder=str(cfg.get("encoder", "efficientnet-b3")), in_channels=int(cfg.get("in_channels", 4)),
                      classes=int(cfg.get("classes", 1)), encoder_weights=weights,
                      decoder_attention_type=cfg.get("decoder_attention_type"))


class UNetExportWrapper(nn.Module):
    """ONNX wrapper: ``image [N,C,S,S] -> prob [N,1,S,S] = sigmoid(unet(image))`` (eval mode)."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model.eval()

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.model(image).float())
