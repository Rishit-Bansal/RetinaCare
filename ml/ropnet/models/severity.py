"""Multi-task severity network (CLAUDE.md B5.1, docs/INTERFACES.md section 3; O1, O2, G1, G3).

Architecture::

    x [B,3,S,S] -> timm backbone.forward_features -> F [B,C,h,w]
                -> GAP -> dropout -> Linear(C, emb_dim)        = embedding [B,emb_dim]  (no non-linearity)
                -> plus_head  Linear(emb_dim, 2)                CORN logits (task0 "worse than normal?",
                                                                 task1 "if worse, plus?")
                -> rop_head   Linear(emb_dim, 1)                binary ROP logit
                -> stage_head Linear(emb_dim, n_stage_classes-1) CORN logits over stage 0..3

Because GAP, the embedding and every head are linear, the class activation map of the plus head is exact::

    plus_logit_k = b + w_k . (W_emb . mean_ij F_ij + b_emb)  =>  CAM_k(i,j) = sum_c v_k[c] F_c(i,j),
    v_k = W_emb^T w_k

The ONNX graph (:class:`SeverityExportWrapper`) outputs ``cam = relu(sum_c (v_0 + v_1)_c F_c)`` (un-normalised).

Backbones: ``efficientnet_b3`` (default) and ``convnext_tiny`` (comparison). For ConvNeXt the head LayerNorm
(``NormMlpClassifierHead``) is deliberately not used: a per-sample normalisation after pooling would break the
exact CAM. ViT backbones (``vit_large_patch16_224``, adult-data strategy S2 with RETFound weights) return patch tokens;
timm applies the pretrained final LayerNorm to every token, the class token is dropped and the patch tokens are
reshaped to ``[B, C, h, w]``, so GAP is the mean of the normalised patch tokens and the heads, the CAM and the ONNX
wrapper are unchanged. (RETFound's own fine-tuning instead mean-pools before a newly initialised ``fc_norm``; keeping the
pretrained per-token norm keeps the CAM exact and is identical for both S2 arms.) Screening support only. Not a diagnosis.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable

import timm
import torch
from torch import nn

__all__ = [
    "BACKBONE_SHORT",
    "SeverityNet",
    "SeverityExportWrapper",
    "SEVERITY_OUTPUT_NAMES",
    "backbone_short",
    "build_severity",
    "param_groups",
    "load_backbone_weights",
    "extract_backbone_state",
]

log = logging.getLogger(__name__)

#: ONNX output names (docs/INTERFACES.md section 3), in the order returned by :class:`SeverityExportWrapper`.
SEVERITY_OUTPUT_NAMES: tuple[str, ...] = ("plus_logits", "rop_logit", "stage_logits", "embedding", "cam")

#: Short backbone names used in ``model_version`` ("severity-effb3-YYYY.MM.DD").
BACKBONE_SHORT: dict[str, str] = {
    "efficientnet_b0": "effb0",
    "efficientnet_b3": "effb3",
    "tf_efficientnet_b3": "tfeffb3",
    "convnext_tiny": "convnextt",
    "efficientnet_b4": "effb4",
    "resnet18": "r18",
    "resnet50": "r50",
    "resnet101": "r101",
    "densenet121": "dn121",
    "inception_v3": "incv3",
    "mobilenetv3_large_100": "mnv3l",
    "swin_tiny_patch4_window7_224": "swint",
    "deit3_base_patch16_224": "deit3b16",
    "vit_large_patch16_224": "vitl16",
    "vit_base_patch16_224": "vitb16",
    "vit_tiny_patch16_224": "vitt16",
}


def backbone_short(name: str) -> str:
    """Short name of a timm backbone for version strings (``efficientnet_b3`` -> ``effb3``)."""
    base = name.split(".")[0]
    if base in BACKBONE_SHORT:
        return BACKBONE_SHORT[base]
    return base.replace("_", "").replace("-", "")[:12]


class SeverityNet(nn.Module):
    """Severity model: timm backbone + linear embedding + linear plus / ROP / stage heads.

    Args:
        backbone: timm model name (``efficientnet_b3`` default, ``convnext_tiny`` alternative).
        pretrained: load timm ImageNet weights (downloads on first use).
        emb_dim: embedding size (256; used by the OOD detector and the bleeding probe).
        n_stage_classes: ordered stage classes (4: none, 1, 2, 3+) -> ``n_stage_classes - 1`` CORN logits.
        drop: dropout before the embedding layer.
        grad_ckpt: enable timm gradient checkpointing (small GPU profile).
        backbone_kwargs: extra keyword arguments for ``timm.create_model`` (e.g. ``drop_path_rate``).
        freeze_bn: keep every BatchNorm layer in eval mode while training (running statistics stay at their
            initial values - ImageNet or SimCLR - and only the affine parameters learn). With 8-image batches from
            several cameras, batch statistics differed so much from the running averages that some FARFUM-RoP and
            SZEH images produced exploding activations in eval mode; freezing makes training and inference
            normalise identically. No effect for BatchNorm-free backbones (ConvNeXt).
        freeze_blocks: ViT only - keep the patch embedding, position embedding, class token and the first
            ``freeze_blocks`` transformer blocks fixed (S2 on an 8 GB GPU; RETFound's own layer-wise LR decay of 0.65
            leaves the first half of ViT-L nearly unchanged as well). 0 = train everything.
    """

    def __init__(self, backbone: str = "efficientnet_b3", pretrained: bool = True, emb_dim: int = 256,
                 n_stage_classes: int = 4, drop: float = 0.3, grad_ckpt: bool = False,
                 backbone_kwargs: dict[str, Any] | None = None, freeze_bn: bool = True,
                 freeze_blocks: int = 0) -> None:
        super().__init__()
        if n_stage_classes < 2:
            raise ValueError("n_stage_classes must be >= 2")
        self.backbone_name = backbone
        self.config: dict[str, Any] = {
            "backbone": backbone, "emb_dim": int(emb_dim), "n_stage_classes": int(n_stage_classes),
            "drop": float(drop), "grad_ckpt": bool(grad_ckpt), "backbone_kwargs": dict(backbone_kwargs or {}),
            "freeze_bn": bool(freeze_bn), "freeze_blocks": int(freeze_blocks),
        }
        self.freeze_bn = bool(freeze_bn)
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, global_pool="",
                                          **(backbone_kwargs or {}))
        self.num_features = int(self.backbone.num_features)
        self.dropout = nn.Dropout(float(drop))
        self.embed = nn.Linear(self.num_features, int(emb_dim))
        self.plus_head = nn.Linear(int(emb_dim), 2)
        self.rop_head = nn.Linear(int(emb_dim), 1)
        self.stage_head = nn.Linear(int(emb_dim), int(n_stage_classes) - 1)
        if grad_ckpt:
            self.set_grad_checkpointing(True)
        if freeze_blocks:
            self.freeze_vit_blocks(int(freeze_blocks))

    def freeze_vit_blocks(self, n: int) -> None:
        """Fix the ViT stem (patch / position embedding, class token) and the first ``n`` transformer blocks."""
        blocks = getattr(self.backbone, "blocks", None)
        if blocks is None:
            raise ValueError(f"freeze_blocks needs a ViT backbone, got {self.backbone_name}")
        if not 0 < n <= len(blocks):
            raise ValueError(f"freeze_blocks must be in 1..{len(blocks)}")
        fixed = list(self.backbone.patch_embed.parameters()) + list(blocks[:n].parameters())
        fixed += [getattr(self.backbone, k) for k in ("cls_token", "pos_embed", "reg_token")
                  if isinstance(getattr(self.backbone, k, None), nn.Parameter)]
        for p_ in fixed:
            p_.requires_grad_(False)

    # ------------------------------------------------------------------------------------------ API
    def train(self, mode: bool = True) -> "SeverityNet":
        """``nn.Module.train`` that keeps BatchNorm layers in eval mode when ``freeze_bn`` is set."""
        super().train(mode)
        if mode and self.freeze_bn:
            for m in self.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()
        return self

    def set_grad_checkpointing(self, enable: bool = True) -> None:
        """Toggle timm gradient checkpointing in the backbone (trades compute for memory)."""
        if hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(enable)
            self.config["grad_ckpt"] = bool(enable)
        elif enable:
            log.warning("backbone %s does not support gradient checkpointing", self.backbone_name)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Last backbone feature map ``[B, C, h, w]`` (ViT patch tokens are reshaped to the patch grid; channels-last
        maps of hierarchical transformers such as Swin are permuted)."""
        feats = self.backbone.forward_features(x)
        if feats.ndim == 4 and str(getattr(self.backbone, "output_fmt", "NCHW")) == "NHWC":  # Swin: [B, h, w, C]
            feats = feats.permute(0, 3, 1, 2)
        if feats.ndim == 3:  # ViT: [B, prefix + h*w, C]
            tokens = feats[:, int(getattr(self.backbone, "num_prefix_tokens", 1)):]
            ps = self.backbone.patch_embed.patch_size
            h, w = x.shape[-2] // ps[0], x.shape[-1] // ps[1]
            feats = tokens.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[2], h, w)
        return feats

    def head_from_features(self, feats: torch.Tensor) -> dict[str, torch.Tensor]:
        """Heads on a feature map (GAP -> dropout -> embedding -> linear heads)."""
        pooled = feats.mean(dim=(2, 3))
        emb = self.embed(self.dropout(pooled))
        return {
            "plus_logits": self.plus_head(emb),
            "rop_logit": self.rop_head(emb).squeeze(1),
            "stage_logits": self.stage_head(emb),
            "embedding": emb,
        }

    def forward(self, x: torch.Tensor, return_features: bool = False) -> dict[str, torch.Tensor]:
        feats = self.forward_features(x)
        out = self.head_from_features(feats)
        if return_features:
            out["features"] = feats
        return out

    def cam_weights(self) -> torch.Tensor:
        """Channel weights ``v = W_emb^T (w_plus_0 + w_plus_1)`` ``[C]`` of the plus-head CAM."""
        return (self.plus_head.weight[0] + self.plus_head.weight[1]) @ self.embed.weight

    def backbone_parameters(self) -> Iterable[nn.Parameter]:
        return self.backbone.parameters()

    def head_parameters(self) -> Iterable[nn.Parameter]:
        for m in (self.embed, self.plus_head, self.rop_head, self.stage_head):
            yield from m.parameters()


def build_severity(cfg: dict[str, Any], pretrained: bool | None = None) -> SeverityNet:
    """Build a :class:`SeverityNet` from a ``model`` config section (keys of :attr:`SeverityNet.config`)."""
    return SeverityNet(
        backbone=str(cfg.get("backbone", "efficientnet_b3")),
        pretrained=bool(cfg.get("pretrained", False)) if pretrained is None else bool(pretrained),
        emb_dim=int(cfg.get("emb_dim", 256)),
        n_stage_classes=int(cfg.get("n_stage_classes", 4)),
        drop=float(cfg.get("drop", 0.3)),
        grad_ckpt=bool(cfg.get("grad_ckpt", False)),
        backbone_kwargs=cfg.get("backbone_kwargs") or None,
        freeze_bn=bool(cfg.get("freeze_bn", True)),
        freeze_blocks=int(cfg.get("freeze_blocks", 0) or 0),
    )


def param_groups(model: SeverityNet, lr_backbone: float = 3e-5, lr_heads: float = 3e-4,
                 weight_decay: float = 1e-2, no_decay_norm_bias: bool = True) -> list[dict[str, Any]]:
    """AdamW parameter groups: backbone (``lr_backbone``) and heads (``lr_heads``), CLAUDE.md B5.1.

    With ``no_decay_norm_bias`` 1-D parameters (biases, norm scales) get no weight decay. Every group carries a
    ``name`` (``backbone`` / ``backbone_no_decay`` / ``heads`` / ``heads_no_decay``) and its ``initial_lr``.
    """
    groups: list[dict[str, Any]] = []
    for name, params, lr in (("backbone", list(model.backbone_parameters()), lr_backbone),
                             ("heads", list(model.head_parameters()), lr_heads)):
        params = [p for p in params if p.requires_grad]
        if no_decay_norm_bias:
            decay = [p for p in params if p.ndim > 1]
            no_decay = [p for p in params if p.ndim <= 1]
            if decay:
                groups.append({"name": name, "params": decay, "lr": lr, "initial_lr": lr,
                               "weight_decay": weight_decay})
            if no_decay:
                groups.append({"name": f"{name}_no_decay", "params": no_decay, "lr": lr, "initial_lr": lr,
                               "weight_decay": 0.0})
        elif params:
            groups.append({"name": name, "params": params, "lr": lr, "initial_lr": lr,
                           "weight_decay": weight_decay})
    return groups


_PREFIXES = ("module.", "_orig_mod.", "model.", "backbone.", "encoder.")


def extract_backbone_state(obj: Any) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Pull a backbone ``state_dict`` out of a loaded checkpoint object.

    Accepts a plain state dict, ``{"state_dict": ...}`` / ``{"backbone": ...}`` / ``{"model": ...}`` (a full
    :class:`SeverityNet` state: only ``backbone.*`` keys are kept). Returns ``(state_dict, metadata)`` where the
    metadata are the other top-level entries of a dict checkpoint (e.g. ``{"backbone_name": "efficientnet_b3"}``).
    """
    meta: dict[str, Any] = {}
    sd = obj
    if isinstance(obj, dict):
        for key in ("state_dict", "backbone_state", "backbone", "model"):
            if key in obj and isinstance(obj[key], dict) and obj[key] and all(
                    isinstance(v, torch.Tensor) for v in obj[key].values()):
                sd = obj[key]
                meta = {k: v for k, v in obj.items() if k != key and not isinstance(v, dict | torch.Tensor)}
                break
    if not isinstance(sd, dict) or not all(isinstance(v, torch.Tensor) for v in sd.values()):
        raise ValueError("could not find a tensor state_dict in the checkpoint")
    # a full SeverityNet state: keep backbone.* only
    if any(k.startswith("backbone.") for k in sd) and any(k.startswith(("embed.", "plus_head.")) for k in sd):
        sd = {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        key = k
        changed = True
        while changed:
            changed = False
            for p in _PREFIXES:
                if key.startswith(p):
                    key = key[len(p):]
                    changed = True
        out[key] = v
    return out, meta


def load_backbone_weights(model: SeverityNet, state_dict_path: str | Path,
                          allow_missing: Iterable[str] = ()) -> dict[str, Any]:
    """Initialise ``model.backbone`` from a checkpoint (SimCLR ``backbone.pt`` or another init, B5.5 S2/S4).

    Strict on the backbone: every backbone key must be present with the same shape, otherwise ``RuntimeError``
    (listing the missing / mismatched keys). Extra keys (e.g. a projection head) are reported and ignored. If the
    checkpoint records ``backbone_name`` and it differs from the model's backbone, ``RuntimeError``.

    Returns:
        ``{"path", "loaded", "missing": [], "unexpected": [...], "backbone_name"}``.
    """
    path = Path(state_dict_path)
    if not path.exists():
        raise FileNotFoundError(f"backbone weights not found: {path}")
    obj = torch.load(path, map_location="cpu", weights_only=False)
    sd, meta = extract_backbone_state(obj)
    name = meta.get("backbone_name") or meta.get("backbone_arch")
    if name and str(name) != model.backbone_name:
        raise RuntimeError(f"checkpoint backbone {name!r} does not match the model backbone {model.backbone_name!r}")
    target = model.backbone.state_dict()
    if "pos_embed" in sd and "pos_embed" in target and sd["pos_embed"].shape != target["pos_embed"].shape:
        sd["pos_embed"] = _resample_pos_embed(sd["pos_embed"], model)
    allow = set(allow_missing)
    missing = [k for k in target if k not in sd and k not in allow]
    mismatched = [k for k in target if k in sd and tuple(sd[k].shape) != tuple(target[k].shape)]
    unexpected = sorted(k for k in sd if k not in target)
    if missing or mismatched:
        raise RuntimeError(
            f"backbone weights {path} do not match {model.backbone_name}: {len(missing)} missing key(s) "
            f"(e.g. {missing[:5]}), {len(mismatched)} shape mismatch(es) (e.g. {mismatched[:5]})")
    model.backbone.load_state_dict({k: sd[k] for k in target if k in sd}, strict=not allow)
    if unexpected:
        log.warning("load_backbone_weights: ignored %d unexpected key(s), e.g. %s", len(unexpected), unexpected[:5])
    log.info("loaded %d backbone tensors from %s", len(target) - len(allow & set(target)), path)
    return {"path": str(path), "loaded": len([k for k in target if k in sd]), "missing": missing,
            "unexpected": unexpected, "backbone_name": model.backbone_name}


def _resample_pos_embed(pos: torch.Tensor, model: SeverityNet) -> torch.Tensor:
    """ViT position embeddings from a checkpoint trained at another grid size, resampled to the model's grid."""
    from timm.layers import resample_abs_pos_embed

    n_prefix = int(getattr(model.backbone, "num_prefix_tokens", 1))
    grid = tuple(model.backbone.patch_embed.grid_size)
    log.info("resampling pos_embed %s -> grid %s", tuple(pos.shape), grid)
    return resample_abs_pos_embed(pos, new_size=list(grid), num_prefix_tokens=n_prefix)


class SeverityExportWrapper(nn.Module):
    """ONNX wrapper: ``image -> (plus_logits [N,2], rop_logit [N,1], stage_logits [N,3], embedding [N,E], cam [N,h,w])``.

    ``cam = relu(einsum("c,nchw->nhw", v, F))`` with ``v = W_emb^T (w_plus_0 + w_plus_1)`` computed in the graph
    from the model parameters (docs/INTERFACES.md section 3). Always used in ``eval()`` mode (dropout off).
    """

    def __init__(self, model: SeverityNet) -> None:
        super().__init__()
        self.model = model.eval()

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, ...]:
        feats = self.model.forward_features(image).float()
        out = self.model.head_from_features(feats)
        v = self.model.cam_weights().float()
        cam = torch.relu(torch.einsum("c,nchw->nhw", v, feats))
        return (out["plus_logits"], out["rop_logit"].unsqueeze(1), out["stage_logits"], out["embedding"], cam)
