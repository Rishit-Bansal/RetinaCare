"""ViT backbones in SeverityNet (adult-data strategy S2, RETFound-format checkpoints)."""
from __future__ import annotations

import timm
import torch

from ropnet.models.severity import SeverityExportWrapper, SeverityNet, backbone_short, load_backbone_weights


def _vit(img: int = 64) -> SeverityNet:
    return SeverityNet("vit_tiny_patch16_224", pretrained=False, emb_dim=16, freeze_bn=False,
                       backbone_kwargs={"img_size": img}).eval()


def test_patch_tokens_become_feature_map():
    m = _vit(64)
    x = torch.randn(2, 3, 64, 64)
    f = m.forward_features(x)
    assert f.shape == (2, m.num_features, 4, 4)
    tokens = m.backbone.forward_features(x)
    # GAP over the map == mean of the (normalised) patch tokens, class token excluded
    torch.testing.assert_close(f.mean(dim=(2, 3)), tokens[:, 1:].mean(dim=1))
    out = m(x)
    assert out["plus_logits"].shape == (2, 2) and out["embedding"].shape == (2, 16)
    cam = SeverityExportWrapper(m)(x)[-1]
    assert cam.shape == (2, 4, 4) and bool((cam >= 0).all())


def test_retfound_style_checkpoint_loads(tmp_path):
    """RETFound releases {"model": encoder state} with MAE decoder / head keys; those are ignored, encoder keys load."""
    src = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0, global_pool="", img_size=64)
    sd = {k: v.clone() for k, v in src.state_dict().items()}
    sd["decoder_embed.weight"] = torch.zeros(8, 192)
    sd["mask_token"] = torch.zeros(1, 1, 8)
    sd["head.weight"] = torch.zeros(5, 192)
    path = tmp_path / "RETFound_test.pth"
    torch.save({"model": sd, "epoch": 3}, path)
    m = _vit(64)
    rep = load_backbone_weights(m, path)
    assert rep["missing"] == [] and "decoder_embed.weight" in rep["unexpected"]
    torch.testing.assert_close(m.backbone.blocks[0].attn.qkv.weight, src.blocks[0].attn.qkv.weight)


def test_pos_embed_resampled_for_other_grid(tmp_path):
    src = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0, global_pool="", img_size=96)
    path = tmp_path / "RETFound_96.pth"
    torch.save({"model": src.state_dict()}, path)
    m = _vit(64)  # 4x4 grid; checkpoint has 6x6
    load_backbone_weights(m, path)
    assert m.backbone.pos_embed.shape == (1, 1 + 16, 192)
    torch.testing.assert_close(m.backbone.pos_embed[:, :1], src.pos_embed[:, :1])  # class-token position kept


def test_backbone_short_names():
    assert backbone_short("vit_large_patch16_224.mae") == "vitl16"
    assert backbone_short("efficientnet_b3") == "effb3"


def test_freeze_blocks_fixes_stem_and_first_blocks():
    m = SeverityNet("vit_tiny_patch16_224", pretrained=False, emb_dim=16, freeze_bn=False, freeze_blocks=6,
                    backbone_kwargs={"img_size": 64})
    assert not m.backbone.pos_embed.requires_grad and not m.backbone.cls_token.requires_grad
    assert not any(p.requires_grad for p in m.backbone.patch_embed.parameters())
    assert not any(p.requires_grad for b in m.backbone.blocks[:6] for p in b.parameters())
    assert all(p.requires_grad for b in m.backbone.blocks[6:] for p in b.parameters())
    assert all(p.requires_grad for p in m.head_parameters())
    from ropnet.models.severity import build_severity, param_groups

    n_train = sum(p.numel() for g in param_groups(m) for p in g["params"])
    assert n_train == sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert build_severity(m.config, pretrained=False).config["freeze_blocks"] == 6
