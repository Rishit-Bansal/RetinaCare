"""SeverityNet, CAM export wrapper, backbone loading and U-Nets (CLAUDE.md B5.1, B5.2; INTERFACES sections 3-4).

All models are built with ``pretrained=False`` / ``encoder_weights=None`` (no downloads in tests).
"""
from __future__ import annotations

import pytest
import torch

from ropnet.models.severity import (
    SEVERITY_OUTPUT_NAMES,
    SeverityExportWrapper,
    SeverityNet,
    backbone_short,
    build_severity,
    extract_backbone_state,
    load_backbone_weights,
    param_groups,
)
from ropnet.models.unet import UNET_OUTPUT_NAMES, UNetExportWrapper, build_unet, build_unet_from_config


@pytest.fixture(scope="module")
def effb3() -> SeverityNet:
    torch.manual_seed(0)
    return SeverityNet("efficientnet_b3", pretrained=False).eval()


@pytest.mark.parametrize("backbone,channels", [("efficientnet_b3", 1536), ("convnext_tiny", 768)])
def test_severity_output_shapes(backbone: str, channels: int) -> None:
    torch.manual_seed(0)
    model = SeverityNet(backbone, pretrained=False, emb_dim=256, n_stage_classes=4).eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        out = model(x, return_features=True)
    assert out["plus_logits"].shape == (2, 2)
    assert out["rop_logit"].shape == (2,)
    assert out["stage_logits"].shape == (2, 3)
    assert out["embedding"].shape == (2, 256)
    # both backbones down-sample by 32: 64 px -> 2 x 2 feature map
    assert out["features"].shape == (2, channels, 2, 2)
    assert model.num_features == channels
    assert "features" not in model(x)


def test_embedding_is_linear_in_pooled_features(effb3: SeverityNet) -> None:
    """embedding = W_emb . GAP(F) + b_emb exactly (no non-linearity; eval mode -> dropout off)."""
    x = torch.randn(3, 3, 64, 64)
    with torch.no_grad():
        out = effb3(x, return_features=True)
        manual = out["features"].mean(dim=(2, 3)) @ effb3.embed.weight.T + effb3.embed.bias
        heads = manual @ effb3.plus_head.weight.T + effb3.plus_head.bias
    torch.testing.assert_close(out["embedding"], manual, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out["plus_logits"], heads, atol=1e-5, rtol=1e-5)


def test_export_wrapper_cam_equals_manual_cam(effb3: SeverityNet) -> None:
    x = torch.randn(2, 3, 96, 96)
    wrapper = SeverityExportWrapper(effb3)
    with torch.no_grad():
        plus, rop, stage, emb, cam = wrapper(x)
        ref = effb3(x, return_features=True)
        feats = ref["features"]
        # manual CAM: v = W_emb^T (w_plus0 + w_plus1); cam = relu(sum_c v_c F_c)
        v = effb3.embed.weight.T @ (effb3.plus_head.weight[0] + effb3.plus_head.weight[1])
        raw = (feats * v[None, :, None, None]).sum(dim=1)
        manual = torch.relu(raw)
    assert len(SEVERITY_OUTPUT_NAMES) == 5
    assert plus.shape == (2, 2) and rop.shape == (2, 1) and stage.shape == (2, 3) and emb.shape == (2, 256)
    assert cam.shape == (2, 3, 3)  # 96 / 32
    torch.testing.assert_close(cam, manual, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(rop[:, 0], ref["rop_logit"], atol=1e-5, rtol=1e-5)
    # exactness of the CAM (hand derivation): plus_logit0 + plus_logit1
    #   = (w0 + w1) . (W_emb . mean_ij F + b_emb) + b0 + b1
    #   = mean_ij (sum_c v_c F_c(i, j)) + (w0 + w1) . b_emb + b0 + b1
    w01 = effb3.plus_head.weight[0] + effb3.plus_head.weight[1]
    const = w01 @ effb3.embed.bias + effb3.plus_head.bias.sum()
    torch.testing.assert_close(plus.sum(dim=1), raw.mean(dim=(1, 2)) + const, atol=1e-4, rtol=1e-4)


def test_param_groups_cover_every_parameter_once(effb3: SeverityNet) -> None:
    groups = param_groups(effb3, lr_backbone=3e-5, lr_heads=3e-4, weight_decay=0.01)
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == len(list(effb3.parameters()))
    by_name = {g["name"]: g for g in groups}
    assert by_name["backbone"]["lr"] == 3e-5 and by_name["heads"]["lr"] == 3e-4
    assert by_name["heads_no_decay"]["weight_decay"] == 0.0 and by_name["heads"]["weight_decay"] == 0.01
    head_ids = {id(p) for p in effb3.head_parameters()}
    assert head_ids == {id(p) for g in groups if g["name"].startswith("heads") for p in g["params"]}
    torch.optim.AdamW(groups)  # accepted by the optimizer


def test_build_severity_from_config_and_grad_ckpt() -> None:
    m = build_severity({"backbone": "efficientnet_b3", "emb_dim": 64, "drop": 0.1, "grad_ckpt": True})
    assert m.config["emb_dim"] == 64 and m.config["grad_ckpt"] is True
    m.train()
    out = m(torch.randn(2, 3, 64, 64))
    out["plus_logits"].sum().backward()  # checkpointed backward works
    assert m.embed.weight.grad is not None


def test_backbone_short() -> None:
    assert backbone_short("efficientnet_b3") == "effb3"
    assert backbone_short("convnext_tiny") == "convnextt"
    assert backbone_short("efficientnet_b3.ra2_in1k") == "effb3"


def test_load_backbone_weights_roundtrip(tmp_path, effb3: SeverityNet) -> None:
    sd = {f"backbone.{k}": v.clone() for k, v in effb3.backbone.state_dict().items()}
    sd["projection_head.layers.0.weight"] = torch.zeros(4, 4)  # SimCLR head: reported, ignored
    path = tmp_path / "backbone.pt"
    torch.save({"state_dict": sd, "backbone_name": "efficientnet_b3"}, path)
    torch.manual_seed(123)
    fresh = SeverityNet("efficientnet_b3", pretrained=False)
    rep = load_backbone_weights(fresh, path)
    assert rep["missing"] == [] and rep["unexpected"] == ["projection_head.layers.0.weight"]
    for k, v in effb3.backbone.state_dict().items():
        assert torch.equal(fresh.backbone.state_dict()[k], v)
    # extract_backbone_state also accepts a full SeverityNet state
    st, _ = extract_backbone_state({"model": effb3.state_dict()})
    assert set(st) == set(effb3.backbone.state_dict())


def test_load_backbone_weights_is_strict(tmp_path, effb3: SeverityNet) -> None:
    sd = dict(effb3.backbone.state_dict())
    sd.pop(next(iter(sd)))
    torch.save({"state_dict": sd}, tmp_path / "missing.pt")
    with pytest.raises(RuntimeError, match="missing"):
        load_backbone_weights(SeverityNet("efficientnet_b3", pretrained=False), tmp_path / "missing.pt")
    torch.save({"state_dict": dict(effb3.backbone.state_dict()), "backbone_name": "resnet18"}, tmp_path / "r18.pt")
    with pytest.raises(RuntimeError, match="does not match"):
        load_backbone_weights(SeverityNet("efficientnet_b3", pretrained=False), tmp_path / "r18.pt")
    with pytest.raises(FileNotFoundError):
        load_backbone_weights(effb3, tmp_path / "nope.pt")


@pytest.mark.parametrize("encoder,channels", [("efficientnet-b3", 4), ("resnet18", 3)])
def test_unet_shapes_and_export_wrapper(encoder: str, channels: int) -> None:
    torch.manual_seed(0)
    net = build_unet(encoder=encoder, in_channels=channels, encoder_weights=None).eval()
    x = torch.randn(2, channels, 64, 64)
    with torch.no_grad():
        logits = net(x)
        prob = UNetExportWrapper(net)(x)
    assert logits.shape == (2, 1, 64, 64)
    assert prob.shape == (2, 1, 64, 64)
    assert float(prob.min()) >= 0.0 and float(prob.max()) <= 1.0
    torch.testing.assert_close(prob, torch.sigmoid(logits))
    assert UNET_OUTPUT_NAMES == ("prob",)


def test_build_unet_from_config_weights_override() -> None:
    net = build_unet_from_config({"encoder": "resnet18", "in_channels": 3, "encoder_weights": "imagenet"},
                                 encoder_weights=False)
    assert net.eval()(torch.randn(1, 3, 32, 32)).shape == (1, 1, 32, 32)
    assert build_unet("resnet18", 3, encoder_weights="none") is not None


def test_freeze_bn_keeps_running_stats_and_eval_mode() -> None:
    """Regression: with freeze_bn (default) BatchNorm layers stay in eval mode during training, so their running
    statistics never change and training normalises exactly like inference."""
    import torch

    from ropnet.models.severity import SeverityNet

    torch.manual_seed(0)
    m = SeverityNet(backbone="efficientnet_b0", pretrained=False, freeze_bn=True)
    bns = [x for x in m.modules() if isinstance(x, torch.nn.modules.batchnorm._BatchNorm)]
    assert bns, "efficientnet should contain BatchNorm layers"
    before = [b.running_var.clone() for b in bns]
    m.train()
    assert all(not b.training for b in bns) and m.embed.training
    out = m(torch.randn(2, 3, 64, 64) * 5)
    out["plus_logits"].sum().backward()
    assert all(torch.equal(a, b.running_var) for a, b in zip(before, bns))
    assert any(b.weight.grad is not None for b in bns)  # affine parameters still learn
    m2 = SeverityNet(backbone="efficientnet_b0", pretrained=False, freeze_bn=False).train()
    assert all(x.training for x in m2.modules() if isinstance(x, torch.nn.modules.batchnorm._BatchNorm))
