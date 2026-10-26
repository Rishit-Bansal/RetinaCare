"""Tests for ropnet.explain.gradcam: hand-checked CAM algebra and Grad-CAM == CAM for GAP+linear."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from ropnet.explain.gradcam import (
    cam_from_features,
    find_target_layer,
    grad_cam,
    linear_head_cam_weights,
    normalize_cam_max,
    plus_logit_sum,
)


class TinySeverityNet(nn.Module):
    """Conv body -> GAP -> Linear embedding -> linear CORN plus head (the SeverityNet pattern)."""

    def __init__(self, c: int = 6, emb: int = 4):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, c, 3, stride=2, padding=1), nn.ReLU()
        )
        self.pool = nn.AdaptiveAvgPool2d(1)  # [B, C, 1, 1]: must NOT be picked as target layer
        self.emb = nn.Linear(c, emb)
        self.plus_head = nn.Linear(emb, 2)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        f = self.body(x)
        e = self.emb(self.pool(f).flatten(1))
        return {"plus_logits": self.plus_head(e), "embedding": e, "features": f}


def _net_and_input(seed: int = 0, b: int = 2, size: int = 16) -> tuple[TinySeverityNet, torch.Tensor]:
    torch.manual_seed(seed)
    net = TinySeverityNet().eval()
    x = torch.randn(b, 3, size, size)
    return net, x


def _reference_cam(net: TinySeverityNet, x: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        feats = net(x)["features"]
    v = linear_head_cam_weights(net.emb.weight, net.plus_head.weight)
    return cam_from_features(feats, v)  # [B, h, w], un-normalised


# ---------------------------------------------------------------------------------------------
# hand-checked algebra
# ---------------------------------------------------------------------------------------------
def test_cam_from_features_hand_checked():
    # F0 = [[1,2],[3,4]], F1 = [[0,1],[-1,0]], w = [1, -2]
    # 1*F0 - 2*F1 = [[1-0, 2-2], [3+2, 4-0]] = [[1, 0], [5, 4]]  (all >= 0, ReLU keeps them)
    feats = np.array([[[1, 2], [3, 4]], [[0, 1], [-1, 0]]], dtype=np.float32)
    assert cam_from_features(feats, [1.0, -2.0]).tolist() == [[1.0, 0.0], [5.0, 4.0]]
    # w = [-1, 0] -> -F0 = [[-1,-2],[-3,-4]] -> ReLU -> zeros; without ReLU the raw values
    assert cam_from_features(feats, [-1.0, 0.0]).tolist() == [[0.0, 0.0], [0.0, 0.0]]
    assert cam_from_features(feats, [-1.0, 0.0], relu=False).tolist() == [[-1.0, -2.0], [-3.0, -4.0]]
    # batched input and torch tensors
    batched = cam_from_features(torch.from_numpy(np.stack([feats, 2 * feats])), torch.tensor([1.0, -2.0]))
    assert batched.shape == (2, 2, 2)
    assert batched[1].tolist() == [[2.0, 0.0], [10.0, 8.0]]
    with pytest.raises(ValueError):
        cam_from_features(feats, [1.0, 2.0, 3.0])


def test_linear_head_cam_weights_hand_checked():
    # W_emb (E=2, C=3) = [[1,0,2],[0,1,-1]], head (K=2, E=2) = [[1,2],[3,-1]]
    # w0 + w1 = [4, 1]; v = W_emb^T [4,1] = [4*1+1*0, 4*0+1*1, 4*2+1*(-1)] = [4, 1, 7]
    we = np.array([[1, 0, 2], [0, 1, -1]], dtype=np.float32)
    wh = np.array([[1, 2], [3, -1]], dtype=np.float32)
    assert linear_head_cam_weights(we, wh).tolist() == [4.0, 1.0, 7.0]
    # only row 1: v = W_emb^T [3, -1] = [3, -1, 7]
    assert linear_head_cam_weights(we, wh, rows=(1,)).tolist() == [3.0, -1.0, 7.0]
    with pytest.raises(ValueError):
        linear_head_cam_weights(we, np.ones((2, 3)))


def test_normalize_cam_max_hand_checked():
    # [[0, 2], [1, 4]] / 4 = [[0, 0.5], [0.25, 1]]; an all-zero map stays zero
    cam = torch.tensor([[[0.0, 2.0], [1.0, 4.0]], [[0.0, 0.0], [0.0, 0.0]]])
    out = normalize_cam_max(cam)
    assert out[0].tolist() == [[0.0, 0.5], [0.25, 1.0]]
    assert out[1].tolist() == [[0.0, 0.0], [0.0, 0.0]]


def test_plus_logit_sum():
    out = {"plus_logits": torch.tensor([[1.0, 2.0], [-1.0, 0.5]])}
    assert plus_logit_sum(out).tolist() == [3.0, -0.5]


# ---------------------------------------------------------------------------------------------
# Grad-CAM == CAM for GAP + linear heads
# ---------------------------------------------------------------------------------------------
def test_target_layer_is_last_spatial_block_not_pool():
    net, x = _net_and_input()
    # body (Sequential) finishes after its last ReLU; pool outputs [B,C,1,1] and is skipped
    assert find_target_layer(net, x) == "body"


def test_grad_cam_equals_cam_for_gap_linear_head():
    # y = sum_c v_c mean_ij F_cij  =>  dy/dF_cij = v_c/(h*w)  =>  alpha_c = v_c/(h*w)
    # so Grad-CAM (un-normalised) = relu(sum_c v_c F_c)/(h*w) = CAM/(h*w); after max-normalisation
    # the two maps are identical.
    for seed in range(3):
        net, x = _net_and_input(seed)
        ref = _reference_cam(net, x)
        h, w = ref.shape[-2:]
        assert ref.max() > 0  # the comparison is not vacuous
        raw = grad_cam(net, x, plus_logit_sum, upsample=False, normalize=False)
        np.testing.assert_allclose(raw, ref / (h * w), rtol=1e-4, atol=1e-6)
        gc = grad_cam(net, x, plus_logit_sum, upsample=False)
        np.testing.assert_allclose(gc, normalize_cam_max(torch.from_numpy(ref)).numpy(), atol=1e-5)


def test_explicit_target_layer_matches_auto_and_upsampling():
    net, x = _net_and_input(1)
    auto = grad_cam(net, x)
    by_name = grad_cam(net, x, target_layer="body")
    by_module = grad_cam(net, x, target_layer=net.body)
    np.testing.assert_allclose(auto, by_name, atol=1e-6)
    np.testing.assert_allclose(auto, by_module, atol=1e-6)
    assert auto.shape == (2, 16, 16) and auto.dtype == np.float32
    assert auto.min() >= 0.0 and auto.max() <= 1.0 + 1e-6


def test_batch_samples_are_independent():
    net, x = _net_and_input(2, b=3)
    batch = grad_cam(net, x)
    for i in range(3):
        np.testing.assert_allclose(batch[i], grad_cam(net, x[i : i + 1])[0], atol=1e-5)


def test_works_under_no_grad_with_frozen_params_and_leaves_state_untouched():
    net, x = _net_and_input(3)
    for p in net.parameters():
        p.requires_grad_(False)
    x_before = x.clone()
    with torch.no_grad():
        cam = grad_cam(net, x)
    assert cam.shape == (2, 16, 16) and np.isfinite(cam).all()
    assert torch.equal(x, x_before) and not x.requires_grad
    assert all(p.grad is None for p in net.parameters())
    assert not net.training
    # hooks are removed: a later forward does not keep references
    assert all(len(m._forward_hooks) == 0 for m in net.modules())


def test_rejects_bad_target_fn_and_inputs():
    net, x = _net_and_input()
    with pytest.raises(ValueError):
        grad_cam(net, x, target_fn=lambda out: out["plus_logits"])  # [B,2], not one per sample
    with pytest.raises(ValueError):
        grad_cam(net, x[0])
    assert all(len(m._forward_hooks) == 0 for m in net.modules())


def test_timm_backbone_auto_layer():
    timm = pytest.importorskip("timm")

    class TimmDictNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = timm.create_model("efficientnet_b0", pretrained=False, num_classes=0)
            self.plus_head = nn.Linear(self.backbone.num_features, 2)

        def forward(self, x):
            return {"plus_logits": self.plus_head(self.backbone(x))}

    torch.manual_seed(0)
    net = TimmDictNet().eval()
    x = torch.randn(2, 3, 64, 64)
    name = find_target_layer(net, x)
    # the final feature block of timm EfficientNet (conv_head -> bn2), before global pooling
    assert name.startswith("backbone.") and "bn2" in name
    cam = grad_cam(net, x)
    assert cam.shape == (2, 64, 64)
    assert np.isfinite(cam).all() and cam.min() >= 0.0 and cam.max() <= 1.0 + 1e-6


def test_package_lazy_exports_resolve():
    import ropnet.explain as ex

    for name in ex.__all__:
        assert getattr(ex, name) is not None, name
    assert ex.DISCLAIMER == "Screening support only. Not a diagnosis."
