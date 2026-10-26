"""Tests for ropnet.losses (CLAUDE.md B5.1 soft-label CORN, B5.2 Dice + BCE). Hand calculations in comments.

Notation: BCE(z, t) = softplus(z) - t * z  (binary cross-entropy with logits).
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ropnet.losses import (
    corn_loss,
    corn_predict,
    corn_probs,
    corn_probs_k,
    corn_soft_loss,
    dice_bce_loss,
    expected_rank,
    np_corn_probs,
    np_corn_probs_k,
    np_vsi,
    vsi_from_logits,
    vsi_from_probs,
)


def softplus(x: float) -> float:
    return math.log1p(math.exp(x))


def reference_corn(logits: torch.Tensor, y: torch.Tensor) -> float:
    """Independent hard-label CORN (Shi et al. 2021): task k uses rows with y >= k, target 1[y > k]; per-task mean
    BCE, summed over tasks. Written with explicit Python loops (no shared code with ropnet.losses)."""
    total = 0.0
    k_tasks = logits.shape[1]
    for k in range(k_tasks):
        terms = []
        for i in range(len(y)):
            if int(y[i]) >= k:
                z = float(logits[i, k])
                t = 1.0 if int(y[i]) > k else 0.0
                terms.append(softplus(z) - t * z)
        if terms:
            total += sum(terms) / len(terms)
    return total


class TestCornSoft:
    def test_targets_example_from_spec(self):
        # votes 3 plus, 2 pre-plus -> (0, 0.4, 0.6): t0 = 1 - 0 = 1.0, t1 = 0.6 / (0.4 + 0.6) = 0.6, w1 = 1.0
        # logits (0, 0): BCE(0, t) = ln 2 for any t -> loss = ln 2 + ln 2 = 1.3862944
        soft = torch.tensor([[0.0, 0.4, 0.6]])
        assert corn_soft_loss(torch.zeros(1, 2), soft).item() == pytest.approx(2 * math.log(2), abs=1e-6)
        # logits (1, -0.5):
        #   l0 = BCE(1, 1)      = softplus(1) - 1        = 1.3132617 - 1   = 0.3132617
        #   l1 = BCE(-0.5, 0.6) = softplus(-0.5) + 0.3   = 0.4740770 + 0.3 = 0.7740770
        #   loss = 0.3132617 + 1.0 * 0.7740770 / 1.0 = 1.0873387
        loss = corn_soft_loss(torch.tensor([[1.0, -0.5]]), soft)
        assert loss.item() == pytest.approx(1.0873387, abs=1e-6)

    def test_batch_hand_value(self):
        # row A: soft (0, .4, .6), logits (1, -.5): l0A = 0.3132617, l1A = 0.7740770, w1A = 1
        # row B: soft (1, 0, 0),   logits (-2, 3):  l0B = BCE(-2, 0) = softplus(-2) = 0.1269280, w1B = 0
        # loss = mean(l0A, l0B) + (1 * l1A + 0 * l1B) / (1 + 0) = 0.2200949 + 0.7740770 = 0.9941719
        logits = torch.tensor([[1.0, -0.5], [-2.0, 3.0]])
        soft = torch.tensor([[0.0, 0.4, 0.6], [1.0, 0.0, 0.0]])
        assert corn_soft_loss(logits, soft).item() == pytest.approx(0.9941719, abs=1e-6)
        # mask out row B -> the single-row value of row A
        m = torch.tensor([True, False])
        assert corn_soft_loss(logits, soft, mask=m).item() == pytest.approx(1.0873387, abs=1e-6)

    def test_one_hot_reduces_to_standard_corn(self):
        g = torch.Generator().manual_seed(0)
        logits = torch.randn(50, 2, generator=g) * 2
        y = torch.randint(0, 3, (50,), generator=g)
        soft = F.one_hot(y, 3).float()
        ref = reference_corn(logits, y)
        assert corn_soft_loss(logits, soft).item() == pytest.approx(ref, abs=1e-5)
        assert corn_loss(logits, y).item() == pytest.approx(ref, abs=1e-5)

    def test_generic_corn_k4_and_missing(self):
        g = torch.Generator().manual_seed(1)
        logits = torch.randn(40, 3, generator=g)
        y = torch.randint(0, 4, (40,), generator=g)
        assert corn_loss(logits, y).item() == pytest.approx(reference_corn(logits, y), abs=1e-5)
        y_miss = y.clone()
        y_miss[:10] = -1  # missing labels are ignored
        assert corn_loss(logits, y_miss).item() == pytest.approx(reference_corn(logits[10:], y[10:]), abs=1e-5)
        mask = torch.zeros(40, dtype=torch.bool)
        mask[20:] = True
        assert corn_loss(logits, y, mask).item() == pytest.approx(reference_corn(logits[20:], y[20:]), abs=1e-5)

    def test_empty_mask_and_gradients(self):
        logits = torch.zeros(3, 2, requires_grad=True)
        soft = torch.tensor([[0.2, 0.3, 0.5]] * 3)
        loss = corn_soft_loss(logits, soft, mask=torch.zeros(3, dtype=torch.bool))
        assert loss.item() == 0.0
        loss.backward()
        assert torch.all(logits.grad == 0)
        logits2 = torch.randn(4, 2, requires_grad=True)
        corn_soft_loss(logits2, torch.tensor([[0.2, 0.3, 0.5]] * 4)).backward()
        assert torch.isfinite(logits2.grad).all()
        with pytest.raises(ValueError):
            corn_soft_loss(torch.zeros(2, 3), torch.zeros(2, 3))

    def test_soft_target_is_minimised_at_matching_probs(self):
        # the soft loss is minimised when corn_probs(logits) equals the target shares
        soft = torch.tensor([[0.2, 0.3, 0.5]])
        a = 0.8  # 1 - p0
        b = 0.5 / 0.8  # p2 / (p1 + p2)
        z_opt = torch.tensor([[math.log(a / (1 - a)), math.log(b / (1 - b))]])
        base = corn_soft_loss(z_opt, soft).item()
        for d in ([0.1, 0], [-0.1, 0], [0, 0.1], [0, -0.1]):
            assert corn_soft_loss(z_opt + torch.tensor([d]), soft).item() > base
        np.testing.assert_allclose(corn_probs(z_opt).numpy(), soft.numpy(), atol=1e-6)


class TestProbsAndVsi:
    def test_probs_hand_and_validity(self):
        # logits (0, 0): a = b = 0.5 -> (1 - a, a(1 - b), ab) = (0.5, 0.25, 0.25)
        np.testing.assert_allclose(corn_probs(torch.zeros(1, 2)).numpy(), [[0.5, 0.25, 0.25]])
        z = torch.randn(1000, 2) * 5
        p = corn_probs(z)
        assert torch.all(p >= 0)
        np.testing.assert_allclose(p.sum(-1).numpy(), 1.0, atol=1e-6)
        np.testing.assert_allclose(np_corn_probs(z.numpy()), p.numpy(), atol=1e-6)
        np.testing.assert_allclose(corn_probs_k(z).numpy(), p.numpy(), atol=1e-6)  # K = 3 special case
        np.testing.assert_allclose(np_corn_probs_k(z.numpy()), p.numpy(), atol=1e-6)

    def test_generic_probs_k(self):
        z = torch.randn(200, 3)
        p = corn_probs_k(z)
        assert p.shape == (200, 4) and torch.all(p >= 0)
        np.testing.assert_allclose(p.sum(-1).numpy(), 1.0, atol=1e-6)
        # hand: logits (0, 0, 0): P(y>0)=.5, P(y>1)=.25, P(y>2)=.125 -> (.5, .25, .125, .125)
        np.testing.assert_allclose(corn_probs_k(torch.zeros(1, 3)).numpy(), [[0.5, 0.25, 0.125, 0.125]])
        # decoding: count of P(y > k) > 0.5
        assert corn_predict(torch.tensor([[5.0, 5.0, -5.0], [-5.0, 5.0, 5.0], [5.0, 5.0, 5.0]])).tolist() == [2, 0, 3]

    def test_vsi_example_from_spec(self):
        # P = (0.10, 0.30, 0.60): expected rank = 0.30 + 2 * 0.60 = 1.5 -> VSI = 1 + 4 * 1.5 = 7.0
        p = torch.tensor([[0.10, 0.30, 0.60]])
        assert expected_rank(p).item() == pytest.approx(1.5)
        assert vsi_from_probs(p).item() == pytest.approx(7.0)
        assert np_vsi(np.array([0.10, 0.30, 0.60])) == pytest.approx(7.0)
        assert vsi_from_probs(np.array([[1.0, 0, 0], [0, 0, 1.0]])).tolist() == [1.0, 9.0]  # range 1..9
        # VSI = 1 + 4 (a + ab) for the CORN parametrisation
        z = torch.randn(10, 2)
        a, b = torch.sigmoid(z[:, 0]), torch.sigmoid(z[:, 1])
        np.testing.assert_allclose(vsi_from_logits(z).numpy(), (1 + 4 * (a + a * b)).numpy(), atol=1e-6)

    def test_temperature(self):
        z = torch.tensor([[3.0, 2.0], [-2.0, 1.0]])
        np.testing.assert_allclose(vsi_from_logits(z, 1.0).numpy(), vsi_from_probs(corn_probs(z)).numpy())
        np.testing.assert_allclose(vsi_from_logits(z, 2.0).numpy(), vsi_from_probs(corn_probs(z / 2)).numpy())
        # T -> infinity: a = b = 0.5 -> P = (.5, .25, .25) -> VSI = 1 + 4 * (.25 + .5) = 4.0
        np.testing.assert_allclose(vsi_from_logits(z, 1e6).numpy(), [4.0, 4.0], atol=1e-4)
        # T > 1 reduces the confidence of a confident prediction
        assert corn_probs(z / 3).max(-1).values[0] < corn_probs(z).max(-1).values[0]
        np.testing.assert_allclose(np_corn_probs(z.numpy(), T=3.0), corn_probs(z / 3).numpy(), atol=1e-6)
        with pytest.raises(ValueError):
            vsi_from_logits(z, 0.0)
        with pytest.raises(ValueError):
            np_corn_probs(z.numpy(), T=-1.0)

    def test_numpy_extremes_are_stable(self):
        p = np_corn_probs(np.array([[1000.0, -1000.0], [-1000.0, 1000.0]]))
        assert np.isfinite(p).all()
        np.testing.assert_allclose(p, [[0, 1, 0], [1, 0, 0]], atol=1e-12)


class TestDiceBce:
    def test_hand_values(self):
        logits = torch.zeros(1, 1, 2, 2)  # p = 0.5 everywhere
        target = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]])
        # BCE = ln 2 = 0.6931472 for every pixel
        # Dice: inter = 0.5 + 0.5 = 1, sum p = 2, sum t = 2 -> (2*1 + 1) / (2 + 2 + 1) = 0.6 -> dice loss 0.4
        # loss = 0.5 * 0.4 + 0.5 * 0.6931472 = 0.5465736
        assert dice_bce_loss(logits, target).item() == pytest.approx(0.5465736, abs=1e-6)
        # ignore the last pixel (target 0): valid = 3 px; BCE = ln 2; inter = 1, sum p = 1.5, sum t = 2
        # Dice = (2 + 1) / (1.5 + 2 + 1) = 0.6666667 -> loss 0.3333333; total = 0.5*0.3333333 + 0.5*0.6931472
        ignore = torch.tensor([[[[0.0, 0.0], [0.0, 1.0]]]])
        assert dice_bce_loss(logits, target, ignore).item() == pytest.approx(0.5132403, abs=1e-6)
        # dice_weight = 1 -> Dice only; 0 -> BCE only
        assert dice_bce_loss(logits, target, dice_weight=1.0).item() == pytest.approx(0.4, abs=1e-6)
        assert dice_bce_loss(logits, target, dice_weight=0.0).item() == pytest.approx(math.log(2), abs=1e-6)

    def test_ignored_pixels_have_no_effect(self):
        g = torch.Generator().manual_seed(0)
        logits = torch.randn(2, 1, 8, 8, generator=g, requires_grad=True)
        target = (torch.rand(2, 1, 8, 8, generator=g) > 0.5).float()
        ignore = torch.zeros(2, 1, 8, 8)
        ignore[:, :, :4] = 1
        loss = dice_bce_loss(logits, target, ignore)
        loss.backward()
        assert torch.all(logits.grad[:, :, :4] == 0)  # ignored pixels get no gradient
        changed = logits.detach().clone()
        changed[:, :, :4] = 100.0  # arbitrary logits on ignored pixels
        target2 = target.clone()
        target2[:, :, :4] = 1 - target2[:, :, :4]
        assert dice_bce_loss(changed, target2, ignore).item() == pytest.approx(loss.item(), abs=1e-6)

    def test_perfect_prediction_and_errors(self):
        target = torch.zeros(1, 1, 4, 4)
        target[..., 1:3, 1:3] = 1
        logits = (target * 2 - 1) * 50
        assert dice_bce_loss(logits, target).item() < 1e-6
        with pytest.raises(ValueError):
            dice_bce_loss(torch.zeros(1, 1, 2, 2), torch.zeros(1, 1, 2, 3))
        with pytest.raises(ValueError):
            dice_bce_loss(torch.zeros(1, 1, 2, 2), torch.zeros(1, 1, 2, 2), dice_weight=1.5)
