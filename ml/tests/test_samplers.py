"""Tests for ropnet.data.samplers (dataset-balanced, then class-balanced sampling)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from torch.utils.data import WeightedRandomSampler

from ropnet.data.samplers import balanced_weights, make_sampler


def _frame() -> pd.DataFrame:
    return pd.DataFrame({"dataset": ["A", "A", "A", "A", "B", "B"], "plus_label": [0, 0, 1, -1, 2, 2]})


def test_hand_weights():
    # A: mass 1/2 over classes {0, 1, missing} -> 1/6 each -> rows 1/12, 1/12, 1/6, 1/6
    # B: mass 1/2 over class {2}              -> rows 1/4, 1/4
    w = balanced_weights(_frame())
    np.testing.assert_allclose(w, [1 / 12, 1 / 12, 1 / 6, 1 / 6, 1 / 4, 1 / 4])
    assert w.sum() == pytest.approx(1.0)


def test_nan_is_missing_and_dataset_only():
    df = pd.DataFrame({"dataset": ["A", "A", "A", "B"], "plus_label": [0, np.nan, 0, 1]})
    # A: classes {0, missing} -> 1/4 each -> rows 1/8, 1/4, 1/8 ; B: 1/2
    np.testing.assert_allclose(balanced_weights(df), [1 / 8, 1 / 4, 1 / 8, 1 / 2])
    # label_col None: datasets only -> A rows 1/6 each, B 1/2
    np.testing.assert_allclose(balanced_weights(df, label_col=None), [1 / 6, 1 / 6, 1 / 6, 1 / 2])


def test_custom_dataset_weights_and_errors():
    # A gets 3/4 of the mass, B 1/4: A rows 3/4 * (1/12, 1/12, 1/6, 1/6) * 2, B rows 1/8 each
    w = balanced_weights(_frame(), dataset_weights={"A": 3, "B": 1})
    np.testing.assert_allclose(w, [0.125, 0.125, 0.25, 0.25, 0.125, 0.125])
    with pytest.raises(ValueError):
        balanced_weights(_frame().iloc[:0])
    with pytest.raises(ValueError):
        balanced_weights(_frame(), label_col="stage_label")
    with pytest.raises(ValueError):
        balanced_weights(_frame(), dataset_weights={"A": 0, "B": 0})


def test_sampler_reproducible_and_matches_weights():
    df = _frame()
    s1 = make_sampler(df, num_samples=60000, seed=3)
    s2 = make_sampler(df, num_samples=60000, seed=3)
    assert isinstance(s1, WeightedRandomSampler) and len(s1) == 60000
    a, b = list(s1), list(s2)
    assert a == b
    freq = np.bincount(a, minlength=len(df)) / len(a)
    np.testing.assert_allclose(freq, balanced_weights(df), atol=0.01)
    assert len(make_sampler(df)) == len(df)
    with pytest.raises(ValueError):
        make_sampler(df, num_samples=0)


def test_on_manifest(manifest_df):
    baby = manifest_df[manifest_df.domain == "baby"]
    w = balanced_weights(baby)
    per_ds = pd.Series(w, index=baby.index).groupby(baby["dataset"]).sum()
    np.testing.assert_allclose(per_ds.to_numpy(), 1 / 4)  # four infant datasets, equal mass
    cz = baby["dataset"] == "czech"
    per_cls = pd.Series(w[cz.to_numpy()]).groupby(baby.loc[cz, "plus_label"].to_numpy()).sum()
    np.testing.assert_allclose(per_cls.to_numpy(), 1 / 8)  # Czech: normal and plus (no pre-plus) equal
