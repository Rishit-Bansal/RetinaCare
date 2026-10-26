"""Tests for ropnet.data.splits: patient-level splits, LODO and leakage assertions (CLAUDE.md B3, M1.3)."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest
import yaml

from ropnet.config import CONFIGS
from ropnet.data.splits import (
    LODO_TASKS,
    assert_external_not_in_train,
    assert_no_duplicate_images,
    assert_no_patient_overlap,
    experiment_split,
    group_strata,
    load_base_splits,
    lodo_experiments,
    make_base_splits,
    patient_groups,
    save_base_splits,
    seg_holdout,
    splits_summary,
)


def _md5(s: str) -> str:
    return hashlib.md5(s.encode()).hexdigest()


def _with_split(df: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    return df.merge(splits, on="image_id", how="left", validate="one_to_one")


def test_lodo_tasks_match_data_facts_and_config():
    assert LODO_TASKS == {"plus": ["farfum", "czech"], "rop": ["farfum", "czech", "hvdropdb", "szeh"],
                          "stage": ["czech", "szeh"]}
    with open(CONFIGS / "splits.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    assert cfg["lodo_tasks"] == LODO_TASKS
    assert cfg["ratios"] == {"train": 0.70, "val": 0.15, "test": 0.15} and cfg["seed"] == 42


class TestBaseSplits:
    def test_deterministic_complete_and_patient_level(self, manifest_df):
        a = make_base_splits(manifest_df, seed=42)
        b = make_base_splits(manifest_df.sample(frac=1.0, random_state=3), seed=42)  # row order does not matter
        assert list(a["image_id"]) == list(manifest_df["image_id"])
        assert set(a["split"]) == {"train", "val", "test"}
        pd.testing.assert_frame_equal(a.set_index("image_id").sort_index(), b.set_index("image_id").sort_index())
        d = _with_split(manifest_df, a)
        assert_no_patient_overlap(d)
        c = make_base_splits(manifest_df, seed=7)
        assert not a["split"].equals(c["split"])  # the seed matters

    def test_ratios_and_stratification(self, make_row):
        rows = []
        for p in range(200):
            label = 2 if p < 20 else (1 if p < 60 else 0)
            for k in range(2):
                rows.append(make_row(image_id=f"farfum/{p}/{k}", path="x", patient_id=f"farfum/{p}",
                                     plus_label=label))
        df = pd.DataFrame(rows)
        d = _with_split(df, make_base_splits(df))
        per_patient = d.groupby("patient_id")["split"].first()
        frac = per_patient.value_counts(normalize=True)
        # strata of 20 / 40 / 140 patients: val = test = round(0.15 n) = 3 / 6 / 21 -> 30 of 200 = 0.15 each
        assert frac["val"] == pytest.approx(0.15) and frac["test"] == pytest.approx(0.15)
        worst = d.groupby("patient_id")["plus_label"].max()
        for lab, n in ((2, 20), (1, 40), (0, 140)):
            s = per_patient[worst == lab].value_counts()
            assert s["val"] == s["test"] == int(np.floor(0.15 * n + 0.5))

    def test_rare_stratum_reaches_val_and_test(self, manifest_df):
        # Czech has only 3 plus babies: one each in train / val / test
        d = _with_split(manifest_df, make_base_splits(manifest_df))
        plus_babies = d[(d.dataset == "czech") & (d.plus_label == 2)].groupby("patient_id")["split"].first()
        assert sorted(plus_babies) == ["test", "train", "val"]

    def test_dataset_independence(self, manifest_df):
        full = make_base_splits(manifest_df)
        only = make_base_splits(manifest_df[manifest_df.dataset == "szeh"])
        merged = full.merge(only, on="image_id", suffixes=("_full", "_only"))
        assert (merged["split_full"] == merged["split_only"]).all()

    def test_md5_duplicates_are_grouped(self, make_row):
        rows = [make_row(image_id=f"hvdropdb/cls/{i}", path="x", dataset="hvdropdb", patient_id=f"hvdropdb/{i}",
                         rop_label=i % 2) for i in range(40)]
        # the same file appears as a segmentation-subset row of a different pseudo patient
        rows.append(make_row(image_id="hvdropdb/vessel_seg/7", path="y", dataset="hvdropdb",
                             patient_id="hvdropdb/v7", md5=rows[7]["md5"]))
        df = pd.DataFrame(rows)
        g = patient_groups(df)
        assert g.iloc[-1] == g.iloc[7]
        d = _with_split(df, make_base_splits(df))
        assert d.iloc[-1]["split"] == d.iloc[7]["split"]
        assert_no_duplicate_images(d, strict=True)

    def test_strata_keys(self, make_row):
        df = pd.DataFrame([
            make_row(image_id="a1", path="x", patient_id="a", plus_label=0, stage_label=3),
            make_row(image_id="a2", path="x", patient_id="a", plus_label=2),
            make_row(image_id="b1", path="x", patient_id="b", stage_label=1, rop_label=1),
            make_row(image_id="c1", path="x", patient_id="c", rop_label=0),
            make_row(image_id="d1", path="x", patient_id="d"),
        ])
        s = group_strata(df, patient_groups(df))
        assert s.to_dict() == {"a": "plus_label=2", "b": "stage_label=1", "c": "rop_label=0", "d": "unlabelled"}

    def test_official_split_honoured(self, make_row):
        rows = []
        for p in range(40):
            off = "test" if p < 10 else "train"
            rows.append(make_row(image_id=f"szeh/{p}", path="x", dataset="szeh", patient_id=f"szeh/{p}",
                                 rop_label=p % 2, extra={"official_split": off}))
        # patient 39 has a second image that the official split put in the test part -> whole patient to test
        rows.append(make_row(image_id="szeh/39b", path="x", dataset="szeh", patient_id="szeh/39", rop_label=1,
                             extra={"official_split": "Test"}))
        df = pd.DataFrame(rows)
        d = _with_split(df, make_base_splits(df))
        assert (d[d.image_id.isin([f"szeh/{p}" for p in range(10)])]["split"] == "test").all()
        assert (d[d.patient_id == "szeh/39"]["split"] == "test").all()
        rest = d[~d.patient_id.isin([f"szeh/{p}" for p in range(10)] + ["szeh/39"])]
        assert set(rest["split"]) == {"train", "val"}  # validation carved out of the official training part
        assert (rest["split"] == "val").sum() >= 1
        assert_no_patient_overlap(d)

    def test_save_load_roundtrip(self, tmp_path, manifest_df):
        s = make_base_splits(manifest_df)
        p = save_base_splits(s, tmp_path / "splits_base.parquet")
        pd.testing.assert_frame_equal(load_base_splits(p), s.astype(str))
        with pytest.raises(FileNotFoundError):
            load_base_splits(tmp_path / "none.parquet")
        bad = s.copy()
        bad.loc[0, "split"] = "external"
        with pytest.raises(ValueError):
            save_base_splits(bad, tmp_path / "bad.parquet")
        with pytest.raises(ValueError):
            make_base_splits(pd.concat([manifest_df, manifest_df.iloc[:1]]))


class TestExperimentSplit:
    def test_holdout(self, manifest_df):
        base = make_base_splits(manifest_df)
        e = experiment_split(manifest_df, base, holdout="czech")
        assert (e.loc[e.dataset == "czech", "split"] == "external").all()
        other = e[e.dataset != "czech"].merge(base, on="image_id", suffixes=("", "_base"))
        assert (other["split"] == other["split_base"]).all()
        assert_no_patient_overlap(e)
        assert_external_not_in_train(e, "czech")
        assert_no_duplicate_images(e)
        multi = experiment_split(manifest_df, base, holdout=["czech", "szeh"])
        assert set(multi.loc[multi.dataset.isin(["czech", "szeh"]), "split"]) == {"external"}
        none = experiment_split(manifest_df, base)
        assert "external" not in set(none["split"])
        assert len(manifest_df) == len(none) and "split" not in manifest_df.columns  # input untouched

    def test_errors(self, manifest_df):
        base = make_base_splits(manifest_df)
        with pytest.raises(ValueError, match="no base split"):
            experiment_split(manifest_df, base.iloc[5:], holdout=None)
        with pytest.raises(ValueError, match="have no rows"):
            experiment_split(manifest_df, base, holdout="aptos")

    def test_lodo_folds(self, manifest_df):
        base = make_base_splits(manifest_df)
        folds = dict(lodo_experiments(manifest_df, base, "plus"))
        assert list(folds) == ["farfum", "czech"]
        folds = dict(lodo_experiments(manifest_df[manifest_df.dataset != "szeh"], base, "stage"))
        assert list(folds) == ["czech"]  # missing dataset -> fold skipped (logged)
        with pytest.raises(ValueError):
            list(lodo_experiments(manifest_df, base, "bleeding"))


class TestLeakageAdversarial:
    def test_patient_shared_with_holdout_is_dropped(self, manifest_df, make_row):
        # adversarial: a farfum row whose patient_id is a Czech baby (cross-dataset identity leak)
        leak = make_row(image_id="farfum/leak/0.jpg", path="x", dataset="farfum", patient_id="czech/005",
                        plus_label=0)
        df = pd.concat([manifest_df, pd.DataFrame([leak])], ignore_index=True)
        base = make_base_splits(df)
        e = experiment_split(df, base, holdout="czech")
        assert "farfum/leak/0.jpg" not in set(e["image_id"])
        assert e.attrs["dropped_leaking"] == ["farfum/leak/0.jpg"]
        assert_external_not_in_train(e, "czech")
        raw = experiment_split(df, base, holdout="czech", drop_leaking=False)
        raw.loc[raw.image_id == "farfum/leak/0.jpg", "split"] = "train"
        with pytest.raises(AssertionError, match="patient"):
            assert_no_patient_overlap(raw)
        with pytest.raises(AssertionError, match="held-out patient"):
            assert_external_not_in_train(raw, "czech")

    def test_duplicate_file_of_holdout_in_train(self, manifest_df, make_row):
        czech_md5 = manifest_df.loc[manifest_df.dataset == "czech", "md5"].iloc[0]
        dup = make_row(image_id="szeh/dup.jpg", path="x", dataset="szeh", patient_id="szeh/dup", rop_label=0,
                       md5=czech_md5)
        df = pd.concat([manifest_df, pd.DataFrame([dup])], ignore_index=True)
        base = make_base_splits(df)
        raw = experiment_split(df, base, holdout="czech", drop_leaking=False)
        raw.loc[raw.image_id == "szeh/dup.jpg", "split"] = "train"
        with pytest.raises(AssertionError, match="md5"):
            assert_external_not_in_train(raw, "czech")
        with pytest.raises(AssertionError, match="duplicate image files"):
            assert_no_duplicate_images(raw)
        clean = experiment_split(df, base, holdout="czech")
        assert "szeh/dup.jpg" not in set(clean["image_id"])
        assert_external_not_in_train(clean, "czech")

    def test_corrupted_splits_are_caught(self, manifest_df):
        base = make_base_splits(manifest_df)
        e = experiment_split(manifest_df, base, holdout="farfum")
        # a held-out row relabelled as training data
        bad = e.copy()
        bad.loc[bad.index[bad.dataset == "farfum"][0], "split"] = "train"
        with pytest.raises(AssertionError, match="outside 'external'"):
            assert_external_not_in_train(bad, "farfum")
        # one image of a patient moved to another split
        bad = e.copy()
        pid = bad.loc[bad.dataset == "czech", "patient_id"].iloc[0]
        rows = bad.index[bad.patient_id == pid]
        bad.loc[rows[0], "split"] = "test" if bad.loc[rows[1], "split"] != "test" else "train"
        with pytest.raises(AssertionError, match="patient leakage"):
            assert_no_patient_overlap(bad)
        # the same file in train and val (different patients)
        bad = e.copy()
        tr = bad.index[bad.split == "train"][0]
        va = bad.index[bad.split == "val"][0]
        bad.loc[va, "md5"] = bad.loc[tr, "md5"]
        with pytest.raises(AssertionError, match="duplicate image files"):
            assert_no_duplicate_images(bad)
        assert_external_not_in_train(e, None)  # no holdout: nothing to check
        with pytest.raises(AssertionError):
            assert_no_patient_overlap(e.drop(columns=["split"]))

    def test_summary(self, manifest_df):
        e = experiment_split(manifest_df, make_base_splits(manifest_df), holdout="szeh")
        s = splits_summary(e)
        assert s.loc[(s.dataset == "szeh") & (s.split == "external"), "images"].item() == 30


class TestSegHoldout:
    def test_seg_holdout(self, manifest_df):
        seg = manifest_df[manifest_df.subset == "vessel_seg"]
        out = seg_holdout(seg, frac=0.2, seed=42)
        assert len(out) == len(seg) and set(out["split"]) == {"train", "test"}
        test = out[out.split == "test"]
        # 5 RetCam + 5 Neo groups: round(0.2 * 5) = 1 test group per camera
        assert sorted(test["camera"]) == ["neo", "retcam"]
        again = seg_holdout(seg, frac=0.2, seed=42)
        assert out["split"].equals(again["split"])
        assert_no_patient_overlap(out)
        with pytest.raises(ValueError):
            seg_holdout(seg, frac=1.0)
