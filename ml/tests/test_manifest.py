"""Tests for ropnet.data.manifest (docs/INTERFACES.md section 1)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ropnet.data.manifest import (
    MANIFEST_COLUMNS,
    coerce_types,
    empty_manifest,
    extra_field,
    load_manifest,
    manifest_counts,
    parse_extra,
    save_manifest,
    validate_manifest,
)

CONTRACT_COLUMNS = [
    "image_id", "path", "dataset", "domain", "subset", "patient_id", "eye", "camera", "plus_label", "plus_soft",
    "n_graders", "rop_label", "stage_label", "bleeding_label", "ga_weeks", "bw_grams", "pma_weeks",
    "has_vessel_mask", "has_disc_mask", "has_ridge_mask", "vessel_mask_path", "disc_mask_path", "ridge_mask_path",
    "fov_mask_path", "md5", "extra",
]


def test_schema_matches_contract():
    assert list(MANIFEST_COLUMNS) == CONTRACT_COLUMNS
    assert MANIFEST_COLUMNS["plus_label"] == "int8" and MANIFEST_COLUMNS["ga_weeks"] == "float64"
    assert MANIFEST_COLUMNS["has_vessel_mask"] == "bool"


def test_empty_manifest():
    m = empty_manifest()
    assert len(m) == 0 and list(m.columns) == CONTRACT_COLUMNS
    assert m["plus_label"].dtype == np.int8 and m["has_disc_mask"].dtype == bool
    assert m["bw_grams"].dtype == np.float64
    validate_manifest(m)


def test_valid_manifest_passes(manifest_df):
    out = validate_manifest(manifest_df)
    assert len(out) == len(manifest_df)
    assert out["stage_label"].dtype == np.int8
    farfum = out[out.dataset == "farfum"]
    assert farfum["n_graders"].between(1, 3).all()  # FARFUM: 1-3 graders per image (not 5)


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d.drop(columns=["md5"]), "missing required columns"),
    (lambda d: d.assign(dataset=["bogus"] + list(d.dataset[1:])), "dataset not in"),
    (lambda d: d.assign(camera=["iphone"] + list(d.camera[1:])), "camera not in"),
    (lambda d: d.assign(image_id=[d.image_id[1]] + list(d.image_id[1:])), "duplicate image_id"),
    (lambda d: d.assign(patient_id=[" "] + list(d.patient_id[1:])), "empty patient_id"),
    (lambda d: d.assign(plus_label=[5] + list(d.plus_label[1:])), "plus_label not in"),
    (lambda d: d.assign(stage_label=[7] + list(d.stage_label[1:])), "stage_label not in"),
    (lambda d: d.assign(eye=["left"] + list(d.eye[1:])), "eye not in"),
    (lambda d: d.assign(domain=["adult"] + list(d.domain[1:])), "infant dataset with domain"),
    (lambda d: d.assign(md5=["xyz"] + list(d.md5[1:])), "md5"),
    (lambda d: d.assign(extra=["[1, 2]"] + list(d.extra[1:])), "extra is not a JSON object"),
])
def test_invalid_manifests_raise(manifest_df, mutate, message):
    with pytest.raises(ValueError, match=message):
        validate_manifest(mutate(manifest_df.copy()))


def test_label_rules(manifest_df, make_row):
    d = manifest_df.copy()
    i = d.index[d.dataset == "farfum"][0]
    d.at[i, "plus_soft"] = [0.5, 0.4, 0.3]
    with pytest.raises(ValueError, match="does not sum to 1"):
        validate_manifest(d)
    d = manifest_df.copy()
    d.at[i, "plus_soft"] = [0.5, 0.5]
    with pytest.raises(ValueError, match="3 entries"):
        validate_manifest(d)
    d = manifest_df.copy()
    j = d.index[d.dataset == "szeh"][0]
    d.at[j, "plus_soft"] = [1.0, 0.0, 0.0]  # soft label without a plus label
    with pytest.raises(ValueError, match="plus_label is -1"):
        validate_manifest(d)
    d = manifest_df.copy()
    d.at[i, "plus_soft"] = None  # plus label without soft label
    with pytest.raises(ValueError, match="plus_soft is None"):
        validate_manifest(d)
    d = manifest_df.copy()
    k = d.index[d.domain == "adult"][0]
    d.at[k, "rop_label"] = 0  # adults are never "no ROP" negatives
    with pytest.raises(ValueError, match="adults are never ROP negatives"):
        validate_manifest(d)
    d = manifest_df.copy()
    d.at[k, "vessel_mask_path"] = ""
    with pytest.raises(ValueError, match="has_vessel_mask is True"):
        validate_manifest(d)
    d = manifest_df.copy()
    d.at[i, "n_graders"] = 0
    with pytest.raises(ValueError, match="n_graders"):
        validate_manifest(d)


def test_roundtrip_parquet(tmp_path, manifest_df):
    path = tmp_path / "interim" / "manifest.parquet"
    saved = save_manifest(manifest_df, path)
    loaded = load_manifest(path)
    assert list(loaded.columns) == CONTRACT_COLUMNS and len(loaded) == len(manifest_df)
    for c, dt in MANIFEST_COLUMNS.items():
        if dt in ("int8", "float64", "bool"):
            assert loaded[c].dtype == np.dtype(dt), c
    for a, b in zip(loaded["plus_soft"], saved["plus_soft"]):
        if b is None:
            assert a is None
        else:
            assert isinstance(a, list) and all(isinstance(x, float) for x in a)
            assert a == pytest.approx(b)
    assert loaded["extra"].tolist() == saved["extra"].tolist()
    assert parse_extra(loaded.loc[0, "extra"])["majority_vote"] in (0, 1, 2)
    pd.testing.assert_frame_equal(loaded.drop(columns=["plus_soft"]), saved.drop(columns=["plus_soft"]),
                                  check_dtype=False)
    with pytest.raises(FileNotFoundError):
        load_manifest(tmp_path / "nope.parquet")


def test_coerce_types(make_row):
    rows = [make_row(image_id="farfum/a/1", path="x", patient_id="farfum/a", plus_label=1),
            make_row(image_id="szeh/1", path="y", dataset="szeh", patient_id="szeh/1")]
    df = pd.DataFrame(rows)
    df = df.astype({"ga_weeks": object, "extra": object, "plus_soft": object})
    df.at[0, "plus_soft"] = np.array([0.0, 1.0, 0.0])
    df.at[1, "ga_weeks"] = "31.5"
    df["has_disc_mask"] = ["false", None]
    df.at[0, "extra"] = {"votes": [1, 1], "majority_vote": 1}  # dict -> JSON string
    df.at[1, "extra"] = None
    out = coerce_types(df)
    assert out.loc[0, "plus_soft"] == [0.0, 1.0, 0.0] and out.loc[1, "plus_soft"] is None
    assert out.loc[1, "ga_weeks"] == 31.5 and not out["has_disc_mask"].any()
    assert json.loads(out.loc[0, "extra"]) == {"majority_vote": 1, "votes": [1, 1]}
    assert out.loc[1, "extra"] == ""
    s = coerce_types(pd.DataFrame({"plus_soft": ["[0.2, 0.3, 0.5]", "null", None]}))["plus_soft"]
    assert s[0] == [0.2, 0.3, 0.5] and s[1] is None and s[2] is None
    with pytest.raises(ValueError):
        coerce_types(pd.DataFrame({"plus_label": [0.5]}))


def test_extra_helpers(manifest_df):
    mv = extra_field(manifest_df, "majority_vote")
    assert mv[manifest_df.dataset == "farfum"].notna().all()
    assert mv[manifest_df.dataset == "czech"].isna().all()
    assert parse_extra("") == {} and parse_extra(None) == {}
    with pytest.raises(ValueError):
        parse_extra("[1]")
    counts = manifest_counts(validate_manifest(manifest_df))
    czech = counts[counts.dataset == "czech"]
    assert czech["images"].sum() == 80 and czech["patients"].sum() == 40
