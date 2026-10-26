"""Tests for ropnet.preprocess.cache (CLAUDE.md B4.7, docs/INTERFACES.md section 2)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ropnet.config import PROCESSED
from ropnet.preprocess import load_image, preprocess_image, warp_mask
from ropnet.preprocess.cache import (
    build_cache,
    cached_path,
    cached_paths,
    load_cache_index,
    read_png,
    safe_id,
    write_png,
)


def _frame(tmp_path: Path, make_fundus, write_img, n: int = 3, with_mask: bool = True) -> pd.DataFrame:
    rows = []
    for i in range(n):
        img = make_fundus(120 + 20 * i, 160, seed=i)
        rel = f"raw/ds/p{i}/img {i}.png"
        write_img(tmp_path / rel, img)
        row = {"image_id": f"ds/p{i}/img{i}.png", "path": rel, "has_vessel_mask": False, "vessel_mask_path": "",
               "has_disc_mask": False, "disc_mask_path": "", "has_ridge_mask": False, "ridge_mask_path": "",
               "fov_mask_path": ""}
        if with_mask and i == 0:
            mask = np.zeros(img.shape[:2], np.uint8)
            mask[50:70, 60:100] = 255
            write_img(tmp_path / "raw/ds/p0/mask.png", mask)
            row.update(has_vessel_mask=True, vessel_mask_path="raw/ds/p0/mask.png")
        rows.append(row)
    return pd.DataFrame(rows)


def test_paths():
    assert safe_id("farfum/p01/a.jpg") == "farfum__p01__a.jpg"
    assert safe_id("x\\y:z") == "x__y_z"
    p = cached_path("farfum/p01/a.jpg", "sev", 448)
    assert p == PROCESSED / "sev_448" / "farfum__p01__a.jpg.png"
    ps = cached_paths("a/b", "seg", 640, root="R")
    assert ps["green"] == Path("R/seg_640/a__b_g.png") and ps["fov"] == Path("R/seg_640/a__b_fov.png")
    assert ps["vessel"] == Path("R/seg_640/a__b_vessel.png")
    with pytest.raises(ValueError):
        cached_path("a", "bogus", 10)


def test_png_roundtrip_unicode(tmp_path):
    rgb = np.random.default_rng(0).integers(0, 255, (8, 9, 3)).astype(np.uint8)
    write_png(tmp_path / "ü dir" / "x.png", rgb)
    np.testing.assert_array_equal(read_png(tmp_path / "ü dir" / "x.png"), rgb)
    m = np.zeros((5, 5), bool)
    m[1, 2] = True
    write_png(tmp_path / "m.png", m)
    g = read_png(tmp_path / "m.png", gray=True)
    assert g[1, 2] == 255 and g.sum() == 255


def test_build_sev_cache_idempotent(tmp_path, make_fundus, write_img):
    df = _frame(tmp_path, make_fundus, write_img, with_mask=False)
    root = tmp_path / "processed"
    out = build_cache(df, "sev", 64, workers=1, root=root, data_root=tmp_path)
    assert list(out["image_id"]) == list(df["image_id"]) and (out["status"] == "written").all()
    assert out["fov_found"].all()
    for iid in df["image_id"]:
        p = cached_path(iid, "sev", 64, root)
        assert p.exists()
        img = read_png(p)
        assert img.shape == (64, 64, 3)
    # identical to the in-memory pipeline
    ref = preprocess_image(load_image(tmp_path / df.loc[1, "path"]), 64).image
    np.testing.assert_array_equal(read_png(cached_path(df.loc[1, "image_id"], "sev", 64, root)), ref)
    meta = json.loads(cached_paths(df.loc[1, "image_id"], "sev", 64, root)["meta"].read_text())
    assert meta["fov_found"] is True and len(meta["bbox"]) == 4
    mtimes = {iid: os.path.getmtime(cached_path(iid, "sev", 64, root)) for iid in df["image_id"]}
    again = build_cache(df, "sev", 64, workers=1, root=root, data_root=tmp_path)
    assert (again["status"] == "skipped").all()
    assert {iid: os.path.getmtime(cached_path(iid, "sev", 64, root)) for iid in df["image_id"]} == mtimes
    idx = load_cache_index("sev", 64, root)
    assert set(idx["image_id"]) == set(df["image_id"])


def test_build_seg_cache_with_masks(tmp_path, make_fundus, write_img):
    df = _frame(tmp_path, make_fundus, write_img, with_mask=True)
    root = tmp_path / "processed"
    out = build_cache(df, "seg", 96, workers=1, root=root, data_root=tmp_path)
    assert (out["status"] == "written").all()
    p0 = cached_paths(df.loc[0, "image_id"], "seg", 96, root)
    for k in ("image", "green", "fov", "vessel", "meta"):
        assert p0[k].exists(), k
    assert not cached_paths(df.loc[1, "image_id"], "seg", 96, root)["vessel"].exists()
    assert out.loc[0, "vessel_mask_cache"] == str(p0["vessel"]) and out.loc[1, "vessel_mask_cache"] == ""
    res = preprocess_image(load_image(tmp_path / df.loc[0, "path"]), 96, vessel=True)
    np.testing.assert_array_equal(read_png(p0["green"], gray=True), res.green)
    np.testing.assert_array_equal(read_png(p0["fov"], gray=True) > 127, res.fov)
    expected = warp_mask(load_image(tmp_path / "raw/ds/p0/mask.png"), res.meta, 96)
    np.testing.assert_array_equal(read_png(p0["vessel"], gray=True) > 127, expected > 0)


def test_errors_are_reported_not_raised(tmp_path, make_fundus, write_img):
    df = _frame(tmp_path, make_fundus, write_img, n=1, with_mask=False)
    df = pd.concat([df, pd.DataFrame([{**df.iloc[0].to_dict(), "image_id": "ds/missing", "path": "raw/none.png"}])],
                   ignore_index=True)
    out = build_cache(df, "sev", 32, workers=1, root=tmp_path / "proc", data_root=tmp_path)
    assert list(out["status"]) == ["written", "error"]
    assert "FileNotFoundError" in out.loc[1, "error"]
    assert set(load_cache_index("sev", 32, tmp_path / "proc")["image_id"]) == {"ds/p0/img0.png"}


def test_multiprocessing_spawn(tmp_path, make_fundus, write_img):
    df = _frame(tmp_path, make_fundus, write_img, n=4, with_mask=True)
    out = build_cache(df, "seg", 48, workers=2, root=tmp_path / "proc", data_root=tmp_path)
    assert (out["status"] == "written").all() and list(out["image_id"]) == list(df["image_id"])
    with pytest.raises(ValueError):
        build_cache(df.drop(columns=["path"]), "sev", 48, workers=1, root=tmp_path / "proc")
