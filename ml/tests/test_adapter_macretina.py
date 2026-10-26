"""Macretina adapter on a synthetic copy of the released folder layout (external test set only)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from ropnet.data.adapters import macretina
from ropnet.data.manifest import parse_extra


def _jpg(path: Path, seed: int, size: tuple[int, int] = (120, 160)) -> None:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (*size, 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


@pytest.fixture()
def raw(tmp_path, monkeypatch) -> Path:
    base = tmp_path / "extracted" / "Macretina"
    for i in range(3):
        _jpg(base / "Ridge Detection" / "ROP" / f"r{i}.jpg", i)
    for i in range(2):
        _jpg(base / "Ridge Detection" / "NOROP" / f"n{i}.jpg", 10 + i)
    vdir = base / "Bv Segmentation"
    _jpg(vdir / "Images" / "ROP1.jpg", 20)
    _jpg(vdir / "Images" / "NOROP38.jpg", 21)
    _jpg(vdir / "Images" / "NOMASK.jpg", 22)  # no mask -> skipped
    trace = np.zeros((60, 80, 4), np.uint8)  # half-size RGBA trace: must be resized to the image
    trace[30, 10:70, :3] = 255
    trace[..., 3] = 255
    (vdir / "Masks").mkdir(parents=True)
    cv2.imwrite(str(vdir / "Masks" / "ROP1.png"), trace)
    cv2.imwrite(str(vdir / "Masks" / "NOROP38 1.png"), trace)  # released with a " 1" suffix
    od = base / "OD Detection" / "test"
    _jpg(od / "images" / "a_jpg.rf.x.jpg", 30)
    (od / "labels").mkdir(parents=True)
    (od / "labels" / "a_jpg.rf.x.txt").write_text("0 0.5 0.4 0.2 0.25\n")
    _jpg(base / "OD Detection" / "train" / "images" / "aug.jpg", 31)  # augmented copies are ignored
    monkeypatch.setattr(macretina, "rel", lambda p: Path(p).resolve().relative_to(tmp_path.resolve()).as_posix())
    return tmp_path


def test_rows_labels_and_test_only(raw):
    df = macretina.build(raw)
    assert df.image_id.is_unique
    assert df.subset.value_counts().to_dict() == {"ridge_cls": 5, "vessel_seg": 2, "od_det": 1}
    ridge = df[df.subset == "ridge_cls"]
    assert sorted(ridge.rop_label.tolist()) == [0, 0, 1, 1, 1]
    assert (df[df.subset != "ridge_cls"].rop_label == -1).all()
    assert (df.plus_label == -1).all() and (df.stage_label == -1).all()
    assert (df.camera == "neo").all() and (df.domain == "baby").all()
    extras = df.extra.map(parse_extra)
    assert all(e["official_split"] == "test" and e["external_only"] for e in extras)
    assert not any("train" in p for p in df.path)


def test_vessel_masks_binarised_at_image_size(raw):
    df = macretina.build(raw)
    v = df[df.subset == "vessel_seg"]
    assert set(v.image_id) == {"macretina/vessel/ROP1", "macretina/vessel/NOROP38"}
    assert v.has_vessel_mask.all()
    for p in v.vessel_mask_path:
        m = cv2.imread(str(raw / p), cv2.IMREAD_GRAYSCALE)
        assert m.shape == (120, 160)
        assert set(np.unique(m)) <= {0, 255} and (m == 255).any()


def test_od_boxes_kept(raw):
    df = macretina.build(raw)
    od = df[df.subset == "od_det"].iloc[0]
    assert od.image_id == "macretina/od/a"
    assert parse_extra(od.extra)["od_boxes_yolo"] == [[0.5, 0.4, 0.2, 0.25]]
    assert any("optic-disc test images 1" in f for f in macretina.FINDINGS)
