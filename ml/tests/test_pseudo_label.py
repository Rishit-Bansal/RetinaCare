"""Frangi pseudo-labels (CLAUDE.md B5.2 stage 3): quantile split, ignore band, filter / model agreement, TRAIN-only
image selection and the 'stop if held-out Dice drops' rule."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ropnet.train.pseudo_label import (
    combine_with_model,
    frangi_pseudo_labels,
    main,
    select_images,
    stop_check,
)


def test_quantile_split_hand_values() -> None:
    # v = 0..99 on a 10 x 10 FOV. np.quantile (linear): hi = q(0.92) = 0.92 * 99 = 91.08, lo = q(0.60) = 59.4
    #   vessel     = v >= 91.08       -> 92..99 =  8 pixels
    #   band       = 59.4 < v < 91.08 -> 60..91 = 32 pixels
    #   background = v <= 59.4        ->  0..59 = 60 pixels
    v = np.arange(100, dtype=np.float64).reshape(10, 10)
    fov = np.ones((10, 10), bool)
    f = frangi_pseudo_labels(np.zeros((10, 10), np.uint8), fov, vesselness=v)
    assert f["hi"] == np.float64(91.08) or abs(f["hi"] - 91.08) < 1e-9
    assert abs(f["lo"] - 59.4) < 1e-9
    assert int(f["vessel"].sum()) == 8 and int(f["band"].sum()) == 32 and int(f["background"].sum()) == 60
    assert not (f["vessel"] & f["band"]).any() and not (f["band"] & f["background"]).any()


def test_combine_with_model_agreement_hand_example() -> None:
    #            pixel:   0      1      2       3        4      5 (outside FOV)
    # filter:            ves    ves    band    bg       bg     ves
    # model >= 0.5:      yes    no     yes     no       yes    yes
    # -> mask:           1      0      0       0        0      0
    # -> ignore:         0      1      1       0        1      1   (agree-vessel / agree-background keep a loss)
    f = {"vessel": np.array([[1, 1, 0, 0, 0, 1]], bool), "band": np.array([[0, 0, 1, 0, 0, 0]], bool),
         "background": np.array([[0, 0, 0, 1, 1, 0]], bool)}
    fov = np.array([[1, 1, 1, 1, 1, 0]], bool)
    prob = np.array([[0.9, 0.2, 0.7, 0.1, 0.6, 0.9]])
    mask, ignore = combine_with_model(f, prob, fov, 0.5)
    assert mask.astype(int).tolist() == [[1, 0, 0, 0, 0, 0]]
    assert ignore.astype(int).tolist() == [[0, 1, 1, 0, 1, 1]]
    # no model: the filter alone decides (band and outside FOV ignored)
    mask0, ignore0 = combine_with_model(f, None, fov)
    assert mask0.astype(int).tolist() == [[1, 1, 0, 0, 0, 0]]
    assert ignore0.astype(int).tolist() == [[0, 0, 1, 0, 0, 1]]


def _vessel_image(size: int = 96) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bright disc (green ~170) with dark 3-px lines (green ~60): returns green, fov, true vessel mask."""
    green = np.zeros((size, size), np.uint8)
    yy, xx = np.mgrid[:size, :size]
    fov = (yy - size / 2) ** 2 + (xx - size / 2) ** 2 <= (0.45 * size) ** 2
    green[fov] = 170
    lines = np.zeros_like(green)
    c = size // 2
    for ang in np.linspace(0, np.pi, 4, endpoint=False):
        dx, dy = int(0.4 * size * np.cos(ang)), int(0.4 * size * np.sin(ang))
        cv2.line(lines, (c - dx, c - dy), (c + dx, c + dy), 255, 3)
    truth = (lines > 0) & fov
    green[truth] = 60
    return green, fov, truth


def test_frangi_pseudo_labels_respect_ignore_band() -> None:
    green, fov, truth = _vessel_image()
    f = frangi_pseudo_labels(green, fov)
    n = int(fov.sum())
    # the three sets partition the FOV; nothing outside the FOV
    assert int((f["vessel"] | f["band"] | f["background"]).sum()) == n
    assert not ((f["vessel"] | f["band"] | f["background"]) & ~fov).any()
    assert not (f["vessel"] & f["band"]).any()
    # B5.2 definitions: vessel = v >= q0.92, band = q0.60 < v < q0.92 (quantiles over the FOV pixels)
    v = f["v"]
    hi, lo = np.quantile(v[fov], [0.92, 0.60])
    assert f["hi"] == hi and f["lo"] == lo
    assert (v[f["vessel"]] >= hi).all() and ((v[f["band"]] > lo) & (v[f["band"]] < hi)).all()
    assert (v[f["background"]] <= lo).all() or (v[f["background"]] < hi).all()
    # about 8 % of the FOV is vessel (more only through ties at the quantile), the band at most 32 %
    assert 0.0 < f["vessel"].sum() <= 0.10 * n and f["band"].sum() <= 0.32 * n + 1
    # pseudo-vessel pixels lie on / next to the drawn vessels (black ridges)
    near = cv2.dilate(truth.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    assert f["vessel"].sum() > 0 and (f["vessel"] & near).sum() / f["vessel"].sum() > 0.9
    # with a model that agrees with the truth: positives only where both agree, band always ignored
    mask, ignore = combine_with_model(f, truth.astype(float), fov)
    assert not (mask & ignore).any()
    assert ignore[f["band"]].all() and ignore[~fov].all()
    assert (mask <= (f["vessel"] & truth)).all()
    keep = ~ignore
    assert (keep == ((f["vessel"] & truth) | (f["background"] & ~truth))).all()


def test_select_images_train_only_and_balanced(manifest_df: pd.DataFrame) -> None:
    from ropnet.data.splits import make_base_splits

    base = make_base_splits(manifest_df)
    sel = select_images(manifest_df, base, max_images=None)
    lookup = dict(zip(base["image_id"], base["split"]))
    assert len(sel) > 0 and all(lookup[i] == "train" for i in sel["image_id"])
    assert (sel["domain"] == "baby").all() and not sel["has_vessel_mask"].any()
    capped = select_images(manifest_df, base, max_images=12, seed=0)
    assert len(capped) == 12
    counts = capped["dataset"].value_counts()
    assert counts.max() - counts.min() <= 1  # equal share per dataset (4 infant datasets -> 3 each)
    assert set(capped["image_id"]) <= set(sel["image_id"])


def _metrics(run: Path, dice: float, init: str | None = None) -> Path:
    run.mkdir(parents=True, exist_ok=True)
    (run / "metrics.json").write_text(json.dumps({"val": {"dice_mean": dice},
                                                  "init": {"init_path": init} if init else {}}), encoding="utf-8")
    return run / "best.pt"


def test_stop_check_and_stopped_round(tmp_path: Path) -> None:
    prev = _metrics(tmp_path / "vessel_adult2infant", 0.70)
    worse = _metrics(tmp_path / "vessel_pseudo_r1", 0.65, init=str(prev))
    better = _metrics(tmp_path / "vessel_pseudo_r1b", 0.72, init=str(prev))
    chk = stop_check(worse)
    assert chk["stop"] and chk["current"] == 0.65 and chk["previous"] == 0.70
    assert not stop_check(better)["stop"]
    assert not stop_check(tmp_path / "nowhere" / "best.pt")["stop"]
    # round 2 from a model whose held-out Dice dropped: not generated, STOPPED.json written, previous round kept
    assert main(["--model", str(worse), "--round", "2", "--out-root", str(tmp_path / "processed")]) == 0
    stopped = tmp_path / "processed" / "pseudo_r2" / "STOPPED.json"
    assert stopped.exists() and json.loads(stopped.read_text(encoding="utf-8"))["stop"] is True
    assert not list((tmp_path / "processed" / "pseudo_r2").glob("*.png"))


def test_select_images_excludes_patients_and_files_of_vessel_mask_images(make_row) -> None:
    """Regression (review): HVDROPDB ships the same image file in several subsets (vessel_seg, disc_seg, cls ...),
    linked by md5 into one patient group. A disc_seg copy of a vessel_seg image has no vessel mask, so it used to be
    selected for pseudo-labelling -- i.e. the vessel held-out test image itself was pseudo-labelled (and
    ``train_seg --stage pseudo`` then failed its disjointness assertion). Images sharing a patient or a file with
    any real-vessel-mask image must never be pseudo-labelled."""
    manifest_row = make_row
    rows = [
        # vessel-mask image and its identical disc_seg copy (same md5, same patient group)
        manifest_row(image_id="hvdropdb/vessel_seg/1", dataset="hvdropdb", subset="vessel_seg",
                     patient_id="hvdropdb/grp0", md5="aaa", has_vessel_mask=True,
                     vessel_mask_path="m/1.png"),
        manifest_row(image_id="hvdropdb/disc_seg/1", dataset="hvdropdb", subset="disc_seg",
                     patient_id="hvdropdb/grp0", md5="aaa"),
        # same patient, different file
        manifest_row(image_id="hvdropdb/cls/1", dataset="hvdropdb", subset="cls", patient_id="hvdropdb/grp0",
                     md5="bbb", rop_label=1),
        # same file under another patient id (md5 link only)
        manifest_row(image_id="hvdropdb/ridge_seg/1", dataset="hvdropdb", subset="ridge_seg",
                     patient_id="hvdropdb/other", md5="aaa"),
        # unrelated infant image: may be selected
        manifest_row(image_id="hvdropdb/cls/2", dataset="hvdropdb", subset="cls", patient_id="hvdropdb/grp9",
                     md5="ccc", rop_label=0),
    ]
    m = pd.DataFrame(rows)
    base = pd.DataFrame({"image_id": m["image_id"], "split": "train"})
    sel = select_images(m, base, max_images=None)
    assert sel["image_id"].tolist() == ["hvdropdb/cls/2"]
