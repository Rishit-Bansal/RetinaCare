"""Tests for ropnet.data.datasets on small synthetic images written to a tmp dir."""
from __future__ import annotations

from pathlib import Path

import albumentations as A
import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from ropnet.data.datasets import (
    SegDataset,
    SeverityDataset,
    TwoViews,
    UnlabeledImageDataset,
    collate_views,
    seed_worker,
    soft_targets,
)
from ropnet.data.manifest import DATASET_INDEX, validate_manifest
from ropnet.preprocess import load_image, preprocess_image, warp_mask
from ropnet.preprocess.cache import build_cache, cached_path, safe_id, write_png


@pytest.fixture
def image_set(tmp_path: Path, make_fundus, write_img, make_row) -> tuple[Path, pd.DataFrame]:
    """5 synthetic fundus images (2 FARFUM, 2 Czech, 1 HVDROPDB with a vessel mask) under tmp_path."""
    rows = []
    specs = [
        dict(dataset="farfum", plus_label=1, plus_soft=[0.0, 2 / 3, 1 / 3], n_graders=3, camera="retcam_shuttle",
             extra={"votes": [1, 1, 2], "majority_vote": 1, "consensus": 1}),
        dict(dataset="farfum", plus_label=1, plus_soft=[0.0, 0.5, 0.5], n_graders=2, camera="retcam_shuttle",
             extra={"votes": [1, 2], "majority_vote": 1, "consensus": 1}),
        dict(dataset="czech", plus_label=2, rop_label=1, stage_label=3, camera="phoenix_icon"),
        dict(dataset="czech", plus_label=-1, rop_label=0, stage_label=0, camera="retcam3"),
        dict(dataset="hvdropdb", rop_label=-1, camera="neo", subset="vessel_seg"),
    ]
    for i, spec in enumerate(specs):
        img = make_fundus(150 + 10 * i, 200, seed=i)
        rel = f"raw/{spec['dataset']}/img_{i}.png"
        write_img(tmp_path / rel, img)
        kw = dict(spec)
        kw.update(image_id=f"{spec['dataset']}/p{i}/{i}.png", path=rel, patient_id=f"{spec['dataset']}/p{i}")
        if spec["dataset"] == "hvdropdb":
            mask = np.zeros(img.shape[:2], np.uint8)
            mask[60:80, 50:150] = 255
            write_img(tmp_path / f"raw/hvdropdb/mask_{i}.png", mask)
            kw.update(has_vessel_mask=True, vessel_mask_path=f"raw/hvdropdb/mask_{i}.png")
        rows.append(make_row(**kw))
    df = pd.DataFrame(rows)
    validate_manifest(df)
    return tmp_path, df


class TestSeverityDataset:
    def test_soft_items(self, image_set):
        root, df = image_set
        ds = SeverityDataset(df, 64, train=False, data_root=root, cache_root=root / "proc")
        assert len(ds) == 5
        item = ds[0]
        assert item["image"].shape == (3, 64, 64) and item["image"].dtype == torch.float32
        np.testing.assert_allclose(item["plus_soft"].numpy(), [0.0, 2 / 3, 1 / 3], atol=1e-6)
        assert bool(item["plus_mask"]) and item["plus_label"].item() == 1
        assert item["dataset_idx"].item() == DATASET_INDEX["farfum"] and item["index"].item() == 0
        c = ds[2]
        np.testing.assert_array_equal(c["plus_soft"].numpy(), [0, 0, 1])
        assert c["rop_label"].item() == 1 and c["stage_label"].item() == 3
        missing = ds[3]
        assert not bool(missing["plus_mask"]) and missing["plus_label"].item() == -1
        np.testing.assert_array_equal(missing["plus_soft"].numpy(), [0, 0, 0])
        # eval image == preprocess_image + ImageNet normalisation
        ref = preprocess_image(load_image(root / df.loc[2, "path"]), 64).image
        from ropnet.preprocess.augment import to_tensor

        assert torch.allclose(c["image"], to_tensor(ref))

    def test_hard_mode_uses_majority_vote(self, image_set):
        _, df = image_set
        t_soft, m_soft = soft_targets(df, "soft")
        t_hard, m_hard = soft_targets(df, "hard")
        # FARFUM row 1: votes (1, 2) -> soft (0, .5, .5); majority vote (tie -> consensus) = 1 -> one-hot (0, 1, 0)
        np.testing.assert_allclose(t_soft[1], [0, 0.5, 0.5])
        np.testing.assert_array_equal(t_hard[1], [0, 1, 0])
        # Czech row: no majority_vote in extra -> one_hot(plus_label = 2)
        np.testing.assert_array_equal(t_hard[2], [0, 0, 1])
        assert (m_soft == m_hard).all() and m_hard.tolist() == [True, True, True, False, False]
        # majority vote differing from the consensus label is used for the target, plus_label stays consensus
        d = df.copy()
        d.loc[0, "extra"] = '{"majority_vote": 2, "consensus": 1}'
        ds = SeverityDataset(d, 32, train=False, label_mode="hard", data_root=image_set[0], use_cache=False)
        item = ds[0]
        np.testing.assert_array_equal(item["plus_soft"].numpy(), [0, 0, 1])
        assert item["plus_label"].item() == 1
        with pytest.raises(ValueError):
            SeverityDataset(df, 32, train=False, label_mode="majority")

    def test_cache_is_used(self, image_set):
        root, df = image_set
        cache = root / "proc"
        build_cache(df, "sev", 48, workers=1, root=cache, data_root=root)
        assert cached_path(df.loc[0, "image_id"], "sev", 48, cache).exists()
        (root / df.loc[0, "path"]).unlink()  # the original is gone: the cached PNG must be read
        ds = SeverityDataset(df, 48, train=False, data_root=root, cache_root=cache)
        assert ds[0]["image"].shape == (3, 48, 48)
        with pytest.raises(FileNotFoundError):
            SeverityDataset(df, 48, train=False, data_root=root, cache_root=cache, use_cache=False)[0]

    def test_train_loader(self, image_set):
        root, df = image_set
        ds = SeverityDataset(df, 64, train=True, data_root=root, cache_root=root / "proc", seed=0)
        batch = next(iter(DataLoader(ds, batch_size=5, shuffle=False, worker_init_fn=seed_worker)))
        assert batch["image"].shape == (5, 3, 64, 64)
        assert batch["plus_soft"].shape == (5, 3) and batch["plus_mask"].dtype == torch.bool
        assert batch["plus_label"].dtype == torch.long
        ds.reseed(1)
        seed_worker(0)  # safe outside a worker process


class TestSegDataset:
    def test_vessel_real_mask(self, image_set):
        root, df = image_set
        ds = SegDataset(df, "vessel", 64, train=False, data_root=root, cache_root=root / "proc")
        assert len(ds) == 1  # only the HVDROPDB row has a vessel mask (others dropped, logged)
        item = ds[0]
        assert item["image"].shape == (4, 64, 64) and item["mask"].shape == (1, 64, 64)
        assert set(np.unique(item["mask"].numpy())) <= {0.0, 1.0}
        assert item["image"][3].min() >= 0 and item["image"][3].max() <= 1  # green CLAHE / 255
        # ignore == outside FOV (no pseudo-labels here)
        np.testing.assert_array_equal(item["ignore"].numpy(), 1 - item["fov"].numpy())
        row = df[df.dataset == "hvdropdb"].iloc[0]
        res = preprocess_image(load_image(root / row["path"]), 64, vessel=True)
        expected = warp_mask(load_image(root / row["vessel_mask_path"]), res.meta, 64) > 0
        np.testing.assert_array_equal(item["mask"][0].numpy() > 0, expected)
        assert not bool(item["pseudo"])

    def test_cache_matches_on_the_fly(self, image_set):
        root, df = image_set
        sub = df[df.dataset == "hvdropdb"]
        fly = SegDataset(sub, "vessel", 64, train=False, data_root=root, cache_root=root / "none")[0]
        build_cache(sub, "seg", 64, workers=1, root=root / "proc", data_root=root)
        cached = SegDataset(sub, "vessel", 64, train=False, data_root=root, cache_root=root / "proc")[0]
        for k in ("image", "mask", "ignore", "fov"):
            assert torch.allclose(fly[k], cached[k]), k

    def test_pseudo_labels_and_disc(self, image_set):
        root, df = image_set
        pseudo = root / "pseudo"
        cz = df[df.dataset == "czech"].iloc[0]
        m = np.zeros((64, 64), np.uint8)
        m[20:30, :] = 255
        ig = np.zeros((64, 64), np.uint8)
        ig[30:34, :] = 255
        write_png(pseudo / f"{safe_id(cz['image_id'])}.png", m)
        write_png(pseudo / f"{safe_id(cz['image_id'])}_ignore.png", ig)
        ds = SegDataset(df, "vessel", 64, train=False, pseudo_root=pseudo, data_root=root, cache_root=root / "x")
        assert len(ds) == 2  # the real-mask row + the pseudo-labelled Czech row
        j = ds.image_ids.index(cz["image_id"])
        item = ds[j]
        assert bool(item["pseudo"])
        np.testing.assert_array_equal(item["mask"][0].numpy(), (m > 0).astype(np.float32))
        assert (item["ignore"][0, 30:34] == 1).all()  # uncertain band ignored
        assert (item["ignore"][0].numpy() >= 1 - item["fov"][0].numpy()).all()  # and outside the FOV
        with pytest.raises(ValueError):
            SegDataset(df[df.dataset == "czech"], "disc", 64, train=False, data_root=root)
        with pytest.raises(ValueError):
            SegDataset(df, "lesion", 64, train=False)

    def test_train_crop_three_channels(self, image_set, make_row):
        root, df = image_set
        d = df.copy()
        i = d.index[d.dataset == "hvdropdb"][0]
        d.loc[i, ["has_disc_mask", "disc_mask_path"]] = [True, d.loc[i, "vessel_mask_path"]]
        ds = SegDataset(d, "disc", 64, train=True, crop=32, data_root=root, cache_root=root / "x", seed=0)
        item = ds[0]
        assert item["image"].shape == (3, 32, 32) and item["mask"].shape == (1, 32, 32)
        assert item["ignore"].shape == (1, 32, 32)


class TestUnlabeled:
    def test_views(self, image_set):
        root, df = image_set
        plain = UnlabeledImageDataset(df, 48, data_root=root, cache_root=root / "x")
        assert plain[0]["image"].shape == (3, 48, 48)
        aug = A.Compose([A.HorizontalFlip(p=0.5), A.RandomBrightnessContrast(p=1.0)], seed=0)
        two = UnlabeledImageDataset(df, 48, transform=TwoViews(aug), data_root=root, cache_root=root / "x")
        item = two[1]
        assert len(item["views"]) == 2 and item["views"][0].shape == (3, 48, 48)
        assert not torch.equal(item["views"][0], item["views"][1])
        batch = collate_views([two[0], two[1]])
        assert batch["views"][0].shape == (2, 3, 48, 48) and batch["index"].tolist() == [0, 1]
        got_pil = []

        def pil_t(im):
            got_pil.append(type(im).__name__)
            return np.asarray(im)

        UnlabeledImageDataset(df, 32, transform=pil_t, pil=True, data_root=root, cache_root=root / "x")[0]
        assert got_pil == ["Image"]
