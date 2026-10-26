"""PyTorch datasets on top of the manifest and the preprocessing cache (CLAUDE.md B4, B5).

* :class:`SeverityDataset` -- severity model (plus / ROP / stage heads, loss masking for missing labels).
* :class:`SegDataset` -- vessel / disc / ridge U-Nets, real masks or Frangi pseudo-labels with ignore masks.
* :class:`UnlabeledImageDataset` -- self-supervised pretraining (SimCLR), one or two views per image.

Images come from ``data/processed/{kind}_{size}/`` (``ropnet.preprocess.cache``) when present, otherwise they are
preprocessed on the fly with exactly the same function (``preprocess_image``), so training never depends on a
complete cache. Paths in the manifest are relative to the repository root (``data_root``).

Pseudo-label layout (``SegDataset(pseudo_root=...)``, written by the vessel self-training step): for an image id,
``{pseudo_root}/{safe_id}.png`` is the pseudo mask and the optional ``{pseudo_root}/{safe_id}_ignore.png`` the
"uncertain" band (both uint8 0/255, in the preprocessed ``size x size`` output coordinates; other sizes are resized
with nearest neighbour). ``safe_id`` is :func:`ropnet.preprocess.cache.safe_id`.

DataLoader workers: pass ``worker_init_fn=seed_worker`` so every worker re-seeds its augmentation pipeline from
the (generator-controlled) torch worker seed -- otherwise forked/spawned copies would repeat the same augmentations.
"""
from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, get_worker_info

from ropnet.config import PROCESSED, ROOT
from ropnet.data.manifest import DATASET_INDEX, parse_extra
from ropnet.preprocess.augment import (
    normalize_image,
    seg_eval_aug,
    seg_train_aug,
    severity_eval_aug,
    severity_train_aug,
    to_tensor,
)
from ropnet.preprocess.cache import cached_path, cached_paths, read_png, safe_id
from ropnet.preprocess.pipeline import load_image, preprocess_image, warp_mask

__all__ = [
    "SEG_KINDS",
    "SeverityDataset",
    "SegDataset",
    "UnlabeledImageDataset",
    "TwoViews",
    "collate_views",
    "seed_worker",
    "soft_targets",
]

log = logging.getLogger(__name__)

SEG_KINDS = ("vessel", "disc", "ridge")


# ----------------------------------------------------------------------------------------------- helpers
def _abs_path(p: Any, data_root: Path) -> str:
    s = "" if p is None or (isinstance(p, float) and np.isnan(p)) else str(p)
    if not s:
        return ""
    q = Path(s)
    return str(q if q.is_absolute() else data_root / q)


def _int_col(df: pd.DataFrame, col: str, default: int = -1) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), default, dtype=np.int64)
    return pd.to_numeric(df[col], errors="coerce").fillna(default).astype(np.int64).to_numpy()


def _one_hot(label: int) -> np.ndarray:
    v = np.zeros(3, dtype=np.float32)
    v[int(label)] = 1.0
    return v


def _soft_row(v: Any) -> np.ndarray | None:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    a = np.asarray(v, dtype=np.float64).ravel()
    if a.size != 3 or not np.isfinite(a).all() or a.min() < 0 or a.sum() <= 0:
        return None
    return (a / a.sum()).astype(np.float32)


def _majority_vote(extra: Any) -> int | None:
    try:
        mv = parse_extra(extra).get("majority_vote")
    except (ValueError, TypeError):
        return None
    if mv is None:
        return None
    try:
        mv = int(mv)
    except (TypeError, ValueError):
        return None
    return mv if mv in (0, 1, 2) else None


def soft_targets(df: pd.DataFrame, label_mode: str = "soft") -> tuple[np.ndarray, np.ndarray]:
    """Plus-head targets ``[N, 3]`` (float32) and validity mask ``[N]`` (bool) for a manifest frame.

    ``soft``: the manifest ``plus_soft`` (grader shares for FARFUM-RoP, one-hot elsewhere; one-hot of
    ``plus_label`` if ``plus_soft`` is absent). ``hard`` (the RQ1 "majority vote" arm): one-hot of
    ``extra.majority_vote`` where the row has it (FARFUM-RoP), else one-hot of ``plus_label``.
    Rows without a plus label get zeros and ``mask = False``.
    """
    if label_mode not in ("soft", "hard"):
        raise ValueError(f"label_mode must be 'soft' or 'hard', got {label_mode!r}")
    n = len(df)
    labels = _int_col(df, "plus_label")
    soft_col = df["plus_soft"].tolist() if "plus_soft" in df.columns else [None] * n
    extra_col = df["extra"].tolist() if "extra" in df.columns else [""] * n
    out = np.zeros((n, 3), dtype=np.float32)
    mask = np.zeros(n, dtype=bool)
    for i in range(n):
        if labels[i] < 0:
            continue
        if label_mode == "soft":
            s = _soft_row(soft_col[i])
            out[i] = s if s is not None else _one_hot(labels[i])
        else:
            mv = _majority_vote(extra_col[i])
            out[i] = _one_hot(mv if mv is not None else labels[i])
        mask[i] = True
    return out, mask


def _resize_to(img: np.ndarray, size: int, nearest: bool = False) -> np.ndarray:
    if img.shape[0] == size and img.shape[1] == size:
        return img
    interp = cv2.INTER_NEAREST if nearest else (cv2.INTER_AREA if img.shape[0] > size else cv2.INTER_LINEAR)
    return cv2.resize(img, (size, size), interpolation=interp)


def _apply_aug(transform: Callable[..., Any], img: np.ndarray) -> np.ndarray:
    out = transform(image=img)
    return out["image"] if isinstance(out, dict) else out


def seed_worker(worker_id: int) -> None:  # noqa: ARG001 - DataLoader signature
    """``DataLoader(worker_init_fn=seed_worker)``: seed numpy / random and the dataset's augmentation per worker."""
    info = get_worker_info()
    seed = int(torch.initial_seed() % 2**32) if info is None else int(info.seed % 2**32)
    np.random.seed(seed)
    random.seed(seed)
    ds = info.dataset if info is not None else None
    while ds is not None and not hasattr(ds, "reseed") and hasattr(ds, "dataset"):
        ds = ds.dataset  # torch.utils.data.Subset and similar wrappers
    if ds is not None and hasattr(ds, "reseed"):
        ds.reseed(seed)


def _reseed_transform(transform: Any, seed: int) -> None:
    if transform is not None and hasattr(transform, "set_random_seed"):
        transform.set_random_seed(seed)


# ----------------------------------------------------------------------------------------------- severity
class SeverityDataset(Dataset):
    """Severity training / evaluation samples.

    Args:
        df: manifest rows (already filtered to one split).
        size: model input size (cache ``sev_{size}`` is used when present).
        train: training augmentation (``severity_train_aug``) vs resize only.
        label_mode: ``"soft"`` (grader shares) or ``"hard"`` (majority vote / one-hot label), see
            :func:`soft_targets`.
        cache_root: cache root (default ``data/processed``); ``use_cache=False`` always preprocesses on the fly.
        data_root: base of the relative manifest paths (default repo root).
        transform: custom albumentations-style transform (``transform(image=...)["image"]``).
        seed: augmentation seed (reproducible single-process runs; workers re-seed via :func:`seed_worker`).

    Each item is a dict: ``image`` float32 ``[3, S, S]`` (ImageNet-normalised), ``plus_soft`` float32 ``[3]``,
    ``plus_mask`` bool, ``plus_label`` / ``rop_label`` / ``stage_label`` long (``-1`` = missing; ``plus_label`` is
    always the manifest label used for evaluation), ``dataset_idx`` long, ``index`` long (row position in ``df``).
    """

    def __init__(self, df: pd.DataFrame, size: int, train: bool, label_mode: str = "soft",
                 cache_root: str | Path | None = None, data_root: str | Path | None = None,
                 transform: Callable[..., Any] | None = None, seed: int | None = None,
                 use_cache: bool = True) -> None:
        if label_mode not in ("soft", "hard"):
            raise ValueError(f"label_mode must be 'soft' or 'hard', got {label_mode!r}")
        self.df = df.reset_index(drop=True)
        self.size = int(size)
        self.train = bool(train)
        self.label_mode = label_mode
        self.cache_root = Path(cache_root) if cache_root is not None else PROCESSED
        self.data_root = Path(data_root) if data_root is not None else ROOT
        self.use_cache = bool(use_cache)
        self.transform = transform if transform is not None else (
            severity_train_aug(self.size, seed=seed) if self.train else severity_eval_aug(self.size, seed=seed))
        self.image_ids = self.df["image_id"].astype(str).tolist()
        self.paths = [_abs_path(p, self.data_root) for p in self.df["path"]]
        self.plus_soft, self.plus_mask = soft_targets(self.df, label_mode)
        self.plus_label = _int_col(self.df, "plus_label")
        self.rop_label = _int_col(self.df, "rop_label")
        self.stage_label = _int_col(self.df, "stage_label")
        ds = self.df["dataset"].astype(str) if "dataset" in self.df.columns else pd.Series([""] * len(self.df))
        self.dataset_idx = np.array([DATASET_INDEX.get(d, -1) for d in ds], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.image_ids)

    def reseed(self, seed: int) -> None:
        """Re-seed the augmentation pipeline (called by :func:`seed_worker`)."""
        _reseed_transform(self.transform, seed)

    def load_preprocessed(self, i: int) -> np.ndarray:
        """Preprocessed uint8 ``S x S x 3`` image of row ``i`` (cache if present, else on the fly)."""
        if self.use_cache:
            p = cached_path(self.image_ids[i], "sev", self.size, self.cache_root)
            if p.exists():
                return _resize_to(read_png(p), self.size)
        return preprocess_image(load_image(self.paths[i]), self.size).image

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        img = _apply_aug(self.transform, self.load_preprocessed(i))
        return {
            "image": to_tensor(np.ascontiguousarray(img)),
            "plus_soft": torch.from_numpy(self.plus_soft[i].copy()),
            "plus_mask": torch.tensor(bool(self.plus_mask[i])),
            "plus_label": torch.tensor(int(self.plus_label[i]), dtype=torch.long),
            "rop_label": torch.tensor(int(self.rop_label[i]), dtype=torch.long),
            "stage_label": torch.tensor(int(self.stage_label[i]), dtype=torch.long),
            "dataset_idx": torch.tensor(int(self.dataset_idx[i]), dtype=torch.long),
            "index": torch.tensor(int(i), dtype=torch.long),
        }


# ----------------------------------------------------------------------------------------------- segmentation
class SegDataset(Dataset):
    """Vessel / disc / ridge segmentation samples.

    Args:
        df: manifest rows (one split).
        kind: ``"vessel"``, ``"disc"`` or ``"ridge"``.
        size: preprocessed size (cache ``seg_{size}``).
        train: training augmentation (``seg_train_aug``) vs resize only.
        crop: random ``crop x crop`` patches when training.
        pseudo_root: directory of pseudo-labels (module docstring); used for rows without a real mask.
        cache_root / data_root / use_cache: as in :class:`SeverityDataset`.
        transform: custom :class:`ropnet.preprocess.augment.SegAug`-compatible callable.
        seed: augmentation seed.
        require_labels: drop rows that have neither a real mask nor a pseudo-label (logged).

    Each item: ``image`` float32 ``[C, H, W]`` (vessel: 4 channels = ImageNet-normalised RGB + green CLAHE / 255;
    disc / ridge: 3 channels), ``mask`` float32 ``[1, H, W]`` in {0, 1}, ``ignore`` float32 ``[1, H, W]`` (1 =
    pseudo-label uncertain band or outside the FOV: no loss), ``fov`` float32 ``[1, H, W]``, ``pseudo`` bool,
    ``index`` long.
    """

    def __init__(self, df: pd.DataFrame, kind: str, size: int, train: bool, crop: int | None = None,
                 pseudo_root: str | Path | None = None, cache_root: str | Path | None = None,
                 data_root: str | Path | None = None, transform: Callable[..., Any] | None = None,
                 seed: int | None = None, use_cache: bool = True, require_labels: bool = True) -> None:
        if kind not in SEG_KINDS:
            raise ValueError(f"kind must be one of {SEG_KINDS}, got {kind!r}")
        self.kind = kind
        self.size = int(size)
        self.train = bool(train)
        self.crop = int(crop) if crop else None
        self.pseudo_root = Path(pseudo_root) if pseudo_root is not None else None
        self.cache_root = Path(cache_root) if cache_root is not None else PROCESSED
        self.data_root = Path(data_root) if data_root is not None else ROOT
        self.use_cache = bool(use_cache)
        d = df.reset_index(drop=True)
        has_col, path_col = f"has_{kind}_mask", f"{kind}_mask_path"
        real = np.zeros(len(d), dtype=bool)
        if has_col in d.columns and path_col in d.columns:
            real = (d[has_col].fillna(False).astype(bool).to_numpy()
                    & (d[path_col].fillna("").astype(str) != "").to_numpy())
        pseudo = np.zeros(len(d), dtype=bool)
        if self.pseudo_root is not None:
            pseudo = np.array([(not r) and (self.pseudo_root / f"{safe_id(i)}.png").exists()
                               for r, i in zip(real, d["image_id"].astype(str))], dtype=bool)
        if require_labels:
            keep = real | pseudo
            if not keep.all():
                log.warning("SegDataset(%s): %d of %d row(s) have neither a %s mask nor a pseudo-label; dropped",
                            kind, int((~keep).sum()), len(d), kind)
            d, real, pseudo = d[keep].reset_index(drop=True), real[keep], pseudo[keep]
            if len(d) == 0:
                raise ValueError(f"SegDataset({kind}): no row has a {kind} mask or a pseudo-label")
        self.df = d
        self.real = real
        self.pseudo = pseudo
        self.image_ids = d["image_id"].astype(str).tolist()
        self.paths = [_abs_path(p, self.data_root) for p in d["path"]]
        self.mask_paths = ([_abs_path(p, self.data_root) for p in d[path_col]] if path_col in d.columns
                           else [""] * len(d))
        self.fov_paths = ([_abs_path(p, self.data_root) for p in d["fov_mask_path"]] if "fov_mask_path" in d.columns
                          else [""] * len(d))
        self.transform = transform if transform is not None else (
            seg_train_aug(self.size, crop=self.crop, seed=seed) if self.train else seg_eval_aug(self.size, seed=seed))

    def __len__(self) -> int:
        return len(self.image_ids)

    def reseed(self, seed: int) -> None:
        """Re-seed the augmentation pipeline (called by :func:`seed_worker`)."""
        _reseed_transform(self.transform, seed)

    def _from_cache(self, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None] | None:
        paths = cached_paths(self.image_ids[i], "seg", self.size, self.cache_root)
        need = [paths["image"], paths["green"], paths["fov"]] + ([paths[self.kind]] if self.real[i] else [])
        if not all(p.exists() for p in need):
            return None
        rgb = _resize_to(read_png(paths["image"]), self.size)
        green = _resize_to(read_png(paths["green"], gray=True), self.size)
        fov = _resize_to(read_png(paths["fov"], gray=True), self.size, nearest=True) > 127
        mask = (_resize_to(read_png(paths[self.kind], gray=True), self.size, nearest=True) > 127
                if self.real[i] else None)
        return rgb, green, fov, mask

    def _on_the_fly(self, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        res = preprocess_image(load_image(self.paths[i]), self.size, vessel=True)
        fov = res.fov
        if self.fov_paths[i]:
            fov = fov & (warp_mask(load_image(self.fov_paths[i]), res.meta, self.size) > 0)
        mask = warp_mask(load_image(self.mask_paths[i]), res.meta, self.size) > 0 if self.real[i] else None
        assert res.green is not None
        return res.image, res.green, fov, mask

    def _pseudo(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        assert self.pseudo_root is not None
        stem = safe_id(self.image_ids[i])
        mask = _resize_to(read_png(self.pseudo_root / f"{stem}.png", gray=True), self.size, nearest=True) > 127
        ig_path = self.pseudo_root / f"{stem}_ignore.png"
        ignore = (_resize_to(read_png(ig_path, gray=True), self.size, nearest=True) > 127 if ig_path.exists()
                  else np.zeros_like(mask))
        return mask, ignore

    def load_sample(self, i: int) -> dict[str, np.ndarray]:
        """Un-augmented preprocessed sample: ``rgb, green, fov, mask, ignore`` (uint8 / bool arrays)."""
        got = self._from_cache(i) if self.use_cache else None
        rgb, green, fov, mask = got if got is not None else self._on_the_fly(i)
        ignore = np.zeros(fov.shape, dtype=bool)
        if mask is None:
            if self.pseudo[i]:
                mask, ignore = self._pseudo(i)
            else:  # require_labels=False and no label: everything ignored
                mask, ignore = np.zeros(fov.shape, dtype=bool), np.ones(fov.shape, dtype=bool)
        return {"rgb": rgb, "green": green, "fov": fov, "mask": mask, "ignore": ignore}

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        s = self.load_sample(i)
        out = self.transform(image=s["rgb"], green=s["green"] if self.kind == "vessel" else None,
                             mask=s["mask"].astype(np.uint8), ignore=s["ignore"].astype(np.uint8),
                             fov=s["fov"].astype(np.uint8))
        rgb = np.ascontiguousarray(out["image"])
        x = normalize_image(rgb)
        if self.kind == "vessel":
            g = np.asarray(out["green"], dtype=np.float32)[None] / 255.0
            x = np.concatenate([x, g], axis=0)
        mask = (np.asarray(out["mask"]) > 0).astype(np.float32)[None]
        fov = (np.asarray(out["fov"]) > 0).astype(np.float32)[None]
        ignore = np.maximum((np.asarray(out["ignore"]) > 0).astype(np.float32)[None], 1.0 - fov)
        return {
            "image": torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
            "mask": torch.from_numpy(mask),
            "ignore": torch.from_numpy(ignore),
            "fov": torch.from_numpy(fov),
            "pseudo": torch.tensor(bool(self.pseudo[i])),
            "index": torch.tensor(int(i), dtype=torch.long),
        }


# ----------------------------------------------------------------------------------------------- unlabelled
class TwoViews:
    """Wrap a transform so it returns two independently augmented views ``[t(x), t(x)]`` (SimCLR)."""

    def __init__(self, transform: Callable[..., Any]) -> None:
        self.transform = transform

    def __call__(self, *args: Any, **kwargs: Any) -> list[Any]:
        return [self.transform(*args, **kwargs), self.transform(*args, **kwargs)]

    def set_random_seed(self, seed: int) -> None:
        _reseed_transform(self.transform, seed)


class UnlabeledImageDataset(Dataset):
    """Preprocessed images without labels, for self-supervised pretraining (CLAUDE.md B5.5 S4).

    Args:
        df: manifest rows (the held-out test dataset must already be excluded by the caller).
        size: preprocessed size (cache ``sev_{size}`` if present).
        transform: ``None`` (-> normalised tensor), an albumentations transform (called as ``t(image=...)``), any
            callable on a uint8 array, or (``pil=True``) on a PIL image (e.g. lightly / torchvision transforms).
            A transform returning a list / tuple (e.g. :class:`TwoViews`, lightly's ``MultiViewTransform``) yields
            several views.
        pil: pass PIL images to ``transform``.

    Items: ``{"image": tensor, "index": i}`` for single-view transforms or ``{"views": [tensor, ...], "index": i}``.
    """

    def __init__(self, df: pd.DataFrame, size: int, transform: Callable[..., Any] | None = None,
                 cache_root: str | Path | None = None, data_root: str | Path | None = None,
                 pil: bool = False, use_cache: bool = True) -> None:
        self.df = df.reset_index(drop=True)
        self.size = int(size)
        self.transform = transform
        self.pil = bool(pil)
        self.cache_root = Path(cache_root) if cache_root is not None else PROCESSED
        self.data_root = Path(data_root) if data_root is not None else ROOT
        self.use_cache = bool(use_cache)
        self.image_ids = self.df["image_id"].astype(str).tolist()
        self.paths = [_abs_path(p, self.data_root) for p in self.df["path"]]

    def __len__(self) -> int:
        return len(self.image_ids)

    def reseed(self, seed: int) -> None:
        _reseed_transform(self.transform, seed)

    def load_preprocessed(self, i: int) -> np.ndarray:
        if self.use_cache:
            p = cached_path(self.image_ids[i], "sev", self.size, self.cache_root)
            if p.exists():
                return _resize_to(read_png(p), self.size)
        return preprocess_image(load_image(self.paths[i]), self.size).image

    def _call(self, img: np.ndarray) -> Any:
        t = self.transform
        assert t is not None
        if self.pil:
            from PIL import Image

            return t(Image.fromarray(img))
        try:
            import albumentations as A

            is_alb = isinstance(t, (A.BaseCompose, A.BasicTransform)) or (
                isinstance(t, TwoViews) and isinstance(t.transform, (A.BaseCompose, A.BasicTransform)))
        except ImportError:  # pragma: no cover
            is_alb = False
        return t(image=img) if is_alb else t(img)

    @staticmethod
    def _to_tensor(v: Any) -> torch.Tensor:
        if isinstance(v, dict):
            v = v["image"]
        if isinstance(v, torch.Tensor):
            return v
        a = np.asarray(v)
        if a.dtype == np.uint8 and a.ndim == 3 and a.shape[2] == 3:
            return to_tensor(np.ascontiguousarray(a))
        return torch.as_tensor(a, dtype=torch.float32)

    def __getitem__(self, i: int) -> dict[str, Any]:
        img = self.load_preprocessed(i)
        if self.transform is None:
            return {"image": to_tensor(img), "index": torch.tensor(int(i), dtype=torch.long)}
        out = self._call(img)
        if isinstance(out, (list, tuple)):
            return {"views": [self._to_tensor(v) for v in out], "index": torch.tensor(int(i), dtype=torch.long)}
        return {"image": self._to_tensor(out), "index": torch.tensor(int(i), dtype=torch.long)}


def collate_views(batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Collate for :class:`UnlabeledImageDataset` multi-view items: ``{"views": [B x C x H x W, ...], "index"}``."""
    n_views = len(batch[0]["views"])
    return {"views": [torch.stack([b["views"][k] for b in batch]) for k in range(n_views)],
            "index": torch.stack([b["index"] for b in batch])}
