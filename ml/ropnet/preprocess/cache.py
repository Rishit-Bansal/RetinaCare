"""Cache of preprocessed images under ``data/processed/{kind}_{size}/`` (CLAUDE.md B4.7, INTERFACES section 2).

Kinds:

* ``sev`` -- ``{stem}.png``: ``PreprocessResult.image`` (RGB) for the severity model.
* ``seg`` -- ``{stem}.png`` (RGB), ``{stem}_g.png`` (CLAHE'd green), ``{stem}_fov.png`` (FOV, 0/255) and, for rows
  that have annotation masks, ``{stem}_vessel.png`` / ``{stem}_disc.png`` / ``{stem}_ridge.png`` warped with the same
  geometry (``warp_mask``). A dataset-provided FOV mask (manifest ``fov_mask_path``, e.g. DRIVE) is intersected
  with the detected FOV.

Every image also gets ``{stem}_meta.json`` (the ``PreprocessResult.meta`` dict). ``{stem}`` is the image_id with
``/`` and ``\\`` replaced by ``__`` (and characters Windows forbids in file names by ``_``).

``build_cache`` is idempotent (existing complete outputs are skipped), writes atomically (temp file + rename, so an
interrupted run never leaves a truncated PNG that would later be skipped) and runs in a ``spawn`` multiprocessing
pool (works on Windows; the worker is a top-level function). It returns -- and stores as ``index.parquet`` in the
cache directory -- one row per image with the cache paths and per-image meta (``fov_found`` etc.).
"""
from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import re
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import pandas as pd

from ropnet.config import PROCESSED, ROOT
from ropnet.preprocess.fov import load_preprocess_config
from ropnet.preprocess.pipeline import load_image, preprocess_image, warp_mask

__all__ = [
    "KINDS",
    "MASK_KINDS",
    "build_cache",
    "cache_dir",
    "cached_path",
    "cached_paths",
    "load_cache_index",
    "read_png",
    "safe_id",
    "write_png",
]

log = logging.getLogger(__name__)

KINDS = ("sev", "seg")
MASK_KINDS = ("vessel", "disc", "ridge")
_FORBIDDEN = re.compile(r'[<>:"|?*\x00-\x1f]')


def safe_id(image_id: str) -> str:
    """File-system-safe stem for an image_id (``farfum/12/a.jpg`` -> ``farfum__12__a.jpg``)."""
    s = str(image_id).replace("\\", "/").replace("/", "__")
    return _FORBIDDEN.sub("_", s)


def cache_dir(kind: str, size: int, root: str | Path | None = None) -> Path:
    """``{root}/{kind}_{size}`` with ``root`` defaulting to ``data/processed``."""
    if kind not in KINDS:
        raise ValueError(f"unknown cache kind {kind!r}; expected one of {KINDS}")
    return Path(root if root is not None else PROCESSED) / f"{kind}_{int(size)}"


def cached_path(image_id: str, kind: str, size: int, root: str | Path | None = None) -> Path:
    """Path of the cached RGB PNG for ``image_id`` (it may not exist yet)."""
    return cache_dir(kind, size, root) / f"{safe_id(image_id)}.png"


def cached_paths(image_id: str, kind: str, size: int, root: str | Path | None = None) -> dict[str, Path]:
    """All cache paths of an image: ``image``, ``meta`` and, for ``seg``, ``green``, ``fov``, ``vessel``,
    ``disc``, ``ridge``."""
    d = cache_dir(kind, size, root)
    stem = safe_id(image_id)
    out = {"image": d / f"{stem}.png", "meta": d / f"{stem}_meta.json"}
    if kind == "seg":
        out["green"] = d / f"{stem}_g.png"
        out["fov"] = d / f"{stem}_fov.png"
        for m in MASK_KINDS:
            out[m] = d / f"{stem}_{m}.png"
    return out


def write_png(path: str | Path, img: np.ndarray, compression: int = 3) -> None:
    """Atomically write an RGB (``HxWx3``) or single-channel uint8 / bool image as PNG (unicode-safe)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    a = img.astype(np.uint8) * 255 if img.dtype == np.bool_ else img
    if a.ndim == 3:
        a = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", a, [cv2.IMWRITE_PNG_COMPRESSION, int(compression)])
    if not ok:  # pragma: no cover
        raise OSError(f"could not encode PNG for {path}")
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    buf.tofile(str(tmp))
    os.replace(tmp, path)


def read_png(path: str | Path, gray: bool = False) -> np.ndarray:
    """Read a cached PNG: RGB uint8 ``HxWx3`` or (``gray=True``) uint8 ``HxW``."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"could not read cached image {path}")
    return img if gray else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _write_json(path: Path, obj: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh)
    os.replace(tmp, path)


def _abs(p: Any, data_root: Path) -> str:
    if p is None or (isinstance(p, float) and np.isnan(p)) or str(p) == "":
        return ""
    q = Path(str(p))
    return str(q if q.is_absolute() else data_root / q)


def _record(task: dict[str, Any], meta: dict[str, Any] | None, status: str, error: str = "") -> dict[str, Any]:
    paths = task["paths"]
    rec: dict[str, Any] = {
        "image_id": task["image_id"],
        "kind": task["kind"],
        "size": task["size"],
        "cache_path": paths["image"],
        "meta_path": paths["meta"],
        "green_path": paths.get("green", "") if task["kind"] == "seg" else "",
        "fov_path": paths.get("fov", "") if task["kind"] == "seg" else "",
    }
    for m in MASK_KINDS:
        rec[f"{m}_mask_cache"] = paths[m] if task["masks"].get(m) else ""
    meta = meta or {}
    bbox = meta.get("bbox", (np.nan,) * 4)
    pad = meta.get("pad", (np.nan,) * 4)
    shape = meta.get("orig_shape", (np.nan, np.nan))
    rec.update({
        "fov_found": bool(meta.get("fov_found", False)),
        "fov_fraction": float(meta.get("fov_fraction", np.nan)),
        "orig_h": shape[0], "orig_w": shape[1],
        "bbox_x0": bbox[0], "bbox_y0": bbox[1], "bbox_x1": bbox[2], "bbox_y1": bbox[3],
        "pad_top": pad[0], "pad_bottom": pad[1], "pad_left": pad[2], "pad_right": pad[3],
        "scale": float(meta.get("scale", np.nan)),
        "status": status,
        "error": error,
    })
    return rec


def _expected_outputs(task: dict[str, Any]) -> list[str]:
    p = task["paths"]
    out = [p["image"], p["meta"]]
    if task["kind"] == "seg":
        out += [p["green"], p["fov"]] + [p[m] for m in MASK_KINDS if task["masks"].get(m)]
    return out


def _cache_one(task: dict[str, Any]) -> dict[str, Any]:
    """Process one image (top-level so it pickles under the Windows ``spawn`` start method)."""
    try:
        if not task["overwrite"] and all(os.path.exists(p) for p in _expected_outputs(task)):
            with open(task["paths"]["meta"], encoding="utf-8") as fh:
                return _record(task, json.load(fh), "skipped")
        paths = task["paths"]
        comp = int(task["png_compression"])
        img = load_image(task["src"])
        res = preprocess_image(img, task["size"], vessel=task["kind"] == "seg")
        meta = dict(res.meta)
        write_png(paths["image"], res.image, comp)
        if task["kind"] == "seg":
            fov = res.fov
            if task["fov_src"]:
                provided = warp_mask(load_image(task["fov_src"]), res.meta, task["size"]) > 0
                fov = fov & provided
                meta["fov_provided"] = True
            write_png(paths["green"], res.green, comp)
            write_png(paths["fov"], fov, comp)
            for m, src in task["masks"].items():
                if src:
                    write_png(paths[m], warp_mask(load_image(src), res.meta, task["size"]), comp)
        _write_json(Path(paths["meta"]), meta)
        return _record(task, meta, "written")
    except Exception as exc:  # noqa: BLE001 - one bad file must not stop the cache build
        return _record(task, None, "error", f"{type(exc).__name__}: {exc}")


def _worker_init() -> None:
    cv2.setNumThreads(1)


def _make_tasks(df: pd.DataFrame, kind: str, size: int, root: Path, data_root: Path,
                overwrite: bool, compression: int) -> list[dict[str, Any]]:
    tasks = []
    has_cols = {m: f"has_{m}_mask" in df.columns and f"{m}_mask_path" in df.columns for m in MASK_KINDS}
    for row in df.to_dict("records"):
        masks: dict[str, str] = {}
        if kind == "seg":
            for m in MASK_KINDS:
                if has_cols[m] and bool(row.get(f"has_{m}_mask")) and str(row.get(f"{m}_mask_path") or ""):
                    masks[m] = _abs(row[f"{m}_mask_path"], data_root)
        paths = {k: str(v) for k, v in cached_paths(row["image_id"], kind, size, root).items()}
        tasks.append({
            "image_id": str(row["image_id"]),
            "src": _abs(row["path"], data_root),
            "fov_src": _abs(row.get("fov_mask_path", ""), data_root) if kind == "seg" else "",
            "masks": masks,
            "paths": paths,
            "kind": kind,
            "size": int(size),
            "overwrite": bool(overwrite),
            "png_compression": compression,
        })
    return tasks


def _iter_progress(it: Iterable[Any], total: int, progress: bool, desc: str) -> Iterable[Any]:
    if not progress:
        return it
    try:
        from tqdm import tqdm

        return tqdm(it, total=total, desc=desc)
    except ImportError:  # pragma: no cover
        return it


def build_cache(df: pd.DataFrame, kind: str, size: int, workers: int | None = None,
                root: str | Path | None = None, data_root: str | Path | None = None,
                overwrite: bool = False, progress: bool = False) -> pd.DataFrame:
    """Preprocess every row of ``df`` (manifest rows: ``image_id``, ``path`` [, mask columns]) into the cache.

    Args:
        df: manifest subset.
        kind: ``"sev"`` or ``"seg"``.
        size: output size.
        workers: processes (default ``os.cpu_count() - 2``); ``<= 1`` runs in-process.
        root: cache root (default ``data/processed``).
        data_root: base for the relative manifest paths (default repo root).
        overwrite: re-create existing outputs.
        progress: show a tqdm bar.

    Returns:
        DataFrame (one row per input row, input order) with ``image_id, kind, size, cache_path, meta_path,
        green_path, fov_path, {vessel,disc,ridge}_mask_cache, fov_found, fov_fraction, orig_h, orig_w, bbox_*,
        pad_*, scale, status ('written' | 'skipped' | 'error'), error``. Also merged into ``index.parquet``.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown cache kind {kind!r}; expected one of {KINDS}")
    missing = {"image_id", "path"} - set(df.columns)
    if missing:
        raise ValueError(f"build_cache: missing columns {sorted(missing)}")
    root_p = Path(root) if root is not None else PROCESSED
    data_root_p = Path(data_root) if data_root is not None else ROOT
    compression = int(load_preprocess_config().get("cache", {}).get("png_compression", 3))
    tasks = _make_tasks(df, kind, size, root_p, data_root_p, overwrite, compression)
    cache_dir(kind, size, root_p).mkdir(parents=True, exist_ok=True)
    if workers is None:
        workers = max(1, (os.cpu_count() or 2) - 2)
    workers = int(min(workers, max(1, len(tasks))))

    if workers <= 1 or len(tasks) <= 1:
        records = [_cache_one(t) for t in _iter_progress(tasks, len(tasks), progress, f"cache {kind}_{size}")]
    else:
        ctx = mp.get_context("spawn")
        chunk = max(1, min(32, len(tasks) // (workers * 4) or 1))
        with ctx.Pool(processes=workers, initializer=_worker_init) as pool:
            records = list(_iter_progress(pool.imap(_cache_one, tasks, chunksize=chunk), len(tasks), progress,
                                          f"cache {kind}_{size}"))
    out = pd.DataFrame.from_records(records) if records else pd.DataFrame(columns=["image_id", "status"])
    n_err = int((out["status"] == "error").sum()) if len(out) else 0
    if n_err:
        log.warning("build_cache(%s, %d): %d of %d images failed, e.g. %s", kind, size, n_err, len(out),
                    out.loc[out["status"] == "error", "error"].iloc[0])
    _merge_index(out, kind, size, root_p)
    return out


def _merge_index(new: pd.DataFrame, kind: str, size: int, root: Path) -> None:
    if not len(new):
        return
    path = cache_dir(kind, size, root) / "index.parquet"
    ok = new[new["status"] != "error"]
    if path.exists():
        try:
            old = pd.read_parquet(path)
            old = old[~old["image_id"].isin(new["image_id"])]
            ok = pd.concat([old, ok], ignore_index=True)
        except Exception:  # noqa: BLE001 - a corrupt index is simply rebuilt
            log.warning("rebuilding corrupt cache index %s", path)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    ok.reset_index(drop=True).to_parquet(tmp, index=False)
    os.replace(tmp, path)


def load_cache_index(kind: str, size: int, root: str | Path | None = None) -> pd.DataFrame:
    """Read ``index.parquet`` of a cache directory (empty DataFrame if the cache was never built)."""
    path = cache_dir(kind, size, root) / "index.parquet"
    if not path.exists():
        return pd.DataFrame(columns=["image_id", "cache_path", "status"])
    return pd.read_parquet(path)
