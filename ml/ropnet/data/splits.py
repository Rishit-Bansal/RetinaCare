"""Patient-level splits, leave-one-dataset-out (LODO) protocol and leakage assertions (CLAUDE.md B3, M1.3).

Base split (``make_base_splits``)
    Within each dataset, *groups* of images are assigned to train / val / test (70 / 15 / 15 by default). A group
    is a patient (``patient_id``), merged with every other patient that shares an identical image file (``md5``),
    so neither a baby nor a duplicated file can cross splits. Groups are stratified on their worst label: the worst
    plus label if any row has one, else the worst stage, else the worst ROP label, else "unlabelled". Inside each
    stratum the groups are shuffled with a generator seeded by ``(seed, dataset, stratum)``, so the split of one
    dataset never changes when another dataset is added. Strata with >= 3 groups always place at least one group
    in val and in test (rare classes, e.g. the 3 Czech plus babies, appear in every part).
    If any row of a dataset carries ``extra.official_split``, the official split is honoured for that whole
    dataset (validation carved out of the official training part when it has none).
    The result (``image_id, split``) is stored in ``data/interim/splits_base.parquet`` and is stable (seed 42).

Experiment split (``experiment_split``)
    Adds a ``split`` column (train / val / test / external) to a manifest copy; every row of a held-out dataset
    becomes ``external``. Rows of other datasets that share a patient or an image file (md5) with a held-out row
    are removed (logged) so the unseen dataset can never leak into training.

Leakage assertions (run at the start of every training script, CLAUDE.md B3)
    ``assert_no_patient_overlap``, ``assert_external_not_in_train``, ``assert_no_duplicate_images``.
    They raise ``AssertionError`` (explicitly, so they also run under ``python -O``).
"""
from __future__ import annotations

import copy
import logging
import zlib
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
import pandas as pd

from ropnet.config import CONFIGS, INTERIM

__all__ = [
    "SPLITS",
    "LODO_TASKS",
    "TASK_LABEL_COLUMNS",
    "BASE_SPLITS_PATH",
    "DEFAULT_SPLITS_CONFIG",
    "load_splits_config",
    "patient_groups",
    "group_strata",
    "make_base_splits",
    "save_base_splits",
    "load_base_splits",
    "experiment_split",
    "lodo_experiments",
    "assert_no_patient_overlap",
    "assert_external_not_in_train",
    "assert_no_duplicate_images",
    "seg_holdout",
    "splits_summary",
]

log = logging.getLogger(__name__)

SPLITS = ("train", "val", "test", "external")

#: Datasets that take turns as the unseen ("external") dataset per task. HVDROPDB is not in plus / stage because
#: its public v3 release has no plus or stage labels (data/DATASETS_FOUND.md); this matches configs/splits.yaml.
LODO_TASKS: dict[str, list[str]] = {
    "plus": ["farfum", "czech"],
    "rop": ["farfum", "czech", "hvdropdb", "szeh"],
    "stage": ["czech", "szeh"],
}
TASK_LABEL_COLUMNS: dict[str, str] = {"plus": "plus_label", "rop": "rop_label", "stage": "stage_label"}
BASE_SPLITS_PATH: Path = INTERIM / "splits_base.parquet"

DEFAULT_SPLITS_CONFIG: dict[str, Any] = {
    "seed": 42,
    "ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
    "base_splits_path": "data/interim/splits_base.parquet",
    "stratify_order": ["plus_label", "stage_label", "rop_label"],
    "official_split_field": "official_split",
    "group_by_md5": True,
    "lodo_tasks": copy.deepcopy(LODO_TASKS),
    "seg_holdout": {"frac": 0.20, "seed": 42, "stratify_col": "camera"},
}

_OFFICIAL_ALIASES = {
    "train": "train", "training": "train", "trn": "train",
    "val": "val", "valid": "val", "validation": "val", "dev": "val",
    "test": "test", "testing": "test", "tst": "test",
}
_HELD_OUT_RANK = {"train": 0, "val": 1, "test": 2}


@lru_cache(maxsize=1)
def _yaml_config() -> dict[str, Any]:
    path = CONFIGS / "splits.yaml"
    cfg = copy.deepcopy(DEFAULT_SPLITS_CONFIG)
    if path.exists():
        import yaml

        with open(path, encoding="utf-8") as fh:
            user = yaml.safe_load(fh) or {}
        for k, v in user.items():
            cfg[k] = {**cfg[k], **v} if isinstance(v, dict) and isinstance(cfg.get(k), dict) else v
    return cfg


def load_splits_config() -> dict[str, Any]:
    """``configs/splits.yaml`` merged over :data:`DEFAULT_SPLITS_CONFIG` (a fresh copy)."""
    return copy.deepcopy(_yaml_config())


# ----------------------------------------------------------------------------------------------- helpers
def _stable_hash(s: str) -> int:
    return zlib.crc32(s.encode("utf-8")) & 0xFFFFFFFF


def _rng(seed: int, *keys: str) -> np.random.Generator:
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, *(_stable_hash(k) for k in keys)])


def _as_list(holdout: str | Sequence[str] | None) -> list[str]:
    if holdout is None:
        return []
    if isinstance(holdout, str):
        return [holdout]
    return [str(h) for h in holdout]


def _official_values(df: pd.DataFrame, field: str) -> pd.Series:
    """Normalised ``extra[field]`` per row (``None`` if absent / unknown)."""
    from ropnet.data.manifest import parse_extra

    def get(v: Any) -> str | None:
        try:
            raw = parse_extra(v).get(field)
        except (ValueError, TypeError):
            return None
        if raw is None:
            return None
        return _OFFICIAL_ALIASES.get(str(raw).strip().lower())

    if "extra" not in df.columns:
        return pd.Series([None] * len(df), index=df.index, dtype=object)
    return pd.Series([get(v) for v in df["extra"]], index=df.index, dtype=object)


def patient_groups(df: pd.DataFrame, group_by_md5: bool = True) -> pd.Series:
    """Group key per row: patients linked by a shared (non-empty) md5 form one group (union-find).

    The key is the lexicographically smallest ``patient_id`` of the group, so it is deterministic.
    """
    pids = df["patient_id"].astype(str).to_numpy()
    uniq = sorted(set(pids))
    parent = {p: p for p in uniq}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if rb < ra:
                ra, rb = rb, ra
            parent[rb] = ra

    if group_by_md5 and "md5" in df.columns:
        md5 = df["md5"].astype(str).to_numpy()
        first: dict[str, str] = {}
        for p, h in zip(pids, md5):
            if not h:
                continue
            if h in first:
                union(first[h], p)
            else:
                first[h] = p
    return pd.Series([find(p) for p in pids], index=df.index, dtype=object)


def group_strata(df: pd.DataFrame, groups: pd.Series, order: Sequence[str] | None = None) -> pd.Series:
    """Stratum per group (indexed by group key): worst plus label, else worst stage, else worst ROP label.

    E.g. ``"plus_label=2"``, ``"stage_label=1"``, ``"rop_label=0"`` or ``"unlabelled"``.
    """
    order = list(order or DEFAULT_SPLITS_CONFIG["stratify_order"])
    tmp = pd.DataFrame({"g": groups.to_numpy()}, index=df.index)
    for col in order:
        tmp[col] = pd.to_numeric(df[col], errors="coerce").fillna(-1).astype(int) if col in df.columns else -1
    worst = tmp.groupby("g", sort=True)[order].max()
    out = pd.Series("unlabelled", index=worst.index, dtype=object)
    done = pd.Series(False, index=worst.index)
    for col in order:
        has = (worst[col] >= 0) & ~done
        out[has] = col + "=" + worst.loc[has, col].astype(str)
        done |= has
    return out


def _allocate(n: int, val_frac: float, test_frac: float) -> tuple[int, int, int]:
    """Number of groups ``(train, val, test)`` for a stratum of ``n`` groups (round half up)."""
    if n <= 0:
        return 0, 0, 0
    if n == 1:
        return 1, 0, 0
    if n == 2:
        return (1, 0, 1) if test_frac > 0 else ((1, 1, 0) if val_frac > 0 else (2, 0, 0))
    n_val = int(np.floor(n * val_frac + 0.5))
    n_test = int(np.floor(n * test_frac + 0.5))
    if val_frac > 0:
        n_val = max(1, n_val)
    if test_frac > 0:
        n_test = max(1, n_test)
    while n_val + n_test > n - 1:  # keep at least one training group
        if n_val >= n_test and n_val > 0:
            n_val -= 1
        else:
            n_test -= 1
    return n - n_val - n_test, n_val, n_test


def _stratified_assign(group_keys: Sequence[str], strata: pd.Series, val_frac: float, test_frac: float,
                       seed: int, dataset: str) -> dict[str, str]:
    """Assign each group to train / val / test, stratified, deterministic."""
    out: dict[str, str] = {}
    keys = pd.Series(sorted(set(group_keys)), dtype=object)
    by_stratum = strata.reindex(keys.to_numpy()).fillna("unlabelled")
    for stratum in sorted(set(by_stratum.tolist())):
        members = sorted(by_stratum.index[by_stratum == stratum].tolist())
        perm = _rng(seed, dataset, stratum).permutation(len(members))
        n_train, n_val, n_test = _allocate(len(members), val_frac, test_frac)
        for rank, j in enumerate(perm):
            g = members[j]
            out[g] = "test" if rank < n_test else ("val" if rank < n_test + n_val else "train")
    return out


def _normalise_ratios(ratios: Sequence[float] | dict[str, float]) -> tuple[float, float, float]:
    if isinstance(ratios, dict):
        r = (float(ratios.get("train", 0)), float(ratios.get("val", 0)), float(ratios.get("test", 0)))
    else:
        r = tuple(float(x) for x in ratios)  # type: ignore[assignment]
    if len(r) != 3 or min(r) < 0 or sum(r) <= 0:
        raise ValueError(f"ratios must be three non-negative numbers (train, val, test), got {ratios}")
    s = sum(r)
    return r[0] / s, r[1] / s, r[2] / s


# ----------------------------------------------------------------------------------------------- base split
def make_base_splits(df: pd.DataFrame, ratios: Sequence[float] | dict[str, float] = (0.70, 0.15, 0.15),
                     seed: int = 42, group_by_md5: bool | None = None,
                     stratify_order: Sequence[str] | None = None) -> pd.DataFrame:
    """Patient-level stratified 70/15/15 split within each dataset (see module docstring).

    Args:
        df: manifest (needs ``image_id, dataset, patient_id``; uses ``md5``, label columns and ``extra``).
        ratios: ``(train, val, test)`` fractions of *groups* per stratum.
        seed: base seed (42).
        group_by_md5: merge patients sharing an image file (default from ``configs/splits.yaml``: True).
        stratify_order: label columns used for the stratum, in priority order.

    Returns:
        DataFrame ``[image_id, split]`` in the row order of ``df``.
    """
    for col in ("image_id", "dataset", "patient_id"):
        if col not in df.columns:
            raise ValueError(f"make_base_splits: missing column {col!r}")
    if df["image_id"].duplicated().any():
        raise ValueError("make_base_splits: image_id must be unique")
    cfg = _yaml_config()
    if group_by_md5 is None:
        group_by_md5 = bool(cfg.get("group_by_md5", True))
    order = list(stratify_order or cfg.get("stratify_order") or DEFAULT_SPLITS_CONFIG["stratify_order"])
    field = str(cfg.get("official_split_field", "official_split"))
    _, val_frac, test_frac = _normalise_ratios(ratios)

    split = pd.Series("", index=df.index, dtype=object)
    for dataset in sorted(df["dataset"].astype(str).unique()):
        sub = df[df["dataset"].astype(str) == dataset]
        groups = patient_groups(sub, group_by_md5)
        strata = group_strata(sub, groups, order)
        official = _official_values(sub, field)
        if official.notna().any():
            assign = _official_assign(groups, official, strata, val_frac, test_frac, seed, dataset)
        else:
            assign = _stratified_assign(groups.tolist(), strata, val_frac, test_frac, seed, dataset)
        split.loc[sub.index] = groups.map(assign).to_numpy()
    if (split == "").any():  # pragma: no cover - every group is assigned above
        raise RuntimeError("make_base_splits: unassigned rows")
    return pd.DataFrame({"image_id": df["image_id"].astype(str).to_numpy(), "split": split.to_numpy()})


def _official_assign(groups: pd.Series, official: pd.Series, strata: pd.Series, val_frac: float,
                     test_frac: float, seed: int, dataset: str) -> dict[str, str]:
    """Honour ``extra.official_split``; a group spanning parts goes to the most held-out part."""
    tmp = pd.DataFrame({"g": groups.to_numpy(), "o": official.to_numpy()})
    assign: dict[str, str] = {}
    for g, vals in tmp.groupby("g", sort=True)["o"]:
        parts = [v for v in vals if v is not None]
        if parts:
            assign[g] = max(parts, key=lambda v: _HELD_OUT_RANK[v])
    crossing = sum(1 for _, vals in tmp.groupby("g")["o"] if len({v for v in vals if v is not None}) > 1)
    if crossing:
        log.warning("%s: %d patient group(s) span several official split parts; moved to the most held-out part",
                    dataset, crossing)
    unassigned = sorted(set(tmp["g"]) - set(assign))
    if unassigned:  # rows without an official value: stratified among themselves
        log.warning("%s: %d group(s) without extra.official_split; split with the project ratios",
                    dataset, len(unassigned))
        assign.update(_stratified_assign(unassigned, strata, val_frac, test_frac, seed, dataset + "/rest"))
    if "val" not in {v for g, v in assign.items() if g not in unassigned}:
        train_groups = sorted(g for g, v in assign.items() if v == "train" and g not in unassigned)
        carve = val_frac / max(val_frac + (1.0 - val_frac - test_frac), 1e-9)
        sub_assign = _stratified_assign(train_groups, strata, carve, 0.0, seed, dataset + "/official-val")
        assign.update({g: v for g, v in sub_assign.items()})
    return assign


def save_base_splits(splits: pd.DataFrame, path: str | Path | None = None) -> Path:
    """Write ``[image_id, split]`` to ``data/interim/splits_base.parquet`` (or ``path``)."""
    _check_split_frame(splits)
    p = Path(path) if path is not None else BASE_SPLITS_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    splits[["image_id", "split"]].astype(str).to_parquet(p, index=False)
    return p


def load_base_splits(path: str | Path | None = None) -> pd.DataFrame:
    """Read the stored base split (``FileNotFoundError`` if it was never built)."""
    p = Path(path) if path is not None else BASE_SPLITS_PATH
    if not p.exists():
        raise FileNotFoundError(f"base splits not found: {p} (build them with scripts/build_manifest.py)")
    out = pd.read_parquet(p)
    _check_split_frame(out)
    return out[["image_id", "split"]].astype(str)


def _check_split_frame(splits: pd.DataFrame) -> None:
    missing = {"image_id", "split"} - set(splits.columns)
    if missing:
        raise ValueError(f"split frame is missing columns {sorted(missing)}")
    bad = ~splits["split"].isin(["train", "val", "test"])
    if bad.any():
        raise ValueError(f"base split values must be train/val/test, got {sorted(splits.loc[bad, 'split'].unique())}")
    if splits["image_id"].duplicated().any():
        raise ValueError("split frame has duplicate image_id")


# ----------------------------------------------------------------------------------------------- experiments
def experiment_split(df: pd.DataFrame, base_splits: pd.DataFrame, holdout: str | Sequence[str] | None = None,
                     drop_leaking: bool = True) -> pd.DataFrame:
    """Manifest copy with a ``split`` column for one experiment.

    Args:
        df: manifest (or a subset of it).
        base_splits: ``[image_id, split]`` from :func:`make_base_splits` / :func:`load_base_splits`.
        holdout: dataset name(s) held out as the unseen ``external`` set (None = in-domain experiment).
        drop_leaking: remove rows of other datasets that share a ``patient_id`` or ``md5`` with a held-out row
            (logged; ``result.attrs["dropped_leaking"]`` holds their image_ids).

    Raises:
        ValueError: a row has no base split (the manifest changed: rebuild the splits) or a held-out dataset has
            no rows in ``df``.
    """
    held = _as_list(holdout)
    present = set(df["dataset"].astype(str))
    unknown = [h for h in held if h not in present]
    if unknown:
        raise ValueError(f"held-out dataset(s) {unknown} have no rows (present: {sorted(present)})")
    lookup = dict(zip(base_splits["image_id"].astype(str), base_splits["split"].astype(str)))
    out = df.copy()
    out["split"] = out["image_id"].astype(str).map(lookup)
    missing = out["split"].isna()
    if missing.any():
        ex = ", ".join(out.loc[missing, "image_id"].astype(str).head(5))
        raise ValueError(f"{int(missing.sum())} row(s) have no base split (e.g. {ex}); rebuild splits_base.parquet")
    is_held = out["dataset"].astype(str).isin(held)
    out.loc[is_held, "split"] = "external"
    dropped: list[str] = []
    if held and drop_leaking:
        held_pids = set(out.loc[is_held, "patient_id"].astype(str))
        held_md5 = set(out.loc[is_held, "md5"].astype(str)) - {""} if "md5" in out.columns else set()
        leak = ~is_held & out["patient_id"].astype(str).isin(held_pids)
        if held_md5:
            leak |= ~is_held & out["md5"].astype(str).isin(held_md5)
        if leak.any():
            dropped = out.loc[leak, "image_id"].astype(str).tolist()
            log.warning("experiment_split(holdout=%s): dropped %d row(s) sharing a patient or image file with the "
                        "held-out data, e.g. %s", held, len(dropped), dropped[:3])
            out = out[~leak]
    out = out.reset_index(drop=True)
    out.attrs["holdout"] = held
    out.attrs["dropped_leaking"] = dropped
    return out


def lodo_experiments(df: pd.DataFrame, base_splits: pd.DataFrame, task: str,
                     check: bool = True) -> Iterator[tuple[str, pd.DataFrame]]:
    """Yield ``(holdout, experiment_df)`` for every LODO fold of ``task`` whose held-out dataset is present.

    The frames keep every row (filter on the task's label column for training); with ``check`` the leakage
    assertions are run on each fold.
    """
    if task not in LODO_TASKS:
        raise ValueError(f"unknown task {task!r}; expected one of {sorted(LODO_TASKS)}")
    present = set(df["dataset"].astype(str))
    for h in LODO_TASKS[task]:
        if h not in present:
            log.warning("LODO %s: dataset %s not in the manifest, fold skipped", task, h)
            continue
        e = experiment_split(df, base_splits, holdout=h)
        if check:
            assert_no_patient_overlap(e)
            assert_external_not_in_train(e, h)
        yield h, e


# ----------------------------------------------------------------------------------------------- assertions
def _fail(msg: str) -> None:
    raise AssertionError(msg)


def assert_no_patient_overlap(df: pd.DataFrame, split_col: str = "split") -> None:
    """No ``patient_id`` appears in more than one of train / val / test / external."""
    if split_col not in df.columns:
        _fail(f"assert_no_patient_overlap: no {split_col!r} column")
    sub = df[df[split_col].isin(SPLITS)]
    n = sub.groupby(sub["patient_id"].astype(str))[split_col].nunique()
    bad = n[n > 1]
    if len(bad):
        ex = []
        for pid in bad.index[:5]:
            parts = sorted(sub.loc[sub["patient_id"].astype(str) == pid, split_col].unique())
            ex.append(f"{pid} in {parts}")
        _fail(f"patient leakage: {len(bad)} patient(s) appear in several splits, e.g. " + "; ".join(ex))


def assert_external_not_in_train(df: pd.DataFrame, holdout: str | Sequence[str] | None,
                                 split_col: str = "split") -> None:
    """The held-out dataset(s) never reach train / val.

    Checks: every row of a held-out dataset is ``external``; no train / val row shares a ``patient_id`` or a
    (non-empty) ``md5`` with an external row of the held-out dataset(s).
    """
    held = _as_list(holdout)
    if not held:
        return
    if split_col not in df.columns:
        _fail(f"assert_external_not_in_train: no {split_col!r} column")
    is_held = df["dataset"].astype(str).isin(held)
    wrong = is_held & (df[split_col] != "external")
    if wrong.any():
        ex = df.loc[wrong, "image_id"].astype(str).head(5).tolist()
        _fail(f"held-out dataset rows outside 'external': {int(wrong.sum())} row(s), e.g. {ex}")
    trainval = df[split_col].isin(["train", "val"])
    held_pids = set(df.loc[is_held, "patient_id"].astype(str))
    pid_leak = trainval & df["patient_id"].astype(str).isin(held_pids)
    if pid_leak.any():
        ex = df.loc[pid_leak, "image_id"].astype(str).head(5).tolist()
        _fail(f"held-out patient(s) in train/val: {int(pid_leak.sum())} row(s), e.g. {ex}")
    if "md5" in df.columns:
        held_md5 = set(df.loc[is_held, "md5"].astype(str)) - {""}
        md5_leak = trainval & df["md5"].astype(str).isin(held_md5)
        if md5_leak.any():
            ex = df.loc[md5_leak, "image_id"].astype(str).head(5).tolist()
            _fail(f"held-out image file(s) (md5) in train/val: {int(md5_leak.sum())} row(s), e.g. {ex}")


def assert_no_duplicate_images(df: pd.DataFrame, split_col: str = "split", strict: bool = False) -> None:
    """No identical image file (``md5``) is in train and in val / test / external.

    With ``strict=True`` an md5 may not appear in any two different splits.
    """
    if split_col not in df.columns:
        _fail(f"assert_no_duplicate_images: no {split_col!r} column")
    if "md5" not in df.columns:
        _fail("assert_no_duplicate_images: no 'md5' column")
    sub = df[(df["md5"].astype(str) != "") & df[split_col].isin(SPLITS)]
    if strict:
        n = sub.groupby(sub["md5"].astype(str))[split_col].nunique()
        bad = n[n > 1].index.tolist()
    else:
        train_md5 = set(sub.loc[sub[split_col] == "train", "md5"].astype(str))
        other_md5 = set(sub.loc[sub[split_col] != "train", "md5"].astype(str))
        bad = sorted(train_md5 & other_md5)
    if bad:
        ex = sub[sub["md5"].astype(str).isin(bad[:3])][["image_id", split_col]].astype(str)
        _fail(f"duplicate image files across splits: {len(bad)} md5(s), e.g. "
              + "; ".join(f"{a} ({b})" for a, b in ex.itertuples(index=False)))


# ----------------------------------------------------------------------------------------------- segmentation
def seg_holdout(df_subset: pd.DataFrame, frac: float = 0.2, seed: int = 42,
                stratify_col: str | None = "camera") -> pd.DataFrame:
    """Hold out ``frac`` of the patient groups of a segmentation subset (e.g. HVDROPDB vessel masks) as its test set.

    Patient-level (md5-grouped), stratified on ``stratify_col`` (the majority value of each group; default camera,
    so RetCam and Neo are both represented), deterministic.

    Returns:
        A copy of ``df_subset`` with a ``split`` column (``"train"`` / ``"test"``).
    """
    if not 0.0 < frac < 1.0:
        raise ValueError("frac must be in (0, 1)")
    out = df_subset.copy()
    if len(out) == 0:
        out["split"] = pd.Series(dtype=object)
        return out
    groups = patient_groups(out, True)
    if stratify_col and stratify_col in out.columns:
        tmp = pd.DataFrame({"g": groups.to_numpy(), "s": out[stratify_col].astype(str).to_numpy()})
        strata = tmp.groupby("g", sort=True)["s"].agg(lambda s: s.value_counts().sort_index().idxmax())
    else:
        strata = pd.Series("all", index=sorted(set(groups)), dtype=object)
    assign: dict[str, str] = {}
    for stratum in sorted(set(strata.tolist())):
        members = sorted(strata.index[strata == stratum].tolist())
        n = len(members)
        n_test = int(np.floor(n * frac + 0.5))
        if n >= 2:
            n_test = min(max(1, n_test), n - 1)
        else:
            n_test = 0
        perm = _rng(seed, "seg", str(stratum)).permutation(n)
        for rank, j in enumerate(perm):
            assign[members[j]] = "test" if rank < n_test else "train"
    out["split"] = groups.map(assign).to_numpy()
    return out


def splits_summary(df: pd.DataFrame, split_col: str = "split",
                   label_cols: Iterable[str] = ("plus_label", "rop_label", "stage_label")) -> pd.DataFrame:
    """Images / patients / labelled rows per dataset and split (for logs and reports)."""
    agg: dict[str, Any] = {"images": ("image_id", "size"), "patients": ("patient_id", "nunique")}
    for c in label_cols:
        if c in df.columns:
            agg[c.replace("_label", "_labelled")] = (c, lambda s: int((s >= 0).sum()))
    return df.groupby(["dataset", split_col], sort=True).agg(**agg).reset_index()
