"""Unified image manifest (``data/interim/manifest.parquet``), CLAUDE.md B3 and docs/INTERFACES.md section 1.

One row per image. This module defines the schema (:data:`MANIFEST_COLUMNS`), coerces dtypes, validates every rule
of the contract with clear error messages and reads / writes the parquet file (``plus_soft`` is stored as
``list<double>`` with nulls and always comes back as ``list[float]`` or ``None``).
"""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ropnet.config import MANIFEST_PATH

__all__ = [
    "MANIFEST_COLUMNS",
    "STR_COLUMNS",
    "LABEL_COLUMNS",
    "FLOAT_COLUMNS",
    "BOOL_COLUMNS",
    "BABY_DATASETS",
    "ADULT_DATASETS",
    "DATASETS",
    "DATASET_INDEX",
    "DOMAINS",
    "CAMERAS",
    "EYES",
    "LABEL_VALUES",
    "empty_manifest",
    "coerce_types",
    "validate_manifest",
    "load_manifest",
    "save_manifest",
    "parse_extra",
    "extra_field",
    "manifest_counts",
]

#: column -> logical dtype (``str`` columns use pandas' default string dtype, "" for "none").
MANIFEST_COLUMNS: dict[str, str] = {
    "image_id": "str",
    "path": "str",
    "dataset": "str",
    "domain": "str",
    "subset": "str",
    "patient_id": "str",
    "eye": "str",
    "camera": "str",
    "plus_label": "int8",
    "plus_soft": "object",          # list[float] of length 3, or None
    "n_graders": "int8",
    "rop_label": "int8",
    "stage_label": "int8",
    "bleeding_label": "int8",
    "ga_weeks": "float64",
    "bw_grams": "float64",
    "pma_weeks": "float64",
    "has_vessel_mask": "bool",
    "has_disc_mask": "bool",
    "has_ridge_mask": "bool",
    "vessel_mask_path": "str",
    "disc_mask_path": "str",
    "ridge_mask_path": "str",
    "fov_mask_path": "str",
    "md5": "str",
    "extra": "str",                 # JSON object as a string ("" = {})
}
STR_COLUMNS = tuple(k for k, v in MANIFEST_COLUMNS.items() if v == "str")
LABEL_COLUMNS = ("plus_label", "rop_label", "stage_label", "bleeding_label")
INT_COLUMNS = tuple(k for k, v in MANIFEST_COLUMNS.items() if v == "int8")
FLOAT_COLUMNS = tuple(k for k, v in MANIFEST_COLUMNS.items() if v == "float64")
BOOL_COLUMNS = tuple(k for k, v in MANIFEST_COLUMNS.items() if v == "bool")

#: Infant datasets (``macretina`` is OPTIONAL in CLAUDE.md B2; COph100 is never a separate dataset: it would leak).
BABY_DATASETS = ("farfum", "czech", "hvdropdb", "szeh", "macretina")
ADULT_DATASETS = ("drive", "stare", "chase", "hrf", "fives", "aptos")
DATASETS = BABY_DATASETS + ADULT_DATASETS
#: Stable integer index per dataset (used as ``dataset_idx`` by the datasets / samplers).
DATASET_INDEX = {name: i for i, name in enumerate(DATASETS)}
DOMAINS = ("baby", "adult")
CAMERAS = ("retcam3", "retcam_envision", "retcam_shuttle", "phoenix_icon", "neo", "retcam", "unknown")
EYES = ("OD", "OS", "unknown")
LABEL_VALUES: dict[str, tuple[int, ...]] = {
    "plus_label": (-1, 0, 1, 2),
    "rop_label": (-1, 0, 1),
    "stage_label": (-1, 0, 1, 2, 3),
    "bleeding_label": (-1, 0, 1),
}
_MD5 = re.compile(r"^[0-9a-f]{32}$")
_SOFT_TOL = 1e-3


def empty_manifest() -> pd.DataFrame:
    """A 0-row manifest with every column and dtype."""
    return coerce_types(pd.DataFrame({c: [] for c in MANIFEST_COLUMNS}))


# ----------------------------------------------------------------------------------------------- coercion
def _is_missing(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    return v is pd.NA


def _to_soft(v: Any) -> list[float] | None:
    if _is_missing(v):
        return None
    if isinstance(v, str):
        s = v.strip()
        if not s or s.lower() in ("none", "null", "nan"):
            return None
        v = json.loads(s)
        if v is None:
            return None
    arr = np.asarray(v, dtype=np.float64).ravel()
    if arr.size == 0:
        return None
    return [float(x) for x in arr]


_TRUE = {"true", "1", "yes", "y", "t"}
_FALSE = {"false", "0", "no", "n", "f", ""}


def _to_bool(v: Any) -> bool:
    if _is_missing(v):
        return False
    if isinstance(v, str):
        s = v.strip().lower()
        if s in _TRUE:
            return True
        if s in _FALSE:
            return False
        raise ValueError(f"cannot interpret {v!r} as bool")
    return bool(v)


def coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with manifest columns cast to their dtypes (contract order first, unknown columns kept last).

    ``str`` columns: missing -> "" (``extra`` dicts -> JSON strings); label / ``n_graders`` columns: missing -> -1 / 0 then int8; floats: numeric
    with NaN; bools: missing -> False; ``plus_soft``: ``list[float]`` or ``None`` (numpy arrays, tuples and JSON
    strings accepted). Missing contract columns are NOT added (``validate_manifest`` reports them).
    """
    out = df.copy()
    if "extra" in out.columns:  # dicts (adapter rows) are serialised as JSON, never as a Python repr
        out["extra"] = out["extra"].map(
            lambda v: json.dumps(v, sort_keys=True, default=str) if isinstance(v, dict) else v)
    for c in STR_COLUMNS:
        if c in out.columns:
            out[c] = out[c].map(lambda v: "" if _is_missing(v) else str(v)).astype(str)
    for c in INT_COLUMNS:
        if c in out.columns:
            fill = 0 if c == "n_graders" else -1
            num = pd.to_numeric(out[c], errors="raise").astype("float64").fillna(fill)
            if not np.all(np.mod(num.to_numpy(), 1) == 0):
                raise ValueError(f"column {c!r} has non-integer values")
            out[c] = num.astype("int8")
    for c in FLOAT_COLUMNS:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
    for c in BOOL_COLUMNS:
        if c in out.columns:
            out[c] = out[c].map(_to_bool).astype(bool)
    if "plus_soft" in out.columns:
        out["plus_soft"] = pd.Series([_to_soft(v) for v in out["plus_soft"]], index=out.index, dtype=object)
    known = [c for c in MANIFEST_COLUMNS if c in out.columns]
    return out[known + [c for c in out.columns if c not in MANIFEST_COLUMNS]].reset_index(drop=True)


def parse_extra(value: Any) -> dict[str, Any]:
    """Parse an ``extra`` JSON string ("" / None -> ``{}``). Raises ``ValueError`` for non-object JSON."""
    if _is_missing(value) or (isinstance(value, str) and not value.strip()):
        return {}
    if isinstance(value, dict):
        return value
    obj = json.loads(value)
    if not isinstance(obj, dict):
        raise ValueError(f"extra must be a JSON object, got {type(obj).__name__}")
    return obj


def extra_field(df: pd.DataFrame, key: str, default: Any = None) -> pd.Series:
    """Series of ``extra[key]`` per row (``default`` when absent / unparsable)."""
    def get(v: Any) -> Any:
        try:
            return parse_extra(v).get(key, default)
        except (ValueError, TypeError):
            return default

    if "extra" not in df.columns:
        return pd.Series([default] * len(df), index=df.index, dtype=object)
    return pd.Series([get(v) for v in df["extra"]], index=df.index, dtype=object)


# ----------------------------------------------------------------------------------------------- validation
def _examples(ids: pd.Series, n: int = 5) -> str:
    vals = [str(v) for v in ids.head(n)]
    more = "" if len(ids) <= n else f" (+{len(ids) - n} more)"
    return ", ".join(vals) + more


def validate_manifest(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a manifest against docs/INTERFACES.md section 1.

    Checks: all columns present and castable; ``image_id`` unique and non-empty; ``path`` / ``patient_id``
    non-empty; allowed values of ``dataset`` / ``domain`` / ``camera`` / ``eye`` / labels; domain matches the
    dataset; ``plus_soft`` (when present) has 3 non-negative entries summing to 1 and is present exactly when
    ``plus_label != -1``; ``n_graders`` is 0 without a plus label and >= 1 with one; adult rows have every label -1
    and no ``plus_soft``; ``has_*_mask`` agrees with ``*_mask_path``; ``md5`` is "" or 32 lowercase hex chars;
    ``extra`` is "" or a JSON object.

    Returns:
        The coerced DataFrame.

    Raises:
        ValueError: listing every problem found.
    """
    missing = [c for c in MANIFEST_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"manifest is missing required columns: {missing}")
    try:
        m = coerce_types(df)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"manifest has values that cannot be cast to the contract dtypes: {exc}") from exc

    errors: list[str] = []

    def check(bad: pd.Series, msg: str) -> None:
        if bool(bad.any()):
            errors.append(f"{msg}: {int(bad.sum())} row(s), e.g. {_examples(m.loc[bad, 'image_id'])}")

    check(m["image_id"] == "", "empty image_id")
    dup = m["image_id"].duplicated(keep=False) & (m["image_id"] != "")
    if dup.any():
        errors.append(f"duplicate image_id: {_examples(m.loc[dup, 'image_id'].drop_duplicates())}")
    check(m["path"] == "", "empty path")
    check(m["patient_id"].str.strip() == "", "empty patient_id")
    check(~m["dataset"].isin(DATASETS), f"dataset not in {list(DATASETS)}")
    check(~m["domain"].isin(DOMAINS), f"domain not in {list(DOMAINS)}")
    check(~m["camera"].isin(CAMERAS), f"camera not in {list(CAMERAS)}")
    check(~m["eye"].isin(EYES), f"eye not in {list(EYES)}")
    check(m["dataset"].isin(BABY_DATASETS) & (m["domain"] != "baby"), "infant dataset with domain != 'baby'")
    check(m["dataset"].isin(ADULT_DATASETS) & (m["domain"] != "adult"), "adult dataset with domain != 'adult'")
    for col, allowed in LABEL_VALUES.items():
        check(~m[col].isin(allowed), f"{col} not in {list(allowed)}")

    soft_present = m["plus_soft"].map(lambda v: v is not None)
    bad_len = soft_present & m["plus_soft"].map(lambda v: v is not None and len(v) != 3)
    check(bad_len, "plus_soft does not have 3 entries")
    ok_len = soft_present & ~bad_len
    bad_neg = ok_len & m["plus_soft"].map(lambda v: v is not None and len(v) == 3 and
                                          (min(v) < -1e-9 or not all(math.isfinite(x) for x in v)))
    check(bad_neg, "plus_soft has negative or non-finite entries")
    bad_sum = ok_len & m["plus_soft"].map(lambda v: v is not None and len(v) == 3 and
                                          abs(sum(v) - 1.0) > _SOFT_TOL)
    check(bad_sum, "plus_soft does not sum to 1")
    check(soft_present & (m["plus_label"] == -1), "plus_soft given but plus_label is -1 (missing)")
    check(~soft_present & (m["plus_label"] != -1), "plus_label given but plus_soft is None")
    check((m["plus_label"] == -1) & (m["n_graders"] != 0), "n_graders must be 0 when plus_label is -1")
    check((m["plus_label"] != -1) & (m["n_graders"] < 1), "n_graders must be >= 1 when plus_label is given")

    adult = m["domain"] == "adult"
    for col in LABEL_COLUMNS:
        check(adult & (m[col] != -1), f"adult row with {col} != -1 (adults are never ROP negatives)")
    check(adult & soft_present, "adult row with plus_soft")

    for kind in ("vessel", "disc", "ridge"):
        has, p = m[f"has_{kind}_mask"], m[f"{kind}_mask_path"]
        check(has & (p == ""), f"has_{kind}_mask is True but {kind}_mask_path is empty")
        check(~has & (p != ""), f"{kind}_mask_path set but has_{kind}_mask is False")
    check((m["md5"] != "") & ~m["md5"].str.match(_MD5), "md5 is not 32 lowercase hex characters")

    def bad_extra(v: str) -> bool:
        try:
            parse_extra(v)
            return False
        except (ValueError, TypeError):
            return True

    check(m["extra"].map(bad_extra).astype(bool), "extra is not a JSON object string")

    if errors:
        raise ValueError("manifest validation failed:\n  - " + "\n  - ".join(errors))
    return m


# ----------------------------------------------------------------------------------------------- IO
def _arrow_schema(df: pd.DataFrame) -> Any:
    import pyarrow as pa

    types = {"str": pa.string(), "int8": pa.int8(), "float64": pa.float64(), "bool": pa.bool_(),
             "object": pa.list_(pa.float64())}
    fields = [pa.field(c, types[MANIFEST_COLUMNS[c]]) for c in df.columns if c in MANIFEST_COLUMNS]
    others = [c for c in df.columns if c not in MANIFEST_COLUMNS]
    if others:
        fields += list(pa.Schema.from_pandas(df[others], preserve_index=False))
    return pa.schema(fields)


def save_manifest(df: pd.DataFrame, path: str | Path = MANIFEST_PATH, validate: bool = True) -> pd.DataFrame:
    """Coerce (and validate) ``df`` and write it to parquet atomically. Returns the written DataFrame."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    m = validate_manifest(df) if validate else coerce_types(df)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(m, schema=_arrow_schema(m), preserve_index=False)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    pq.write_table(table, tmp)
    os.replace(tmp, path)
    return m


def load_manifest(path: str | Path = MANIFEST_PATH, validate: bool = True) -> pd.DataFrame:
    """Read the manifest parquet, coerce dtypes (``plus_soft`` -> ``list[float]`` / None) and validate."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"manifest not found: {path} (build it with scripts/build_manifest.py)")
    df = pd.read_parquet(path)
    return validate_manifest(df) if validate else coerce_types(df)


def manifest_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Image / patient counts and label availability per dataset and camera (for logging, P1 acceptance)."""
    g = df.groupby(["dataset", "camera"], dropna=False)
    return g.agg(
        images=("image_id", "size"),
        patients=("patient_id", "nunique"),
        plus_labelled=("plus_label", lambda s: int((s >= 0).sum())),
        rop_labelled=("rop_label", lambda s: int((s >= 0).sum())),
        stage_labelled=("stage_label", lambda s: int((s >= 0).sum())),
        vessel_masks=("has_vessel_mask", "sum"),
    ).reset_index()
