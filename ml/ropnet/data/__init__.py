"""Data layer: manifest schema (``manifest``), patient-level splits and LODO (``splits``), torch datasets
(``datasets``) and balanced samplers (``samplers``). Dataset adapters live in ``ropnet.data.adapters``.

Only the pandas-based modules are imported eagerly; ``datasets`` and ``samplers`` (torch, albumentations) are
loaded on first attribute access so the adapters and scripts that only need the manifest stay light.
"""
from __future__ import annotations

import importlib
from typing import Any

from ropnet.data import manifest, splits
from ropnet.data.manifest import (
    MANIFEST_COLUMNS,
    coerce_types,
    empty_manifest,
    load_manifest,
    save_manifest,
    validate_manifest,
)
from ropnet.data.splits import (
    LODO_TASKS,
    assert_external_not_in_train,
    assert_no_duplicate_images,
    assert_no_patient_overlap,
    experiment_split,
    make_base_splits,
)

_LAZY = {
    "datasets": "ropnet.data.datasets",
    "samplers": "ropnet.data.samplers",
    "SeverityDataset": "ropnet.data.datasets",
    "SegDataset": "ropnet.data.datasets",
    "UnlabeledImageDataset": "ropnet.data.datasets",
    "balanced_weights": "ropnet.data.samplers",
    "make_sampler": "ropnet.data.samplers",
}

__all__ = [
    "LODO_TASKS",
    "MANIFEST_COLUMNS",
    "SegDataset",
    "SeverityDataset",
    "UnlabeledImageDataset",
    "assert_external_not_in_train",
    "assert_no_duplicate_images",
    "assert_no_patient_overlap",
    "balanced_weights",
    "coerce_types",
    "datasets",
    "empty_manifest",
    "experiment_split",
    "load_manifest",
    "make_base_splits",
    "make_sampler",
    "manifest",
    "samplers",
    "save_manifest",
    "splits",
    "validate_manifest",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        module = importlib.import_module(_LAZY[name])
        return module if module.__name__.endswith(name) else getattr(module, name)
    raise AttributeError(f"module 'ropnet.data' has no attribute {name!r}")
