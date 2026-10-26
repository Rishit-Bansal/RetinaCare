"""Re-run trained PyTorch models on manifest rows for evaluation (TTA, train-split embeddings, adult/OOD sets).

Serving uses ONNX (ropnet.serve); these helpers use the run's best.pt so evaluation does not depend on export.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from ropnet.config import RUNS


def run_config(run_name: str) -> dict:
    with open(RUNS / run_name / "config.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _find_size(cfg: dict) -> int:
    for path in (("size",), ("data", "size"), ("train", "size"), ("model", "size")):
        node: Any = cfg
        for k in path:
            node = node.get(k) if isinstance(node, dict) else None
        if node:
            return int(node)
    return 448


def load_severity(run_name: str, device: str | None = None) -> tuple[torch.nn.Module, int]:
    from ropnet.models.severity import build_severity

    cfg = run_config(run_name)
    model = build_severity(cfg.get("model", {}), pretrained=False)
    state = torch.load(RUNS / run_name / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"] if "model" in state else state)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    return model.to(dev).eval(), _find_size(cfg)


def predict_rows(run_name: str, df: pd.DataFrame, tta: bool = False, batch: int = 32) -> tuple[pd.DataFrame, np.ndarray]:
    """Severity predictions (+ embeddings) for arbitrary manifest rows; ``tta`` averages logits over a horizontal flip."""
    from ropnet.train.predict import predict_df

    model, size = load_severity(run_name)
    if not tta:
        return predict_df(model, df, size, batch=batch, return_embeddings=True)

    class Flip(torch.nn.Module):
        def __init__(self, m: torch.nn.Module):
            super().__init__()
            self.m = m

        def forward(self, x):
            a, b = self.m(x), self.m(torch.flip(x, dims=[3]))
            return {k: (a[k] + b[k]) / 2 if k in ("plus_logits", "rop_logit", "stage_logits", "embedding") else a[k]
                    for k in a}

    return predict_df(Flip(model).eval(), df, size, batch=batch, return_embeddings=True)


def manifest_rows(image_ids: list[str] | None = None, **filters: Any) -> pd.DataFrame:
    from ropnet.data.manifest import load_manifest
    from ropnet.eval.runs import with_base_split

    m = with_base_split(load_manifest())
    if image_ids is not None:
        m = m[m.image_id.isin(image_ids)]
    for k, v in filters.items():
        m = m[m[k].isin(v if isinstance(v, (list, tuple, set)) else [v])]
    return m.reset_index(drop=True).assign(split=lambda d: d["base_split"])


def checkpoint_exists(run_name: str) -> bool:
    return (Path(RUNS) / run_name / "best.pt").exists()
