"""Bleeding (retinal haemorrhage) probe on frozen severity embeddings (CLAUDE.md B5.6 "Bleeding").

- :class:`BleedingProbe`: a small MLP ``256 -> 64 -> 1`` (ReLU) trained with torch (CPU is enough) on standardised
  embeddings, with class weighting (``pos_weight = n_neg / n_pos``) and early stopping on the weighted validation
  loss of a **patient-grouped** (and, when possible, stratified) validation split. Serving uses a pure-numpy
  forward pass (:meth:`BleedingProbe.predict_proba`), so torch is not needed at serve time.
- :func:`decide_bleeding_availability`: the "fewer than about 50 positive babies -> fold into the OOD flag" rule.
  The Czech set has 35 babies with haemorrhage, so the probe is **exploratory only** there and ``bleeding.json`` is
  written with ``available: false``.

``bleeding.json``: ``{"available": bool, "reason": str, "n_pos_babies": int, ...}`` plus, when a probe was trained,
``{"in_dim", "hidden", "input_mean", "input_std", "W1", "b1", "W2", "b2", "history"}``.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ropnet.eval.metrics import auc as _auc

__all__ = ["DEFAULT_MIN_POSITIVE_BABIES", "BleedingProbe", "decide_bleeding_availability", "grouped_split",
           "load_bleeding", "save_unavailable"]

DEFAULT_MIN_POSITIVE_BABIES = 50


# ----------------------------------------------------------------------------------------------- availability
def decide_bleeding_availability(df: pd.DataFrame, min_positive_babies: int = DEFAULT_MIN_POSITIVE_BABIES,
                                 label_col: str = "bleeding_label",
                                 patient_col: str = "patient_id") -> tuple[bool, str, int]:
    """Apply the B5.6 rule: a bleeding probe is offered only with at least ``min_positive_babies`` positive babies.

    Args:
        df: rows with ``label_col`` (1 haemorrhage, 0 none, -1 missing) and ``patient_col``.

    Returns:
        ``(available, reason, n_pos_babies)`` where ``n_pos_babies`` is the number of distinct patients with at
        least one image labelled 1.
    """
    if label_col not in df.columns or patient_col not in df.columns:
        n = 0
    else:
        lab = pd.to_numeric(df[label_col], errors="coerce")
        n = int(df.loc[lab == 1, patient_col].astype(str).nunique())
    if n >= int(min_positive_babies):
        return True, (f"{n} babies with haemorrhage labels (at least {min_positive_babies}); "
                      "bleeding probe trained on frozen embeddings."), n
    return False, (f"Only {n} babies with haemorrhage labels (fewer than {min_positive_babies}); the bleeding probe "
                   "is exploratory only and possible bleeding is folded into the unusual-image (OOD) flag."), n


# ----------------------------------------------------------------------------------------------- split
def grouped_split(labels: np.ndarray, groups: np.ndarray, val_frac: float = 0.2,
                  seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Patient-grouped train/validation split (no patient in both), stratified when both classes allow it.

    Returns boolean masks ``(train, val)``.
    """
    from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

    n = len(labels)
    idx = np.arange(n)
    n_splits = max(2, int(round(1.0 / max(min(val_frac, 0.5), 1e-3))))
    n_groups_pos = len(np.unique(groups[labels == 1]))
    n_groups_neg = len(np.unique(groups[labels == 0]))
    tr_idx = va_idx = None
    if min(n_groups_pos, n_groups_neg) >= n_splits:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for tr, va in sgkf.split(idx, labels, groups):
            if len(np.unique(labels[va])) == 2 and len(np.unique(labels[tr])) == 2:
                tr_idx, va_idx = tr, va
                break
    if tr_idx is None:
        gss = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
        tr_idx, va_idx = next(gss.split(idx, labels, groups))
    train = np.zeros(n, dtype=bool)
    val = np.zeros(n, dtype=bool)
    train[tr_idx] = True
    val[va_idx] = True
    return train, val


# ----------------------------------------------------------------------------------------------- probe
def _sigmoid(z: np.ndarray) -> np.ndarray:
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1.0 + np.exp(-np.abs(z))))


class BleedingProbe:
    """MLP ``in_dim -> hidden -> 1`` on standardised frozen embeddings; numpy forward for serving."""

    def __init__(self, in_dim: int = 256, hidden: int = 64, lr: float = 1e-3, weight_decay: float = 1e-4,
                 max_epochs: int = 300, patience: int = 25, batch_size: int = 64, val_frac: float = 0.2,
                 seed: int = 42) -> None:
        self.in_dim = int(in_dim)
        self.hidden = int(hidden)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.batch_size = int(batch_size)
        self.val_frac = float(val_frac)
        self.seed = int(seed)
        self.input_mean: np.ndarray | None = None
        self.input_std: np.ndarray | None = None
        self.W1: np.ndarray | None = None  # [hidden, in_dim]
        self.b1: np.ndarray | None = None  # [hidden]
        self.W2: np.ndarray | None = None  # [1, hidden]
        self.b2: np.ndarray | None = None  # [1]
        self.history: dict[str, Any] = {}

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], in_dim: int = 256) -> "BleedingProbe":
        keys = ("hidden", "lr", "weight_decay", "max_epochs", "patience", "batch_size", "val_frac", "seed")
        return cls(in_dim=in_dim, **{k: cfg[k] for k in keys if k in cfg})

    @property
    def fitted(self) -> bool:
        return self.W1 is not None

    # ------------------------------------------------------------------------------------------- training
    def fit(self, emb: Any, labels: Any, groups: Any | None = None,
            val_mask: np.ndarray | None = None) -> "BleedingProbe":
        """Train with class weighting and early stopping on a patient-grouped validation split.

        Args:
            emb: ``[N, in_dim]`` frozen embeddings.
            labels: ``[N]`` 0/1 (rows with other values are dropped).
            groups: ``[N]`` patient ids for the grouped split (``None`` = each row its own patient).
            val_mask: optional explicit validation mask (overrides the grouped split).
        """
        import torch
        from torch import nn

        x = np.asarray(emb, dtype=np.float32)
        y = np.asarray(labels, dtype=np.float64)
        keep = (y == 0) | (y == 1)
        g = np.arange(len(y)).astype(str) if groups is None else np.asarray(groups).astype(str)
        x, y, g = x[keep], y[keep].astype(np.int64), g[keep]
        if x.ndim != 2 or x.shape[1] != self.in_dim:
            raise ValueError(f"fit expects [N, {self.in_dim}] embeddings, got {x.shape}")
        if len(np.unique(y)) < 2:
            raise ValueError("fit needs both positive and negative examples")
        if val_mask is not None:
            va = np.asarray(val_mask, dtype=bool)[keep]
            tr = ~va
        else:
            tr, va = grouped_split(y, g, self.val_frac, self.seed)

        self.input_mean = x[tr].mean(axis=0)
        self.input_std = x[tr].std(axis=0) + 1e-6
        xs = (x - self.input_mean) / self.input_std

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        model = nn.Sequential(nn.Linear(self.in_dim, self.hidden), nn.ReLU(), nn.Linear(self.hidden, 1))
        n_pos, n_neg = int((y[tr] == 1).sum()), int((y[tr] == 0).sum())
        pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        xt, yt = torch.from_numpy(xs[tr]), torch.from_numpy(y[tr].astype(np.float32))
        xv, yv = torch.from_numpy(xs[va]), torch.from_numpy(y[va].astype(np.float32))

        best_loss, best_state, best_epoch, bad = float("inf"), copy.deepcopy(model.state_dict()), 0, 0
        losses: list[float] = []
        for epoch in range(self.max_epochs):
            model.train()
            order = rng.permutation(len(xt))
            for s in range(0, len(order), self.batch_size):
                b = torch.from_numpy(order[s:s + self.batch_size])
                opt.zero_grad()
                loss = loss_fn(model(xt[b]).squeeze(1), yt[b])
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                vloss = float(loss_fn(model(xv).squeeze(1), yv)) if len(xv) else float(loss.detach())
            losses.append(vloss)
            if vloss < best_loss - 1e-6:
                best_loss, best_state, best_epoch, bad = vloss, copy.deepcopy(model.state_dict()), epoch, 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        model.load_state_dict(best_state)
        self.W1 = model[0].weight.detach().numpy().astype(np.float64)
        self.b1 = model[0].bias.detach().numpy().astype(np.float64)
        self.W2 = model[2].weight.detach().numpy().astype(np.float64)
        self.b2 = model[2].bias.detach().numpy().astype(np.float64)
        p_val = self.predict_proba(x[va]) if va.any() else np.array([])
        self.history = {
            "best_epoch": int(best_epoch),
            "epochs_run": len(losses),
            "best_val_loss": float(best_loss),
            "val_auc": _auc(y[va], p_val) if va.any() else float("nan"),
            "n_train": int(tr.sum()),
            "n_val": int(va.sum()),
            "n_pos_train": n_pos,
            "n_pos_val": int((y[va] == 1).sum()),
            "n_patients_train": int(len(np.unique(g[tr]))),
            "n_patients_val": int(len(np.unique(g[va]))),
            "pos_weight": float(pos_weight.item()),
            "val_loss_curve": losses,
        }
        return self

    # ------------------------------------------------------------------------------------------- inference
    def _check(self) -> None:
        if not self.fitted:
            raise RuntimeError("BleedingProbe is not fitted")

    def logits(self, emb: Any) -> np.ndarray:
        """``[N]`` logits with the pure-numpy forward pass."""
        self._check()
        assert self.W1 is not None and self.b1 is not None and self.W2 is not None and self.b2 is not None
        x = np.asarray(emb, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        xs = (x - self.input_mean) / self.input_std
        h = np.maximum(xs @ self.W1.T + self.b1, 0.0)
        return (h @ self.W2.T + self.b2)[:, 0]

    def predict_proba(self, emb: Any) -> np.ndarray:
        """``[N]`` probability of haemorrhage (numpy only; torch not required)."""
        return _sigmoid(self.logits(emb))

    def torch_forward(self, emb: Any) -> np.ndarray:
        """Reference torch forward pass with the same weights (tests: numpy forward == torch forward)."""
        import torch
        from torch import nn

        self._check()
        model = nn.Sequential(nn.Linear(self.in_dim, self.hidden), nn.ReLU(), nn.Linear(self.hidden, 1)).double()
        with torch.no_grad():
            model[0].weight.copy_(torch.from_numpy(self.W1))
            model[0].bias.copy_(torch.from_numpy(self.b1))
            model[2].weight.copy_(torch.from_numpy(self.W2))
            model[2].bias.copy_(torch.from_numpy(self.b2))
            x = np.asarray(emb, dtype=np.float64)
            xs = torch.from_numpy((x - self.input_mean) / self.input_std)
            return torch.sigmoid(model(xs)[:, 0]).numpy()

    # ------------------------------------------------------------------------------------------- files
    def to_dict(self, available: bool = True, reason: str = "", **meta: Any) -> dict[str, Any]:
        self._check()
        assert self.W1 is not None and self.b1 is not None and self.W2 is not None and self.b2 is not None
        from ropnet.eval.metrics import json_safe

        return json_safe({
            "available": bool(available),
            "reason": reason,
            **meta,
            "model": "mlp",
            "in_dim": self.in_dim,
            "hidden": self.hidden,
            "input_mean": self.input_mean,
            "input_std": self.input_std,
            "W1": self.W1,
            "b1": self.b1,
            "W2": self.W2,
            "b2": self.b2,
            "history": self.history,
        })

    def save(self, path: str | Path, available: bool = True, reason: str = "", **meta: Any) -> None:
        """Write ``bleeding.json`` (weights + availability flag)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(available, reason, **meta), fh)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BleedingProbe":
        if "W1" not in data:
            raise ValueError("bleeding.json has no probe weights (available: false)")
        obj = cls(in_dim=int(data["in_dim"]), hidden=int(data["hidden"]))
        obj.input_mean = np.asarray(data["input_mean"], dtype=np.float64)
        obj.input_std = np.asarray(data["input_std"], dtype=np.float64)
        obj.W1 = np.asarray(data["W1"], dtype=np.float64)
        obj.b1 = np.asarray(data["b1"], dtype=np.float64)
        obj.W2 = np.asarray(data["W2"], dtype=np.float64)
        obj.b2 = np.asarray(data["b2"], dtype=np.float64)
        if obj.W1.shape != (obj.hidden, obj.in_dim) or obj.W2.shape != (1, obj.hidden):
            raise ValueError("bleeding.json: inconsistent weight shapes")
        obj.history = dict(data.get("history", {}))
        return obj

    @classmethod
    def load(cls, path: str | Path) -> "BleedingProbe":
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


def save_unavailable(path: str | Path, reason: str, n_pos_babies: int, **meta: Any) -> None:
    """Write ``bleeding.json`` with ``available: false`` (no weights): bleeding folded into the OOD flag."""
    from ropnet.eval.metrics import json_safe

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(json_safe({"available": False, "reason": reason, "n_pos_babies": int(n_pos_babies),
                             "folded_into": "ood", **meta}), fh, indent=2)


def load_bleeding(path: str | Path) -> dict[str, Any]:
    """Serving helper: ``{"available": bool, "reason": str, "probe": BleedingProbe | None}``.

    A missing file -> ``available: false`` with reason "bleeding probe not trained yet".
    """
    p = Path(path)
    if not p.exists():
        return {"available": False, "reason": "bleeding probe not trained yet", "probe": None}
    with open(p, encoding="utf-8") as fh:
        data = json.load(fh)
    available = bool(data.get("available", False)) and "W1" in data
    probe = BleedingProbe.from_dict(data) if available else None
    return {"available": available, "reason": str(data.get("reason", "")), "probe": probe}
