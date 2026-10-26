"""Unusual-image (OOD) detector (CLAUDE.md B5.6 "Unusual image"; docs/INTERFACES.md section 5).

Mahalanobis distance of the 256-d severity embedding to class-conditional Gaussians fitted on infant
**training** images (Lee et al. 2018 style):

- one mean ``mu_k`` per class (e.g. plus class 0/1/2),
- one **shared** covariance: the pooled within-class scatter ``S = 1/N sum_i (x_i - mu_{y_i})(x_i - mu_{y_i})^T``,
  shrunk with Ledoit-Wolf (default) or OAS (scikit-learn, ``assume_centered=True`` on the class-centred data), or
  left unshrunk (``"none"``; pseudo-inverse used if singular),
- ``distance(x) = min_k sqrt((x - mu_k)^T P (x - mu_k))`` with precision ``P = S^-1``,
- threshold = ``q``-th percentile (default 95, numpy linear interpolation) of the distances of **validation**
  images (:meth:`MahalanobisOOD.calibrate`), so about 5 % of in-distribution validation images are flagged.

Saved as ``ood.json``: ``{"method", "shrinkage", "shrinkage_value", "classes", "means", "precision", "threshold",
"q", "n_per_class", "n_val", "dim", "fitted_on"}``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ropnet.eval.metrics import auc as _auc

__all__ = ["SHRINKAGE_METHODS", "MahalanobisOOD", "evaluate_ood", "evaluate_ood_sets", "percentile_threshold"]

SHRINKAGE_METHODS: tuple[str, ...] = ("ledoit_wolf", "oas", "none")


def percentile_threshold(distances: Any, q: float = 95.0) -> float:
    """``q``-th percentile of finite ``distances`` (numpy ``linear`` method: rank ``q/100 * (n - 1)``)."""
    d = np.asarray(distances, dtype=np.float64).ravel()
    d = d[np.isfinite(d)]
    if d.size == 0:
        raise ValueError("percentile_threshold: no finite distances")
    if not 0.0 <= float(q) <= 100.0:
        raise ValueError(f"q must be in [0, 100], got {q}")
    return float(np.percentile(d, float(q)))


class MahalanobisOOD:
    """Class-conditional Gaussian Mahalanobis OOD detector with a shared shrinkage covariance."""

    def __init__(self, shrinkage: str = "ledoit_wolf") -> None:
        if shrinkage not in SHRINKAGE_METHODS:
            raise ValueError(f"shrinkage must be one of {SHRINKAGE_METHODS}, got {shrinkage!r}")
        self.shrinkage = shrinkage
        self.shrinkage_value: float | None = None
        self.classes: list[Any] = []
        self.means: np.ndarray | None = None  # [K, D]
        self.precision: np.ndarray | None = None  # [D, D]
        self.threshold: float | None = None
        self.q: float | None = None
        self.n_per_class: dict[str, int] = {}
        self.n_val: int = 0
        self.fitted_on: str = ""

    # ------------------------------------------------------------------------------------------- fitting
    @property
    def fitted(self) -> bool:
        return self.means is not None and self.precision is not None

    @property
    def dim(self) -> int:
        return 0 if self.means is None else int(self.means.shape[1])

    def fit(self, emb: Any, labels: Sequence[Any] | np.ndarray | None = None,
            fitted_on: str = "") -> "MahalanobisOOD":
        """Fit class means and the shared shrinkage covariance.

        Args:
            emb: ``[N, D]`` embeddings of in-distribution (infant training) images.
            labels: ``[N]`` class per row (any hashable values); ``None`` = a single class.
            fitted_on: free-text provenance stored in ``ood.json``.
        """
        x = np.asarray(emb, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] < 2:
            raise ValueError(f"fit expects [N>=2, D] embeddings, got {x.shape}")
        if not np.isfinite(x).all():
            raise ValueError("fit: embeddings contain NaN/inf")
        y = np.zeros(len(x), dtype=np.int64) if labels is None else np.asarray(labels)
        if len(y) != len(x):
            raise ValueError("fit: labels and embeddings differ in length")
        classes = sorted(np.unique(y).tolist())
        means = np.stack([x[y == c].mean(axis=0) for c in classes])
        centred = x - means[np.searchsorted(np.asarray(classes), y)]  # classes are sorted -> index of own class
        cov, alpha = self._covariance(centred)
        try:
            prec = np.linalg.inv(cov)
            if not np.isfinite(prec).all():
                raise np.linalg.LinAlgError
        except np.linalg.LinAlgError:
            prec = np.linalg.pinv(cov, hermitian=True)
        self.classes = [c.item() if hasattr(c, "item") else c for c in classes]
        self.means = means
        self.precision = 0.5 * (prec + prec.T)
        self.shrinkage_value = alpha
        self.n_per_class = {str(c): int((y == c).sum()) for c in classes}
        self.fitted_on = fitted_on
        self.threshold, self.q, self.n_val = None, None, 0
        return self

    def _covariance(self, centred: np.ndarray) -> tuple[np.ndarray, float | None]:
        if self.shrinkage == "none":
            return centred.T @ centred / centred.shape[0], None
        from sklearn.covariance import OAS, LedoitWolf

        est = LedoitWolf(assume_centered=True) if self.shrinkage == "ledoit_wolf" else OAS(assume_centered=True)
        est.fit(centred)
        return np.asarray(est.covariance_, dtype=np.float64), float(est.shrinkage_)

    # ------------------------------------------------------------------------------------------- scoring
    def distance(self, emb: Any) -> np.ndarray:
        """``[N]`` minimum Mahalanobis distance over the classes (accepts a single ``[D]`` vector too)."""
        if not self.fitted:
            raise RuntimeError("MahalanobisOOD is not fitted")
        x = np.asarray(emb, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        if x.shape[1] != self.dim:
            raise ValueError(f"embedding dim {x.shape[1]} != fitted dim {self.dim}")
        assert self.means is not None and self.precision is not None
        d2 = np.empty((x.shape[0], self.means.shape[0]), dtype=np.float64)
        for k, mu in enumerate(self.means):
            diff = x - mu
            d2[:, k] = np.einsum("nd,de,ne->n", diff, self.precision, diff)
        return np.sqrt(np.clip(d2.min(axis=1), 0.0, None))

    def calibrate(self, val_emb: Any, q: float = 95.0) -> float:
        """Set the threshold to the ``q``-th percentile of validation distances; returns it."""
        d = self.distance(val_emb)
        self.threshold = percentile_threshold(d, q)
        self.q = float(q)
        self.n_val = int(d.size)
        return self.threshold

    def flag(self, emb: Any) -> np.ndarray:
        """``[N]`` bool: distance strictly above the calibrated threshold."""
        if self.threshold is None:
            raise RuntimeError("MahalanobisOOD is not calibrated (call calibrate(val_emb, q))")
        return self.distance(emb) > self.threshold

    def score(self, emb: Any) -> dict[str, Any]:
        """Serving helper for one image: ``{"flag": bool, "distance": float, "threshold": float}``."""
        d = float(self.distance(emb)[0])
        if self.threshold is None:
            raise RuntimeError("MahalanobisOOD is not calibrated")
        return {"flag": bool(d > self.threshold), "distance": d, "threshold": float(self.threshold)}

    # ------------------------------------------------------------------------------------------- files
    def to_dict(self) -> dict[str, Any]:
        if not self.fitted:
            raise RuntimeError("MahalanobisOOD is not fitted")
        assert self.means is not None and self.precision is not None
        return {
            "method": "mahalanobis",
            "shrinkage": self.shrinkage,
            "shrinkage_value": self.shrinkage_value,
            "classes": self.classes,
            "means": self.means.tolist(),
            "precision": self.precision.tolist(),
            "threshold": self.threshold,
            "q": self.q,
            "n_per_class": self.n_per_class,
            "n_val": self.n_val,
            "dim": self.dim,
            "fitted_on": self.fitted_on,
        }

    def save(self, path: str | Path) -> None:
        """Write ``ood.json``."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MahalanobisOOD":
        obj = cls(shrinkage=str(data.get("shrinkage", "ledoit_wolf")))
        obj.shrinkage_value = data.get("shrinkage_value")
        obj.classes = list(data["classes"])
        obj.means = np.asarray(data["means"], dtype=np.float64)
        obj.precision = np.asarray(data["precision"], dtype=np.float64)
        if obj.means.ndim != 2 or obj.precision.shape != (obj.means.shape[1], obj.means.shape[1]):
            raise ValueError("ood.json: inconsistent means / precision shapes")
        thr = data.get("threshold")
        obj.threshold = None if thr is None else float(thr)
        obj.q = None if data.get("q") is None else float(data["q"])
        obj.n_per_class = {str(k): int(v) for k, v in dict(data.get("n_per_class", {})).items()}
        obj.n_val = int(data.get("n_val", 0))
        obj.fitted_on = str(data.get("fitted_on", ""))
        return obj

    @classmethod
    def load(cls, path: str | Path) -> "MahalanobisOOD":
        """Read ``ood.json`` written by :meth:`save`."""
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


# ----------------------------------------------------------------------------------------------- evaluation
def evaluate_ood(in_dist_scores: Any, ood_scores: Any, threshold: float | None = None,
                 tpr: float = 0.95) -> dict[str, Any]:
    """Separation of in-distribution vs OOD distances (higher distance = more unusual).

    - ``auroc``: P(distance of an OOD image > distance of an in-distribution image), ties 1/2.
    - ``fpr_at_95_tpr``: in-distribution is the positive class; with the threshold at the ``tpr`` quantile of
      in-distribution distances (95 % of them kept), the fraction of OOD images NOT flagged
      (``distance <= threshold``), i.e. OOD images mistaken for normal ones.
    - ``in_flag_rate`` / ``ood_flag_rate``: fractions with distance > ``threshold`` (the deployed threshold when
      given, else the 95 %-TPR threshold).
    """
    a = np.asarray(in_dist_scores, dtype=np.float64).ravel()
    b = np.asarray(ood_scores, dtype=np.float64).ravel()
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        raise ValueError("evaluate_ood needs at least one in-distribution and one OOD score")
    y = np.concatenate([np.zeros(a.size), np.ones(b.size)])
    s = np.concatenate([a, b])
    t95 = percentile_threshold(a, 100.0 * tpr)
    thr = t95 if threshold is None else float(threshold)
    return {
        "auroc": _auc(y, s),
        "fpr_at_95_tpr": float((b <= t95).mean()),
        "threshold_95_tpr": t95,
        "threshold": thr,
        "in_flag_rate": float((a > thr).mean()),
        "ood_flag_rate": float((b > thr).mean()),
        "n_in": int(a.size),
        "n_ood": int(b.size),
    }


def evaluate_ood_sets(detector: MahalanobisOOD, in_emb: Any, ood_sets: Mapping[str, Any]) -> dict[str, Any]:
    """:func:`evaluate_ood` for each named OOD set (e.g. adult images, non-fundus, rare Czech findings) using the
    detector's calibrated threshold."""
    d_in = detector.distance(in_emb)
    return {name: evaluate_ood(d_in, detector.distance(e), detector.threshold) for name, e in ood_sets.items()}
