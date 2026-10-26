"""Measured vessel evidence in the posterior pole (CLAUDE.md B5.4; O3, G4, RQ3).

The functions here turn a vessel probability map (or binary mask) and an optic-disc estimate into
the five numbers shown to the user and analysed in ``reports/explainability.md``:

* ``tortuosity_top10`` / ``tortuosity_median`` -- path length / chord length per skeleton branch
  (``skan``: ``branch_distance`` / ``euclidean_distance``), over branches longer than
  ``min_branch_px``; mean of the ``top_k`` most tortuous branches and the median.
* ``width_top20_px`` -- vessel thickness sampled on skeleton pixels, mean of the widest 20 %.
* ``density`` -- vessel pixels / ROI pixels.
* ``branches`` -- number of branches longer than ``min_branch_px``.

Region of interest (ROI): a circle of radius ``radius_factor x disc diameter`` around the disc
centre, minus the disc itself (a circle of diameter ``diameter_px``), intersected with the FOV.

Measurement conventions (documented because they change the numbers):

* **Thickness.** ``2 x EDT - 1`` where ``EDT`` is the Euclidean distance transform of the full
  binarised vessel mask sampled on skeleton pixels. The EDT measures the distance from a pixel
  centre to the nearest *background pixel centre*; the vessel boundary lies half a pixel before
  it, so the half-width is ``EDT - 0.5`` and the width ``2 x (EDT - 0.5)``. This is the usual
  discrete correction of "2 x distance transform": a 5 px wide straight vessel has EDT 3 on its
  centre line and is reported as 5 px (not 6). The EDT is computed on the full mask (not the
  ROI-cropped one) so vessels crossing the ROI border are not artificially thinned.
* **Path length.** ``skan``'s ``branch_distance`` sums 8-connected steps (1 or sqrt(2)). This
  chain-code length depends on the vessel's direction: a perfectly straight vessel at 22.5 deg
  gets ``cos 22.5 + (sqrt 2 - 1) sin 22.5 = 1.082``, i.e. a tortuosity of 1.08 instead of 1.00,
  while horizontal / vertical / 45 deg vessels get exactly 1.00. Because retinal vessels leave the
  disc in every direction, that artefact is as large as the normal-vs-plus differences we want to
  measure. The default ``path_length="smoothed"`` therefore measures the length of the branch's
  skan path coordinates after Gaussian smoothing along the path (sigma = 2 px, end points fixed);
  on synthetic tests it is within 0.5 % of the analytic arc length for lines of any direction,
  semicircles and sinusoids. ``path_length="branch_distance"`` gives the raw skan value. The
  branch-length filter (``> min_branch_px``) and the ``branches`` count always use skan's
  ``branch_distance``; the chord is skan's ``euclidean_distance`` in both modes.
* **Loops.** Closed skeleton cycles have a zero chord; they are counted in ``branches`` but
  excluded from tortuosity (chord < 1 px).
* All outputs are NaN-free: 0.0 / 0 when nothing is found (empty mask, empty ROI).

The ``image`` argument is accepted for API symmetry (``vessel_features(image, mask, disc)`` in
CLAUDE.md C1) and only used to validate the spatial size; results never depend on its pixel values.
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as ndi

__all__ = [
    "FEATURE_KEYS",
    "DEFAULTS",
    "load_params",
    "binarise",
    "posterior_pole_roi",
    "vessel_features",
    "radius_sensitivity",
    "disc_from_prob",
    "branch_table",
]

#: Exact keys returned by :func:`vessel_features` (docs/INTERFACES.md section 4).
FEATURE_KEYS: tuple[str, ...] = (
    "tortuosity_top10",
    "tortuosity_median",
    "width_top20_px",
    "density",
    "branches",
    "roi_px",
    "disc_found",
)

#: Defaults; kept identical to ``configs/explain.yaml`` (a unit test checks this).
DEFAULTS: dict[str, Any] = {
    "radius_factor": 2.5,
    "sensitivity_factors": [2.0, 2.5, 3.0],
    "min_branch_px": 20,
    "top_k": 10,
    "width_top_frac": 0.2,
    "threshold": 0.5,
    "disc_threshold": 0.5,
    "disc_fallback_diameter_frac": 0.12,
    "disc_min_area_px": 10,
    "path_length": "smoothed",
    "smooth_sigma": 2.0,
}

DiscDict = dict[str, Any]


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------
def load_params(path: str | Path | None = None) -> dict[str, Any]:
    """Return the explainability parameters from ``configs/explain.yaml`` merged over DEFAULTS."""
    params = dict(DEFAULTS)
    try:
        from ropnet.config import CONFIGS, load_config

        cfg_path = Path(path) if path is not None else CONFIGS / "explain.yaml"
        if cfg_path.exists():
            cfg = load_config(cfg_path)
            for key in DEFAULTS:
                if key in cfg:
                    params[key] = cfg[key]
    except ImportError:  # pragma: no cover - ropnet.config always exists in this repo
        pass
    return params


def _as_2d(arr: np.ndarray, name: str) -> np.ndarray:
    """Squeeze singleton batch/channel axes ([1,1,H,W] / [1,H,W] / [H,W,1] -> [H,W])."""
    a = np.asarray(arr)
    while a.ndim > 2 and a.shape[0] == 1:
        a = a[0]
    if a.ndim == 3 and a.shape[-1] == 1:
        a = a[..., 0]
    if a.ndim != 2:
        raise ValueError(f"{name} must be a 2-D map, got shape {np.asarray(arr).shape}")
    return a


def binarise(mask: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Binarise a vessel mask or probability map.

    * bool arrays are returned as-is;
    * integer arrays whose maximum exceeds 1 are treated as 0..255 images and scaled to [0, 1];
    * the result is ``value > threshold`` (NaNs count as background).
    """
    m = _as_2d(mask, "mask")
    if m.dtype == bool:
        return m.copy()
    m = m.astype(np.float32)
    if np.issubdtype(np.asarray(mask).dtype, np.integer) and m.size and float(np.nanmax(m)) > 1.0:
        m = m / 255.0
    with np.errstate(invalid="ignore"):
        return np.nan_to_num(m, nan=0.0) > float(threshold)


def _validate_disc(disc: Mapping[str, Any]) -> tuple[float, float, float]:
    try:
        x, y, d = float(disc["x"]), float(disc["y"]), float(disc["diameter_px"])
    except (KeyError, TypeError) as exc:
        raise ValueError("disc must be a dict with keys x, y, diameter_px (and found)") from exc
    if not all(math.isfinite(v) for v in (x, y, d)):
        raise ValueError(f"disc values must be finite, got {disc}")
    return x, y, max(d, 0.0)


def _shape_hw(shape: Iterable[int]) -> tuple[int, int]:
    s = tuple(int(v) for v in shape)
    if len(s) < 2:
        raise ValueError(f"shape must have at least 2 dimensions, got {s}")
    return s[0], s[1]


# --------------------------------------------------------------------------------------------
# ROI and disc
# --------------------------------------------------------------------------------------------
def posterior_pole_roi(
    shape: Iterable[int],
    disc: Mapping[str, Any],
    radius_factor: float = 2.5,
    fov: np.ndarray | None = None,
) -> np.ndarray:
    """Boolean posterior-pole ROI of size ``shape[:2]``.

    Pixel (r, c) is inside when its centre lies at distance ``dist`` from the disc centre with
    ``diameter/2 < dist <= radius_factor * diameter`` and (if given) ``fov[r, c]`` is true.
    A disc with zero diameter gives an empty ROI.
    """
    h, w = _shape_hw(shape)
    x, y, d = _validate_disc(disc)
    rows = np.arange(h, dtype=np.float64)[:, None]
    cols = np.arange(w, dtype=np.float64)[None, :]
    dist2 = (cols - x) ** 2 + (rows - y) ** 2
    outer = (float(radius_factor) * d) ** 2
    inner = (d / 2.0) ** 2
    roi = (dist2 <= outer) & (dist2 > inner)
    if d <= 0:
        roi[:] = False
    if fov is not None:
        f = _as_2d(fov, "fov").astype(bool)
        if f.shape != (h, w):
            raise ValueError(f"fov shape {f.shape} does not match {(h, w)}")
        roi &= f
    return roi


def disc_from_prob(
    prob: np.ndarray,
    fov: np.ndarray | None = None,
    threshold: float = 0.5,
    min_area_px: int = 10,
    fallback_diameter_frac: float = 0.12,
) -> DiscDict:
    """Optic-disc centre and diameter from a disc probability map (docs/INTERFACES.md section 4).

    The largest 8-connected component of ``prob > threshold`` (inside ``fov`` when given) gives
    the centroid (x = column, y = row, in pixels of ``prob``) and the equivalent diameter
    ``sqrt(4 * area / pi)``; ``found=True``. When no component of at least ``min_area_px`` pixels
    exists the fallback is the FOV bounding-box centre with diameter
    ``fallback_diameter_frac x FOV width`` (whole image when no FOV is available), ``found=False``.
    """
    p = binarise(prob, threshold)
    h, w = p.shape
    f: np.ndarray | None = None
    if fov is not None:
        f = _as_2d(fov, "fov").astype(bool)
        if f.shape != (h, w):
            raise ValueError(f"fov shape {f.shape} does not match prob shape {(h, w)}")
        p &= f
    labels, n = ndi.label(p, structure=np.ones((3, 3), dtype=bool))
    if n > 0:
        areas = np.bincount(labels.ravel())[1:]
        k = int(np.argmax(areas))
        area = int(areas[k])
        if area >= int(min_area_px):
            rr, cc = np.nonzero(labels == k + 1)
            return {
                "x": float(cc.mean()),
                "y": float(rr.mean()),
                "diameter_px": float(math.sqrt(4.0 * area / math.pi)),
                "found": True,
            }
    # fallback: FOV centre, 0.12 x FOV width
    if f is not None and f.any():
        rr, cc = np.nonzero(f)
        x0, x1, y0, y1 = cc.min(), cc.max(), rr.min(), rr.max()
        fov_w = float(x1 - x0 + 1)
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    else:
        fov_w = float(w)
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    return {
        "x": float(cx),
        "y": float(cy),
        "diameter_px": float(fallback_diameter_frac * fov_w),
        "found": False,
    }


# --------------------------------------------------------------------------------------------
# skeleton / branches
# --------------------------------------------------------------------------------------------
def _remove_isolated(skel: np.ndarray) -> np.ndarray:
    """Drop skeleton pixels without any 8-neighbour (they cannot form a branch)."""
    nb = ndi.convolve(skel.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), mode="constant")
    return skel & (nb > 1)


def branch_table(skeleton: np.ndarray, smooth_sigma: float = 2.0):
    """Per-branch table of a boolean skeleton (empty DataFrame when nothing is found).

    Built from ``skan.summarize(Skeleton(skel))``; columns used downstream:
    ``branch_distance`` (chain-code path length, px), ``euclidean_distance`` (chord, px),
    ``branch_type`` (0 endpoint-endpoint, 1 junction-endpoint, 2 junction-junction, 3 cycle) and
    the added ``smoothed_distance`` (length of the path after Gaussian smoothing of its pixel
    coordinates along the path with ``smooth_sigma`` px, end points kept fixed).
    """
    import pandas as pd

    skel = _remove_isolated(np.asarray(skeleton, dtype=bool))
    if skel.sum() < 2:
        return pd.DataFrame(
            columns=["branch_distance", "euclidean_distance", "branch_type", "smoothed_distance"]
        )
    from skan import Skeleton, summarize  # lazy: skan pulls in numba (slow first import)

    sk = Skeleton(skel)
    with warnings.catch_warnings():
        # skan 0.13 calls DataFrame.rename(inplace=True), deprecated in recent pandas
        warnings.filterwarnings("ignore", message=".*inplace keyword.*")
        table = summarize(sk, separator="_")
    smoothed = np.empty(len(table), dtype=np.float64)
    for row, path_idx in enumerate(table.index.to_numpy()):
        coords = np.asarray(sk.path_coordinates(int(path_idx)), dtype=np.float64)
        smoothed[row] = _smoothed_length(coords, smooth_sigma)
    table["smoothed_distance"] = smoothed
    return table


def _smoothed_length(coords: np.ndarray, sigma: float) -> float:
    """Polyline length of ``coords`` (n x 2) after Gaussian smoothing along the path."""
    if len(coords) < 2:
        return 0.0
    if sigma > 0 and len(coords) > 2:
        sm = ndi.gaussian_filter1d(coords, sigma=float(sigma), axis=0, mode="nearest")
        sm[0], sm[-1] = coords[0], coords[-1]
    else:
        sm = coords
    return float(np.sum(np.hypot(*np.diff(sm, axis=0).T)))


def _empty_features(roi_px: int, disc_found: bool) -> dict[str, Any]:
    return {
        "tortuosity_top10": 0.0,
        "tortuosity_median": 0.0,
        "width_top20_px": 0.0,
        "density": 0.0,
        "branches": 0,
        "roi_px": int(roi_px),
        "disc_found": bool(disc_found),
    }


def _finite(v: float) -> float:
    v = float(v)
    return v if math.isfinite(v) else 0.0


def vessel_features(
    image: np.ndarray | None,
    mask: np.ndarray,
    disc: Mapping[str, Any],
    radius_factor: float = 2.5,
    fov: np.ndarray | None = None,
    threshold: float = 0.5,
    min_branch_px: float = 20,
    top_k: int = 10,
    width_top_frac: float = 0.2,
    path_length: str = "smoothed",
    smooth_sigma: float = 2.0,
) -> dict[str, Any]:
    """Vessel measurements in the posterior-pole ROI (keys: :data:`FEATURE_KEYS`).

    Args:
        image: the image the mask was computed on (HxW or HxWx3). Only its size is checked.
        mask: vessel probability map in [0, 1], binary mask (bool / 0-1 / 0-255), same HxW.
        disc: ``{"x", "y", "diameter_px", "found"}`` in pixel coordinates of ``mask``.
        radius_factor: ROI radius as a multiple of the disc diameter.
        fov: optional boolean field-of-view mask (HxW).
        threshold: binarisation threshold for probability maps.
        min_branch_px: branches with path length <= this are ignored (spurs, fragments).
        top_k: number of most tortuous branches averaged for ``tortuosity_top10``.
        width_top_frac: fraction of widest skeleton samples averaged for ``width_top20_px``.
        path_length: ``"smoothed"`` (default, direction-independent) or ``"branch_distance"``
            (raw skan chain-code length); see the module docstring.
        smooth_sigma: Gaussian sigma (px along the path) for ``path_length="smoothed"``.

    Returns:
        dict with floats ``tortuosity_top10, tortuosity_median, width_top20_px, density``, ints
        ``branches, roi_px`` and bool ``disc_found``. Never NaN.
    """
    from skimage.morphology import skeletonize

    if path_length not in ("smoothed", "branch_distance"):
        raise ValueError(f"path_length must be 'smoothed' or 'branch_distance', got {path_length!r}")
    vessels = binarise(mask, threshold)
    h, w = vessels.shape
    if image is not None:
        ih, iw = np.asarray(image).shape[:2]
        if (ih, iw) != (h, w):
            raise ValueError(f"image size {(ih, iw)} does not match mask size {(h, w)}")
    roi = posterior_pole_roi((h, w), disc, radius_factor=radius_factor, fov=fov)
    roi_px = int(roi.sum())
    disc_found = bool(disc.get("found", False))
    if roi_px == 0:
        return _empty_features(roi_px, disc_found)

    vessel_roi = vessels & roi
    density = float(vessel_roi.sum()) / float(roi_px)
    out = _empty_features(roi_px, disc_found)
    out["density"] = _finite(density)
    if not vessel_roi.any():
        return out

    skel = skeletonize(vessel_roi)
    # thickness: 2 x (EDT - 0.5) on skeleton pixels, EDT on the full mask (see module docstring)
    edt = ndi.distance_transform_edt(vessels)
    widths = np.maximum(2.0 * edt[skel] - 1.0, 0.0)
    if widths.size:
        n_top = max(1, int(math.ceil(float(width_top_frac) * widths.size)))
        out["width_top20_px"] = _finite(np.sort(widths)[::-1][:n_top].mean())

    table = branch_table(skel, smooth_sigma=smooth_sigma)
    if len(table):
        skan_len = table["branch_distance"].to_numpy(dtype=np.float64)
        path = table[
            "smoothed_distance" if path_length == "smoothed" else "branch_distance"
        ].to_numpy(dtype=np.float64)
        chord = table["euclidean_distance"].to_numpy(dtype=np.float64)
        long_ = skan_len > float(min_branch_px)
        out["branches"] = int(long_.sum())
        valid = long_ & (chord >= 1.0)
        if valid.any():
            tort = np.sort(path[valid] / chord[valid])[::-1]
            out["tortuosity_top10"] = _finite(tort[: max(1, int(top_k))].mean())
            out["tortuosity_median"] = _finite(np.median(tort))
    return out


def radius_sensitivity(
    image: np.ndarray | None,
    mask: np.ndarray,
    disc: Mapping[str, Any],
    factors: Iterable[float] = (2.0, 2.5, 3.0),
    fov: np.ndarray | None = None,
    **kwargs: Any,
) -> dict[float, dict[str, Any]]:
    """:func:`vessel_features` for each ROI radius factor (B5.4 "test sensitivity to the radius").

    Returns ``{factor: features}`` with float keys (``json.dump`` writes them as strings).
    Extra keyword arguments are forwarded to :func:`vessel_features`.
    """
    return {
        float(f): vessel_features(image, mask, disc, radius_factor=float(f), fov=fov, **kwargs)
        for f in factors
    }
