# disk_mask and target_masks are copied verbatim from the authors' earlier 2D field-completion code; numpy only.
from __future__ import annotations

from typing import Tuple

import numpy as np


def disk_mask(X: np.ndarray, Y: np.ndarray, cx: float, cy: float, r_mm: float) -> np.ndarray:
    return (X - cx) ** 2 + (Y - cy) ** 2 <= r_mm ** 2


def target_masks(
    X: np.ndarray,
    Y: np.ndarray,
    phantom_mask: np.ndarray,
    centers_xy: np.ndarray,
    *,
    r_tumor_mm: float,
    risk_margin_mm: float,
    excluded: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Batched tumor and healthy masks ``[N, H, W]`` for a list of centers.

    Healthy tissue = phantom minus the exclusion disk of radius
    ``r_tumor + risk_margin`` (the 3 mm margin of the paper), minus the
    ``excluded`` pixels if given (e.g. the skin, assumed cooled by a water bolus).
    The tumor mask is not affected by ``excluded``.
    """
    centers_xy = np.atleast_2d(centers_xy)
    N = centers_xy.shape[0]
    tum = np.zeros((N,) + X.shape, dtype=bool)
    hea = np.zeros_like(tum)
    for i, (cx, cy) in enumerate(centers_xy):
        tum[i] = disk_mask(X, Y, cx, cy, r_tumor_mm) & phantom_mask
        hea[i] = phantom_mask & ~disk_mask(X, Y, cx, cy, r_tumor_mm + risk_margin_mm)
        if excluded is not None:
            hea[i] &= ~excluded.astype(bool)
    return tum, hea
