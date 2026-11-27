"""Spatial baseline: inverse-squared-distance weighting over the k nearest training pixels."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def predict(train_xyz: np.ndarray, train_val: np.ndarray, query_xyz: np.ndarray, k: int = 4, workers: int = 4):
    """Returns (predictions, distance to nearest training sample in mm) for each query point."""
    tree = cKDTree(train_xyz)
    d, ix = tree.query(query_xyz, k=k, workers=workers)
    if k == 1:  # cKDTree returns 1-D arrays for k=1
        d, ix = d[:, None], ix[:, None]
    w = 1.0 / np.maximum(d, 1e-6) ** 2
    pred = (train_val[ix] * w).sum(1) / w.sum(1)
    return pred, d[:, 0]
