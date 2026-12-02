"""Shared segmentation post-processing.

The learned whole-organ segmenters are scored after the same step (audit F-02): only the largest
26-connected foreground component is kept. MedSAM2 does this per object (the official
``getLargestCC``) and the trained DynUNet on its argmax. The threshold baseline does not use this
module: it keeps its largest 6-connected component after hole filling and a size filter
(``seg/threshold.py``).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import label as cc_label

FULL_CONNECTIVITY = np.ones((3, 3, 3), dtype=int)


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep the largest 26-connected component of a binary mask (the official ``getLargestCC`` behaviour)."""
    labels, count = cc_label(mask, structure=FULL_CONNECTIVITY)
    if count <= 1:
        return np.asarray(mask, dtype=bool)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(np.argmax(sizes))


def keep_largest_foreground(labels: np.ndarray) -> np.ndarray:
    """Zero every voxel outside the largest 26-connected component of the foreground (``labels > 0``).

    Class ids inside that component are kept, so a multi-class organ stays one organ with its parts.
    """
    labels = np.asarray(labels)
    foreground = labels > 0
    if not foreground.any():
        return labels.copy()
    return np.where(largest_component(foreground), labels, np.zeros((), dtype=labels.dtype))
