"""Box prompts for promptable segmenters.

Promptable models (MedSAM2) need a user-drawn box on one key slice. In batch evaluation nobody
draws boxes, so the **oracle** prompt derives one from the reference label resampled onto the
reconstruction grid: the slice with the largest foreground area and its bounding box, padded by
``margin_vox``. This is the only place a reference touches a model input, it is opt-in, it is a
4-number stand-in for a human interaction, and every report records it as such. Automatic
segmenters never receive prompts.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np

from sonovision.data.types import Volume, VolumeGrid
from sonovision.geometry.resample import resample_reference
from sonovision.seg.base import BoxPrompt

ORACLE_NOTE = (
    "oracle box prompt: bounding box of the reference label on its largest slice, padded by margin_vox; "
    "evaluation-only stand-in for a user-drawn box (not a learned or automatic prediction)"
)


def oracle_box_prompts(
    reference_labels: Volume,
    grid: VolumeGrid,
    *,
    margin_vox: int = 3,
    labels: list[int] | None = None,
) -> list[BoxPrompt]:
    """One :class:`BoxPrompt` per requested foreground label present on ``grid``."""
    if reference_labels.kind != "label":
        raise ValueError("oracle prompts need a label volume")
    if not isinstance(margin_vox, int) or isinstance(margin_vox, bool) or margin_vox < 0:
        raise ValueError("margin_vox must be a non-negative integer")
    resampled, support = resample_reference(reference_labels, grid)
    array = np.where(support, resampled.array, 0)
    present = sorted(int(v) for v in np.unique(array) if v > 0)
    wanted = present if labels is None else [int(v) for v in labels if int(v) in present]
    prompts = []
    depth, height, width = array.shape
    for label in wanted:
        mask = array == label
        areas = mask.reshape(depth, -1).sum(axis=1)
        k = int(np.argmax(areas))
        rows, cols = np.nonzero(mask[k])
        prompts.append(
            BoxPrompt(
                label=label,
                key_slice_k=k,
                x0=int(max(0, cols.min() - margin_vox)),
                y0=int(max(0, rows.min() - margin_vox)),
                x1=int(min(width, cols.max() + 1 + margin_vox)),
                y1=int(min(height, rows.max() + 1 + margin_vox)),
            )
        )
    return prompts


def prompts_from_options(options: dict[str, Any], reference_labels: Volume | None, grid: VolumeGrid) -> list[BoxPrompt]:
    """Resolve the ``evaluation.segmentation.prompts`` block to concrete prompts."""
    source = str(options.get("source", "none"))
    if source == "none":
        return []
    if source == "manual":
        return [BoxPrompt(**{k: int(v) for k, v in box.items()}) for box in options.get("boxes", [])]
    if source == "reference_oracle":
        if reference_labels is None:
            return []
        return oracle_box_prompts(
            reference_labels, grid, margin_vox=int(options.get("margin_vox", 3)), labels=options.get("labels")
        )
    raise ValueError(f"unknown prompt source {source!r}; use none, manual or reference_oracle")


def describe_prompts(options: dict[str, Any], prompts: list[BoxPrompt]) -> dict[str, Any]:
    source = str(options.get("source", "none"))
    return {
        "source": source,
        "note": ORACLE_NOTE if source == "reference_oracle" else None,
        "boxes": [asdict(p) for p in prompts],
    }
