"""Binary foreground threshold baseline; no tissue subclasses are inferred."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_fill_holes, gaussian_filter, label
from skimage.filters import threshold_otsu

from sonovision.data.types import Volume
from sonovision.recon.base import IntegrationStatus, MethodInfo
from sonovision.seg.base import BoxPrompt, SegmentationResult, Segmenter


class ThresholdSegmenter(Segmenter):
    """Smooth, threshold, optionally fill holes and filter six-connected components.

    A constant image yields empty foreground under Otsu (no evidence for two classes).
    Fixed thresholds use strict ``>``. This predicts one whole-organ foreground label,
    which includes synthetic vessel/cyst labels only when evaluating their union.
    """

    info = MethodInfo(
        "Binary threshold",
        IntegrationStatus.SIMPLIFIED,
        "Otsu / fixed intensity threshold and connected components",
        notes="Educational binary baseline; cannot identify individual tissues or organs.",
    )

    def __init__(
        self,
        threshold: str | float = "otsu",
        smoothing_sigma_vox: float = 1.0,
        min_component_voxels: int = 200,
        keep_largest: bool = True,
        fill_holes: bool = True,
        class_names: dict[int, str] | None = None,
    ) -> None:
        if isinstance(threshold, str):
            if threshold != "otsu":
                raise ValueError("threshold must be 'otsu' or a finite number in [0,1]")
        elif not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be 'otsu' or a finite number in [0,1]")
        if not np.isfinite(smoothing_sigma_vox) or smoothing_sigma_vox < 0:
            raise ValueError("smoothing_sigma_vox must be non-negative finite")
        if min_component_voxels < 0:
            raise ValueError("min_component_voxels must be non-negative")
        self.threshold = threshold
        self.smoothing_sigma_vox = smoothing_sigma_vox
        self.min_component_voxels = min_component_voxels
        self.keep_largest = keep_largest
        self.fill_holes = fill_holes
        self.class_names = {int(k): str(v) for k, v in (class_names or {1: "organ"}).items()}
        if set(self.class_names) != {1}:
            raise ValueError("binary threshold baseline requires exactly one foreground class with ID 1")

    def _segment(self, volume: Volume, prompts: list[BoxPrompt]) -> SegmentationResult:
        arr = gaussian_filter(volume.array, self.smoothing_sigma_vox) if self.smoothing_sigma_vox else volume.array
        constant = bool(arr.max() == arr.min())
        threshold = (
            float(arr.flat[0])
            if self.threshold == "otsu" and constant
            else (float(threshold_otsu(arr)) if self.threshold == "otsu" else float(self.threshold))
        )
        mask = arr > threshold
        if self.fill_holes:
            mask = binary_fill_holes(mask)
        components, count = label(mask)
        sizes = np.bincount(components.ravel(), minlength=count + 1)
        sizes[0] = 0
        allowed = sizes >= max(1, self.min_component_voxels)
        allowed[0] = False
        if self.keep_largest and allowed.any():
            largest = int(np.argmax(np.where(allowed, sizes, 0)))
            allowed[:] = False
            allowed[largest] = True
        mask = allowed[components]
        return SegmentationResult(
            Volume(mask.astype(np.uint8), volume.grid, "label", self.class_names),
            self.info,
            0.0,
            self.class_names,
            {"threshold": threshold, "constant_input": constant, "semantics": "whole-organ binary foreground"},
        )
