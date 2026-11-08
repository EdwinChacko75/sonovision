"""Shared segmentation interface.

A :class:`Segmenter` consumes an intensity :class:`~sonovision.data.types.Volume` (reconstructed
or reference) and returns an integer label :class:`~sonovision.data.types.Volume` on the same
grid. Promptable models (MedSAM2) additionally take :class:`BoxPrompt` objects; automatic models
(nnU-Net, DynUNet, thresholding) ignore prompts.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sonovision.data.types import Volume
from sonovision.recon.base import MethodInfo


@dataclass(frozen=True)
class BoxPrompt:
    """A 2D bounding box on one key slice of a volume, in voxel indices.

    ``key_slice_k`` indexes the first array axis (``D``); ``(x0, y0, x1, y1)`` are inclusive-
    exclusive column/row bounds on that ``[H, W]`` slice. ``label`` is the class the box refers to.
    """

    label: int
    key_slice_k: int
    x0: int
    y0: int
    x1: int
    y1: int

    def as_xyxy(self) -> np.ndarray:
        return np.array([self.x0, self.y0, self.x1, self.y1], dtype=np.int64)


@dataclass
class SegmentationResult:
    """Output of :meth:`Segmenter.segment`."""

    labels: Volume
    method: MethodInfo
    inference_seconds: float
    class_names: dict[int, str]
    extras: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        present = {int(v): int(c) for v, c in zip(*np.unique(self.labels.array, return_counts=True), strict=False)}
        return {
            "method": self.method.to_dict(),
            "inference_seconds": self.inference_seconds,
            "class_names": {int(k): v for k, v in self.class_names.items()},
            "voxels_per_label": present,
        }


class Segmenter(ABC):
    """Base class for all segmentation methods."""

    info: MethodInfo
    class_names: dict[int, str]

    @property
    def requires_prompts(self) -> bool:
        return False

    def segment(self, volume: Volume, prompts: list[BoxPrompt] | None = None) -> SegmentationResult:
        """Segment ``volume``; validates inputs and records inference time."""
        if volume.kind != "intensity":
            raise ValueError("Segmenter.segment expects an intensity volume (kind='intensity')")
        if self.requires_prompts and not prompts:
            raise ValueError(f"{self.info.name} requires at least one BoxPrompt")
        start = time.perf_counter()
        result = self._segment(volume, prompts or [])
        result.inference_seconds = time.perf_counter() - start
        if result.labels.kind != "label":
            raise RuntimeError(f"{self.info.name} must return a label volume")
        if result.labels.grid.shape_zyx != volume.grid.shape_zyx:
            raise RuntimeError(
                f"{self.info.name} returned labels of shape {result.labels.grid.shape_zyx} for a volume of shape "
                f"{volume.grid.shape_zyx}"
            )
        return result

    @abstractmethod
    def _segment(self, volume: Volume, prompts: list[BoxPrompt]) -> SegmentationResult:
        """Method-specific segmentation. ``inference_seconds`` is filled in by :meth:`segment`."""
