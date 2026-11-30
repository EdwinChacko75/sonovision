"""Shared segmentation interfaces.

Two routes produce a label volume on the reconstruction grid:

- **Volume route** (:class:`Segmenter`): consumes an intensity :class:`~sonovision.data.types.Volume`
  (reconstructed or reference) and returns an integer label volume on the same grid. Promptable
  models (MedSAM2) additionally take :class:`BoxPrompt` objects; automatic models (nnU-Net, DynUNet,
  thresholding) ignore prompts.
- **Frames route** (:class:`SweepSegmenter`): consumes the modelling sweep, the 2D frames and poses the
  reconstructor saw, segments each frame and fuses the results onto the reconstruction grid. It
  refuses a sweep that carries masks or labels (constraint C3), so a frames-route prediction comes
  from images alone by construction; the pipeline strips both in ``eval.protocols.modelling_sweep``
  before the reconstructor or this route sees the sweep.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from sonovision.data.types import Sweep, Volume, VolumeGrid
from sonovision.recon.base import MethodInfo

if TYPE_CHECKING:
    from sonovision.recon.cache import ReconstructionCache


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
        if not result.labels.grid.same_geometry(volume.grid):
            raise RuntimeError(
                f"{self.info.name} returned labels on a different physical grid (shape, origin, spacing or direction)"
            )
        return result

    @abstractmethod
    def _segment(self, volume: Volume, prompts: list[BoxPrompt]) -> SegmentationResult:
        """Method-specific segmentation. ``inference_seconds`` is filled in by :meth:`segment`."""


def require_images_only(sweep: Sweep, consumer: str) -> None:
    """Refuse a sweep that carries expert masks or label names (constraint C3)."""
    if sweep.masks is not None or sweep.labels is not None:
        raise ValueError(
            f"{consumer} accepts only images and poses (constraint C3): strip masks and labels first, "
            "as eval.protocols.modelling_sweep does"
        )


class SweepSegmenter(ABC):
    """Frames-route segmentation: label a reconstruction grid from the modelling sweep's 2D frames."""

    info: MethodInfo
    class_names: dict[int, str]

    @property
    def requires_prompts(self) -> bool:
        return False

    def segment_sweep(
        self, sweep: Sweep, grid: VolumeGrid, *, cache: ReconstructionCache | None = None
    ) -> SegmentationResult:
        """Segment ``sweep``'s frames and fuse them onto ``grid``; validates inputs and records time.

        A positive ``inference_seconds`` set by :meth:`_segment_sweep` is kept (a route whose fusion may
        come from the cache reports the original fusion time); otherwise the wall time is recorded.
        """
        require_images_only(sweep, f"{self.info.name}.segment_sweep")
        start = time.perf_counter()
        result = self._segment_sweep(sweep, grid, cache)
        if result.inference_seconds <= 0:
            result.inference_seconds = time.perf_counter() - start
        if result.labels.kind != "label":
            raise RuntimeError(f"{self.info.name} must return a label volume")
        if not result.labels.grid.same_geometry(grid):
            raise RuntimeError(
                f"{self.info.name} returned labels on a different physical grid (shape, origin, spacing or direction)"
            )
        return result

    def frame_masks(self, sweep: Sweep) -> np.ndarray | None:
        """Per-frame foreground masks ``[N, H, W]`` for scoring frames the fusion never saw, or ``None``.

        Only for evaluation (withheld frames); the pipeline never fuses these.
        """
        return None

    @abstractmethod
    def _segment_sweep(self, sweep: Sweep, grid: VolumeGrid, cache: ReconstructionCache | None) -> SegmentationResult:
        """Method-specific frames-route segmentation. ``inference_seconds`` is filled in by :meth:`segment_sweep`."""
