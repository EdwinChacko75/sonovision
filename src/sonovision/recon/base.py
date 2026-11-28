"""Shared reconstruction interface.

A :class:`Reconstructor` consumes a :class:`~sonovision.data.types.Sweep` (2D frames + poses) and
produces a :class:`ReconstructionResult` holding an intensity :class:`~sonovision.data.types.Volume`
on a :class:`~sonovision.data.types.VolumeGrid`. Reconstructors never receive reference 3D data
(constraint C3): the signature of :meth:`Reconstructor.fit` makes leakage impossible by
construction.

Methods declare their :class:`IntegrationStatus` honestly so that reports can distinguish a
validated integration from an adapted re-implementation or a simplified baseline.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np

from sonovision.data.types import PoseSource, Sweep, Volume, VolumeGrid
from sonovision.geometry.transforms import grid_from_sweep, resample_plane

PlaneRenderer = Callable[[np.ndarray, tuple[int, int], tuple[float, float]], np.ndarray]
"""``(pose_4x4, shape_hw, spacing_rc) -> image [H, W]`` rendered directly by a model."""


class IntegrationStatus(StrEnum):
    """How faithfully a method reproduces its reference publication/implementation."""

    FAITHFUL = "faithful_integration"
    ADAPTED = "adapted_reimplementation"
    SIMPLIFIED = "simplified_baseline"
    UNIMPLEMENTED = "unimplemented"


@dataclass(frozen=True)
class MethodInfo:
    """Provenance of a method implementation (surfaced in every result and report)."""

    name: str
    status: IntegrationStatus
    reference: str
    official_code: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status.value,
            "reference": self.reference,
            "official_code": self.official_code,
            "notes": self.notes,
        }


@dataclass
class ReconstructionResult:
    """Output of :meth:`Reconstructor.fit`.

    Attributes:
        volume: Intensity volume on the reconstruction grid (values in ``[0, 1]``).
        method: Provenance of the method that produced it.
        fit_seconds: Wall-clock time spent in :meth:`Reconstructor.fit`.
        poses: Final frame poses used by the method (``[N, 4, 4]``). Equal to the input poses
            for known-pose methods; refined/estimated poses otherwise.
        pose_source: Provenance of ``poses``.
        plane_renderer: Optional callable rendering a plane directly from the fitted model
            (neural methods). When absent, planes are resampled from ``volume``.
        extras: Method-specific diagnostics (losses, number of primitives, weight volumes...).
    """

    volume: Volume
    method: MethodInfo
    fit_seconds: float
    poses: np.ndarray
    pose_source: PoseSource
    plane_renderer: PlaneRenderer | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def render_mode(self) -> str:
        return "model" if self.plane_renderer is not None else "volume"

    def render_plane(
        self,
        pose: np.ndarray,
        shape_hw: tuple[int, int],
        spacing_rc: tuple[float, float],
        *,
        from_volume: bool = False,
    ) -> np.ndarray:
        """Image ``[H, W]`` seen by a frame at ``pose``.

        Uses the model renderer when available unless ``from_volume`` is set.
        """
        if self.plane_renderer is not None and not from_volume:
            return np.asarray(self.plane_renderer(np.asarray(pose), shape_hw, spacing_rc), dtype=np.float32)
        return resample_plane(self.volume, pose, shape_hw, spacing_rc, mode="linear", fill_value=0.0)

    def summary(self) -> dict[str, Any]:
        return {
            "method": self.method.to_dict(),
            "fit_seconds": self.fit_seconds,
            "pose_source": self.pose_source,
            "render_mode": self.render_mode,
            "grid": self.volume.grid.to_dict(),
            "extras": {k: v for k, v in self.extras.items() if isinstance(v, (int, float, str, bool, list, dict))},
        }


class Reconstructor(ABC):
    """Base class for all reconstruction methods.

    Subclasses implement :meth:`_fit` and set :attr:`info`. The public :meth:`fit` handles
    timing, grid construction and pose bookkeeping uniformly.
    """

    info: MethodInfo
    CACHE_REVISION: int = 0
    """Bump when :meth:`_fit` output changes bit-for-bit for the same inputs and :meth:`cache_params`."""

    def __init__(
        self,
        grid_spacing_xyz: tuple[float, float, float] = (1.0, 1.0, 1.0),
        grid_margin_mm: float = 2.0,
    ) -> None:
        if any(s <= 0 for s in grid_spacing_xyz):
            raise ValueError(f"grid_spacing_xyz must be positive, got {grid_spacing_xyz}")
        self.grid_spacing_xyz = tuple(float(s) for s in grid_spacing_xyz)
        self.grid_margin_mm = float(grid_margin_mm)

    def cache_params(self) -> dict[str, Any] | None:
        """JSON-serialisable parameters that, with :attr:`info` and :attr:`CACHE_REVISION`, fix the output.

        ``None`` (the default) marks the method as not cacheable: stochastic or device-dependent
        fits, or results that carry a plane renderer the cache could not restore.
        """
        return None

    @property
    def supports_pose_estimation(self) -> bool:
        """True if the method can refine or estimate frame poses (estimated-pose mode)."""
        return False

    def default_grid(self, sweep: Sweep) -> VolumeGrid:
        return grid_from_sweep(sweep, self.grid_spacing_xyz, margin_mm=self.grid_margin_mm)  # type: ignore[arg-type]

    def fit(self, sweep: Sweep, grid: VolumeGrid | None = None) -> ReconstructionResult:
        """Reconstruct a volume from ``sweep`` on ``grid`` (or the default enclosing grid)."""
        grid = grid or self.default_grid(sweep)
        start = time.perf_counter()
        result = self._fit(sweep, grid)
        result.fit_seconds = time.perf_counter() - start
        if not result.volume.grid.same_geometry(grid):
            raise RuntimeError(
                f"{self.info.name} returned a volume on a different physical grid (shape, origin, spacing or direction)"
            )
        return result

    @abstractmethod
    def _fit(self, sweep: Sweep, grid: VolumeGrid) -> ReconstructionResult:
        """Method-specific reconstruction. ``fit_seconds`` is filled in by :meth:`fit`."""
