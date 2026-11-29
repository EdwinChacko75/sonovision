"""Named 3D layers on one PyVista plotter, shared by the browser viewer's modes.

Every layer is placed in world millimetres through :func:`volume_to_pyvista` /
:func:`label_surface` (which apply the grid's direction matrix), so reference lattices with
flipped axes and rotated probe frames land where the data says. Layers are replaced by name, and
the optional clipping plane is re-applied to whatever is currently drawn.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

from sonovision.data.types import Volume, VolumeGrid
from sonovision.viz.compare import frame_grid
from sonovision.viz.viewer import label_color, label_surface, volume_to_pyvista

EXPERT_COLOUR = "limegreen"
# Magenta, not the 2D galleries' red: in 3D a red error surface would merge with the predicted surface.
FALSE_POSITIVE_COLOUR = "#e95dff"
FALSE_NEGATIVE_COLOUR = "#42a5ff"  # as viz/diagnostics.py
SUPPORT_COLOUR = "white"
FRAME_EDGE_COLOUR = "yellow"
BACKGROUND = "#182431"

#: Volume opacity transfer functions over the display window, from transparent to opaque.
OPACITY_PRESETS: dict[str, tuple[float, ...]] = {
    "faint": (0.0, 0.0, 0.01, 0.04, 0.1),
    "soft": (0.0, 0.0, 0.03, 0.12, 0.35),
    "dense": (0.0, 0.05, 0.2, 0.5, 0.8),
}
CLIPPED_KINDS = ("volume", "slice", "surface")


def label_colour(label_id: int) -> str:
    """Colour of a label id: the same id has the same colour in every run, view and mode."""
    return label_color(label_id)


def opacity_curve(preset: str, scale: float) -> list[float]:
    if preset not in OPACITY_PRESETS:
        raise ValueError(f"opacity preset must be one of {sorted(OPACITY_PRESETS)}")
    return np.clip(np.asarray(OPACITY_PRESETS[preset]) * float(scale), 0.0, 1.0).tolist()


def mask_volume(mask: np.ndarray, grid: VolumeGrid, name: str) -> Volume:
    return Volume(np.asarray(mask, dtype=np.uint8), grid, "label", {1: name})


class Scene:
    """A plotter whose layers are addressed by name: ``volume``, ``slice-<axis>``, surfaces, ``frame``."""

    def __init__(self, plotter: Any) -> None:
        import vtk

        self.plotter = plotter
        self.actors: dict[str, Any] = {}
        self.kinds: dict[str, str] = {}
        self._clip = vtk.vtkPlane()
        self._clip_enabled = False
        self.plotter.set_background(BACKGROUND)

    # ------------------------------------------------------------------ bookkeeping
    def _store(self, name: str, kind: str, actor: Any) -> Any:
        self.actors[name], self.kinds[name] = actor, kind
        self._apply_clip(name)
        return actor

    def remove(self, name: str) -> None:
        if name in self.actors:
            self.plotter.remove_actor(self.actors.pop(name), render=False)
            self.kinds.pop(name, None)

    def set_visible(self, name: str, visible: bool) -> None:
        if name in self.actors:
            self.actors[name].SetVisibility(bool(visible))

    def is_visible(self, name: str) -> bool:
        return name in self.actors and bool(self.actors[name].GetVisibility())

    def set_opacity(self, name: str, opacity: float) -> None:
        if name in self.actors and self.kinds[name] != "volume":
            self.actors[name].GetProperty().SetOpacity(float(opacity))

    # ------------------------------------------------------------------ layers
    def set_volume(
        self,
        volume: Volume | None,
        *,
        preset: str = "soft",
        scale: float = 1.0,
        window: Sequence[float] = (0.0, 1.0),
        visible: bool = True,
    ) -> None:
        """Volume-render an intensity volume through an opacity preset scaled by ``scale``."""
        self.remove("volume")
        if volume is None:
            return
        actor = self.plotter.add_volume(
            volume_to_pyvista(volume),
            scalars="intensity",
            clim=(float(window[0]), float(window[1])),
            cmap="gray",
            opacity=opacity_curve(preset, scale),
            show_scalar_bar=False,
            name="volume",
            render=False,
        )
        self._store("volume", "volume", actor).SetVisibility(bool(visible))
        self.style_volume(preset=preset, scale=scale, window=window)

    def set_slice_window(self, window: Sequence[float]) -> None:
        """Re-map the slices' grey levels in place (no re-slicing)."""
        for axis in range(3):
            name = f"slice-{axis}"
            if name in self.actors:
                self.actors[name].GetMapper().SetScalarRange(float(window[0]), float(window[1]))

    def style_volume(self, *, preset: str = "soft", scale: float = 1.0, window: Sequence[float] = (0.0, 1.0)) -> None:
        """Re-map grey levels and opacity of the drawn volume in place (cheap enough for live sliders)."""
        import vtk

        if "volume" not in self.actors:
            return
        lo, hi = float(window[0]), float(window[1])
        if not hi > lo:
            hi = lo + 1e-3
        colour = vtk.vtkColorTransferFunction()
        colour.AddRGBPoint(lo, 0.0, 0.0, 0.0)
        colour.AddRGBPoint(hi, 1.0, 1.0, 1.0)
        opacity = vtk.vtkPiecewiseFunction()
        curve = opacity_curve(preset, scale)
        for x, y in zip(np.linspace(lo, hi, len(curve)), curve, strict=True):
            opacity.AddPoint(float(x), float(y))
        prop = self.actors["volume"].GetProperty()
        prop.SetColor(colour)
        prop.SetScalarOpacity(opacity)

    def set_slices(
        self,
        volume: Volume | None,
        indices: Sequence[int],
        *,
        window: Sequence[float] = (0.0, 1.0),
        opacity: float = 0.75,
        visible: bool = True,
    ) -> None:
        """Three orthogonal physical slices of ``volume`` at grid indices ``(i, j, k)``."""
        for axis in range(3):
            self.remove(f"slice-{axis}")
        if volume is None:
            return
        image = volume_to_pyvista(volume)
        grid = volume.grid
        for axis, index in enumerate(indices):
            ijk = (np.asarray(grid.shape_xyz, dtype=float) - 1) / 2
            ijk[axis] = int(np.clip(index, 0, grid.shape_xyz[axis] - 1))
            mesh = image.slice(normal=grid.direction[:, axis], origin=grid.index_to_world(ijk))
            if not mesh.n_points:
                continue
            actor = self.plotter.add_mesh(
                mesh,
                scalars="intensity",
                clim=(float(window[0]), float(window[1])),
                cmap="gray",
                opacity=float(opacity),
                show_scalar_bar=False,
                name=f"slice-{axis}",
                reset_camera=False,
                render=False,
            )
            self._store(f"slice-{axis}", "slice", actor).SetVisibility(bool(visible))

    def set_surface(
        self, name: str, labels: Volume | None, label: int, colour: str, *, opacity: float = 0.55, visible: bool = True
    ) -> bool:
        """Isosurface of one label id; returns whether anything was drawn (empty labels draw nothing)."""
        self.remove(name)
        if labels is None:
            return False
        mesh = label_surface(labels, label)
        if mesh.n_points == 0:
            return False
        actor = self.plotter.add_mesh(
            mesh, color=colour, opacity=float(opacity), name=name, reset_camera=False, render=False, smooth_shading=True
        )
        self._store(name, "surface", actor).SetVisibility(bool(visible))
        return True

    def set_frame(
        self,
        image: np.ndarray | None,
        pose: np.ndarray | None = None,
        spacing_rc: tuple[float, float] = (1.0, 1.0),
        *,
        visible: bool = True,
    ) -> None:
        """A 2D frame drawn at its pose (pixel centres exactly where the pose puts them), with a yellow edge."""
        self.remove("frame")
        self.remove("frame-edge")
        if image is None or pose is None:
            return
        grid = frame_grid(pose, image.shape, spacing_rc)
        plane = volume_to_pyvista(Volume(np.asarray(image, dtype=np.float32)[None], grid))
        frame = self.plotter.add_mesh(
            plane,
            scalars="intensity",
            clim=(0.0, 1.0),
            cmap="gray",
            show_scalar_bar=False,
            lighting=False,
            name="frame",
            reset_camera=False,
            render=False,
        )
        edge = self.plotter.add_mesh(
            plane.outline(), color=FRAME_EDGE_COLOUR, line_width=3, name="frame-edge", reset_camera=False, render=False
        )
        self._store("frame", "frame", frame).SetVisibility(bool(visible))
        self._store("frame-edge", "frame", edge).SetVisibility(bool(visible))

    # ------------------------------------------------------------------ clipping
    def set_clip(self, enabled: bool, axis: int = 0, fraction: float = 0.5, grid: VolumeGrid | None = None) -> None:
        """Cut away everything on the positive side of a plane normal to grid axis ``axis``."""
        self._clip_enabled = bool(enabled) and grid is not None
        if grid is not None:
            ijk = (np.asarray(grid.shape_xyz, dtype=float) - 1) / 2
            ijk[axis] = float(np.clip(fraction, 0.0, 1.0)) * (grid.shape_xyz[axis] - 1)
            self._clip.SetOrigin(*grid.index_to_world(ijk))
            self._clip.SetNormal(*(-grid.direction[:, axis]))
        for name in self.actors:
            self._apply_clip(name)

    def _apply_clip(self, name: str) -> None:
        if self.kinds.get(name) not in CLIPPED_KINDS:
            return
        mapper = self.actors[name].GetMapper()
        mapper.RemoveAllClippingPlanes()
        if self._clip_enabled:
            mapper.AddClippingPlane(self._clip)

    @property
    def clipping(self) -> bool:
        return self._clip_enabled

    # ------------------------------------------------------------------ camera and output
    def reset_camera(self) -> None:
        self.plotter.view_isometric()
        self.plotter.reset_camera()

    def screenshot(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.plotter.render()
        cast(Any, self.plotter).screenshot(str(path))
        return path
