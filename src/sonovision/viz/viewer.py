"""Interactive PyVista educational viewer with physically placed volume exports.

All geometry uses project world millimetres. Surfaces are display isosurfaces of
voxel labels, not anatomical validation. This module has no fitting/evaluation role.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

from sonovision.data.io import write_json
from sonovision.data.types import Sweep, Volume
from sonovision.geometry.transforms import resample_plane

DISCLAIMER = "SonoVision — EDUCATIONAL ONLY. Not for diagnosis or commercial use."
LABEL_COLORS = (
    "tomato",
    "royalblue",
    "gold",
    "mediumseagreen",
    "orchid",
    "cyan",
    "darkorange",
    "slateblue",
    "yellowgreen",
    "deeppink",
    "turquoise",
    "sienna",
)


def label_color(label: int) -> str:
    """Colour of a label id; the same id keeps its colour in every case, view and viewer."""
    if label < 1:
        raise ValueError("label ids start at 1")
    return LABEL_COLORS[(label - 1) % len(LABEL_COLORS)]


def label_colors(labels: Iterable[int]) -> dict[int, str]:
    """Colours of the positive label ids present: by id where possible, never shared within one volume.

    Ids keep their :func:`label_color` across cases; an id whose colour another id in the same
    volume already has (ids 12 apart) takes the next unused palette colour instead.
    """
    colours: dict[int, str] = {}
    for label in sorted({int(value) for value in labels if int(value) > 0}):
        colour = label_color(label)
        if colour in colours.values():
            colour = next((c for c in LABEL_COLORS if c not in colours.values()), colour)
        colours[label] = colour
    return colours


def volume_to_pyvista(volume: Volume) -> Any:
    """Map [D,H,W] voxel-centre samples to VTK point data without axis transposition."""
    import pyvista as pv

    grid = pv.ImageData(
        dimensions=volume.grid.shape_xyz,
        spacing=volume.grid.spacing_xyz,
        origin=volume.grid.origin_xyz,
    )
    # VTK's direction API also works with PyVista 0.44, before direction_matrix
    # was exposed as a constructor argument in PyVista 0.45.
    grid.SetDirectionMatrix(*volume.grid.direction.ravel().tolist())
    grid.point_data["labels" if volume.kind == "label" else "intensity"] = volume.array.ravel(order="C")
    return grid


def label_surface(segmentation: Volume, label: int) -> Any:
    """Return an unsmoothed 0.5 isosurface of one binary label in world mm."""
    import pyvista as pv

    if segmentation.kind != "label":
        raise ValueError("segmentation must be a label volume")
    if min(segmentation.shape_zyx) < 2:
        return pv.PolyData()
    # Contour in voxel-index space and place the vertices with the grid's own index-to-world map.
    # Contouring the oriented image itself does not apply its direction matrix, which misplaces the
    # surface of any grid whose axes are rotated against world.
    index_grid = pv.ImageData(dimensions=segmentation.grid.shape_xyz)
    index_grid.point_data["foreground"] = (segmentation.array == label).astype(np.float32).ravel(order="C")
    surface = index_grid.contour([0.5], scalars="foreground")
    surface.points = segmentation.grid.index_to_world(np.asarray(surface.points, dtype=np.float64))
    return surface


class EducationalViewer:
    """Rotate/zoom anatomy, slide three physical slices, toggle labels and compare frames.

    ``sweep`` enables a frame slider and side-by-side original/reconstructed views.
    The reconstructed comparison uses trilinear volume sampling at the original pose.
    Offscreen mode uses the same scene and supports screenshots in EGL environments.
    """

    def __init__(
        self,
        volume: Volume,
        segmentation: Volume | None = None,
        sweep: Sweep | None = None,
        off_screen: bool = False,
        window_size: tuple[int, int] = (1280, 900),
        interactive: bool = True,
    ) -> None:
        import pyvista as pv

        if volume.kind != "intensity":
            raise ValueError("Viewer volume must be intensity")
        if segmentation is not None:
            if segmentation.kind != "label":
                raise ValueError("Viewer segmentation must be a label volume")
            if not volume.grid.same_geometry(segmentation.grid):
                raise ValueError("Viewer intensity/segmentation physical grids must match")
        self.volume = volume
        self.segmentation = segmentation
        self.sweep = sweep
        self.grid = volume_to_pyvista(volume)
        # PyVista exposes dynamically wrapped VTK methods; keep that optional API boundary explicit.
        self.plotter = cast(
            Any,
            pv.Plotter(
                off_screen=off_screen, window_size=list(window_size), shape=(1, 3) if sweep is not None else (1, 1)
            ),
        )
        self.label_actors: dict[int, Any] = {}
        self.label_meshes: dict[int, Any] = {}
        self.slice_indices: dict[int, int] = {}
        self._comparison_grids: list[Any] = []
        self._comparison_titles: list[Any] = []
        self.frame_index = 0
        self.plotter.set_background("#182431", all_renderers=True)
        self.plotter.add_text(DISCLAIMER, position="upper_left", font_size=8, color="white", name="disclaimer")
        if self.volume.metadata.get("display_notice"):
            self.plotter.add_text(
                str(self.volume.metadata["display_notice"]),
                position="lower_left",
                font_size=7,
                color="white",
                name="display-notice",
            )
        self.plotter.add_volume(
            self.grid,
            scalars="intensity",
            clim=(0, 1),
            cmap="gray",
            opacity=[0, 0, 0.03, 0.12, 0.35],
            show_scalar_bar=False,
            name="intensity-volume",
        )
        self.plotter.add_axes()
        self.plotter.show_bounds(
            grid="front",
            location="outer",
            all_edges=True,
            color="white",
            xtitle="x (mm)",
            ytitle="y (mm)",
            ztitle="z (mm)",
            font_size=8,
            n_xlabels=3,
            n_ylabels=3,
            n_zlabels=3,
            fmt="%.0f",
        )
        for axis, n in enumerate(volume.grid.shape_xyz):
            middle = (n - 1) // 2
            self.set_slice(axis, middle)
            if interactive and n > 1:
                y = 0.08 + axis * 0.07
                self.plotter.add_slider_widget(
                    lambda value, axis=axis: self.set_slice(axis, round(value)),
                    rng=(0, n - 1),
                    value=middle,
                    title=f"{'ijk'[axis]} slice",
                    pointa=(0.1, y),
                    pointb=(0.9, y),
                    style="modern",
                    title_height=0.018,
                )
        if segmentation is not None:
            labels = [int(v) for v in np.unique(segmentation.array) if v > 0]  # negatives mark ignored voxels
            colours = label_colors(labels)
            for pos, label in enumerate(labels):
                mesh = label_surface(segmentation, label)
                if mesh.n_points == 0:
                    continue
                self.label_meshes[label] = mesh
                color = colours[label]
                self.label_actors[label] = self.plotter.add_mesh(mesh, color=color, opacity=0.55, name=f"label-{label}")
                name = (segmentation.labels or {}).get(label, f"label {label}")
                if interactive:
                    self.plotter.add_checkbox_button_widget(
                        lambda value, label=label: self.set_label_visible(label, value),
                        value=True,
                        position=(8, 30 + 32 * pos),
                        size=20,
                        color_on=color,
                    )
                self.plotter.add_text(name, position=(34, 32 + 32 * pos), font_size=9, color=color)
        self.plotter.view_isometric()
        self.plotter.reset_camera()
        if sweep is not None:
            self._build_comparison(interactive)
        self.plotter.subplot(0, 0)

    def set_slice(self, axis: int, index: int) -> None:
        """Move a slice along a grid axis; rotations and anisotropic spacing are respected."""
        if axis not in {0, 1, 2} or not 0 <= index < self.volume.grid.shape_xyz[axis]:
            raise ValueError("Invalid slice axis/index")
        self.plotter.subplot(0, 0)
        self.slice_indices[axis] = index
        ijk = (np.asarray(self.volume.grid.shape_xyz, dtype=float) - 1) / 2
        ijk[axis] = index
        origin = self.volume.grid.index_to_world(ijk)
        mesh = self.grid.slice(normal=self.volume.grid.direction[:, axis], origin=origin)
        if mesh.n_points:
            self.plotter.add_mesh(
                mesh,
                scalars="intensity",
                clim=(0, 1),
                cmap="gray",
                opacity=0.75,
                show_scalar_bar=False,
                name=f"slice-{axis}",
                reset_camera=False,
            )

    def set_label_visible(self, label: int, visible: bool) -> None:
        if label not in self.label_actors:
            raise KeyError(label)
        self.label_actors[label].SetVisibility(bool(visible))

    def _build_comparison(self, interactive: bool) -> None:
        import pyvista as pv

        assert self.sweep is not None
        h, w = self.sweep.frame_shape_hw
        for panel, title in ((1, "Original ultrasound"), (2, "Reconstructed plane")):
            self.plotter.subplot(0, panel)
            grid = pv.ImageData(dimensions=(w, h, 1), spacing=(*self.sweep.spacing_rc[::-1], 1))
            grid.point_data["intensity"] = np.zeros(h * w, dtype=np.float32)
            self._comparison_grids.append(grid)
            self.plotter.add_mesh(grid, scalars="intensity", clim=(0, 1), cmap="gray", show_scalar_bar=False)
            self.plotter.add_text(title, position="upper_left", color="white", font_size=11)
            self._comparison_titles.append(self.plotter.add_text("", position=(8, 32), color="white", font_size=8))
            center = np.asarray(grid.center)
            distance = max(w * self.sweep.spacing_rc[1], h * self.sweep.spacing_rc[0]) * 2
            self.plotter.camera_position = [center + np.array([0, 0, -distance]), center, [0, -1, 0]]
            self.plotter.enable_parallel_projection()
            self.plotter.reset_camera()
        if interactive and len(self.sweep) > 1:
            self.plotter.subplot(0, 1)
            self.plotter.add_slider_widget(
                lambda value: self.set_frame(round(value)),
                rng=(0, len(self.sweep) - 1),
                value=0,
                title="Frame",
                pointa=(0.1, 0.1),
                pointb=(0.9, 0.1),
                style="modern",
            )
        self.set_frame(0)

    def set_frame(self, index: int) -> None:
        """Update both comparison panes to one acquired frame and its physical reslice."""
        if self.sweep is None or not 0 <= index < len(self.sweep):
            raise ValueError("No sweep or invalid frame index")
        self.frame_index = index
        reconstructed = resample_plane(
            self.volume, self.sweep.poses[index], self.sweep.frame_shape_hw, self.sweep.spacing_rc, mode="linear"
        )
        for grid, image, title in zip(
            self._comparison_grids, (self.sweep.images[index], reconstructed), self._comparison_titles, strict=True
        ):
            grid.point_data["intensity"] = image.ravel()
            frame_id = self.sweep.frame_ids[index] if self.sweep.frame_ids else str(index)
            title.SetInput(f"{self.sweep.subject_id} / frame {frame_id}")

    def export(self, directory: str | Path, formats: Sequence[str] = ("vti", "stl", "png")) -> dict[str, str]:
        """Export physical VTI volumes, label STL surfaces and the visible scene PNG."""
        if not formats or set(formats) - {"vti", "stl", "png"}:
            raise ValueError("Viewer export formats must be a nonempty subset of vti, stl, png")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        outputs: dict[str, str] = {}
        if "vti" in formats:
            outputs["volume"] = str(directory / "reconstruction.vti")
            self.grid.save(outputs["volume"])
        if "vti" in formats and self.segmentation is not None:
            outputs["segmentation"] = str(directory / "segmentation.vti")
            volume_to_pyvista(self.segmentation).save(outputs["segmentation"])
        if "stl" in formats:
            for label, mesh in self.label_meshes.items():
                outputs[f"label_{label}"] = str(directory / f"label_{label}.stl")
                mesh.save(outputs[f"label_{label}"])
        if "png" in formats:
            outputs["image"] = str(directory / "viewer.png")
            self.plotter.screenshot(outputs["image"])
        write_json(
            directory / "manifest.json",
            {
                "disclaimer": DISCLAIMER,
                "grid": self.volume.grid.to_dict(),
                "volume_semantics": self.volume.metadata.get("volume_semantics", "reconstructed intensity volume"),
                "labels": None if self.segmentation is None else self.segmentation.labels,
                "exports": {key: Path(value).name for key, value in outputs.items()},
            },
        )
        return outputs

    def show(self) -> None:
        self.plotter.show()

    def close(self) -> None:
        self.plotter.close()
