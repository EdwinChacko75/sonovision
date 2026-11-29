"""Reference-vs-reconstruction comparisons on the reconstruction's own grid, for display.

Pure NumPy. The *display grid* is the reconstruction lattice. References are resampled onto it
(trilinear intensity, nearest labels) with an explicit support mask, so nothing outside the
reference is invented, and errors use the foreground union exactly like the scored Dice. The
scored metrics themselves are computed by the pipeline on the reference lattice; the quantities
here describe pictures and agree with those metrics only to within the resampling (on TRUSTED 263L
about 0.001 Dice). :attr:`LabelComparison.outside_grid_reference_voxels` counts the expert voxels
the display grid cannot show at all, which the scored Dice counts as missed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_erosion

from sonovision.data.types import Volume, VolumeGrid
from sonovision.geometry.resample import resample_reference
from sonovision.geometry.transforms import resample_plane
from sonovision.viz.diagnostics import segmentation_errors

#: ``segmentation_errors`` codes used for display (3, wrong class, cannot occur on foreground masks).
AGREE, FALSE_POSITIVE, FALSE_NEGATIVE, OUTSIDE_REFERENCE = 0, 1, 2, 4


@dataclass(frozen=True)
class IntensityComparison:
    """Reference intensity on the display grid and where it exists."""

    reference: Volume
    support: np.ndarray

    def difference(self, reconstruction: Volume) -> np.ndarray:
        """Signed ``reconstruction - reference`` (float32), NaN where the reference has no support."""
        if not reconstruction.grid.same_geometry(self.reference.grid):
            raise ValueError("the reconstruction is not on this comparison's display grid")
        diff = reconstruction.array.astype(np.float32) - self.reference.array.astype(np.float32)
        return np.where(self.support, diff, np.float32(np.nan))


def compare_intensity(reconstruction: Volume, reference: Volume) -> IntensityComparison:
    if reference.kind != "intensity":
        raise ValueError("the intensity reference must be an intensity volume")
    on_grid, support = resample_reference(reference, reconstruction.grid)
    return IntensityComparison(on_grid.with_array(on_grid.array.astype(np.float32)), support)


def reference_labels_on_grid(reference: Volume, grid: VolumeGrid) -> tuple[Volume, np.ndarray]:
    """Expert labels (all classes kept) on the display grid, 0 outside support, and that support."""
    if reference.kind != "label":
        raise ValueError("reference labels must be a label volume")
    return resample_reference(reference, grid)


def outside_grid_voxels(labels: Volume, grid: VolumeGrid) -> int:
    """Foreground voxels of ``labels`` the scored Dice counts as missed because ``grid`` cannot reach them.

    The pipeline resamples the prediction onto the reference lattice with
    :func:`resample_reference`, which is zero outside ``grid``'s voxel-centre domain
    ``[0, n - 1]`` (with the same round-off tolerance), so these are the expert voxels whose centres
    fall outside that domain.
    """
    ijk = np.argwhere(labels.array > 0)[:, ::-1]  # (k, j, i) -> (i, j, k)
    if not len(ijk):
        return 0
    target = grid.world_to_index(labels.grid.index_to_world(ijk.astype(np.float64)))
    upper = np.asarray(grid.shape_xyz, dtype=np.float64) - 1
    inside = np.all((target >= -1e-7) & (target <= upper + 1e-7), axis=1)
    return int((~inside).sum())


@dataclass(frozen=True)
class LabelComparison:
    """Predicted against expert foreground on the display grid."""

    errors: np.ndarray
    predicted: np.ndarray
    reference: np.ndarray
    support: np.ndarray
    dice: float | None
    outside_grid_reference_voxels: int
    outside_grid_reference_mm3: float

    @property
    def false_positive(self) -> np.ndarray:
        return self.errors == FALSE_POSITIVE

    @property
    def false_negative(self) -> np.ndarray:
        return self.errors == FALSE_NEGATIVE


def compare_labels(
    prediction: Volume,
    reference: Volume,
    resampled: tuple[Volume, np.ndarray] | None = None,
    outside_voxels: int | None = None,
) -> LabelComparison:
    """FP/FN of the predicted foreground against the expert foreground, on the prediction's grid.

    ``resampled`` and ``outside_voxels`` reuse :func:`reference_labels_on_grid` and
    :func:`outside_grid_voxels` for the same grid (runs that share a grid share both).
    """
    if prediction.kind != "label":
        raise ValueError("the prediction must be a label volume")
    on_grid, support = resampled if resampled is not None else reference_labels_on_grid(reference, prediction.grid)
    if not on_grid.grid.same_geometry(prediction.grid):
        raise ValueError("resampled reference labels are not on the prediction's grid")
    target = np.where(support, (on_grid.array > 0).astype(np.int16), np.int16(-1))
    predicted = prediction.array > 0
    errors = segmentation_errors(predicted.astype(np.int16), target)
    expert = target > 0
    outside = outside_grid_voxels(reference, prediction.grid) if outside_voxels is None else int(outside_voxels)
    outside_mm3 = outside * float(np.prod(reference.grid.spacing_xyz))
    # Expert tissue the grid cannot reach is missed in the scored Dice too: count it, in display voxels.
    unreachable = outside_mm3 / float(np.prod(prediction.grid.spacing_xyz))
    overlap = float(np.count_nonzero(predicted & expert & support))
    total = float(np.count_nonzero(predicted & support) + np.count_nonzero(expert)) + unreachable
    return LabelComparison(
        errors=errors,
        predicted=predicted,
        reference=expert,
        support=support,
        dice=None if total == 0 else 2.0 * overlap / total,
        outside_grid_reference_voxels=outside,
        outside_grid_reference_mm3=outside_mm3,
    )


# ---------------------------------------------------------------------------- slices and frames
def grid_slice(array: np.ndarray, axis: int, index: int) -> np.ndarray:
    """2D cut of a ``[D, H, W]`` array at grid axis ``axis`` (0 = i/x, 1 = j/y, 2 = k/z).

    Rows and columns: axis 0 gives (k, j), axis 1 gives (k, i), axis 2 gives (j, i).
    """
    if axis == 0:
        return array[:, :, index]
    if axis == 1:
        return array[:, index, :]
    if axis == 2:
        return array[index]
    raise ValueError("axis must be 0, 1 or 2")


def slice_spacing(grid: VolumeGrid, axis: int) -> tuple[float, float]:
    """Pixel size ``(row_mm, col_mm)`` of :func:`grid_slice` along ``axis``."""
    sx, sy, sz = grid.spacing_xyz
    return {0: (sz, sy), 1: (sz, sx), 2: (sy, sx)}[axis]


def frame_grid(pose: np.ndarray, shape_hw: tuple[int, int], spacing_rc: tuple[float, float]) -> VolumeGrid:
    """A one-slice lattice whose voxel centres are a frame's pixel centres in world mm.

    Index ``(i, j, 0)`` is pixel ``(row j, col i)``; drawing a frame through this grid (with
    ``Volume(image[None], frame_grid(...))``) places it where the pose says, without texture
    coordinates. Sweeps admit poses that are rigid only to a tolerance (``Sweep.rigid_atol``, up to
    0.01 for the UltraNeRF ``l2`` sweep), while a grid needs orthonormal axes: the rotation is
    replaced by its nearest rotation (polar decomposition), which moves pixels by at most that
    tolerance times their distance from the frame origin. Display only.
    """
    h, w = shape_hw
    sr, sc = spacing_rc
    pose = np.asarray(pose, dtype=np.float64)
    u, _, vt = np.linalg.svd(pose[:3, :3])
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:  # a reflection is not a pose; keep the frame's handedness
        rotation = u @ np.diag([1.0, 1.0, -1.0]) @ vt
    return VolumeGrid((1, h, w), (sc, sr, 1.0), tuple(pose[:3, 3]), rotation)


def predicted_outline(
    segmentation: Volume, pose: np.ndarray, shape_hw: tuple[int, int], spacing_rc: tuple[float, float]
) -> np.ndarray:
    """Predicted foreground on a frame (nearest reslice), as the pipeline's per-frame Dice sees it."""
    return resample_plane(segmentation, pose, shape_hw, spacing_rc, mode="nearest") > 0


# ---------------------------------------------------------------------------- images
_LUTS: dict[str, tuple[tuple[float, ...], tuple[tuple[int, int, int], ...]]] = {
    "gray": ((0.0, 1.0), ((0, 0, 0), (255, 255, 255))),
    # Blue below zero, red above (a coolwarm-like diverging map for signed differences).
    "diverging": ((0.0, 0.5, 1.0), ((59, 76, 192), (236, 236, 236), (180, 4, 38))),
    # Black to pale yellow through purple and orange (magma-like) for absolute errors.
    "error": ((0.0, 0.25, 0.5, 0.75, 1.0), ((0, 0, 4), (81, 18, 124), (183, 55, 121), (252, 137, 97), (252, 253, 191))),
}
NAN_RGB = (48, 48, 48)


def colorize(image: np.ndarray, vmin: float, vmax: float, cmap: str = "gray") -> np.ndarray:
    """``uint8 [H, W, 3]`` colours of a float image; NaN pixels are dark grey."""
    if cmap not in _LUTS:
        raise ValueError(f"cmap must be one of {sorted(_LUTS)}")
    if not vmax > vmin:
        raise ValueError("vmax must exceed vmin")
    image = np.asarray(image, dtype=np.float64)
    finite = np.isfinite(image)
    t = np.clip((np.where(finite, image, vmin) - vmin) / (vmax - vmin), 0.0, 1.0)
    stops, colours = _LUTS[cmap]
    rgb = np.stack([np.interp(t, stops, [c[channel] for c in colours]) for channel in range(3)], axis=-1)
    rgb = np.rint(rgb).astype(np.uint8)
    rgb[~finite] = NAN_RGB
    return rgb


def draw_outline(rgb: np.ndarray, mask: np.ndarray, colour: tuple[int, int, int]) -> np.ndarray:
    """Copy of ``rgb`` with the one-pixel boundary of ``mask`` painted in ``colour``."""
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != rgb.shape[:2]:
        raise ValueError("outline mask and image shapes differ")
    edge = mask & ~binary_erosion(mask, border_value=0)
    out = rgb.copy()
    out[edge] = colour
    return out


def upscale(rgb: np.ndarray, spacing_rc: tuple[float, float] = (1.0, 1.0), scale: int = 2) -> np.ndarray:
    """Nearest-neighbour enlargement with roughly square physical pixels (crisp in a browser)."""
    finest = min(spacing_rc)
    rows = max(1, round(scale * spacing_rc[0] / finest))
    cols = max(1, round(scale * spacing_rc[1] / finest))
    return np.repeat(np.repeat(rgb, rows, axis=0), cols, axis=1)


def to_png(rgb: np.ndarray) -> bytes:
    import imageio.v3 as iio

    return bytes(iio.imwrite("<bytes>", np.ascontiguousarray(rgb, dtype=np.uint8), extension=".png"))


def data_url(png: bytes) -> str:
    import base64

    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def panel_image(
    image: np.ndarray,
    *,
    vmin: float,
    vmax: float,
    cmap: str = "gray",
    outlines: Sequence[tuple[np.ndarray, tuple[int, int, int]]] = (),
    spacing_rc: tuple[float, float] = (1.0, 1.0),
    scale: int = 2,
) -> str:
    """One 2D pane as a PNG data URL: colour map, outlines, then enlargement."""
    rgb = colorize(image, vmin, vmax, cmap)
    for mask, colour in outlines:
        rgb = draw_outline(rgb, mask, colour)
    return data_url(to_png(upscale(rgb, spacing_rc, scale)))
