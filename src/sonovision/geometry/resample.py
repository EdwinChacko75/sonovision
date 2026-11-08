"""Physical-space volume resampling for evaluation, never reconstruction initialization."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates

from sonovision.data.types import Volume, VolumeGrid


def resample_reference(volume: Volume, target_grid: VolumeGrid) -> tuple[Volume, np.ndarray]:
    """Resample a reference onto a target lattice and return its valid centre-domain support.

    Reference labels use nearest-neighbour interpolation; intensities use trilinear.
    Uncovered output centres receive zero, but the separate support mask prevents these
    invented outside values from being scored as reference background/intensity.
    """
    output = np.empty(target_grid.shape_zyx, dtype=volume.array.dtype)
    support = np.empty(target_grid.shape_zyx, dtype=bool)
    height, width = target_grid.shape_zyx[1:]
    j, i = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    upper = np.asarray(volume.grid.shape_xyz) - 1
    for k in range(target_grid.shape_zyx[0]):
        indices = np.stack([i, j, np.full_like(i, k)], axis=-1)
        world = target_grid.index_to_world(indices)
        source_indices = volume.grid.world_to_index(world)
        # Round-off at an exactly shared physical boundary must not create false missing support.
        inside = np.all((source_indices >= -1e-7) & (source_indices <= upper + 1e-7), axis=-1)
        source_indices = np.clip(source_indices, 0, upper)
        samples = map_coordinates(
            volume.array,
            source_indices[..., [2, 1, 0]].reshape(-1, 3).T,
            order=0 if volume.kind == "label" else 1,
            mode="constant",
            cval=0,
        )
        output[k] = np.where(inside, samples.reshape(height, width), 0)
        support[k] = inside
    return Volume(output, target_grid, volume.kind, volume.labels, dict(volume.metadata)), support


def resample_volume(volume: Volume, target_grid: VolumeGrid) -> Volume:
    """Convenience wrapper; use :func:`resample_reference` when scoring partial overlap."""
    return resample_reference(volume, target_grid)[0]
