"""2.5D input: each frame with its previous and next frame of the same acquisition sweep as channels.

Neighbours are taken in the order the frames are given, within one ``sweep_id``; the first and last
frame of a sweep replicate themselves. Inference stacks the frames of the mask-free fitting sweep it is
given, so the neighbours of a fitting frame are the nearest fitting frames around it (withheld frames
leave gaps). Training mimics those gaps: :func:`gapped_neighbours` skips each candidate neighbour with
the withheld probability. The arrays here are plain ``[N, H, W]`` stacks, so the nnU-Net export can
use the same function to write neighbours as extra channels.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from sonovision.data.types import Sweep
from sonovision.seg.base import require_images_only


def sweep_groups(sweep_ids: Sequence[str] | None, count: int) -> list[np.ndarray]:
    """Frame indices of each acquisition sweep, in the given order (one group without ids)."""
    if sweep_ids is None:
        return [np.arange(count, dtype=np.int64)] if count else []
    if len(sweep_ids) != count:
        raise ValueError(f"{len(sweep_ids)} sweep ids for {count} frames")
    groups: dict[str, list[int]] = {}
    for index, sweep_id in enumerate(sweep_ids):
        groups.setdefault(str(sweep_id), []).append(index)
    return [np.asarray(indices, dtype=np.int64) for indices in groups.values()]


def neighbour_indices(sweep_ids: Sequence[str] | None, count: int) -> np.ndarray:
    """``[N, 3]`` indices (previous, centre, next) within each sweep; edges replicate the centre."""
    out = np.empty((count, 3), dtype=np.int64)
    for group in sweep_groups(sweep_ids, count):
        out[group, 0] = np.concatenate([group[:1], group[:-1]])
        out[group, 1] = group
        out[group, 2] = np.concatenate([group[1:], group[-1:]])
    return out


def stack_neighbours(images: np.ndarray, sweep_ids: Sequence[str] | None) -> np.ndarray:
    """Frames ``[N, H, W]`` as ``[N, 3, H, W]``: previous, centre and next frame of the same sweep."""
    images = np.asarray(images)
    if images.ndim != 3:
        raise ValueError("expected frames [N, H, W]")
    return images[neighbour_indices(sweep_ids, len(images))]


def sweep_neighbour_stack(sweep: Sweep) -> np.ndarray:
    """:func:`stack_neighbours` of an images-only sweep (masks or labels are refused, constraint C3)."""
    require_images_only(sweep, "sweep_neighbour_stack")
    return stack_neighbours(sweep.images, sweep.sweep_ids)


def gapped_neighbours(position: int, length: int, rng: np.random.Generator, drop: float) -> tuple[int, int]:
    """Positions of the previous and next kept frame of a sweep of ``length`` frames around ``position``.

    Every other frame is missing with probability ``drop`` (the withheld fraction), independently, so the
    neighbour is 1 frame away with probability ``1 - drop``, 2 away with ``drop * (1 - drop)``, and so on.
    Running off either end replicates ``position``, as at inference.
    """
    if not 0 <= position < length:
        raise ValueError("position outside the sweep")
    if not 0.0 <= drop < 1.0:
        raise ValueError("drop must be in [0, 1)")
    if drop == 0.0:
        before, after = 1, 1
    else:
        before, after = (int(v) for v in rng.geometric(1.0 - drop, size=2))
    previous = position - before if position - before >= 0 else position
    following = position + after if position + after < length else position
    return previous, following
