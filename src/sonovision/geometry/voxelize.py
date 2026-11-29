"""Solid voxelisation of a closed triangle mesh by voxel-centre containment.

A voxel is foreground exactly when its centre lies inside the mesh, so the voxelised volume
converges on the mesh volume instead of carrying the extra shell of surface-touching voxels that
a "mark every voxel the surface passes through, then fill" voxelisation adds (about +10 % volume
and a 0.3 to 0.4 mm outward shift for bone-sized shapes at 0.5 mm pitch).

Containment is the winding number along +z: one ray per (x, y) column of voxel centres, counting
+1 where it enters the surface and -1 where it leaves. No spatial index is needed (trimesh's own
``contains`` requires ``rtree`` or ``embree``).
"""

from __future__ import annotations

import numpy as np

#: Upper bound on (triangle, column) candidates tested at once; bounds peak memory, not the result.
_MAX_PAIRS = 2_000_000


def voxelize_closed_mesh(vertices: np.ndarray, faces: np.ndarray, pitch: float) -> tuple[np.ndarray, np.ndarray]:
    """Occupancy of a closed triangle mesh on a world-anchored lattice.

    Returns ``(occupancy, low_index)``: a boolean array indexed ``[x, y, z]`` and the integer lattice
    index of its first voxel. Voxel ``(i, j, k)`` has its centre at ``(low_index + (i, j, k)) * pitch``,
    so lattices of different meshes at one pitch coincide. The lattice spans the mesh bounding box.

    A centre exactly on the surface counts as inside on the low side of each axis and outside on the
    high side, so an axis-aligned box whose faces lie on voxel centres keeps its exact volume.

    Every edge must be shared by exactly two triangles with consistent winding (a watertight,
    consistently oriented mesh); a ray whose entries and exits do not balance raises ``ValueError``.
    A voxel is inside where the winding number is non-zero, so closed components that overlap (the
    separately segmented bones of a merged model) give their union, and an oppositely oriented shell
    inside another is a cavity.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise ValueError("vertices must be [V, 3] and faces a non-empty [F, 3]")
    if not np.isfinite(pitch) or pitch <= 0 or not np.isfinite(vertices).all():
        raise ValueError("pitch must be positive and vertices finite")
    low = np.floor(vertices.min(0) / pitch).astype(np.int64)
    high = np.ceil(vertices.max(0) / pitch).astype(np.int64)
    nx, ny, nz = (int(n) for n in high - low + 1)
    origin = low * pitch  # world position of the centre of voxel (0, 0, 0)

    triangles = vertices[faces]  # [F, 3 corners, 3 xyz]
    x, y, z = triangles[..., 0], triangles[..., 1], triangles[..., 2]
    # Columns whose centres can fall in each triangle's xy footprint (a superset; the edge rule decides).
    i_lo = np.clip(np.floor((x.min(1) - origin[0]) / pitch).astype(np.int64), 0, nx - 1)
    i_hi = np.clip(np.ceil((x.max(1) - origin[0]) / pitch).astype(np.int64), 0, nx - 1)
    j_lo = np.clip(np.floor((y.min(1) - origin[1]) / pitch).astype(np.int64), 0, ny - 1)
    j_hi = np.clip(np.ceil((y.max(1) - origin[1]) / pitch).astype(np.int64), 0, ny - 1)
    width = i_hi - i_lo + 1
    counts = width * (j_hi - j_lo + 1)

    # Each projected edge with its endpoints ordered by y. Two triangles sharing an edge then evaluate
    # the identical expression for it, so a centre that projects onto the edge (or within rounding of
    # it) is claimed by exactly one of them and the entries and exits of a closed mesh stay balanced.
    x_next, y_next = np.roll(x, -1, axis=1), np.roll(y, -1, axis=1)
    swap = y > y_next
    edge_x0, edge_y0 = np.where(swap, x_next, x), np.where(swap, y_next, y)
    edge_x1, edge_y1 = np.where(swap, x, x_next), np.where(swap, y, y_next)
    rise = edge_y1 - edge_y0
    slope = np.divide(edge_x1 - edge_x0, rise, out=np.zeros_like(rise), where=rise > 0)

    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    z_low, z_high = z.min(1), z.max(1)

    winding = np.zeros((nx, ny, nz + 1), dtype=np.int8)
    cumulative = np.cumsum(counts)
    start = 0
    while start < len(faces):
        budget = (cumulative[start - 1] if start else 0) + _MAX_PAIRS
        stop = max(start + 1, int(np.searchsorted(cumulative, budget, side="right")))
        chunk_counts = counts[start:stop]
        face = np.repeat(np.arange(start, stop), chunk_counts)
        local = np.arange(len(face)) - np.repeat(np.cumsum(chunk_counts) - chunk_counts, chunk_counts)
        ci = i_lo[face] + local % width[face]
        cj = j_lo[face] + local // width[face]
        px, py = origin[0] + ci * pitch, origin[1] + cj * pitch
        inside = np.zeros(len(face), dtype=bool)
        for edge in range(3):  # crossing number of a +x ray from the centre against the triangle's edges
            y0 = edge_y0[face, edge]
            crosses = (y0 <= py) & (py < edge_y1[face, edge])
            crosses &= edge_x0[face, edge] + (py - y0) * slope[face, edge] > px
            inside ^= crosses
        face, ci, cj, px, py = face[inside], ci[inside], cj[inside], px[inside], py[inside]
        n = normal[face]
        tilt = n[:, 0] * (px - triangles[face, 0, 0]) + n[:, 1] * (py - triangles[face, 0, 1])
        # A triangle seen edge-on is hit only within rounding of its footprint; any z in its range will do.
        z_hit = triangles[face, 0, 2] - np.divide(tilt, n[:, 2], out=np.zeros_like(tilt), where=n[:, 2] != 0)
        z_hit = np.clip(z_hit, z_low[face], z_high[face])
        # First voxel centre at or above the crossing: the winding number changes from there upwards.
        ck = np.clip(np.ceil((z_hit - origin[2]) / pitch).astype(np.int64), 0, nz)
        # A face whose normal points down is crossed on the way in, one whose normal points up on the way out.
        np.add.at(winding, (ci, cj, ck), -np.sign(n[:, 2]).astype(np.int8))
        start = stop
    np.cumsum(winding, axis=2, dtype=np.int8, out=winding)
    if winding[..., -1].any():
        raise ValueError("mesh is not closed and consistently oriented: a ray's surface crossings do not balance")
    return winding[..., :-1] != 0, low
