"""Canonical in-memory data containers and their validation.

Conventions (authoritative description in ``docs/conventions.md``):

* World coordinates are right-handed and expressed in **millimetres**.
* A 2D ultrasound frame is an array ``[H, W]``. Row index ``r`` runs along the axial
  (depth) direction and column index ``c`` along the lateral direction.
* Frame-plane physical coordinates (mm): ``x = c * spacing_rc[1]``, ``y = r * spacing_rc[0]``,
  ``z = 0``. Pixel ``(0, 0)`` is the *centre* of the top-left pixel.
* A frame pose ``T`` is a ``4x4`` homogeneous matrix mapping frame-plane coordinates to world
  coordinates: ``p_world = T @ [x, y, 0, 1]``. Columns of the rotation block are therefore the
  world directions of the lateral axis, the depth axis and the plane normal (elevational axis).
* Volumes are arrays ``[D, H, W]`` indexed ``(k, j, i)``. Voxel index ``(i, j, k)`` (x, y, z
  order) has centre ``origin_xyz + direction @ (i*sx, j*sy, k*sz)``.

Everything is NumPy on the data side; model code converts to tensors explicitly.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np

PoseSource = Literal["tracked", "simulated", "estimated", "unknown"]
VolumeKind = Literal["intensity", "label"]


class SweepValidationError(ValueError):
    """Raised when a :class:`Sweep` or :class:`Volume` violates the data conventions."""


def _as_tuple3(values: Any, name: str, dtype: type) -> tuple[Any, Any, Any]:
    try:
        out = tuple(dtype(v) for v in values)
    except (TypeError, ValueError) as exc:
        raise SweepValidationError(f"{name} must be a sequence of three numbers, got {values!r}") from exc
    if len(out) != 3:
        raise SweepValidationError(f"{name} must have length 3, got {len(out)}")
    return out  # type: ignore[return-value]


@dataclass
class VolumeGrid:
    """A voxel lattice placed in world millimetres.

    Attributes:
        shape_zyx: Array shape ``(D, H, W)``.
        spacing_xyz: Voxel size ``(sx, sy, sz)`` in mm (note: x/y/z order, not array order).
        origin_xyz: World position (mm) of the centre of voxel index ``(0, 0, 0)``.
        direction: ``3x3`` matrix whose columns are the world unit directions of the ``i``
            (x), ``j`` (y) and ``k`` (z) index axes. Identity means axis-aligned.
    """

    shape_zyx: tuple[int, int, int]
    spacing_xyz: tuple[float, float, float]
    origin_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    direction: np.ndarray = field(default_factory=lambda: np.eye(3))

    def __post_init__(self) -> None:
        self.shape_zyx = _as_tuple3(self.shape_zyx, "shape_zyx", int)
        self.spacing_xyz = _as_tuple3(self.spacing_xyz, "spacing_xyz", float)
        self.origin_xyz = _as_tuple3(self.origin_xyz, "origin_xyz", float)
        if any(s <= 0 for s in self.shape_zyx):
            raise SweepValidationError(f"shape_zyx entries must be positive, got {self.shape_zyx}")
        if any(not np.isfinite(s) or s <= 0 for s in self.spacing_xyz):
            raise SweepValidationError(f"spacing_xyz entries must be positive finite, got {self.spacing_xyz}")
        if any(not np.isfinite(o) for o in self.origin_xyz):
            raise SweepValidationError(f"origin_xyz must be finite, got {self.origin_xyz}")
        self.direction = np.asarray(self.direction, dtype=np.float64)
        if self.direction.shape != (3, 3):
            raise SweepValidationError(f"direction must be 3x3, got shape {self.direction.shape}")
        if not np.allclose(self.direction.T @ self.direction, np.eye(3), atol=1e-6):
            raise SweepValidationError("direction must be orthonormal (columns are unit axes)")

    # ------------------------------------------------------------------ properties
    @property
    def shape_xyz(self) -> tuple[int, int, int]:
        d, h, w = self.shape_zyx
        return (w, h, d)

    @property
    def spacing_zyx(self) -> tuple[float, float, float]:
        sx, sy, sz = self.spacing_xyz
        return (sz, sy, sx)

    @property
    def n_voxels(self) -> int:
        return int(np.prod(self.shape_zyx))

    @property
    def extent_xyz_mm(self) -> tuple[float, float, float]:
        """Physical size spanned by voxel centres plus one voxel (outer extent)."""
        return tuple(float(n * s) for n, s in zip(self.shape_xyz, self.spacing_xyz, strict=True))  # type: ignore[return-value]

    def same_geometry(self, other: VolumeGrid, *, atol: float = 1e-6) -> bool:
        """Whether two lattices match in shape and world mm (absolute tolerance only)."""
        return self.shape_zyx == other.shape_zyx and all(
            np.allclose(a, b, rtol=0.0, atol=atol)
            for a, b in (
                (self.spacing_xyz, other.spacing_xyz),
                (self.origin_xyz, other.origin_xyz),
                (self.direction, other.direction),
            )
        )

    # ------------------------------------------------------------------ transforms
    def index_to_world(self, ijk: np.ndarray) -> np.ndarray:
        """Map continuous voxel indices ``[..., 3]`` in (i, j, k) order to world mm."""
        ijk = np.asarray(ijk, dtype=np.float64)
        scaled = ijk * np.asarray(self.spacing_xyz)
        return scaled @ self.direction.T + np.asarray(self.origin_xyz)

    def world_to_index(self, points_xyz: np.ndarray) -> np.ndarray:
        """Map world points ``[..., 3]`` to continuous voxel indices in (i, j, k) order."""
        points = np.asarray(points_xyz, dtype=np.float64) - np.asarray(self.origin_xyz)
        local = points @ self.direction  # == direction.T @ p for each row
        return local / np.asarray(self.spacing_xyz)

    def voxel_centers_world(self) -> np.ndarray:
        """World coordinates of all voxel centres as ``[D, H, W, 3]``."""
        d, h, w = self.shape_zyx
        k, j, i = np.meshgrid(np.arange(d), np.arange(h), np.arange(w), indexing="ij")
        ijk = np.stack([i, j, k], axis=-1).astype(np.float64)
        return self.index_to_world(ijk)

    def corners_world(self) -> np.ndarray:
        """World coordinates ``[8, 3]`` of the outer corners of the lattice (half-voxel padded)."""
        lo = np.full(3, -0.5)
        hi = np.asarray(self.shape_xyz, dtype=np.float64) - 0.5
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        return self.index_to_world(corners)

    @classmethod
    def from_bounds(
        cls,
        min_xyz: np.ndarray,
        max_xyz: np.ndarray,
        spacing_xyz: tuple[float, float, float],
        margin_mm: float = 0.0,
    ) -> VolumeGrid:
        """Build an axis-aligned grid that covers ``[min_xyz, max_xyz]`` plus a margin."""
        min_xyz = np.asarray(min_xyz, dtype=np.float64) - margin_mm
        max_xyz = np.asarray(max_xyz, dtype=np.float64) + margin_mm
        if np.any(max_xyz < min_xyz):
            raise SweepValidationError(f"max_xyz {max_xyz} must be >= min_xyz {min_xyz}")
        spacing = np.asarray(spacing_xyz, dtype=np.float64)
        n_xyz = np.maximum(np.ceil((max_xyz - min_xyz) / spacing).astype(int) + 1, 1)
        shape_zyx = (int(n_xyz[2]), int(n_xyz[1]), int(n_xyz[0]))
        return cls(shape_zyx=shape_zyx, spacing_xyz=spacing_xyz, origin_xyz=tuple(min_xyz.tolist()))

    # ------------------------------------------------------------------ interop
    def to_sitk_params(self) -> dict[str, Any]:
        """Parameters for ``SimpleITK.Image.SetOrigin/SetSpacing/SetDirection``."""
        return {
            "origin": tuple(float(v) for v in self.origin_xyz),
            "spacing": tuple(float(v) for v in self.spacing_xyz),
            "direction": tuple(float(v) for v in self.direction.flatten(order="C")),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape_zyx": list(self.shape_zyx),
            "spacing_xyz": list(self.spacing_xyz),
            "origin_xyz": list(self.origin_xyz),
            "direction": self.direction.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VolumeGrid:
        return cls(
            shape_zyx=tuple(data["shape_zyx"]),
            spacing_xyz=tuple(data["spacing_xyz"]),
            origin_xyz=tuple(data.get("origin_xyz", (0.0, 0.0, 0.0))),
            direction=np.asarray(data.get("direction", np.eye(3))),
        )


@dataclass
class Volume:
    """A 3D array (intensity or integer labels) attached to a :class:`VolumeGrid`."""

    array: np.ndarray
    grid: VolumeGrid
    kind: VolumeKind = "intensity"
    labels: dict[int, str] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.array = np.asarray(self.array)
        if self.array.ndim != 3:
            raise SweepValidationError(f"Volume array must be 3D [D, H, W], got shape {self.array.shape}")
        if tuple(self.array.shape) != tuple(self.grid.shape_zyx):
            raise SweepValidationError(
                f"Volume array shape {self.array.shape} does not match grid shape_zyx {self.grid.shape_zyx}"
            )
        if self.kind == "label":
            if not np.issubdtype(self.array.dtype, np.integer):
                raise SweepValidationError(f"label volumes must have an integer dtype, got {self.array.dtype}")
            if self.labels is not None:
                present = set(np.unique(self.array).tolist())
                unknown = present - set(self.labels) - {0}
                if unknown:
                    raise SweepValidationError(
                        f"label volume contains values {sorted(unknown)} not described in labels={self.labels}"
                    )
        elif self.kind == "intensity":
            if not np.issubdtype(self.array.dtype, np.floating):
                raise SweepValidationError(f"intensity volumes must be floating point, got {self.array.dtype}")
            if not np.all(np.isfinite(self.array)):
                raise SweepValidationError("intensity volume contains NaN or Inf")
        else:
            raise SweepValidationError(f"unknown volume kind {self.kind!r}")

    @property
    def shape_zyx(self) -> tuple[int, int, int]:
        return self.grid.shape_zyx

    def with_array(
        self, array: np.ndarray, kind: VolumeKind | None = None, labels: dict[int, str] | None = None
    ) -> Volume:
        """Return a new volume on the same grid with a different array."""
        return replace(self, array=array, kind=kind or self.kind, labels=labels if labels is not None else self.labels)


@dataclass
class Sweep:
    """A set of 2D ultrasound frames with known (or estimated) poses for one subject.

    Attributes:
        images: ``[N, H, W]`` float32 intensities in ``[0, 1]``.
        poses: ``[N, 4, 4]`` float64 rigid transforms (frame plane mm -> world mm).
        spacing_rc: Pixel spacing ``(row_mm, col_mm)`` = (axial, lateral).
        subject_id: Identifier used for subject-level splitting. Never mix subjects in one sweep.
        masks: Optional ``[N, H, W]`` integer per-frame label maps aligned with ``images``.
        labels: Mapping from mask value to anatomical name (``0`` is implicit background).
        frame_ids: Per-frame identifiers (default ``"0000"``...).
        sweep_ids: Per-frame identifier of the acquisition sweep the frame belongs to.
        pose_source: Provenance of ``poses``.
        metadata: Free-form provenance (dataset name, file paths, simulation parameters...).
    """

    images: np.ndarray
    poses: np.ndarray
    spacing_rc: tuple[float, float]
    subject_id: str
    masks: np.ndarray | None = None
    labels: dict[int, str] | None = None
    frame_ids: list[str] | None = None
    sweep_ids: list[str] | None = None
    pose_source: PoseSource = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.images = np.asarray(self.images)
        self.poses = np.asarray(self.poses, dtype=np.float64)
        try:
            self.spacing_rc = (float(self.spacing_rc[0]), float(self.spacing_rc[1]))
        except (TypeError, IndexError, ValueError) as exc:
            raise SweepValidationError(f"spacing_rc must be (row_mm, col_mm), got {self.spacing_rc!r}") from exc
        if self.frame_ids is None:
            self.frame_ids = [f"{i:04d}" for i in range(len(self.images))]
        if self.sweep_ids is None:
            self.sweep_ids = ["0"] * len(self.images)
        if self.masks is not None:
            self.masks = np.asarray(self.masks)
        validate_sweep(self, rigid_atol=rigid_tolerance(self.metadata))

    def __len__(self) -> int:
        return int(self.images.shape[0])

    @property
    def n_frames(self) -> int:
        return len(self)

    @property
    def frame_shape_hw(self) -> tuple[int, int]:
        return (int(self.images.shape[1]), int(self.images.shape[2]))

    @property
    def has_masks(self) -> bool:
        return self.masks is not None

    def subset(self, indices: np.ndarray | list[int]) -> Sweep:
        """Return a sweep containing only the given frame indices (order preserved)."""
        idx = np.asarray(indices, dtype=int)
        return Sweep(
            images=self.images[idx],
            poses=self.poses[idx],
            spacing_rc=self.spacing_rc,
            subject_id=self.subject_id,
            masks=None if self.masks is None else self.masks[idx],
            labels=self.labels,
            frame_ids=[self.frame_ids[i] for i in idx],  # type: ignore[index]
            sweep_ids=[self.sweep_ids[i] for i in idx],  # type: ignore[index]
            pose_source=self.pose_source,
            metadata=dict(self.metadata),
        )

    def with_poses(self, poses: np.ndarray, pose_source: PoseSource) -> Sweep:
        """Return a copy with replaced poses (e.g. after pose estimation)."""
        return replace(self, poses=np.asarray(poses, dtype=np.float64), pose_source=pose_source)


DEFAULT_RIGID_ATOL = 1e-4


def rigid_tolerance(metadata: Mapping[str, Any]) -> float:
    """Orthonormality tolerance for pose rotations, ``metadata["rigid_atol"]`` or the default.

    Dataset adapters that knowingly admit slightly non-orthonormal source poses (the
    UltraNeRF-Studio ``l2`` sweep deviates by up to 0.010) set the key explicitly so the
    relaxation travels with the sweep through subsets, saves and reports instead of being
    patched into the validator process-wide.
    """
    value = metadata.get("rigid_atol", DEFAULT_RIGID_ATOL)
    try:
        atol = float(value)
    except (TypeError, ValueError) as exc:
        raise SweepValidationError(f"metadata['rigid_atol'] must be a positive finite float, got {value!r}") from exc
    if not np.isfinite(atol) or atol <= 0:
        raise SweepValidationError(f"metadata['rigid_atol'] must be a positive finite float, got {value!r}")
    return atol


def validate_sweep(sweep: Sweep, *, rigid_atol: float = DEFAULT_RIGID_ATOL) -> None:
    """Validate shapes, dtypes, finiteness and rigidity of a :class:`Sweep`.

    Raises:
        SweepValidationError: with an actionable message describing the first violation.
    """
    images, poses = sweep.images, sweep.poses
    if images.ndim != 3:
        raise SweepValidationError(f"images must be [N, H, W], got shape {images.shape}")
    n = images.shape[0]
    if n == 0:
        raise SweepValidationError("sweep contains no frames")
    if not np.issubdtype(images.dtype, np.floating):
        raise SweepValidationError(
            f"images must be floating point in [0, 1] (got dtype {images.dtype}); "
            "normalise with sonovision.data.preprocess.normalize_intensity"
        )
    if not np.all(np.isfinite(images)):
        raise SweepValidationError("images contain NaN or Inf")
    lo, hi = float(images.min()), float(images.max())
    if lo < -1e-6 or hi > 1 + 1e-6:
        raise SweepValidationError(f"images must lie in [0, 1], got range [{lo:.4g}, {hi:.4g}]")
    if poses.shape != (n, 4, 4):
        raise SweepValidationError(f"poses must be [N, 4, 4] with N={n}, got shape {poses.shape}")
    if not np.all(np.isfinite(poses)):
        raise SweepValidationError("poses contain NaN or Inf")
    if not np.allclose(poses[:, 3, :], np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-8):
        raise SweepValidationError("poses must be homogeneous: last row must equal [0, 0, 0, 1]")
    rot = poses[:, :3, :3]
    gram = np.einsum("nij,nik->njk", rot, rot)
    if not np.allclose(gram, np.eye(3), atol=rigid_atol):
        worst = int(np.argmax(np.abs(gram - np.eye(3)).reshape(n, -1).max(axis=1)))
        raise SweepValidationError(
            f"pose rotation blocks must be orthonormal (frame {worst} deviates by "
            f"{np.abs(gram[worst] - np.eye(3)).max():.3g} > {rigid_atol}); poses are mm-rigid transforms, "
            "not pixel transforms - apply spacing before building poses"
        )
    dets = np.linalg.det(rot)
    if np.any(dets < 0):
        raise SweepValidationError("pose rotation blocks must be proper rotations (det=+1), found reflections")
    if any(not np.isfinite(s) or s <= 0 for s in sweep.spacing_rc):
        raise SweepValidationError(f"spacing_rc must be positive finite mm, got {sweep.spacing_rc}")
    if sweep.masks is not None:
        if sweep.masks.shape != images.shape:
            raise SweepValidationError(f"masks shape {sweep.masks.shape} must equal images shape {images.shape}")
        if not np.issubdtype(sweep.masks.dtype, np.integer):
            raise SweepValidationError(f"masks must be integer label maps, got dtype {sweep.masks.dtype}")
        if sweep.labels is not None:
            unknown = set(np.unique(sweep.masks).tolist()) - set(sweep.labels) - {0}
            if unknown:
                raise SweepValidationError(
                    f"masks contain values {sorted(unknown)} not described in labels={sweep.labels}"
                )
    if sweep.frame_ids is None or len(sweep.frame_ids) != n:
        raise SweepValidationError("frame_ids must have one entry per frame")
    if sweep.sweep_ids is None or len(sweep.sweep_ids) != n:
        raise SweepValidationError("sweep_ids must have one entry per frame")
    if not sweep.subject_id:
        raise SweepValidationError("subject_id must be a non-empty string")
