"""SegThy: real tracked 3D thyroid ultrasound of healthy volunteers with expert labels (TUM CAMP).

Source: Krönke et al., "Tracked 3D ultrasound and deep neural network-based thyroid segmentation
reduce interobserver variability in thyroid volumetry", PLOS ONE 2022,
https://doi.org/10.1371/journal.pone.0268550. Dataset page
https://www.cs.cit.tum.de/camp/publications/segthy-dataset/ (US_data.zip, CC BY: cite the authors).

The release holds **compounded 3D volumes** (0.12 mm isotropic, uint8 0..247), not raw 2D frames:
``ground_truth_data`` (32 scans with hand-drawn thyroid / carotid / jugular labels) and
``network_results`` (~505 scans with the authors' network thyroid labels). Each scan is resliced
into posed 2D frames, so the frames carry real texture but no acquisition physics of their own
(see :mod:`sonovision.data.reslice`); poses are exact by construction and the 3D label volume is
kept aside as the evaluation reference.

This adapter reproduces Tanish's benchmark loader (``bench/segthy.py``) frame for frame in its
default ``layout="axis_aligned"``: intensities divided by 247, 4x block mean, labels sampled at
the centre of every downsampled voxel (4/5 merged into 2/3), two perpendicular linear sweeps
(sagittal along x, transverse along z) of ``frame_step_mm`` spacing, one frame size for both
sweeps (centre-cropped to the narrower direction). ``layout="trajectories"`` instead uses the
TRUSTED-style :func:`~sonovision.data.reslice.reslice_sweep` with explicit sweep specs.
"""

from __future__ import annotations

import os
import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import nibabel as nib
import numpy as np

from sonovision.data.datasets.base import SweepCase, SweepDataset
from sonovision.data.datasets.trusted import _plain, _source_hashes, downsample_volume
from sonovision.data.reslice import ACQUISITION, FrameSpec, _read_nifti, reslice_sweep
from sonovision.data.synthetic import SweepSpec
from sonovision.data.types import Sweep, SweepValidationError, Volume, VolumeGrid
from sonovision.geometry.transforms import resample_plane

CITATION = (
    "Krönke M. et al., Tracked 3D ultrasound and deep neural network-based thyroid segmentation reduce "
    "interobserver variability in thyroid volumetry, PLOS ONE 17(7): e0268550 (2022)"
)
LICENCE = "CC BY (dataset page); cite the authors"
LABELS = {1: "thyroid", 2: "carotid_artery", 3: "jugular_vein"}
#: Some scans store the vessels as 4/5 instead of 2/3 (torch-em SegThy loader: carotid = 2 or 4, jugular = 3 or 5).
LABEL_VALUE_MERGE = {4: 2, 5: 3}
SOURCES = {"expert": "ground_truth_data", "network": "network_results"}
#: Three label files in network_results are misnamed; key = case name (from the US file), value = released name.
LABEL_TYPOS = {"005_P2_3_left": "005_P2_3_lett", "010_P2_1_right": "010_P2_1_rigtt", "026_P2_3_left": "026_P2_left"}
CASE_PATTERN = re.compile(r"^(?P<volunteer>\d{3})_(?P<physician>P\d)_(?P<repeat>\d)_(?P<lobe>left|right)$")
INTENSITY_MAX = 247.0  # stored uint8 maximum of the release; bench divided by this, not by 255
SegThySource = Literal["expert", "network"]
Layout = Literal["axis_aligned", "trajectories"]
AXIS_SWEEPS = ("sagittal", "transverse")


def _strip_nifti(name: str) -> str:
    return name.split(".nii", maxsplit=1)[0]


class SegThyDataset(SweepDataset):
    """Reslice SegThy compounded thyroid volumes into posed frames with per-frame labels."""

    name = "segthy_us"
    is_synthetic = False
    reference_labels_trainable = True  # CC BY release of expert labels; cite the paper
    labels = dict(LABELS)

    def __init__(
        self,
        root: str | Path,
        source: SegThySource = "expert",
        downsample: int = 4,
        frame_step_mm: float = 1.0,
        sweeps: Sequence[str] | Sequence[Mapping[str, Any] | SweepSpec] = AXIS_SWEEPS,
        frame: Mapping[str, Any] | FrameSpec | None = None,
        layout: Layout = "axis_aligned",
        intensity_divisor: float | None = INTENSITY_MAX,
        world: Literal["index", "affine"] = "index",
        subjects: Sequence[str] | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.root = Path(root)
        if source not in SOURCES:
            raise ValueError(f"source must be one of {sorted(SOURCES)}")
        if not isinstance(downsample, int) or isinstance(downsample, bool) or downsample < 1:
            raise ValueError("downsample must be a positive integer")
        if not np.isfinite(frame_step_mm) or frame_step_mm <= 0:
            raise ValueError("frame_step_mm must be positive")
        if layout not in ("axis_aligned", "trajectories"):
            raise ValueError("layout must be 'axis_aligned' or 'trajectories'")
        if intensity_divisor is not None and (not np.isfinite(intensity_divisor) or intensity_divisor <= 0):
            raise ValueError("intensity_divisor must be positive or null (stored dtype maximum)")
        if world not in ("index", "affine"):
            raise ValueError(
                "world must be 'index' (bench: voxel index x spacing, flips and origin ignored) or 'affine'"
            )
        self.world = world
        self.source, self.downsample, self.frame_step_mm, self.layout = source, downsample, float(frame_step_mm), layout
        self.intensity_divisor = None if intensity_divisor is None else float(intensity_divisor)
        if layout == "axis_aligned":
            names = [str(s) for s in sweeps]
            if not names or len(set(names)) != len(names) or set(names) - set(AXIS_SWEEPS):
                raise ValueError(f"axis_aligned sweeps must be unique names from {AXIS_SWEEPS}")
            self.axis_sweeps, self.trajectories = names, []
        else:
            if any(not isinstance(s, SweepSpec | Mapping) for s in sweeps):
                raise ValueError(
                    "trajectories layout needs sweep specifications (mappings with kind, n_frames, ...), "
                    f"not axis names; got {list(sweeps)!r}"
                )
            specs = [s if isinstance(s, SweepSpec) else SweepSpec(**_plain(s)) for s in sweeps]
            if not specs:
                raise ValueError("trajectories layout needs at least one sweep specification")
            self.axis_sweeps, self.trajectories = [], specs
        self.frame = frame if isinstance(frame, FrameSpec) else FrameSpec(**_plain(frame or {}))
        self.cache_dir = None if cache_dir is None else Path(cache_dir)
        self.images_dir = self.root / SOURCES[source] / "US"
        self.labels_dir = self.root / SOURCES[source] / "US_thyroid_label"
        if not self.images_dir.is_dir() or not self.labels_dir.is_dir():
            raise SweepValidationError(f"SegThy layout not found under {self.root} (expected {SOURCES[source]}/US)")
        fixed = {v: k for k, v in LABEL_TYPOS.items()}
        discovered = sorted(
            fixed.get(_strip_nifti(p.name), _strip_nifti(p.name))
            for p in self.labels_dir.glob("*.nii*")
            if not p.name.startswith(".")
        )
        bad = [c for c in discovered if not CASE_PATTERN.match(c)]
        if bad:
            raise SweepValidationError(f"Unexpected SegThy case names {bad[:5]}")
        if subjects is not None:
            unknown = sorted(set(subjects) - set(discovered))
            if unknown:
                raise KeyError(f"Unknown SegThy cases {unknown}")
            discovered = sorted(set(subjects))
        if not discovered:
            raise SweepValidationError("No SegThy labelled scans found")
        for case in discovered:
            if self.image_path(case) is None:
                raise SweepValidationError(f"Missing ultrasound volume for SegThy case {case}")
        self._subjects = discovered
        # volunteer_physician_repeat_lobe: group by volunteer so one person never straddles splits
        self.groups: dict[str, str] = {c: c[:3] for c in discovered}

    # ------------------------------------------------------------------ paths
    def image_path(self, case: str) -> Path | None:
        exact = sorted(self.images_dir.glob(f"{case}_US.nii*"))
        loose = sorted(self.images_dir.glob(f"{case}*.nii*"))
        found = exact or loose
        return found[0] if found else None

    def label_path(self, case: str) -> Path:
        matches = sorted(self.labels_dir.glob(f"{LABEL_TYPOS.get(case, case)}.nii*"))
        if not matches:
            raise SweepValidationError(f"Missing label volume for SegThy case {case}")
        return matches[0]

    # ------------------------------------------------------------------ dataset API
    @property
    def subject_ids(self) -> list[str]:
        return list(self._subjects)

    @property
    def volunteers(self) -> list[str]:
        return sorted(set(self.groups.values()))

    def describe(self) -> dict[str, Any]:
        return {
            **super().describe(),
            "source": self.source,
            "n_volunteers": len(self.volunteers),
            "downsample": self.downsample,
            "layout": self.layout,
            "acquisition": ACQUISITION,
            "licence": LICENCE,
            "citation": CITATION,
        }

    # ------------------------------------------------------------------ volumes
    def _cache_path(self, case: str) -> Path | None:
        if self.cache_dir is None:
            return None
        divisor = "dtype" if self.intensity_divisor is None else f"{self.intensity_divisor:g}"
        return self.cache_dir / f"{case}_{self.source}_ds{self.downsample}_div{divisor}_v3.npz"

    def _volumes(self, case: str) -> tuple[Volume, Volume]:
        """Downsampled intensity and the label volume sampled on its grid, from the NPZ cache when present."""
        image_path, label_path = self.image_path(case), self.label_path(case)
        assert image_path is not None
        sizes = [image_path.stat().st_size, label_path.stat().st_size]
        cache = self._cache_path(case)
        hashes = [] if cache is None else _source_hashes([image_path, label_path])
        if cache is not None and cache.is_file():
            with np.load(cache, allow_pickle=False) as record:
                if int(record["schema"]) == 3 and record["source_sha256"].tolist() == hashes:
                    grid = self._grid(_grid_from_record(record))
                    meta = {"source": str(image_path), "downsample": self.downsample, "cache": str(cache)}
                    return (
                        Volume(record["intensity"], grid, kind="intensity", metadata=meta),
                        Volume(record["labels"], grid, kind="label", labels=dict(LABELS), metadata=meta),
                    )
        raw, grid = _read_nifti(image_path, "intensity")
        image_affine = _affine(image_path)
        if not np.issubdtype(raw.dtype, np.integer):
            raise SweepValidationError("SegThy ultrasound volumes are stored as integers")
        divisor = float(np.iinfo(raw.dtype).max) if self.intensity_divisor is None else self.intensity_divisor
        intensity = Volume(
            raw.astype(np.float32).transpose(2, 1, 0).copy() / divisor,
            grid,
            kind="intensity",
            metadata={"source": str(image_path), "intensity_scaling": f"{raw.dtype.name}/{divisor:g}"},
        )
        intensity = downsample_volume(intensity, self.downsample)
        intensity = Volume(
            np.clip(intensity.array, 0, 1), intensity.grid, kind="intensity", metadata=intensity.metadata
        )
        raw_labels, _ = _read_nifti(label_path, "label")
        label_affine = _affine(label_path)
        merged = np.rint(raw_labels).astype(np.int64)
        for stored, class_id in LABEL_VALUE_MERGE.items():
            merged[merged == stored] = class_id
        unknown = set(np.unique(merged).tolist()) - set(LABELS) - {0}
        if unknown:
            raise SweepValidationError(f"SegThy label {label_path.name} holds unmapped values {sorted(unknown)}")
        labels = Volume(
            _labels_at_block_centres(
                merged.astype(np.uint8), label_affine, image_affine, intensity.shape_zyx[::-1], self.downsample
            ),
            intensity.grid,
            kind="label",
            labels=dict(LABELS),
            metadata={"source": str(label_path)},
        )
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_name(f"{cache.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.npz")
            g = intensity.grid
            np.savez(
                tmp,
                schema=np.int64(3),
                source_sizes=np.asarray(sizes, dtype=np.int64),
                source_sha256=np.asarray(hashes),
                shape_zyx=np.asarray(g.shape_zyx, dtype=np.int64),
                spacing_xyz=np.asarray(g.spacing_xyz, dtype=np.float64),
                origin_xyz=np.asarray(g.origin_xyz, dtype=np.float64),
                direction=np.asarray(g.direction, dtype=np.float64),
                intensity=intensity.array.astype(np.float32),
                labels=labels.array.astype(np.uint8),
            )
            tmp.replace(cache)
        grid = self._grid(intensity.grid)
        return (
            Volume(intensity.array, grid, kind="intensity", metadata=intensity.metadata),
            Volume(labels.array, grid, kind="label", labels=dict(LABELS), metadata=labels.metadata),
        )

    def _grid(self, affine_grid: VolumeGrid) -> VolumeGrid:
        """The working grid: bench's index world (voxel index x spacing, origin 0, no flips) or the NIfTI affine's.

        The frames and both reference volumes share whichever world is chosen, so metrics are
        unaffected; the choice matters for bit-level parity with bench, whose nearest-neighbour ties
        between equidistant frames resolve by coordinate values.
        """
        if self.world == "affine":
            return affine_grid
        s = float(affine_grid.spacing_xyz[0])
        if not np.allclose(affine_grid.spacing_xyz, s):
            raise SweepValidationError(f"SegThy volumes are expected isotropic, got spacing {affine_grid.spacing_xyz}")
        return VolumeGrid(affine_grid.shape_zyx, (s, s, s))

    # ------------------------------------------------------------------ reslicing
    def _axis_aligned(self, case: str, intensity: Volume, labels: Volume, provenance: dict[str, Any]) -> Sweep:
        """Tanish's reslice: two perpendicular linear sweeps through the volume's own index axes."""
        grid = intensity.grid
        s = float(grid.spacing_xyz[0])
        if not np.allclose(grid.spacing_xyz, s):
            raise SweepValidationError("axis_aligned layout expects isotropic voxels")
        nz, ny, nx = grid.shape_zyx
        ex, ey, ez = grid.direction.T  # world directions of the i (x), j (y), k (z) index axes
        # (name, column axis, row axis = depth, sweep axis, n_cols, n_steps)
        table = {"sagittal": (ez, ey, 0, nz, nx), "transverse": (ex, ey, 2, nx, nz)}
        step = max(1, round(self.frame_step_mm / s))
        width = min(nx, nz)  # one frame size for both sweeps: centre-crop the wider direction
        images, masks, poses, frame_ids, sweep_ids = [], [], [], [], []
        for name in self.axis_sweeps:
            col, row, sweep_axis, n_cols, n_steps = table[name]
            normal = np.cross(col, row)
            col_offset = (n_cols - width) // 2
            for i, k in enumerate(range(step, n_steps - step, step)):
                pose = np.eye(4)
                pose[:3, 0], pose[:3, 1], pose[:3, 2] = col, row, normal
                ijk = np.zeros(3)
                ijk[sweep_axis] = k
                ijk[2 if name == "sagittal" else 0] += col_offset
                pose[:3, 3] = grid.index_to_world(ijk)
                images.append(resample_plane(intensity, pose, (ny, width), (s, s), mode="linear", fill_value=0.0))
                masks.append(resample_plane(labels, pose, (ny, width), (s, s), mode="nearest", fill_value=0))
                poses.append(pose)
                frame_ids.append(f"{name}/{i:04d}")
                sweep_ids.append(name)
        if not images:
            raise SweepValidationError(f"SegThy case {case}: volume too small for frame_step_mm={self.frame_step_mm}")
        return Sweep(
            np.clip(np.stack(images), 0, 1).astype(np.float32),
            np.stack(poses),
            (s, s),
            case,
            masks=np.stack(masks).astype(np.uint8),
            labels=dict(LABELS),
            frame_ids=frame_ids,
            sweep_ids=sweep_ids,
            pose_source="simulated",
            metadata={
                "dataset": self.name,
                "synthetic": False,
                "acquisition": ACQUISITION,
                "acquisition_note": (
                    "frames resliced from one compounded real 3D volume: real texture, poses exact by "
                    "construction, no view-dependent artefacts; reconstruction tests geometry not acoustics"
                ),
                "layout": "axis_aligned",
                "sweeps": list(self.axis_sweeps),
                "frame": {"shape_hw": [int(ny), int(width)], "spacing_rc": [s, s]},
                "frame_step_mm": self.frame_step_mm,
                "frame_step_voxels": int(step),
                **provenance,
            },
        )

    def load(self, case: str) -> SweepCase:
        if case not in self._subjects:
            raise KeyError(case)
        intensity, labels = self._volumes(case)
        match = CASE_PATTERN.match(case)
        assert match is not None
        provenance = {
            **match.groupdict(),
            "label_source": self.source,
            "resliced_from_compounded_volume": True,
            "voxel_mm": float(intensity.grid.spacing_xyz[0]),
            "downsample": self.downsample,
            "intensity_divisor": self.intensity_divisor,
            "source_image": self.image_path(case).name,  # type: ignore[union-attr]
            "source_label": self.label_path(case).name,
            "citation": CITATION,
            "licence": LICENCE,
        }
        if self.layout == "axis_aligned":
            sweep = self._axis_aligned(case, intensity, labels, provenance)
        else:
            sweep = reslice_sweep(
                intensity,
                labels,
                self.trajectories,
                self.frame,
                case,
                dataset=self.name,
                metadata={"layout": "trajectories", "frame_spec": asdict(self.frame), **provenance},
            )
        return SweepCase(
            sweep=sweep,
            reference_label_volume=labels,
            reference_intensity_volume=intensity,
            metadata={"synthetic": False, "acquisition": ACQUISITION, **provenance},
        )


def _affine(path: Path) -> np.ndarray:
    image = nib.load(str(path))
    if not isinstance(image, nib.Nifti1Image):
        raise SweepValidationError(f"Expected a NIfTI-1 image at {path}")
    return np.asarray(image.affine, dtype=np.float64)


def _labels_at_block_centres(
    labels_xyz: np.ndarray, label_affine: np.ndarray, image_affine: np.ndarray, small_xyz: tuple[int, int, int], f: int
) -> np.ndarray:
    """Nearest label at the centre of every downsampled image voxel, bench ``labels_on_image_grid`` arithmetic.

    network_results labels are stored rotated and cropped relative to their images, so image voxel
    (full-resolution units ``i * f + (f - 1) / 2``) -> world mm through the image affine -> label
    voxel through the inverse label affine -> ``np.rint`` -> label value, 0 outside the label volume.
    The exact operation order and rounding are kept so masks match bench voxel for voxel.
    """
    nx, ny, nz = small_xyz
    i, j, k = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    centres = np.stack([i, j, k], -1).reshape(-1, 3) * f + (f - 1) / 2
    world = centres @ image_affine[:3, :3].T + image_affine[:3, 3]
    index = np.rint((world - label_affine[:3, 3]) @ np.linalg.inv(label_affine[:3, :3]).T).astype(np.int64)
    inside = np.all((index >= 0) & (index < np.asarray(labels_xyz.shape)), axis=1)
    out = np.zeros(len(index), dtype=np.uint8)
    picked = index[inside]
    out[inside] = labels_xyz[picked[:, 0], picked[:, 1], picked[:, 2]]
    return out.reshape(nx, ny, nz).transpose(2, 1, 0).copy()


def _grid_from_record(record: Any) -> VolumeGrid:
    shape, spacing, origin = record["shape_zyx"], record["spacing_xyz"], record["origin_xyz"]
    return VolumeGrid(
        (int(shape[0]), int(shape[1]), int(shape[2])),
        (float(spacing[0]), float(spacing[1]), float(spacing[2])),
        (float(origin[0]), float(origin[1]), float(origin[2])),
        record["direction"],
    )
