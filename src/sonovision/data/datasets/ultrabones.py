"""UltraBones100k: real tracked freehand 2D ultrasound sweeps of cadaveric lower limbs with CT bone models.

Source: Wu et al., "UltraBones100k: A reliable automated labeling method and large-scale dataset for
ultrasound-based bone surface extraction", Computers in Biology and Medicine 194:110435 (2025),
arXiv:2502.03783. Data: https://huggingface.co/datasets/luohwu/UltraBones100k (CC BY 4.0, 14 specimen
zips); code: https://github.com/luohwu/UltraBones100k. Cite the paper.

Unlike TRUSTED and SegThy, these are **genuine 2D acquisitions**: 950 x 811 px frames at 0.05392 mm
per pixel, optically tracked probe poses (``tracking.csv``: tracker position in mm and extrinsic
x-y-z Euler angles in degrees, plus intensity-refined ``*_optimized`` variants), per-frame bone
surface labels (``Labels``: thin surface line used by the authors' reconstruction; ``Labels_full``:
the full labelled band) and a CT bone mesh per anatomy (``CT_bone_segmentations/<anatomy>.stl``)
already expressed in the tracker frame. The frame-to-world convention is the authors'
``3D_reconstruction_from_US.py``: ``T_img_2_world = T_tracking @ T_calibration @ T_scale`` with pixel
centres at ``(col + 0.5, row + 0.5)``; this adapter folds it into the package's pixel-(0,0)-centre
pose convention and was checked against the released point clouds (median 0.05 mm, one pixel).

A subject is one record (``specimen01_fibula_record01``); records of one specimen share a cadaver,
so splits group by specimen. The reference label volume is a CT bone mesh voxelised (solid: the
voxels whose centres lie inside the mesh) at ``reference_voxel_mm`` on the sweep's bounding box plus
a margin, background wherever that box holds no bone, so that Dice and surface distances describe
the whole scanned region: bone predicted anywhere in it is scored, not only near the mesh.
``reference="merged"`` (the default) uses the specimen's complete bone model, so every bone the
sweep can see is in the reference. ``reference="anatomy"`` is the per-bone view: only the record's
own bone is foreground, and any neighbouring bone in the scanned box counts as background, which
makes a correct prediction of that neighbour a false positive. There is no intensity reference: the
frames are the only measurement, so ``reference/ssim`` is undefined by design.
"""

from __future__ import annotations

import csv
import hashlib
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.spatial.transform import Rotation
from skimage.io import imread

from sonovision.data.datasets.base import SweepCase, SweepDataset, save_npz_atomically
from sonovision.data.types import Sweep, SweepValidationError, Volume, VolumeGrid
from sonovision.geometry.transforms import frame_pixel_centers_world
from sonovision.geometry.voxelize import voxelize_closed_mesh

SOURCE_URL = "https://huggingface.co/datasets/luohwu/UltraBones100k"
CODE_URL = "https://github.com/luohwu/UltraBones100k"
CITATION = (
    "Wu L. et al., UltraBones100k: A reliable automated labeling method and large-scale dataset for "
    "ultrasound-based bone surface extraction, Computers in Biology and Medicine 194:110435 (2025), "
    "doi:10.1016/j.compbiomed.2025.110435"
)
LICENCE = "CC BY 4.0"
LABELS = {1: "bone"}
SOURCE_SHAPE_HW = (811, 950)
# scale_X = scale_Y hard-coded in the authors' reconstruction script; tracking.csv space_factor agrees.
PIXEL_MM = 0.05392
#: Probe-to-image calibration from the authors' 3D_reconstruction_from_US.py (mm, extrinsic xyz Euler degrees).
CALIBRATION_T = (26.44694442, -0.52572229, 128.00100047)
CALIBRATION_EULER = (92.48865621, -0.46874914, 179.2277322)
ANATOMIES = ("fibula", "foot", "tibia")
SUBJECT_PATTERN = re.compile(r"^(?P<specimen>specimen\d{2})_(?P<anatomy>fibula|foot|tibia)_(?P<record>record\d{2})$")
PoseChoice = Literal["tracked", "optimized"]
LabelChoice = Literal["Labels", "Labels_full"]
ReferenceChoice = Literal["anatomy", "merged"]
#: Frame cache layout. 2: the entry is keyed by the content of the selected image and label files as
#: well as tracking.csv (1 checked tracking.csv only, so corrected PNGs were served stale).
FRAME_CACHE_SCHEMA = 2
#: Voxelised-mesh cache layout, part of the entry's file name. 2: voxel-centre containment and the
#: mesh's content hash (1 marked every voxel the surface touched and had no source identity).
MESH_CACHE_SCHEMA = 2


def pose_matrix(translation: Sequence[float], euler_xyz_deg: Sequence[float]) -> np.ndarray:
    """The authors' ``vectorToMatrix``: extrinsic x-y-z Euler angles in degrees plus a translation."""
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("xyz", np.asarray(euler_xyz_deg, dtype=np.float64), degrees=True).as_matrix()
    matrix[:3, 3] = np.asarray(translation, dtype=np.float64)
    return matrix


CALIBRATION = pose_matrix(CALIBRATION_T, CALIBRATION_EULER)


def frame_pose(tracking: np.ndarray, downsample: int = 1) -> np.ndarray:
    """Package pose (pixel (0,0) centre, frame mm) from the tracker pose of one frame.

    Authors: world = T_tracking @ T_calibration @ diag(s, s, 1) @ (col + 0.5, row + 0.5, 0, 1). With
    block-mean ``downsample`` d the retained pixel (r', c') is the mean of source block
    [r'd, r'd + d) x [c'd, c'd + d); its centre is at source pixel coordinates (c'd + d/2 - 0.5 + 0.5)
    = c'd + d/2, so the package pose (local = (c' * d s, r' * d s, 0)) is the authors' chain followed
    by a translation of (d/2) s along both in-plane axes.
    """
    shift = np.eye(4)
    shift[0, 3] = shift[1, 3] = downsample / 2 * PIXEL_MM
    return tracking @ CALIBRATION @ shift


def block_mean(images: np.ndarray, factor: int) -> np.ndarray:
    n, h, w = images.shape
    if factor == 1:
        return images.astype(np.float32)
    hh, ww = h // factor * factor, w // factor * factor
    return images[:, :hh, :ww].astype(np.float32).reshape(n, hh // factor, factor, ww // factor, factor).mean((2, 4))


def block_any(masks: np.ndarray, factor: int) -> np.ndarray:
    n, h, w = masks.shape
    if factor == 1:
        return masks.astype(np.uint8)
    hh, ww = h // factor * factor, w // factor * factor
    return masks[:, :hh, :ww].reshape(n, hh // factor, factor, ww // factor, factor).max((2, 4)).astype(np.uint8)


def voxelize_mesh(path: Path, pitch_mm: float) -> Volume:
    """Solid label volume of a watertight STL on an axis-aligned grid of ``pitch_mm``.

    A voxel is bone when its centre lies inside the mesh, so the labelled volume matches the mesh
    volume. Voxel centres sit at integer multiples of ``pitch_mm`` in the mesh's (tracker) frame.
    Marking every voxel the surface touches instead would add a shell about a third of a voxel
    thick (+4 % and +11 % volume on specimen 1's tibia and fibula meshes at 0.5 mm).
    """
    import trimesh

    mesh = trimesh.load(str(path), force="mesh")
    if not isinstance(mesh, trimesh.Trimesh):
        raise SweepValidationError(f"{path.name} did not load as a triangle mesh")
    if not mesh.is_watertight:
        # Known in the release: tibia.stl and CT_bone_model_merged.stl of specimens 11 and 13 have a hole in
        # the tibia surface, so every record of those specimens stops here with reference="merged".
        # See "Known mesh defects" under UltraBones100k in docs/datasets.md before repairing or bypassing this.
        raise SweepValidationError(
            f"{path} is not watertight; cannot voxelise a solid reference "
            '(known for specimens 11 and 13: see "Known mesh defects" in docs/datasets.md)'
        )
    if not mesh.is_winding_consistent:
        raise SweepValidationError(f"{path.name} has inconsistent face winding; cannot voxelise a solid reference")
    try:
        matrix, low = voxelize_closed_mesh(mesh.vertices, mesh.faces, pitch_mm)  # indexed [x, y, z]
    except ValueError as error:
        raise SweepValidationError(f"{path.name}: {error}") from error
    volume_grid = VolumeGrid(
        shape_zyx=(int(matrix.shape[2]), int(matrix.shape[1]), int(matrix.shape[0])),
        spacing_xyz=(pitch_mm, pitch_mm, pitch_mm),
        origin_xyz=(float(low[0] * pitch_mm), float(low[1] * pitch_mm), float(low[2] * pitch_mm)),
    )
    return Volume(
        matrix.transpose(2, 1, 0).astype(np.uint8),
        volume_grid,
        kind="label",
        labels=dict(LABELS),
        metadata={
            "source": str(path),
            "voxel_mm": pitch_mm,
            "faces": len(mesh.faces),
            "voxelisation": "voxel centres inside the mesh",
        },
    )


def _sources_digest(paths: Sequence[Path]) -> str:
    """One SHA-256 over the names and contents of ``paths``, in order: the identity of a cache entry."""
    digest = hashlib.sha256()
    for path in paths:
        with path.open("rb") as stream:
            digest.update(f"{path.name}\0{hashlib.file_digest(stream, 'sha256').hexdigest()}\n".encode())
    return digest.hexdigest()


def crop_volume(volume: Volume, lo_xyz: np.ndarray, hi_xyz: np.ndarray) -> Volume:
    """The volume on the part of its (axis-aligned) lattice that covers world box ``[lo, hi]``.

    The result's voxel centres span the whole box: where the box extends beyond the volume it is
    padded with zeros (background for a label volume), and it is all zeros when the two do not
    overlap. Clipping the box to the volume instead would confine every later score to the volume's
    own bounding box.
    """
    grid = volume.grid
    if not np.allclose(grid.direction, np.eye(3)):
        raise ValueError("crop_volume needs an axis-aligned volume")
    lo_idx = np.floor((lo_xyz - np.asarray(grid.origin_xyz)) / np.asarray(grid.spacing_xyz)).astype(int)
    # Exclusive end one past the first centre at or beyond ``hi``, so the centres reach both faces of the box.
    hi_idx = np.ceil((hi_xyz - np.asarray(grid.origin_xyz)) / np.asarray(grid.spacing_xyz)).astype(int) + 1
    src_lo = np.clip(lo_idx, 0, np.asarray(grid.shape_xyz))
    src_hi = np.clip(hi_idx, src_lo, np.asarray(grid.shape_xyz))
    dst_lo, dst_hi = src_lo - lo_idx, src_hi - lo_idx
    size = hi_idx - lo_idx
    array = np.zeros((int(size[2]), int(size[1]), int(size[0])), dtype=volume.array.dtype)
    array[dst_lo[2] : dst_hi[2], dst_lo[1] : dst_hi[1], dst_lo[0] : dst_hi[0]] = volume.array[
        src_lo[2] : src_hi[2], src_lo[1] : src_hi[1], src_lo[0] : src_hi[0]
    ]
    origin = np.asarray(grid.origin_xyz) + lo_idx * np.asarray(grid.spacing_xyz)
    new_grid = VolumeGrid(
        shape_zyx=(int(array.shape[0]), int(array.shape[1]), int(array.shape[2])),
        spacing_xyz=grid.spacing_xyz,
        origin_xyz=(float(origin[0]), float(origin[1]), float(origin[2])),
    )
    return Volume(array, new_grid, kind=volume.kind, labels=volume.labels, metadata=dict(volume.metadata))


class UltraBonesDataset(SweepDataset):
    """One subject per tracked sweep record; CT bone mesh voxelised on the sweep box as the reference label.

    ``reference="merged"`` scores against every bone of the specimen; ``reference="anatomy"`` is the
    per-bone view against the record's own bone only (see the module docstring for what that scores).
    """

    name = "ultrabones100k"
    is_synthetic = False
    reference_labels_trainable = True  # CC BY 4.0; per-frame bone labels are part of the release
    labels = dict(LABELS)

    def __init__(
        self,
        root: str | Path,
        specimens: Sequence[str] | None = None,
        anatomies: Sequence[str] | None = None,
        subjects: Sequence[str] | None = None,
        poses: PoseChoice = "tracked",
        frame_labels: LabelChoice = "Labels",
        downsample: int = 4,
        frame_stride: int = 1,
        reference: ReferenceChoice = "merged",
        reference_voxel_mm: float = 0.5,
        reference_margin_mm: float = 5.0,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.root = Path(root)
        if poses not in ("tracked", "optimized"):
            raise ValueError("poses must be 'tracked' or 'optimized'")
        if frame_labels not in ("Labels", "Labels_full"):
            raise ValueError("frame_labels must be 'Labels' or 'Labels_full'")
        if reference not in ("anatomy", "merged"):
            raise ValueError("reference must be 'anatomy' or 'merged'")
        for name, value in (("downsample", downsample), ("frame_stride", frame_stride)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not np.isfinite(reference_voxel_mm) or reference_voxel_mm <= 0 or reference_margin_mm < 0:
            raise ValueError("reference_voxel_mm must be positive and reference_margin_mm non-negative")
        self.poses, self.frame_labels, self.downsample, self.frame_stride = (
            poses,
            frame_labels,
            downsample,
            frame_stride,
        )
        self.reference, self.reference_voxel_mm = reference, float(reference_voxel_mm)
        self.reference_margin_mm = float(reference_margin_mm)
        self.cache_dir = None if cache_dir is None else Path(cache_dir)
        wanted_anatomies = set(ANATOMIES if anatomies is None else anatomies)
        if wanted_anatomies - set(ANATOMIES):
            raise ValueError(f"anatomies must be from {ANATOMIES}")
        discovered: list[str] = []
        for specimen_dir in sorted(self.root.glob("specimen[0-9][0-9]")):
            if specimens is not None and specimen_dir.name not in set(specimens):
                continue
            records_dir = specimen_dir / "ultrasound_records"
            if not records_dir.is_dir():
                raise SweepValidationError(f"{specimen_dir} has no ultrasound_records directory")
            for anatomy in sorted(wanted_anatomies):
                for record_dir in sorted((records_dir / anatomy).glob("record[0-9][0-9]")):
                    if (record_dir / "tracking.csv").is_file():
                        discovered.append(f"{specimen_dir.name}_{anatomy}_{record_dir.name}")
        if specimens is not None and (set(specimens) - {s.split("_")[0] for s in discovered}):
            raise KeyError(f"specimens not found under {self.root}: {sorted(set(specimens))}")
        if subjects is not None:
            unknown = sorted(set(subjects) - set(discovered))
            if unknown:
                raise KeyError(f"Unknown UltraBones subjects {unknown}")
            discovered = sorted(set(subjects))
        if not discovered:
            raise SweepValidationError(
                f"No UltraBones100k records found under {self.root} (expected specimenNN/ultrasound_records)"
            )
        self._subjects = discovered
        self.groups: dict[str, str] = {s: s.split("_")[0] for s in discovered}

    # ------------------------------------------------------------------ paths
    def _parts(self, subject: str) -> tuple[str, str, str]:
        match = SUBJECT_PATTERN.match(subject)
        if match is None:
            raise KeyError(subject)
        return match["specimen"], match["anatomy"], match["record"]

    def record_dir(self, subject: str) -> Path:
        specimen, anatomy, record = self._parts(subject)
        return self.root / specimen / "ultrasound_records" / anatomy / record

    def mesh_path(self, subject: str) -> Path:
        specimen, anatomy, _ = self._parts(subject)
        name = f"{anatomy}.stl" if self.reference == "anatomy" else "CT_bone_model_merged.stl"
        return self.root / specimen / "CT_bone_segmentations" / name

    # ------------------------------------------------------------------ dataset API
    @property
    def subject_ids(self) -> list[str]:
        return list(self._subjects)

    @property
    def specimens(self) -> list[str]:
        return sorted(set(self.groups.values()))

    def describe(self) -> dict[str, Any]:
        return {
            **super().describe(),
            "n_specimens": len(self.specimens),
            "poses": self.poses,
            "frame_labels": self.frame_labels,
            "downsample": self.downsample,
            "frame_stride": self.frame_stride,
            "reference": self.reference,
            "reference_voxel_mm": self.reference_voxel_mm,
            "acquisition": "tracked_freehand",
            "licence": LICENCE,
            "citation": CITATION,
            "source": SOURCE_URL,
        }

    @property
    def frame_shape_hw(self) -> tuple[int, int]:
        """Frame size after block-mean downsampling (trailing rows/columns are cropped)."""
        return (SOURCE_SHAPE_HW[0] // self.downsample, SOURCE_SHAPE_HW[1] // self.downsample)

    def tracked_poses(self, subject: str) -> tuple[np.ndarray, np.ndarray]:
        """Acquisition times in seconds and poses of the frames :meth:`load` keeps, without decoding images."""
        timestamps, poses = self._tracking(subject)
        selected = np.arange(0, len(timestamps), self.frame_stride)
        return np.asarray(timestamps, dtype=np.float64)[selected] / 1000.0, poses[selected]

    # ------------------------------------------------------------------ frames
    def _tracking(self, subject: str) -> tuple[list[int], np.ndarray]:
        rows = list(csv.DictReader((self.record_dir(subject) / "tracking.csv").open()))
        if not rows:
            raise SweepValidationError(f"{subject}: empty tracking.csv")
        suffix = "" if self.poses == "tracked" else "_optimized"
        timestamps, poses = [], []
        for line, row in enumerate(rows, start=2):  # line 1 is the header
            try:
                timestamp, pose = self._tracking_row(subject, row, suffix)
            except SweepValidationError:
                raise
            except (TypeError, ValueError) as exc:  # blank cells or a short row (DictReader fills None)
                raise SweepValidationError(f"{subject}: tracking.csv line {line} is malformed: {exc}") from exc
            timestamps.append(timestamp)
            poses.append(pose)
        return timestamps, np.stack(poses)

    def _tracking_row(self, subject: str, row: dict[str, Any], suffix: str) -> tuple[int, np.ndarray]:
        """Timestamp and frame pose of one tracking.csv row; raises SweepValidationError on a bad value."""
        factor = float(row.get("space_factor", PIXEL_MM))
        if not np.isclose(factor, PIXEL_MM, atol=1e-6):
            raise SweepValidationError(f"{subject}: space_factor {factor} differs from the authors' {PIXEL_MM} mm/px")
        # Two released schemas: specimen 1 carries width/height columns; specimens 2-14 carry
        # file_path/sweep_index/error instead. The decoded frame is checked against SOURCE_SHAPE_HW either way.
        if "height" in row and "width" in row and (int(row["height"]), int(row["width"])) != SOURCE_SHAPE_HW:
            raise SweepValidationError(
                f"{subject}: frame size {(row['height'], row['width'])} is not {SOURCE_SHAPE_HW}"
            )
        translation = [float(row[f"{axis}{suffix}"]) for axis in ("x", "y", "z")]
        euler = [float(row[f"euler_{axis}{suffix}"]) for axis in ("x", "y", "z")]
        return int(row["timestamp"]), frame_pose(pose_matrix(translation, euler), self.downsample)

    def _cache_path(self, subject: str) -> Path | None:
        if self.cache_dir is None:
            return None
        return (
            self.cache_dir
            / f"{subject}_{self.poses}_{self.frame_labels}_ds{self.downsample}_stride{self.frame_stride}.npz"
        )

    def _frames(self, subject: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
        """Downsampled images [N, H, W] in [0, 1], masks [N, H, W] uint8, poses [N, 4, 4], frame ids.

        With a ``cache_dir`` the decoded, downsampled frames are stored once per (record, poses,
        labels, downsample, stride). The entry is keyed by the content of tracking.csv and of every
        selected image and label file, so a corrected PNG invalidates it even at an unchanged size
        and timestamp; reading the files to hash them is far cheaper than decoding them.
        """
        record = self.record_dir(subject)
        timestamps, poses = self._tracking(subject)
        selected = list(range(0, len(timestamps), self.frame_stride))
        image_paths = [record / "UltrasoundImages" / f"{timestamps[i]}.png" for i in selected]
        label_paths = [record / self.frame_labels / f"{timestamps[i]}_label.png" for i in selected]
        cache = self._cache_path(subject)
        digest = "" if cache is None else _sources_digest([record / "tracking.csv", *image_paths, *label_paths])
        if cache is not None and cache.is_file():
            with np.load(cache, allow_pickle=False) as rec:
                if int(rec["schema"]) == FRAME_CACHE_SCHEMA and str(rec["source_sha256"]) == digest:
                    return rec["images"], rec["masks"], rec["poses"], [str(f) for f in rec["frame_ids"]]
        images, masks = [], []
        for index, image_path, label_path in zip(selected, image_paths, label_paths, strict=True):
            stamp = timestamps[index]
            image = imread(image_path)
            label = imread(label_path)
            if image.ndim == 3:
                image = image[..., 0]
            if label.ndim == 3:
                label = label[..., 0]
            if image.shape != SOURCE_SHAPE_HW or label.shape != SOURCE_SHAPE_HW:
                raise SweepValidationError(
                    f"{subject}: frame {stamp} has shape {image.shape}, expected {SOURCE_SHAPE_HW}"
                )
            images.append(image)
            masks.append(label > 0)
        stacked = block_mean(np.stack(images), self.downsample) / 255.0
        stacked_masks = block_any(np.stack(masks), self.downsample)
        chosen_poses = poses[selected]
        frame_ids = [f"{timestamps[i]}" for i in selected]
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            save_npz_atomically(
                cache,
                compressed=True,
                schema=np.int64(FRAME_CACHE_SCHEMA),
                source_sha256=np.str_(digest),
                images=stacked.astype(np.float32),
                masks=stacked_masks,
                poses=chosen_poses,
                frame_ids=np.asarray(frame_ids),
            )
        return stacked.astype(np.float32), stacked_masks, chosen_poses, frame_ids

    def _reference(self, subject: str, sweep: Sweep) -> Volume:
        mesh = self.mesh_path(subject)
        if not mesh.is_file():
            raise SweepValidationError(f"{subject}: missing CT mesh {mesh}")
        # One entry per (specimen, mesh, pitch), shared by every record of that bone. The layout
        # revision is in the name so entries written by the earlier, dilating voxelisation are never read.
        cache = (
            None
            if self.cache_dir is None
            else self.cache_dir
            / f"{mesh.parent.parent.name}_{mesh.stem}_{self.reference_voxel_mm:g}mm_v{MESH_CACHE_SCHEMA}.npz"
        )
        digest = "" if cache is None else _sources_digest([mesh])
        full = None
        if cache is not None and cache.is_file():
            with np.load(cache, allow_pickle=False) as rec:
                if int(rec["schema"]) == MESH_CACHE_SCHEMA and str(rec["source_sha256"]) == digest:
                    shape, spacing, origin = rec["shape_zyx"], rec["spacing_xyz"], rec["origin_xyz"]
                    grid = VolumeGrid(
                        (int(shape[0]), int(shape[1]), int(shape[2])),
                        (float(spacing[0]), float(spacing[1]), float(spacing[2])),
                        (float(origin[0]), float(origin[1]), float(origin[2])),
                    )
                    full = Volume(
                        rec["labels"], grid, kind="label", labels=dict(LABELS), metadata={"source": str(mesh)}
                    )
        if full is None:
            full = voxelize_mesh(mesh, self.reference_voxel_mm)
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                save_npz_atomically(
                    cache,
                    compressed=True,
                    schema=np.int64(MESH_CACHE_SCHEMA),
                    source_sha256=np.str_(digest),
                    shape_zyx=np.asarray(full.grid.shape_zyx),
                    spacing_xyz=np.asarray(full.grid.spacing_xyz),
                    origin_xyz=np.asarray(full.grid.origin_xyz),
                    labels=full.array.astype(np.uint8),
                )
        corners = np.concatenate(
            [
                frame_pixel_centers_world(pose, sweep.frame_shape_hw, sweep.spacing_rc).reshape(-1, 3)[[0, -1]]
                for pose in sweep.poses
            ]
            + [
                frame_pixel_centers_world(pose, sweep.frame_shape_hw, sweep.spacing_rc)[[0, -1], [-1, 0]]
                for pose in sweep.poses
            ]
        )
        lo, hi = corners.min(0) - self.reference_margin_mm, corners.max(0) + self.reference_margin_mm
        # The reference lattice is the scanned box itself, not its overlap with the mesh's bounding
        # box, so bone predicted anywhere in the scanned region meets a reference voxel.
        cropped = crop_volume(full, lo, hi)
        cropped.metadata.update(
            {
                "crop_box_mm": [lo.tolist(), hi.tolist()],
                "reference": self.reference,
                "reference_scope": (
                    "every bone of the specimen" if self.reference == "merged" else "the record's own bone only"
                ),
                "voxel_mm": self.reference_voxel_mm,
            }
        )
        return cropped

    def load(self, subject: str) -> SweepCase:
        if subject not in self._subjects:
            raise KeyError(subject)
        specimen, anatomy, record = self._parts(subject)
        images, masks, poses, frame_ids = self._frames(subject)
        spacing = PIXEL_MM * self.downsample
        provenance = {
            "specimen": specimen,
            "anatomy": anatomy,
            "record": record,
            "poses": self.poses,
            "frame_labels": self.frame_labels,
            "downsample": self.downsample,
            "frame_stride": self.frame_stride,
            "source_pixel_mm": PIXEL_MM,
            "calibration_t": list(CALIBRATION_T),
            "calibration_euler_xyz_deg": list(CALIBRATION_EULER),
            "citation": CITATION,
            "licence": LICENCE,
            "source": SOURCE_URL,
        }
        sweep = Sweep(
            images,
            poses,
            (spacing, spacing),
            subject,
            masks=masks,
            labels=dict(LABELS),
            frame_ids=frame_ids,
            sweep_ids=[record] * len(frame_ids),
            pose_source="tracked",
            metadata={
                "dataset": self.name,
                "synthetic": False,
                "acquisition": "tracked_freehand",
                # Frame ids are tracker timestamps (ms); sonovision.eval.realism reads times from them.
                "frame_ids_are_timestamps_ms": True,
                "acquisition_note": (
                    "genuine tracked freehand 2D frames of an ex-vivo lower limb (optical tracking, "
                    "authors' probe calibration); frames carry real acoustics and may disagree between passes"
                ),
                **provenance,
            },
        )
        return SweepCase(
            sweep=sweep,
            reference_label_volume=self._reference(subject, sweep),
            reference_intensity_volume=None,
            metadata={"synthetic": False, "acquisition": "tracked_freehand", **provenance},
        )
