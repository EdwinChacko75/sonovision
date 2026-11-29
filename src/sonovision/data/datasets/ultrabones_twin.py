"""UltraBones records resliced from their own compounded volume: the same-anatomy twin of a real sweep.

Comparing a resliced dataset (TRUSTED kidneys) with real tracked sweeps (UltraBones bone and soft
tissue) mixes two differences: the anatomy, and how the frames were made. The twin removes the first.
Every frame of a record is compounded into one volume at the source poses (the authors' refined
poses by default, the best available estimate of the truth). Every frame is then resampled from that
volume at the same pose. Anatomy, field of view, pixel size, frame timing and per-frame labels are
those of the real record. What is lost is what a fixed volume cannot hold: speckle redrawn for every
view, shadows along each frame's own beam, gain changes between passes.

The sweep carries the dataset's ``poses``: ``tracked`` adds the real tracker error relative to the
source poses, ``optimized`` (with the default source) gives exact poses. The source poses travel in
``metadata["frames"]`` for diagnostics only, exactly as in :mod:`sonovision.data.freehand`.

The volume averages every pass, so it is smoother than any single real frame; see docs/realism.md.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from sonovision.data.datasets.base import SweepCase, save_npz_atomically
from sonovision.data.datasets.ultrabones import LabelChoice, PoseChoice, ReferenceChoice, UltraBonesDataset
from sonovision.data.types import Sweep, Volume, VolumeGrid
from sonovision.geometry.transforms import resample_plane
from sonovision.recon.compounding import CompoundingReconstructor

TWIN_CACHE_SCHEMA = 1


class UltraBonesTwinDataset(UltraBonesDataset):
    """UltraBones records with every frame resliced from the record's own compounded volume."""

    name = "ultrabones100k_resliced_twin"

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
        source_poses: PoseChoice = "optimized",
        volume_voxel_mm: float = 0.6,
        volume_kernel_mm: float = 0.9,
    ) -> None:
        super().__init__(
            root,
            specimens=specimens,
            anatomies=anatomies,
            subjects=subjects,
            poses=poses,
            frame_labels=frame_labels,
            downsample=downsample,
            frame_stride=frame_stride,
            reference=reference,
            reference_voxel_mm=reference_voxel_mm,
            reference_margin_mm=reference_margin_mm,
            cache_dir=cache_dir,
        )
        if source_poses not in ("tracked", "optimized"):
            raise ValueError("source_poses must be 'tracked' or 'optimized'")
        for name, value in (("volume_voxel_mm", volume_voxel_mm), ("volume_kernel_mm", volume_kernel_mm)):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive finite")
        self.source_poses: PoseChoice = source_poses
        self.volume_voxel_mm = float(volume_voxel_mm)
        self.volume_kernel_mm = float(volume_kernel_mm)
        # The real record at the source poses: its frames build the volume, its poses are the truth.
        self._source = UltraBonesDataset(
            root,
            specimens=specimens,
            anatomies=anatomies,
            subjects=subjects,
            poses=source_poses,
            frame_labels=frame_labels,
            downsample=downsample,
            frame_stride=frame_stride,
            reference=reference,
            reference_voxel_mm=reference_voxel_mm,
            reference_margin_mm=reference_margin_mm,
            cache_dir=cache_dir,
        )

    def describe(self) -> dict[str, Any]:
        return {
            **super().describe(),
            "acquisition_model": "resliced_twin",
            "twin": self._twin_params(),
        }

    def _twin_params(self) -> dict[str, Any]:
        return {
            "source_poses": self.source_poses,
            "volume_voxel_mm": self.volume_voxel_mm,
            "volume_kernel_mm": self.volume_kernel_mm,
            "compounding": "distance_weighted",
        }

    def _volume_cache_path(self, subject: str) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / (
            f"{subject}_twin_{self.source_poses}_{self.frame_labels}_ds{self.downsample}"
            f"_stride{self.frame_stride}_vox{self.volume_voxel_mm:g}_k{self.volume_kernel_mm:g}.npz"
        )

    def twin_volume(self, subject: str, source: Sweep) -> Volume:
        """The record compounded at the source poses (cached per record, frames and parameters)."""
        digest = hashlib.sha256()
        digest.update(np.ascontiguousarray(source.images, dtype=np.float32).tobytes())
        digest.update(np.ascontiguousarray(source.poses, dtype=np.float64).tobytes())
        digest.update(json.dumps(self._twin_params(), sort_keys=True).encode())
        key = digest.hexdigest()
        cache = self._volume_cache_path(subject)
        if cache is not None and cache.is_file():
            with np.load(cache, allow_pickle=False) as record:
                if int(record["schema"]) == TWIN_CACHE_SCHEMA and str(record["key"]) == key:
                    grid = VolumeGrid.from_dict(json.loads(str(record["grid"])))
                    return Volume(record["intensity"], grid, kind="intensity", metadata={"cache": str(cache)})
        voxel = self.volume_voxel_mm
        reconstructor = CompoundingReconstructor(
            grid_spacing_xyz=(voxel, voxel, voxel), kernel_radius_mm=self.volume_kernel_mm
        )
        modelling = Sweep(source.images, source.poses, source.spacing_rc, source.subject_id)
        volume = reconstructor.fit(modelling).volume
        volume = Volume(np.asarray(volume.array, dtype=np.float32), volume.grid, kind="intensity")
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            save_npz_atomically(
                cache,
                compressed=True,
                schema=np.int64(TWIN_CACHE_SCHEMA),
                key=np.str_(key),
                grid=np.str_(json.dumps(volume.grid.to_dict())),
                intensity=volume.array,
            )
        return volume

    def load(self, subject: str) -> SweepCase:
        source_case = self._source.load(subject)
        source = source_case.sweep
        volume = self.twin_volume(subject, source)
        shape, spacing = source.frame_shape_hw, source.spacing_rc
        images = np.stack(
            [np.clip(resample_plane(volume, pose, shape, spacing), 0.0, 1.0) for pose in source.poses]
        ).astype(np.float32)
        timestamps, record_poses = self._tracking(subject)
        selected = list(range(0, len(timestamps), self.frame_stride))
        if [str(timestamps[i]) for i in selected] != list(source.frame_ids or []):
            raise RuntimeError(f"{subject}: tracked and source frames do not line up")
        observed = record_poses[selected]
        frames = {
            fid: {"time_s": timestamps[i] / 1000.0, "true_pose": pose[:3].tolist()}
            for fid, i, pose in zip(source.frame_ids or [], selected, source.poses, strict=True)
        }
        note = (
            "UltraBones frames resampled from the record's own compounded volume at the source poses: real "
            "anatomy and geometry, but every view of a point reads the same value (no view-dependent speckle, "
            "shadows or gain). The sweep carries the dataset's poses; true (source) poses are in metadata['frames']."
        )
        metadata = {
            **source.metadata,
            "dataset": self.name,
            "acquisition": "resliced_reference_volume",
            "acquisition_model": "resliced_twin",
            "acquisition_note": note,
            "poses": self.poses,
            "twin": self._twin_params(),
            "frames": frames,
        }
        sweep = Sweep(
            images,
            observed,
            source.spacing_rc,
            subject,
            masks=source.masks,
            labels=source.labels,
            frame_ids=source.frame_ids,
            sweep_ids=source.sweep_ids,
            pose_source="tracked",
            metadata=metadata,
        )
        return SweepCase(
            sweep=sweep,
            reference_label_volume=source_case.reference_label_volume,
            reference_intensity_volume=volume,
            metadata={
                **source_case.metadata,
                "dataset": self.name,
                "acquisition": "resliced_reference_volume",
                "poses": self.poses,
                "twin": self._twin_params(),
            },
        )
