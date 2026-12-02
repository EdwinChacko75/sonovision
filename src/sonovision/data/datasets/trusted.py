"""TRUSTED kidney adapter: real 3D ultrasound volumes + expert masks, resliced into posed sweeps.

Source: "TRUSTED: The Paired 3D Ultrasound and CT Human Data for Kidney Segmentation and
Registration Research" (IRCAD France; figshare doi:10.6084/m9.figshare.27981050, Sci Data 2025).
59 transabdominal 3D ultrasound volumes of single kidneys from 39 patients (both kidneys for
20 patients), ~0.3 mm isotropic, with whole-kidney masks from two annotators and an estimated
ground truth (STAPLE), plus paired CT (not used here).

**Licensing:** figshare lists CC BY 4.0, but the archive ships a Data Use Agreement that must
be signed and e-mailed to the dataset administrators, forbids redistribution and requires
citation. Treat the DUA as binding: each user signs it, the raw data stays outside Git and
outside shared public storage, and every report cites the paper.

**Acquisition caveat:** frames are *resliced* from the 3D volume (see
:mod:`sonovision.data.reslice`): real texture, exact poses, but artefacts frozen to the original
probe direction. Reconstruction on this data tests geometry, not acoustics.

Subject ids are ``<patient><L|R>`` (e.g. ``206L``); ``groups`` maps them to the patient so that
both kidneys of one patient always share a split.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
from omegaconf import OmegaConf

from sonovision.data.datasets.base import SweepCase, SweepDataset, save_npz_atomically
from sonovision.data.freehand import FreehandSpec, PoseErrorSpec, beam_alignment, freehand_sweep
from sonovision.data.reslice import FrameSpec, load_nifti_intensity, load_nifti_labels, reslice_sweep
from sonovision.data.synthetic import SweepSpec
from sonovision.data.types import SweepValidationError, Volume, VolumeGrid

SUBJECT_PATTERN = re.compile(r"^(?P<patient>\d{3})(?P<side>[LR])$")
US_CV_PATTERN = re.compile(r"US_cv(?P<fold>\d+)\s*=\s*\[(?P<ids>[^\]]*)\]")


def trusted_cv_folds(readme: str | Path) -> list[list[str]]:
    """The published 5-fold patient-level cross-validation of the US data (test kidneys per fold).

    Read from the dataset's ``README.txt`` (``US_cv1 = ['263R', ...]``), so the folds are the ones the
    TRUSTED paper reports (Ndzimbong et al., Sci Data 2025). Folds must be disjoint and keep both kidneys
    of a patient together.
    """
    text = Path(readme).read_text(encoding="utf-8", errors="replace")
    found = sorted((int(m["fold"]), re.findall(r"'([^']+)'", m["ids"])) for m in US_CV_PATTERN.finditer(text))
    if not found:
        raise SweepValidationError(f"{readme}: no US_cv fold lists found")
    if [index for index, _ in found] != list(range(1, len(found) + 1)):
        raise SweepValidationError(f"{readme}: US_cv folds are not numbered 1..{len(found)}")
    folds = [ids for _, ids in found]
    if any(not ids for ids in folds):
        raise SweepValidationError(f"{readme}: a US_cv fold is empty")
    seen: dict[str, int] = {}
    for index, ids in enumerate(folds):
        for subject in ids:
            match = SUBJECT_PATTERN.match(subject)
            if match is None:
                raise SweepValidationError(f"{readme}: {subject!r} is not a TRUSTED kidney id")
            if subject in seen:
                raise SweepValidationError(f"{readme}: {subject} is in folds {seen[subject] + 1} and {index + 1}")
            seen[subject] = index
    patients: dict[str, int] = {}
    for subject, index in seen.items():
        patient = subject[:-1]
        if patients.setdefault(patient, index) != index:
            raise SweepValidationError(f"{readme}: patient {patient} is split across folds")
    return folds


ANNOTATORS = {"GT_estimated_masksUS": "", "Annotator1": "1", "Annotator2": "2"}
LABELS = {1: "kidney"}
CITATION = "Ndzimbong et al., TRUSTED: paired 3D US and CT kidney data, Scientific Data 12:615 (2025)"
#: The nnU-Net export refuses data terms that do not name the DUA while this string does.
LICENCE = "CC BY 4.0 on figshare; archive DUA requires signature, citation and no redistribution"


def _source_hashes(paths: Sequence[Path]) -> list[str]:
    hashes = []
    for path in paths:
        with path.open("rb") as stream:
            hashes.append(hashlib.file_digest(stream, "sha256").hexdigest())
    return hashes


def _plain(value: Any) -> Any:
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, str):
        return [_plain(v) for v in value]
    return value


def downsample_volume(volume: Volume, factor: int) -> Volume:
    """Block-average (intensity) or block-majority (labels) by an integer factor per axis.

    The grid spacing is multiplied by ``factor`` and the origin moves to the centre of the
    first block, so world coordinates of the retained samples stay exact.
    """
    if not isinstance(factor, int) or isinstance(factor, bool) or factor < 1:
        raise ValueError("factor must be a positive integer")
    if factor == 1:
        return volume
    d, h, w = volume.shape_zyx
    nd, nh, nw = d // factor, h // factor, w // factor
    if min(nd, nh, nw) < 1:
        raise SweepValidationError(f"factor {factor} exceeds volume shape {volume.shape_zyx}")
    cropped = volume.array[: nd * factor, : nh * factor, : nw * factor]
    blocks = cropped.reshape(nd, factor, nh, factor, nw, factor)
    if volume.kind == "intensity":
        array = blocks.mean(axis=(1, 3, 5), dtype=np.float64).astype(np.float32)
    else:
        classes = [0, *sorted(volume.labels or {int(v) for v in np.unique(volume.array) if v})]
        counts = np.stack([(blocks == c).sum(axis=(1, 3, 5)) for c in classes])
        array = np.asarray(classes, dtype=volume.array.dtype)[counts.argmax(axis=0)]
    grid = volume.grid
    shift = np.asarray(grid.spacing_xyz) * (factor - 1) / 2.0
    sx, sy, sz = grid.spacing_xyz
    ox, oy, oz = (np.asarray(grid.origin_xyz) + grid.direction @ shift).tolist()
    new_grid = VolumeGrid(
        shape_zyx=(nd, nh, nw),
        spacing_xyz=(sx * factor, sy * factor, sz * factor),
        origin_xyz=(ox, oy, oz),
        direction=grid.direction,
    )
    return Volume(
        array, new_grid, kind=volume.kind, labels=volume.labels, metadata={**volume.metadata, "downsample": factor}
    )


class TrustedKidneyDataset(SweepDataset):
    """Reslice TRUSTED 3D kidney ultrasound into posed frames with per-frame kidney masks."""

    name = "trusted_kidney_us"
    is_synthetic = False
    reference_labels_trainable = True  # released for supervised kidney segmentation research (DUA + citation)
    labels = dict(LABELS)

    def __init__(
        self,
        root: str | Path,
        sweeps: Sequence[Mapping[str, Any] | SweepSpec],
        frame: Mapping[str, Any] | FrameSpec | None = None,
        subjects: Sequence[str] | None = None,
        annotator: str = "GT_estimated_masksUS",
        mask_value_map: Mapping[int, int] | None = None,
        downsample: int = 1,
        cache_dir: str | Path | None = None,
        beam_world: Sequence[float] | None = None,
    ) -> None:
        self.root = Path(root)
        if annotator not in ANNOTATORS:
            raise ValueError(f"annotator must be one of {sorted(ANNOTATORS)}")
        self.annotator = annotator
        self.sweeps = self._parse_sweeps(sweeps)
        if not self.sweeps:
            raise ValueError("At least one sweep specification is required")
        # None keeps the legacy probe side (beam along world +y, from the deep side of the kidney);
        # [0, -1, 0] puts the probe on the side of the original 3D probe (see docs/realism.md).
        self.beam_world = None if beam_world is None else tuple(float(v) for v in _plain(beam_world))
        beam_alignment(self.beam_world, np.zeros(3))  # reject a bad direction at construction, not at load
        self.frame = frame if isinstance(frame, FrameSpec) else FrameSpec(**_plain(frame or {}))
        self.mask_value_map = {int(k): int(v) for k, v in _plain(mask_value_map or {1: 1}).items()}
        if set(self.mask_value_map.values()) != {1}:
            raise ValueError("TRUSTED masks describe one class; mask_value_map must map onto class 1")
        if not isinstance(downsample, int) or isinstance(downsample, bool) or downsample < 1:
            raise ValueError("downsample must be a positive integer")
        self.downsample = downsample
        self.cache_dir = None if cache_dir is None else Path(cache_dir)
        images_dir = self.root / "US_DATA" / "US_images"
        if not images_dir.is_dir():
            raise SweepValidationError(f"TRUSTED layout not found under {self.root} (missing US_DATA/US_images)")
        discovered = sorted(p.name.removesuffix("_imgUS.nii.gz") for p in images_dir.glob("*_imgUS.nii.gz"))
        bad = [s for s in discovered if not SUBJECT_PATTERN.match(s)]
        if bad:
            raise SweepValidationError(f"Unexpected TRUSTED subject ids {bad[:5]}")
        if subjects is not None:
            unknown = sorted(set(subjects) - set(discovered))
            if unknown:
                raise KeyError(f"Unknown TRUSTED subjects {unknown}")
            discovered = sorted(set(subjects))
        if not discovered:
            raise SweepValidationError("No TRUSTED ultrasound subjects found")
        self._subjects = discovered
        self.groups: dict[str, str] = {s: s[:-1] for s in discovered}
        for subject in discovered:
            if not self.mask_path(subject).is_file():
                raise SweepValidationError(f"Missing {annotator} mask for TRUSTED subject {subject}")

    @staticmethod
    def _parse_sweeps(sweeps: Sequence[Mapping[str, Any] | Any]) -> list[Any]:
        return [s if isinstance(s, SweepSpec) else SweepSpec(**_plain(s)) for s in sweeps]

    # ------------------------------------------------------------------ paths
    def image_path(self, subject_id: str) -> Path:
        return self.root / "US_DATA" / "US_images" / f"{subject_id}_imgUS.nii.gz"

    def mask_path(self, subject_id: str) -> Path:
        return (
            self.root
            / "US_DATA"
            / "US_masks"
            / self.annotator
            / f"{subject_id}{ANNOTATORS[self.annotator]}_maskUS.nii.gz"
        )

    # ------------------------------------------------------------------ dataset API
    @property
    def subject_ids(self) -> list[str]:
        return list(self._subjects)

    @property
    def patients(self) -> list[str]:
        return sorted(set(self.groups.values()))

    def cv_folds(self) -> list[list[str]]:
        """The published US cross-validation folds (:func:`trusted_cv_folds`) for this dataset root."""
        return trusted_cv_folds(self.root / "README.txt")

    def describe(self) -> dict[str, Any]:
        return {
            **super().describe(),
            "n_patients": len(self.patients),
            "annotator": self.annotator,
            "downsample": self.downsample,
            "acquisition": "resliced_reference_volume",
            "licence": LICENCE,
            "citation": CITATION,
            # Only when set, so a locked-protocol run (legacy probe side) keeps its dataset.json.
            **({} if self.beam_world is None else {"beam_world": list(self.beam_world)}),
        }

    def _cache_path(self, subject_id: str) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"{subject_id}_{self.annotator}_ds{self.downsample}.npz"

    def _volumes(self, subject_id: str) -> tuple[Volume, Volume]:
        """Source volumes at the configured downsampling, from the NPZ cache when present.

        Decompressing a ~570M-voxel gzipped NIfTI and downsampling it takes minutes; the cache
        stores the result once per (subject, annotator, downsample). Source content hashes
        invalidate entries even when corrected files retain their sizes and timestamps.
        """
        cache = self._cache_path(subject_id)
        sizes = [self.image_path(subject_id).stat().st_size, self.mask_path(subject_id).stat().st_size]
        hashes = [] if cache is None else _source_hashes([self.image_path(subject_id), self.mask_path(subject_id)])
        if cache is not None and cache.is_file():
            with np.load(cache, allow_pickle=False) as record:
                if int(record["schema"]) == 2 and record["source_sha256"].tolist() == hashes:
                    shape = record["shape_zyx"]
                    spacing = record["spacing_xyz"]
                    origin = record["origin_xyz"]
                    grid = VolumeGrid(
                        (int(shape[0]), int(shape[1]), int(shape[2])),
                        (float(spacing[0]), float(spacing[1]), float(spacing[2])),
                        (float(origin[0]), float(origin[1]), float(origin[2])),
                        record["direction"],
                    )
                    meta = {
                        "source": str(self.image_path(subject_id)),
                        "downsample": self.downsample,
                        "cache": str(cache),
                    }
                    intensity = Volume(record["intensity"], grid, kind="intensity", metadata=meta)
                    labels = Volume(record["labels"], grid, kind="label", labels=dict(LABELS), metadata=meta)
                    return intensity, labels
        intensity = load_nifti_intensity(self.image_path(subject_id))
        labels = load_nifti_labels(self.mask_path(subject_id), self.mask_value_map, LABELS)
        if not labels.grid.same_geometry(intensity.grid, atol=1e-3):
            raise SweepValidationError(f"TRUSTED {subject_id}: mask and image grids disagree")
        labels = Volume(labels.array, intensity.grid, kind="label", labels=labels.labels, metadata=labels.metadata)
        if self.downsample > 1:
            intensity = downsample_volume(intensity, self.downsample)
            labels = downsample_volume(labels, self.downsample)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            grid = intensity.grid
            save_npz_atomically(
                cache,
                schema=np.int64(2),
                source_sizes=np.asarray(sizes, dtype=np.int64),
                source_sha256=np.asarray(hashes),
                shape_zyx=np.asarray(grid.shape_zyx, dtype=np.int64),
                spacing_xyz=np.asarray(grid.spacing_xyz, dtype=np.float64),
                origin_xyz=np.asarray(grid.origin_xyz, dtype=np.float64),
                direction=np.asarray(grid.direction, dtype=np.float64),
                intensity=intensity.array.astype(np.float32),
                labels=labels.array.astype(np.uint8),
            )
        return intensity, labels

    def reference_volumes(self, subject_id: str) -> tuple[Volume, Volume]:
        """The source volume and expert mask without reslicing a sweep (seconds from the cache, not minutes)."""
        if subject_id not in self._subjects:
            raise KeyError(subject_id)
        return self._volumes(subject_id)

    def _provenance(self, subject_id: str) -> dict[str, Any]:
        match = SUBJECT_PATTERN.match(subject_id)
        assert match is not None
        return {
            "patient": match.group("patient"),
            "side": match.group("side"),
            "annotator": self.annotator,
            "downsample": self.downsample,
            "cache_dir": None if self.cache_dir is None else str(self.cache_dir),
            "source_image": self.image_path(subject_id).name,
            "source_mask": self.mask_path(subject_id).name,
            "citation": CITATION,
        }

    def load(self, subject_id: str) -> SweepCase:
        if subject_id not in self._subjects:
            raise KeyError(subject_id)
        intensity, labels = self._volumes(subject_id)
        provenance = self._provenance(subject_id)
        sweep = reslice_sweep(
            intensity,
            labels,
            self.sweeps,
            self.frame,
            subject_id,
            dataset=self.name,
            metadata=provenance,
            beam_world=self.beam_world,
        )
        return SweepCase(
            sweep=sweep,
            reference_label_volume=labels,
            reference_intensity_volume=intensity,
            metadata={"synthetic": False, "acquisition": "resliced_reference_volume", **provenance},
        )


class TrustedFreehandDataset(TrustedKidneyDataset):
    """TRUSTED kidneys swept by a simulated hand instead of an ideal linear stage.

    Same volumes, masks, frame lattice and splits as :class:`TrustedKidneyDataset`; ``sweeps``
    are :class:`~sonovision.data.freehand.FreehandSpec` entries (multi-pass, wobbling, irregular
    hand-held trajectories with frame drops), the probe sits on the original 3D probe's side by
    default, and the sweep carries tracking-error poses (``pose_error: null`` for exact ones).
    Frames are resampled at the true poses, so the source volume stays the intensity reference.
    Acoustics remain those of the source volume (see :mod:`sonovision.data.freehand`).
    """

    name = "trusted_kidney_us_freehand"

    def __init__(
        self,
        root: str | Path,
        sweeps: Sequence[Mapping[str, Any] | FreehandSpec],
        frame: Mapping[str, Any] | FrameSpec | None = None,
        subjects: Sequence[str] | None = None,
        annotator: str = "GT_estimated_masksUS",
        mask_value_map: Mapping[int, int] | None = None,
        downsample: int = 1,
        cache_dir: str | Path | None = None,
        beam_world: Sequence[float] | None = (0.0, -1.0, 0.0),
        pose_error: Mapping[str, Any] | PoseErrorSpec | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__(
            root,
            # _parse_sweeps is overridden below, so the base class builds FreehandSpecs, not SweepSpecs.
            cast(Sequence[Any], sweeps),
            frame=frame,
            subjects=subjects,
            annotator=annotator,
            mask_value_map=mask_value_map,
            downsample=downsample,
            cache_dir=cache_dir,
            beam_world=beam_world,
        )
        if pose_error is None or isinstance(pose_error, PoseErrorSpec):
            self.pose_error = pose_error
        else:
            self.pose_error = PoseErrorSpec(**_plain(pose_error))
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError("seed must be an integer")
        self.seed = seed

    @staticmethod
    def _parse_sweeps(sweeps: Sequence[Mapping[str, Any] | Any]) -> list[Any]:
        return [s if isinstance(s, FreehandSpec) else FreehandSpec(**_plain(s)) for s in sweeps]

    def describe(self) -> dict[str, Any]:
        return {
            **super().describe(),
            "acquisition_model": "freehand",
            "beam_world": None if self.beam_world is None else list(self.beam_world),
            "pose_error": "none (exact poses)" if self.pose_error is None else "tracking + calibration error",
            "seed": self.seed,
        }

    def load(self, subject_id: str) -> SweepCase:
        if subject_id not in self._subjects:
            raise KeyError(subject_id)
        intensity, labels = self._volumes(subject_id)
        provenance = self._provenance(subject_id)
        sweep = freehand_sweep(
            intensity,
            labels,
            self.sweeps,
            self.frame.shape_hw,
            self.frame.spacing_rc,
            self.frame.probe_offset_mm,
            subject_id,
            dataset=self.name,
            beam_world=self.beam_world,
            pose_error=self.pose_error,
            seed=self.seed,
            metadata=provenance,
        )
        return SweepCase(
            sweep=sweep,
            reference_label_volume=labels,
            reference_intensity_volume=intensity,
            metadata={
                "synthetic": False,
                "acquisition": "resliced_reference_volume",
                "acquisition_model": "freehand",
                **provenance,
            },
        )
