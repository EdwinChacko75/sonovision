"""Volume-route nnU-Net cases: each kidney's sweep reconstruction and, optionally, its source volume.

Two image sources per subject, both labelled with the same expert mask:

- ``reconstruction``: the sweep-only reconstruction of all frames (masks stripped), exactly the image
  and target the DynUNet module trains on (:func:`~sonovision.training.seg_data.reconstructed_training_subject`).
- ``reference``: the source 3D ultrasound volume, low-pass filtered and resampled onto an axis-aligned
  lattice of ``reference_spacing_mm`` (1 mm, the reconstruction spacing, so nnU-Net plans one target
  spacing and resamples nothing). Training on source volumes was decided by Edwin on 2026-11-29 for the
  nnU-Net model only; the DynUNet data module keeps its sweep-only rule.

Only the subjects passed in are read, so test subjects never reach an export that excludes them.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

from sonovision.data.datasets.base import SweepDataset
from sonovision.data.types import Volume, VolumeGrid
from sonovision.geometry.resample import resample_reference
from sonovision.recon.base import Reconstructor
from sonovision.recon.cache import ReconstructionCache
from sonovision.training.nnunet_export import write_case
from sonovision.training.seg_data import reconstructed_training_subject

SOURCES = ("reconstruction", "reference")
CASE_SUFFIX = {"reconstruction": "rec", "reference": "ref"}


def reference_on_spacing(intensity: Volume, labels: Volume, spacing_mm: float) -> tuple[Volume, np.ndarray]:
    """The source volume and its whole-organ target on an isotropic ``spacing_mm`` lattice.

    The lattice keeps the source origin and axes and spans its voxel-centre extent. Intensities are
    Gaussian pre-filtered (sigma ``(spacing / source - 1) / 2`` source voxels per axis, the usual
    anti-aliasing rule) before trilinear sampling; labels are sampled nearest. The target is ``-1``
    where the source has no support (outside its box), as for reconstructions.
    """
    if intensity.kind != "intensity" or labels.kind != "label":
        raise ValueError("expected an intensity volume and a label volume")
    if not labels.grid.same_geometry(intensity.grid, atol=1e-3):
        raise ValueError("source volume and labels must share one grid")
    if not np.isfinite(spacing_mm) or spacing_mm <= 0:
        raise ValueError("spacing_mm must be positive")
    grid = intensity.grid
    source = np.asarray(grid.spacing_xyz, dtype=np.float64)
    extent = (np.asarray(grid.shape_xyz, dtype=np.float64) - 1) * source
    shape_xyz = np.floor(extent / spacing_mm + 1e-6).astype(int) + 1
    target = VolumeGrid(
        shape_zyx=(int(shape_xyz[2]), int(shape_xyz[1]), int(shape_xyz[0])),
        spacing_xyz=(spacing_mm, spacing_mm, spacing_mm),
        origin_xyz=grid.origin_xyz,
        direction=grid.direction,
    )
    sigma_zyx = np.maximum(0.0, (spacing_mm / source - 1.0) / 2.0)[::-1]
    smoothed = gaussian_filter(intensity.array.astype(np.float32), sigma=tuple(sigma_zyx), mode="nearest")
    image, _ = resample_reference(intensity.with_array(smoothed), target)
    sampled, support = resample_reference(labels, target)
    target_labels = (sampled.array > 0).astype(np.int64)
    target_labels[~support] = -1
    return image, target_labels


def _export_subject(
    dataset: SweepDataset,
    reconstructor: Reconstructor,
    subject: str,
    dataset_dir: Path,
    sources: Sequence[str],
    reference_spacing_mm: float,
    cache: ReconstructionCache | None,
) -> dict[str, dict[str, Any]]:
    cases: dict[str, dict[str, Any]] = {}
    if "reconstruction" in sources:
        volume, labels, info = reconstructed_training_subject(dataset, reconstructor, subject, cache=cache)
        case = f"{subject}_{CASE_SUFFIX['reconstruction']}"
        entry = write_case(
            dataset_dir,
            case,
            volume.array.astype(np.float32),
            volume.grid.spacing_xyz,
            labels,
            origin_xyz=volume.grid.origin_xyz,
            direction=volume.grid.direction,
        )
        cases[case] = {"subject": subject, "source": "reconstruction", **entry, **info}
    if "reference" in sources:
        intensity, reference_labels = dataset.reference_volumes(subject)
        if intensity is None or reference_labels is None:
            raise ValueError(f"Subject {subject} has no reference volumes")
        image, target = reference_on_spacing(intensity, reference_labels, reference_spacing_mm)
        case = f"{subject}_{CASE_SUFFIX['reference']}"
        entry = write_case(
            dataset_dir,
            case,
            image.array.astype(np.float32),
            image.grid.spacing_xyz,
            target,
            origin_xyz=image.grid.origin_xyz,
            direction=image.grid.direction,
        )
        cases[case] = {
            "subject": subject,
            "source": "reference",
            "source_spacing_xyz": list(intensity.grid.spacing_xyz),
            "grid": image.grid.to_dict(),
            **entry,
        }
    return cases


# Per-process state of the export pool, inherited through fork (nothing heavy is pickled).
_POOL_STATE: dict[str, Any] = {}


def _pool_export(subject: str) -> dict[str, dict[str, Any]]:
    return _export_subject(subject=subject, **_POOL_STATE)


def export_volume_cases(
    dataset: SweepDataset,
    reconstructor: Reconstructor,
    subjects: Sequence[str],
    dataset_dir: str | Path,
    *,
    sources: Sequence[str] = SOURCES,
    reference_spacing_mm: float = 1.0,
    cache: ReconstructionCache | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    """Write ``{subject}_{rec|ref}`` training cases; returns the manifest with ``case_to_subject``.

    ``sources`` picks the image sources (see the module docstring). The reference source reads
    ``dataset.reference_volumes`` (TRUSTED skips reslicing a sweep there). ``workers > 1`` exports
    subjects in forked processes; every subject writes its own files and the cache stores atomically,
    so the result is the same as a serial export.
    """
    unknown = set(sources) - set(SOURCES)
    if unknown or not sources:
        raise ValueError(f"sources must be a non-empty subset of {SOURCES}, got {list(sources)}")
    if not (dataset.is_synthetic or dataset.reference_labels_trainable):
        raise ValueError("the dataset's reference labels are evaluation-only (reference_labels_trainable is False)")
    if len(set(subjects)) != len(subjects) or set(subjects) - set(dataset.subject_ids):
        raise ValueError("subjects must be distinct dataset subjects")
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
        raise ValueError("workers must be a positive integer")
    state = {
        "dataset": dataset,
        "reconstructor": reconstructor,
        "dataset_dir": Path(dataset_dir),
        "sources": list(sources),
        "reference_spacing_mm": float(reference_spacing_mm),
        "cache": cache,
    }
    if workers == 1 or len(subjects) < 2:
        per_subject = [_export_subject(subject=subject, **state) for subject in subjects]
    else:
        import multiprocessing

        _POOL_STATE.clear()
        _POOL_STATE.update(state)
        try:
            with multiprocessing.get_context("fork").Pool(min(workers, len(subjects))) as pool:
                per_subject = pool.map(_pool_export, list(subjects), chunksize=1)
        finally:
            _POOL_STATE.clear()
    cases = {case: entry for result in per_subject for case, entry in result.items()}
    return {
        "cases": cases,
        "case_to_subject": {case: entry["subject"] for case, entry in cases.items()},
        "sources": list(sources),
        "reference_spacing_mm": float(reference_spacing_mm),
        "reconstruction": reconstructor.info.to_dict(),
    }
