"""Frames-route nnU-Net cases: every 2D frame of a subject as one case of an nnU-Net ``2d`` dataset.

Each frame is written with :func:`~sonovision.training.nnunet_export.write_frame_case` as
``{subject}_{sweep}_{index:04d}`` (the index counts frames within the sweep, in sweep order), labelled
with its whole-organ expert mask. Frames keep their native lattice and pixel size, so nnU-Net plans
that spacing and resamples nothing. Splits are grouped by subject by the caller
(:func:`~sonovision.training.nnunet_export.grouped_splits`): frames of one kidney never fall on both
sides of a fold.

Only the subjects passed in are read (through the frame cache of
:mod:`sonovision.training.frame_seg_data`), so test subjects never reach an export that excludes them.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from sonovision.data.datasets.base import SweepDataset
from sonovision.training.frame_seg_data import load_subject_frames
from sonovision.training.nnunet_export import write_frame_case

_UNSAFE = re.compile(r"[^A-Za-z0-9\-]")


def frame_case_ids(subject: str, sweep_ids: Sequence[str]) -> list[str]:
    """``{subject}_{sweep}_{index:04d}`` per frame; characters nnU-Net case names cannot hold become ``-``."""
    counts: dict[str, int] = {}
    cases = []
    for sweep_id in sweep_ids:
        sweep = _UNSAFE.sub("-", str(sweep_id)) or "sweep"
        cases.append(f"{_UNSAFE.sub('-', subject)}_{sweep}_{counts.get(sweep, 0):04d}")
        counts[sweep] = counts.get(sweep, 0) + 1
    return cases


def _export_subject(
    subject: str,
    dataset: SweepDataset,
    dataset_dir: Path,
    cache_dir: str | Path | None,
    cache_config: Mapping[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    frames = load_subject_frames(dataset, subject, cache_dir=cache_dir, cache_config=cache_config)
    cases: dict[str, dict[str, Any]] = {}
    for index, case in enumerate(frame_case_ids(subject, frames.sweep_ids)):
        entry = write_frame_case(
            dataset_dir, case, frames.images[index], frames.spacing_rc, frames.foreground[index].astype("int64")
        )
        cases[case] = {
            "subject": subject,
            "source": "frame",
            "sweep_id": frames.sweep_ids[index],
            "frame_id": frames.frame_ids[index],
            "frame_index": index,
            "spacing_rc": list(frames.spacing_rc),
            "frames_cache_hit": frames.cache_hit,
            **entry,
        }
    return cases


# Per-process state of the export pool, inherited through fork (nothing heavy is pickled).
_POOL_STATE: dict[str, Any] = {}


def _pool_export(subject: str) -> dict[str, dict[str, Any]]:
    return _export_subject(subject=subject, **_POOL_STATE)


def export_frame_cases(
    dataset: SweepDataset,
    subjects: Sequence[str],
    dataset_dir: str | Path,
    *,
    cache_dir: str | Path | None = None,
    cache_config: Mapping[str, Any] | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    """Write every frame of ``subjects`` as a training case; returns the manifest with ``case_to_subject``.

    ``cache_dir`` and ``cache_config`` are the frame cache of the frame data module, so an export after
    a Lightning frame run reslices nothing (and the other way round). ``workers > 1`` exports subjects
    in forked processes; every subject writes its own files, so the result equals a serial export.
    """
    if not (dataset.is_synthetic or dataset.reference_labels_trainable):
        raise ValueError("the dataset's frame masks are evaluation-only (reference_labels_trainable is False)")
    if not subjects or len(set(subjects)) != len(subjects) or set(subjects) - set(dataset.subject_ids):
        raise ValueError("subjects must be distinct dataset subjects")
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
        raise ValueError("workers must be a positive integer")
    state = {
        "dataset": dataset,
        "dataset_dir": Path(dataset_dir),
        "cache_dir": cache_dir,
        "cache_config": cache_config,
    }
    if workers == 1 or len(subjects) < 2:
        per_subject = [_export_subject(subject=subject, **state) for subject in subjects]  # type: ignore[arg-type]
    else:
        import multiprocessing

        _POOL_STATE.clear()
        _POOL_STATE.update(state)
        try:
            with multiprocessing.get_context("fork").Pool(min(workers, len(subjects))) as pool:
                per_subject = pool.map(_pool_export, list(subjects), chunksize=1)
        finally:
            _POOL_STATE.clear()
    cases: dict[str, dict[str, Any]] = {}
    for result in per_subject:
        if duplicates := set(result) & set(cases):
            raise ValueError(f"case names are not unique: {sorted(duplicates)[:5]}")
        cases.update(result)
    lattices = {(tuple(entry["shape_zyx"][1:]), tuple(entry["spacing_rc"])) for entry in cases.values()}
    if len(lattices) != 1:
        raise ValueError(f"frames are on {len(lattices)} lattices; one frame lattice per nnU-Net dataset")
    ((shape_hw, spacing_rc),) = lattices
    return {
        "cases": cases,
        "case_to_subject": {case: entry["subject"] for case, entry in cases.items()},
        "sources": ["frames"],
        "frame_shape_hw": list(shape_hw),
        "frame_spacing_rc": list(spacing_rc),
        "has_ignore": any(entry["voxels"]["ignore"] for entry in cases.values()),
    }
