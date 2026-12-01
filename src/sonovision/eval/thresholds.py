"""Thresholds and rescoring for saved label probabilities (frames route and volume DynUNet).

A run that saved ``foreground_probability.nii.gz`` can be scored at another threshold, or with or
without the largest-component step, without inference. The threshold is chosen on validation
subjects only (:func:`choose_threshold`) and applied to the test split once. Every score goes
through :func:`sonovision.eval.segmentation.score_labels`, the scorer the pipeline uses, and lands in
``<subject>/rescored.json`` beside the run's ``metrics.json`` (:func:`merge_rescored`). A metric the
run recorded itself is never replaced.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from sonovision.data.types import Volume
from sonovision.eval.results_table import RESCORED_FILE, file_sha256
from sonovision.eval.types import MetricReport, MetricValue
from sonovision.seg.postprocess import keep_largest_foreground

logger = logging.getLogger(__name__)

WHOLE_ORGAN = {1: "whole_organ"}


def threshold_probability(probability: Volume, threshold: float, *, keep_largest_component: bool) -> Volume:
    """Whole-organ labels ``probability > threshold`` (then the largest 26-connected component)."""
    if not (np.isfinite(threshold) and 0.0 < threshold < 1.0):
        raise ValueError("threshold must be in (0, 1)")
    labels = (np.asarray(probability.array) > threshold).astype(np.uint8)
    if keep_largest_component:
        labels = keep_largest_foreground(labels)
    return Volume(labels, probability.grid, "label", dict(WHOLE_ORGAN))


def threshold_grid(start: float, stop: float, step: float) -> list[float]:
    """Inclusive, rounded grid of thresholds in (0, 1), e.g. ``0.20, 0.25, ..., 0.80``."""
    if not (0.0 < start <= stop < 1.0) or step <= 0:
        raise ValueError("need 0 < start <= stop < 1 and step > 0")
    count = int(np.floor((stop - start) / step + 1e-9)) + 1
    return [round(start + i * step, 10) for i in range(count)]


def choose_threshold(scores: Mapping[float, Sequence[float]]) -> dict[str, Any]:
    """Threshold with the highest mean score; ties go to the value closest to 0.5, then the lower one.

    ``scores`` maps each threshold to the per-subject scores (every threshold the same subjects).
    """
    if not scores:
        raise ValueError("no thresholds scored")
    lengths = {len(values) for values in scores.values()}
    if len(lengths) != 1 or 0 in lengths:
        raise ValueError("every threshold needs the same, nonzero number of subject scores")
    means = {float(t): float(np.mean(values)) for t, values in scores.items()}
    best_mean = max(means.values())
    tied = [t for t, mean in means.items() if abs(mean - best_mean) <= 1e-12]
    # The distance is rounded: abs(0.7 - 0.5) < abs(0.3 - 0.5) in floating point, which would beat the lower value.
    chosen = min(tied, key=lambda t: (round(abs(t - 0.5), 9), t))
    return {"threshold": chosen, "mean_score": means[chosen], "mean_score_by_threshold": means}


def prefixed(metrics: Iterable[MetricValue], prefix: str) -> list[MetricValue]:
    """The same metrics under ``prefix`` (``tuned/whole_organ_dice``...)."""
    return [replace(metric, name=f"{prefix}{metric.name}") for metric in metrics]


def merge_rescored(case_dir: Path, metrics: Sequence[MetricValue], *, source: str, notes: Mapping[str, Any]) -> Path:
    """Add ``metrics`` to ``<case_dir>/rescored.json``; return its path.

    Names the run recorded in ``metrics.json`` are skipped (never replaced). Rescored metrics from
    other scripts are kept; this call's names replace earlier values of the same names, and its notes
    are merged over the notes ``source`` left before. A file
    computed beside a different ``metrics.json`` (the subject was re-run) is discarded first, as
    ``sonovision-results`` would ignore it anyway. The read-merge-write holds a lock on the case folder
    and replaces the file atomically, so scripts rescoring one run at the same time keep each other's metrics.
    """
    with _case_lock(case_dir):
        return _merge_rescored(case_dir, metrics, source=source, notes=notes)


@contextmanager
def _case_lock(case_dir: Path) -> Iterator[None]:
    """Exclusive advisory lock on the case folder, so concurrent rescoring scripts merge one at a time."""
    try:
        import fcntl
    except ImportError:  # no flock on this platform: the atomic replace still prevents truncated files
        yield
        return
    handle = os.open(case_dir, os.O_RDONLY)
    try:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield
    finally:
        os.close(handle)  # closing releases the lock


def _merge_rescored(case_dir: Path, metrics: Sequence[MetricValue], *, source: str, notes: Mapping[str, Any]) -> Path:
    metrics_path = case_dir / "metrics.json"
    report = MetricReport.load(metrics_path)
    recorded = {m.name for m in report.metrics}
    current_sha = file_sha256(metrics_path)
    path = case_dir / RESCORED_FILE
    existing = MetricReport(report.subject_id, report.method, [], metadata={})
    if path.is_file():
        loaded = MetricReport.load(path)
        if loaded.metadata.get("metrics_sha256") == current_sha:
            existing = loaded
        else:
            logger.warning("%s: computed beside a different metrics.json; replaced", path)
    new = [m for m in metrics if m.name not in recorded]
    names = {m.name for m in new}
    merged = [m for m in existing.metrics if m.name not in names] + new
    metadata = dict(existing.metadata)
    metadata["metrics_sha256"] = current_sha
    sources = dict(metadata.get("sources") or {})
    if "source" in metadata and metadata["source"] not in sources:
        sources[str(metadata["source"])] = {"note": "first writer of this file"}
    # A script's notes accumulate while the file stays current: a later call without an option keeps the
    # note an earlier call left for a metric that is still in the file.
    sources[source] = {**dict(sources.get(source) or {}), **dict(notes)}
    metadata["sources"] = sources
    # Written beside the file and moved into place: a reader or an interrupted writer never sees half a file.
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        MetricReport(report.subject_id, report.method, merged, metadata=metadata).save(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def case_dirs(run_dir: Path) -> list[Path]:
    """``<run>/<subject>/`` directories that hold a finished case (``metrics.json``), sorted."""
    return sorted(p.parent for p in Path(run_dir).glob("*/metrics.json"))


def reference_labels(run_dir: Path, subject: str, data_root: str | Path | None = None) -> Volume:
    """The expert labels a run's subject was scored against, through the run's own dataset adapter."""
    from sonovision.viz.scene import load_references, load_viewer_run

    references = load_references(load_viewer_run(run_dir, subject), data_root)
    if references.labels is None:
        raise ValueError(f"{run_dir}/{subject}: the dataset has no reference labels to score against")
    return references.labels


def run_splits(run_dir: Path) -> dict[str, list[str]]:
    """The run's ``splits.json`` splits."""
    from sonovision.training.frame_seg_data import splits_from_file

    return splits_from_file(Path(run_dir) / "splits.json")


def model_splits_file(case_dir: Path) -> Path | None:
    """``splits.json`` of the training run that labelled a case: the split that model trained on.

    Frames-route runs record the frame model's checkpoint in their metadata; the volume DynUNet records
    it in ``segmentation.nii.gz``'s metadata. The file is looked for beside the checkpoint and, for a
    kept epoch checkpoint, above its ``checkpoints/`` folder. ``None`` when no checkpoint path is
    recorded (nnU-Net models: pass the split file explicitly) or neither place has the file.
    """
    import json

    from sonovision.data.io import load_volume

    metadata = json.loads((Path(case_dir) / "metadata.json").read_text())
    checkpoint = ((metadata.get("frame_segmentation") or {}).get("frame_segmenter") or {}).get("checkpoint")
    labels = Path(case_dir) / "segmentation.nii.gz"
    if checkpoint is None and labels.is_file():
        checkpoint = load_volume(labels).metadata.get("checkpoint")
    if checkpoint is None:
        return None
    folder = Path(str(checkpoint)).parent
    for candidate in (folder / "splits.json", folder.parent / "splits.json"):
        if candidate.is_file():
            return candidate
    return None


def require_validation_run(run_dir: Path, cases: Sequence[Path], model_splits: Path | None = None) -> Path:
    """Check that a run scores validation subjects of the split its model trained on; return that split file.

    The split is ``model_splits`` or the ``splits.json`` of the model's training run
    (:func:`model_splits_file`). The run's own ``splits.json`` must equal it, and every scored subject
    must be in its validation list: a run made with another split seed has a ``val`` list of its own,
    which can hold the model's test subjects. Raises ``SystemExit`` with the reason otherwise.
    """
    from sonovision.training.frame_seg_data import splits_from_file

    if not cases:
        raise SystemExit(f"{run_dir}: no finished subjects")
    found = model_splits or model_splits_file(cases[0])
    if found is None or not found.is_file():
        raise SystemExit(f"{run_dir}: cannot find the model's training splits.json; pass --model-splits")
    for case in cases[1:]:
        if model_splits is None and model_splits_file(case) != found:
            raise SystemExit(f"{case}: labelled by a different model than {cases[0]}")
    trained = splits_from_file(found)
    evaluated = run_splits(run_dir)
    if any(set(trained[name]) != set(evaluated[name]) for name in ("train", "val", "test")):
        raise SystemExit(f"{run_dir}: its splits.json differs from the model's {found}")
    outside = sorted(c.name for c in cases if c.name not in set(trained["val"]))
    if outside:
        raise SystemExit(f"{run_dir}: subjects {outside} are not validation subjects of the model's split")
    missing = sorted(set(trained["val"]) - {c.name for c in cases})
    if missing:
        raise SystemExit(
            f"{run_dir}: validation subjects {missing} have no finished case; "
            "the run is incomplete, and a choice made on part of the split is not the validation choice"
        )
    return found


def model_fingerprint(case_dir: Path) -> str | None:
    """Hash of the model that labelled a case, as the run recorded it; ``None`` when it recorded none.

    Frames-route runs record the frame model's fingerprint in their metadata; volume segmenters record
    their checkpoint hash (nnU-Net: the hashes of every fold's checkpoint) in ``segmentation.nii.gz``.
    """
    import json

    from sonovision.data.io import load_volume

    metadata = json.loads((Path(case_dir) / "metadata.json").read_text())
    segmenter = (metadata.get("frame_segmentation") or {}).get("frame_segmenter") or {}
    recorded = segmenter.get("fingerprint") or segmenter.get("checkpoint_sha256")
    labels = Path(case_dir) / "segmentation.nii.gz"
    if recorded is None and labels.is_file():
        stored = load_volume(labels).metadata
        recorded = stored.get("checkpoint_sha256") or stored.get("checkpoints_sha256")
    return None if recorded in (None, "", "None") else str(recorded)


def run_model_fingerprint(cases: Sequence[Path]) -> str | None:
    """The one model fingerprint of a run's cases; raises ``SystemExit`` when its cases disagree."""
    found = {model_fingerprint(case) for case in cases}
    if len(found) > 1:
        raise SystemExit(f"{cases[0].parent}: its subjects were labelled by different models")
    return next(iter(found), None)


def format_score(value: float | None, digits: int = 4) -> str:
    """A score for progress lines; undefined scores print as ``n/a``."""
    return "n/a" if value is None else f"{value:.{digits}f}"
