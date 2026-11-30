"""One scorer for every label volume: the pipeline, the ceiling, threshold tuning and rescoring.

A predicted label volume is resampled (nearest voxel) onto the full reference lattice, so missing
reconstruction coverage is penalised, and scored there. Whole-organ scores use every nonzero label.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from sonovision.data.types import Sweep, Volume
from sonovision.eval.metrics import dice, label_error_metrics, per_class_dice, surface_distances
from sonovision.eval.types import MetricValue
from sonovision.geometry.resample import resample_volume
from sonovision.geometry.transforms import frame_pixel_centers_world, sample_volume_at_world_points


def score_labels(
    labels: Volume,
    reference: Volume,
    *,
    class_names: Mapping[int, str],
    options: Mapping[str, Any] | None = None,
) -> list[MetricValue]:
    """``whole_organ_dice``, surface distances, per-class Dice and label errors on the reference lattice.

    ``options`` is the ``eval.segmentation`` mapping: ``surface_distances``, ``per_class_dice`` and
    ``label_errors`` switch their families off. ``class_names`` are the predicted classes; a single
    class reports the reference's tissue classes as undefined instead of scoring them.
    """
    settings = dict(options or {})
    predicted = resample_volume(labels, reference.grid)
    organ, reference_organ = predicted.array > 0, reference.array > 0
    metrics = [dice(organ, reference_organ, "whole_organ_dice")]
    if settings.get("surface_distances", True):
        metrics.extend(surface_distances(organ, reference_organ, reference.grid))
    if not settings.get("per_class_dice", True):
        pass
    elif len(class_names) == 1:
        metrics.extend(
            MetricValue.undefined(
                f"dice_class_{label_id}",
                "whole-organ binary method does not predict individual tissue classes",
                category="segmentation_accuracy",
            )
            for label_id in reference.labels or {}
        )
    else:
        metrics.extend(per_class_dice(predicted.array, reference.array, reference.labels or {}))
    if settings.get("label_errors", True):
        metrics.extend(label_error_metrics(organ, reference_organ, reference.grid))
    return metrics


def frame_dice_metrics(predicted: np.ndarray, masks: np.ndarray, prefix: str) -> list[MetricValue]:
    """2D whole-organ Dice of per-frame predicted masks against frame masks ``[N, H, W]``.

    ``<prefix>_dice`` is the mean over frames where either mask has foreground (frames empty in both are
    excluded and counted in ``<prefix>_frames_empty``); ``<prefix>_dice_pooled`` pools every pixel.
    """
    pred, ref = np.asarray(predicted).astype(bool), np.asarray(masks) > 0
    if pred.shape != ref.shape or pred.ndim != 3:
        raise ValueError("frame predictions and masks must both be [N, H, W] with matching shapes")
    category = "segmentation_accuracy"
    scores = [
        2.0 * np.count_nonzero(p & r) / (np.count_nonzero(p) + np.count_nonzero(r))
        for p, r in zip(pred, ref, strict=True)
        if p.any() or r.any()
    ]
    empty = len(pred) - len(scores)
    mean = (
        MetricValue(f"{prefix}_dice", float(np.mean(scores)), category=category)
        if scores
        else MetricValue.undefined(f"{prefix}_dice", "no frame has foreground in either mask", category=category)
    )
    pooled = dice(pred, ref, f"{prefix}_dice_pooled")
    return [
        mean,
        pooled,
        MetricValue(f"{prefix}_frames_scored", float(len(scores)), category=category),
        MetricValue(f"{prefix}_frames_empty", float(empty), category=category),
    ]


def reference_fraction_inside(support: Volume, reference: Volume) -> MetricValue:
    """Share of reference foreground (on the reference lattice) inside a predicted label support.

    Separates organ the prediction could never label (unobserved) from organ it observed and missed.
    """
    inside = resample_volume(support, reference.grid).array > 0
    organ = reference.array > 0
    if not organ.any():
        return MetricValue.undefined(
            "label_support_reference_fraction", "reference foreground is empty", category="coverage"
        )
    return MetricValue("label_support_reference_fraction", float(inside[organ].mean()), category="coverage")


def shared_false_positive_fraction(labels: Volume, other: Volume, reference: Volume) -> MetricValue:
    """Share of ``labels``' false-positive voxels that ``other`` labels falsely too, on the reference lattice.

    It tells whether two routes make the same mistakes (a high share) or one route's false positives
    are its own. Undefined when ``labels`` has no false positives.
    """
    reference_organ = reference.array > 0
    mine = (resample_volume(labels, reference.grid).array > 0) & ~reference_organ
    theirs = (resample_volume(other, reference.grid).array > 0) & ~reference_organ
    name, category = "false_positive_shared_fraction", "segmentation_accuracy"
    if not mine.any():
        return MetricValue.undefined(name, "no false-positive voxels", category=category)
    shared = int(np.count_nonzero(mine & theirs)) / int(np.count_nonzero(mine))
    return MetricValue(name, shared, category=category)


def empty_frame_false_positives(
    labels: Volume, sweep: Sweep, frame_ids: Sequence[str] | None = None
) -> list[MetricValue]:
    """False positives of a label volume on the frames whose expert mask is empty (past the organ's poles).

    The label volume is sampled (nearest voxel) at every pixel of those frames, among ``frame_ids`` (a
    run's fitting frames) or all frames. ``empty_frame_false_positive_pixel_fraction`` is the share of
    their pixels labelled organ and ``empty_frames_with_false_positives_fraction`` the share of those
    frames with any; both are undefined when no frame is empty. Scoring only: it reads the masks.
    """
    if sweep.masks is None:
        raise ValueError("empty-frame false positives need the sweep's expert masks")
    wanted = None if frame_ids is None else {str(f) for f in frame_ids}
    known = [str(f) for f in sweep.frame_ids or []]
    if wanted is not None and wanted - set(known):
        raise ValueError(f"{len(wanted - set(known))} frame ids are not in the sweep")
    empty = [
        index
        for index, mask in enumerate(sweep.masks)
        if (wanted is None or known[index] in wanted) and not np.any(mask > 0)
    ]
    category = "segmentation_accuracy"
    count = MetricValue("empty_fitting_frames", float(len(empty)), category=category)
    names = ("empty_frame_false_positive_pixel_fraction", "empty_frames_with_false_positives_fraction")
    if not empty:
        return [count, *(MetricValue.undefined(n, "no frame with an empty mask", category=category) for n in names)]
    pixels = frames_hit = 0
    for index in empty:
        points = frame_pixel_centers_world(sweep.poses[index], sweep.frame_shape_hw, sweep.spacing_rc)
        hit = sample_volume_at_world_points(labels, points, mode="nearest", fill_value=0.0) > 0
        pixels += int(np.count_nonzero(hit))
        frames_hit += bool(hit.any())
    total = len(empty) * int(np.prod(sweep.frame_shape_hw))
    return [
        count,
        MetricValue(names[0], pixels / total, category=category),
        MetricValue(names[1], frames_hit / len(empty), category=category),
    ]
