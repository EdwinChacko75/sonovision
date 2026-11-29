"""One scorer for every label volume: the pipeline, the ceiling, threshold tuning and rescoring.

A predicted label volume is resampled (nearest voxel) onto the full reference lattice, so missing
reconstruction coverage is penalised, and scored there. Whole-organ scores use every nonzero label.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from sonovision.data.types import Volume
from sonovision.eval.metrics import dice, label_error_metrics, per_class_dice, surface_distances
from sonovision.eval.types import MetricValue
from sonovision.geometry.resample import resample_volume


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
