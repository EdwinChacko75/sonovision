"""One scorer for every label volume: the pipeline, the ceiling, threshold tuning and rescoring.

A predicted label volume is resampled (nearest voxel) onto the full reference lattice, so missing
reconstruction coverage is penalised, and scored there. Whole-organ scores use every nonzero label.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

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
