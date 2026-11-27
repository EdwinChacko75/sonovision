"""Leakage-resistant frame withholding and evaluation-only reconstruction comparisons."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from sonovision.data.types import Sweep, Volume
from sonovision.eval.metrics import dice, image_similarity
from sonovision.eval.types import MetricValue
from sonovision.geometry.transforms import resample_plane
from sonovision.recon.base import ReconstructionResult


def split_withheld(
    sweep: Sweep,
    fraction: float = 0.2,
    seed: int = 0,
    indices: Sequence[int] | None = None,
    allow_empty_sweeps: bool = False,
) -> tuple[Sweep, Sweep | None]:
    """Split before fitting, keeping at least one fitting frame per acquisition sweep.

    ``allow_empty_sweeps`` lifts that guard for explicit ``indices`` so a whole acquisition
    sweep can be withheld (cross-sweep / orthogonal-view protocols).

    Automatic selection is deterministic for a given frame order and seed. A positive
    fraction with a multi-frame sweep withholds at least one frame from that sweep.
    Single-frame sweeps remain entirely in fitting. Explicit indices that empty any
    acquisition sweep are rejected rather than silently adjusted. The returned fitting
    Sweep has no withheld images, poses, or masks. An empty withheld set returns None.
    """
    if not np.isfinite(fraction) or not 0 <= fraction < 1:
        raise ValueError("withheld fraction must be finite in [0, 1)")
    if sweep.sweep_ids is None:
        raise ValueError("sweep IDs are required for stratified withholding")
    groups = {key: np.flatnonzero(np.asarray(sweep.sweep_ids) == key) for key in sorted(set(sweep.sweep_ids))}
    if indices is None:
        rng = np.random.default_rng(seed)
        chosen: list[int] = []
        for group in groups.values():
            count = min(len(group) - 1, max(1, round(len(group) * fraction))) if fraction > 0 else 0
            chosen.extend(int(i) for i in rng.choice(group, size=count, replace=False))
        withheld_indices = np.asarray(sorted(chosen), dtype=int)
    else:
        raw = np.asarray(indices)
        if raw.ndim != 1 or (raw.size and not np.issubdtype(raw.dtype, np.integer)):
            raise ValueError("withheld indices must be a one-dimensional sequence of integers")
        withheld_indices = raw.astype(int)
        if len(np.unique(withheld_indices)) != len(withheld_indices):
            raise ValueError("withheld indices must be unique")
        if np.any((withheld_indices < 0) | (withheld_indices >= len(sweep))):
            raise ValueError("withheld index outside the sweep")
        if not allow_empty_sweeps and any(np.isin(group, withheld_indices).all() for group in groups.values()):
            raise ValueError("withholding must retain at least one fitting frame per acquisition sweep")
        if len(withheld_indices) >= len(sweep):
            raise ValueError("withholding must leave at least one fitting frame")
        withheld_indices = np.sort(withheld_indices)
    fit_indices = np.flatnonzero(~np.isin(np.arange(len(sweep)), withheld_indices))
    fit = sweep.subset(fit_indices)
    fit = replace(fit, metadata={**fit.metadata, "evaluation_role": "fitting", "withheld_count": len(withheld_indices)})
    if withheld_indices.size == 0:
        return fit, None
    withheld = sweep.subset(withheld_indices)
    withheld = replace(withheld, metadata={**withheld.metadata, "evaluation_role": "withheld"})
    return fit, withheld


def mean_defined(metrics: list[MetricValue], name: str, *, category: str, unit: str = "") -> MetricValue:
    """Mean finite defined scores; report aggregate counts separately with :func:`metric_counts`."""
    values = [m.value for m in metrics if m.defined and m.value is not None]
    if not values:
        return MetricValue.undefined(name, "no defined observations", unit, category)
    return MetricValue(name, float(np.mean(values)), unit, category=category)


def metric_counts(metrics: list[MetricValue]) -> dict[str, int]:
    return {"defined": sum(m.defined for m in metrics), "undefined": sum(not m.defined for m in metrics)}


def evaluate_withheld(
    result: ReconstructionResult,
    withheld: Sweep | None,
    segmentation: Volume | None = None,
    *,
    window_size: int = 7,
    image_metrics: bool = True,
    mask_metrics: bool = True,
    role: str = "withheld",
) -> list[MetricValue]:
    """Render withheld poses only after fitting; score whole-organ foreground as label > 0.

    ``role`` names the metric family (``withheld`` by default; ``fitting`` scores the planes the
    model was fitted on, the "training SSIM" of the reconstruction papers).

    Image metrics score the complete withheld frame, including reconstruction holes as
    zero. This deliberately penalizes missing reconstruction support. No reference 3D
    intensity, label or withheld mask is used to tune any model parameter or grid.
    If frame labels exist, consistency compares all foreground labels with the predicted
    whole-organ foreground; this is distinct from individual tissue-label accuracy.
    """
    metrics: list[MetricValue] = []
    families: dict[str, list[MetricValue]] = {}
    if image_metrics:
        families.update({"psnr": [], "ssim": []})
    if mask_metrics:
        families["dice"] = []
    if withheld is None:
        return [
            MetricValue.undefined(f"{role}_{name}", f"no {role} frames", category="consistency") for name in families
        ]
    for index, pose in enumerate(withheld.poses):
        frame_id = withheld.frame_ids[index] if withheld.frame_ids is not None else str(index)
        # Acquisition sources may repeat frame names; the stable positional index disambiguates.
        prefix = f"{role}/{index:04d}_{frame_id}/"
        if image_metrics:
            rendered = result.render_plane(pose, withheld.frame_shape_hw, withheld.spacing_rc)
            scores = image_similarity(rendered, withheld.images[index], prefix=prefix, window_size=window_size)
            metrics.extend(scores)
            families["psnr"].append(scores[0])
            families["ssim"].append(scores[1])
        if mask_metrics and segmentation is not None and withheld.masks is not None:
            label_plane = resample_plane(
                segmentation, pose, withheld.frame_shape_hw, withheld.spacing_rc, mode="nearest"
            )
            score = dice(label_plane > 0, withheld.masks[index] > 0, name=f"{prefix}organ_dice")
            metrics.append(score)
            families["dice"].append(score)
    for key, values in families.items():
        unit = "dB" if key == "psnr" else ""
        metrics.append(mean_defined(values, f"{role}_{key}", category="consistency", unit=unit))
        metrics.append(
            MetricValue(f"{role}_{key}_defined_count", float(sum(v.defined for v in values)), category="consistency")
        )
        metrics.append(
            MetricValue(
                f"{role}_{key}_undefined_count", float(sum(not v.defined for v in values)), category="consistency"
            )
        )
    return metrics
