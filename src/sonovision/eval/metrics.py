"""Deterministic metrics with explicit support and undefined-value policies.

Surface points are six-connected boundary voxel centres, including the image exterior as
background. MSSD is the arithmetic mean of the two directed mean distances. HD95 is the
maximum of the two directed 95th percentiles (NumPy's linear percentile interpolation),
not a pooled percentile. Distances are Euclidean millimetres on one orthonormal grid.
An absent class in both masks has undefined Dice; one empty mask has Dice zero. Surface
metrics require two nonempty masks. Infinite PSNR for an exact match is reported undefined
with an explicit reason so reports contain finite JSON numbers or null, never infinity.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure, minimum_filter
from scipy.ndimage import label as connected_components
from skimage.metrics import structural_similarity

from sonovision.data.types import VolumeGrid
from sonovision.eval.types import MetricValue


def _pair(prediction: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pred, ref = np.asarray(prediction), np.asarray(reference)
    if pred.shape != ref.shape or pred.size == 0:
        raise ValueError("metric arrays must be nonempty and have matching shapes")
    if not np.all(np.isfinite(pred)) or not np.all(np.isfinite(ref)):
        raise ValueError("metric arrays must contain only finite values")
    return pred, ref


def dice(prediction: np.ndarray, reference: np.ndarray, name: str = "dice") -> MetricValue:
    """Binary foreground Dice; callers explicitly choose the foreground label semantics."""
    pred, ref = _pair(prediction, reference)
    pred, ref = pred.astype(bool), ref.astype(bool)
    denominator = int(pred.sum()) + int(ref.sum())
    if denominator == 0:
        return MetricValue.undefined(name, "foreground absent from both masks", category="segmentation_accuracy")
    value = 2.0 * np.count_nonzero(pred & ref) / denominator
    return MetricValue(name, value, category="segmentation_accuracy")


def per_class_dice(
    prediction: np.ndarray,
    reference: np.ndarray,
    labels: Mapping[int, str] | Sequence[int],
    *,
    include_background: bool = False,
) -> list[MetricValue]:
    """Score explicit tissue IDs without merging them into the whole-organ foreground."""
    pred, ref = _pair(prediction, reference)
    ids = sorted(labels)
    return [
        dice(pred == label, ref == label, f"dice_class_{label}") for label in ids if include_background or label != 0
    ]


def surface_distances(prediction: np.ndarray, reference: np.ndarray, grid: VolumeGrid) -> list[MetricValue]:
    """Return MSSD and HD95 under the boundary/directed-percentile convention above."""
    pred, ref = _pair(prediction, reference)
    if pred.shape != grid.shape_zyx:
        raise ValueError("surface masks must match the physical grid shape")
    pred, ref = pred.astype(bool), ref.astype(bool)
    names = ("mssd_mm", "hd95_mm")
    if not pred.any() or not ref.any():
        return [
            MetricValue.undefined(name, "surface distance requires two nonempty masks", "mm", "geometric_accuracy")
            for name in names
        ]
    connectivity = generate_binary_structure(3, 1)
    pred_surface = pred & ~binary_erosion(pred, structure=connectivity, border_value=0)
    ref_surface = ref & ~binary_erosion(ref, structure=connectivity, border_value=0)
    pred_to_ref = distance_transform_edt(~ref_surface, sampling=grid.spacing_zyx)[pred_surface]
    ref_to_pred = distance_transform_edt(~pred_surface, sampling=grid.spacing_zyx)[ref_surface]
    mssd = 0.5 * (pred_to_ref.mean() + ref_to_pred.mean())
    hd95 = max(np.percentile(pred_to_ref, 95, method="linear"), np.percentile(ref_to_pred, 95, method="linear"))
    return [
        MetricValue("mssd_mm", float(mssd), "mm", category="geometric_accuracy"),
        MetricValue("hd95_mm", float(hd95), "mm", category="geometric_accuracy"),
    ]


#: Distance from the reference foreground beyond which a false positive is a leak, not a boundary error.
LEAK_DISTANCE_MM = 10.0
#: False positives no farther than this from the reference are a loose boundary, not a leak.
BOUNDARY_DISTANCE_MM = 3.0


def label_error_metrics(prediction: np.ndarray, reference: np.ndarray, grid: VolumeGrid) -> list[MetricValue]:
    """Where a whole-organ prediction is wrong, in millilitres on the scoring grid.

    ``false_positive_beyond_10mm_fraction`` is the share of false-positive voxels whose centre lies more
    than :data:`LEAK_DISTANCE_MM` from the nearest reference foreground voxel centre: leaks into other
    tissue rather than a loose boundary. ``false_positive_within_3mm_fraction`` is the share within
    :data:`BOUNDARY_DISTANCE_MM`: a loose boundary. Both are undefined without false positives or
    without a reference foreground. ``predicted_components`` counts 26-connected foreground components
    of the prediction.
    """
    pred, ref = _pair(prediction, reference)
    if pred.shape != grid.shape_zyx:
        raise ValueError("label masks must match the physical grid shape")
    pred, ref = pred.astype(bool), ref.astype(bool)
    voxel_ml = float(np.prod(grid.spacing_xyz)) / 1e3
    false_positive = pred & ~ref
    category = "segmentation_accuracy"
    metrics = [
        MetricValue("predicted_volume_ml", float(pred.sum()) * voxel_ml, "ml", category=category),
        MetricValue("reference_volume_ml", float(ref.sum()) * voxel_ml, "ml", category=category),
        MetricValue("false_positive_volume_ml", float(false_positive.sum()) * voxel_ml, "ml", category=category),
        MetricValue("false_negative_volume_ml", float((ref & ~pred).sum()) * voxel_ml, "ml", category=category),
    ]
    far = f"false_positive_beyond_{LEAK_DISTANCE_MM:g}mm_fraction"
    near = f"false_positive_within_{BOUNDARY_DISTANCE_MM:g}mm_fraction"
    if not false_positive.any():
        metrics.extend(MetricValue.undefined(n, "no false-positive voxels", category=category) for n in (far, near))
    elif not ref.any():
        metrics.extend(
            MetricValue.undefined(n, "reference foreground is empty", category=category) for n in (far, near)
        )
    else:
        distance = distance_transform_edt(~ref, sampling=grid.spacing_zyx)[false_positive]
        metrics.append(MetricValue(far, float((distance > LEAK_DISTANCE_MM).mean()), category=category))
        metrics.append(MetricValue(near, float((distance <= BOUNDARY_DISTANCE_MM).mean()), category=category))
    _, count = connected_components(pred, structure=np.ones((3, 3, 3), dtype=int))
    metrics.append(MetricValue("predicted_components", float(count), category=category))
    return metrics


def _image_support(prediction: np.ndarray, reference: np.ndarray, mask: np.ndarray | None) -> tuple:
    pred, ref = _pair(prediction, reference)
    support = np.ones(pred.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if support.shape != pred.shape:
        raise ValueError("metric support must match image shape")
    return pred.astype(np.float64), ref.astype(np.float64), support


def psnr(
    prediction: np.ndarray,
    reference: np.ndarray,
    *,
    data_range: float = 1.0,
    mask: np.ndarray | None = None,
    name: str = "psnr",
) -> MetricValue:
    """PSNR over the requested support, with a fixed declared intensity range."""
    pred, ref, support = _image_support(prediction, reference, mask)
    if not np.isfinite(data_range) or data_range <= 0:
        raise ValueError("data_range must be positive finite")
    if not support.any():
        return MetricValue.undefined(name, "no supported image samples", "dB", "image_similarity")
    mse = float(np.mean((pred[support] - ref[support]) ** 2))
    if mse == 0:
        return MetricValue.undefined(name, "zero MSE: exact-match PSNR is positive infinity", "dB", "image_similarity")
    return MetricValue(name, float(10.0 * np.log10(data_range**2 / mse)), "dB", category="image_similarity")


def ssim(
    prediction: np.ndarray,
    reference: np.ndarray,
    *,
    data_range: float = 1.0,
    window_size: int = 7,
    mask: np.ndarray | None = None,
    name: str = "ssim",
) -> MetricValue:
    """Uniform-window SSIM; only fully supported windows without boundary padding count.

    A requested window is reduced to the largest odd size fitting the image. Dimensions
    smaller than three have undefined SSIM. The actual window policy is part of the metric
    definition, not a tuned parameter selected using the reference.
    """
    pred, ref, support = _image_support(prediction, reference, mask)
    if pred.ndim not in (2, 3):
        raise ValueError("SSIM expects a 2D image or 3D volume")
    if not np.isfinite(data_range) or data_range <= 0:
        raise ValueError("data_range must be positive finite")
    if window_size < 3 or window_size % 2 == 0:
        raise ValueError("window_size must be an odd integer >= 3")
    win = min(window_size, *pred.shape)
    win -= int(win % 2 == 0)
    if win < 3:
        return MetricValue.undefined(
            name, "SSIM requires at least three samples along every dimension", category="image_similarity"
        )
    interior = minimum_filter(support.astype(np.uint8), size=win, mode="constant", cval=0).astype(bool)
    if not interior.any():
        return MetricValue.undefined(name, "no fully supported SSIM windows", category="image_similarity")
    _, score = structural_similarity(pred, ref, data_range=data_range, win_size=win, full=True)
    return MetricValue(name, float(score[interior].mean()), category="image_similarity")


def image_similarity(
    prediction: np.ndarray,
    reference: np.ndarray,
    *,
    prefix: str = "",
    mask: np.ndarray | None = None,
    window_size: int = 7,
) -> list[MetricValue]:
    return [
        psnr(prediction, reference, mask=mask, name=f"{prefix}psnr"),
        ssim(prediction, reference, mask=mask, window_size=window_size, name=f"{prefix}ssim"),
    ]


def coverage_metrics(observed: np.ndarray, filled: np.ndarray | None = None) -> list[MetricValue]:
    """Report original observations and imputed voxels separately over the complete grid.

    ``filled`` contains only imputed voxels. An overlap with observed voxels is rejected.
    """
    observed = np.asarray(observed, dtype=bool)
    if observed.size == 0:
        raise ValueError("coverage must be nonempty")
    filled = np.zeros_like(observed) if filled is None else np.asarray(filled, dtype=bool)
    if filled.shape != observed.shape or np.any(observed & filled):
        raise ValueError("filled coverage must match shape and exclude observed voxels")
    return [
        MetricValue("observed_coverage", float(observed.mean()), category="coverage"),
        MetricValue("filled_coverage", float(filled.mean()), category="coverage"),
        MetricValue("total_coverage", float((observed | filled).mean()), category="coverage"),
    ]
