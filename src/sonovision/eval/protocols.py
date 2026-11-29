"""Leakage-resistant frame withholding and evaluation-only reconstruction comparisons."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from sonovision.data.types import Sweep, Volume
from sonovision.eval.metrics import dice, image_similarity, psnr, ssim
from sonovision.eval.types import MetricValue
from sonovision.geometry.transforms import frame_pixel_centers_world, resample_plane
from sonovision.recon.base import ReconstructionResult


def modelling_sweep(fitting: Sweep, *, dataset: Any, synthetic: bool) -> Sweep:
    """The sweep a reconstructor sees: the fitting frames without masks, labels or reference metadata.

    The one key passed on is ``rigid_atol``, a pose-validation tolerance an adapter sets when it
    knowingly admits slightly non-orthonormal source poses (the simulated liver's ``l2`` sweep); it
    carries no reference information, and without it those poses fail validation.
    """
    return replace(
        fitting,
        masks=None,
        labels=None,
        metadata={
            "dataset": dataset,
            "synthetic": synthetic,
            **({"rigid_atol": fitting.metadata["rigid_atol"]} if "rigid_atol" in fitting.metadata else {}),
        },
    )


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
    fit = replace(
        fit,
        metadata={
            **fit.metadata,
            "evaluation_role": "fitting",
            "withheld_count": len(withheld_indices),
            "source_frame_indices": fit_indices.tolist(),
        },
    )
    if withheld_indices.size == 0:
        return fit, None
    withheld = sweep.subset(withheld_indices)
    withheld = replace(withheld, metadata={**withheld.metadata, "evaluation_role": "withheld"})
    return fit, withheld


def split_block(
    sweep: Sweep,
    *,
    sweep_id: str | None = None,
    test_start: int | None = None,
    test_frac: float | None = None,
    test_len: int = 20,
    buffer: int = 0,
    n_train: int | None = 120,
) -> tuple[Sweep, Sweep]:
    """Coverage-gap protocol: withhold a contiguous block of one acquisition sweep plus a buffer.

    Frames ``test_start .. test_start + test_len - 1`` of ``sweep_id`` (default: the first
    acquisition sweep) are withheld; ``buffer`` further frames on each side are removed as
    well, so the nearest fitting frame moves away from the block as the buffer grows. The
    fitting set is ``n_train`` frames spread evenly over what is left of that sweep (all of it
    when ``n_train`` is None). Frames of other acquisition sweeps are dropped so the withheld
    block is a genuine gap. ``test_frac`` places the block at ``round(frac * (n - test_len))``
    of the sweep's ``n`` frames instead of an absolute start (bench's SegThy runs). This
    reproduces Tanish's benchmark split (``bench/splits.py``, ``bench/run.py``) frame for frame:
    deterministic, no random draw.
    """
    ids = np.asarray(sweep.sweep_ids)
    chosen = ids[0] if sweep_id is None else sweep_id
    members = np.flatnonzero(ids == chosen)
    if members.size == 0:
        raise ValueError(f"sweep id {chosen!r} not present in {sorted(set(ids.tolist()))}")
    if test_len < 1 or buffer < 0 or (n_train is not None and n_train < 1):
        raise ValueError("test_len and n_train must be positive and buffer non-negative")
    n = members.size
    if (test_start is None) == (test_frac is None):
        raise ValueError("give exactly one of test_start and test_frac")
    if test_frac is not None:
        if not 0 <= test_frac <= 1:
            raise ValueError("test_frac must lie in [0, 1]")
        test_start = round(test_frac * (n - test_len))
    assert test_start is not None
    test = np.arange(test_start, test_start + test_len)
    if test[0] < 0 or test[-1] >= n:
        raise ValueError(f"test block {test_start}..{test[-1]} outside 0..{n - 1} of sweep {chosen!r}")
    excluded = np.arange(test_start - buffer, test_start + test_len + buffer)
    eligible = np.setdiff1d(np.arange(n), excluded)
    if n_train is None:
        train = eligible
    else:
        if eligible.size < n_train:
            raise ValueError(f"only {eligible.size} eligible frames in sweep {chosen!r}, need {n_train}")
        train = eligible[np.round(np.linspace(0, eligible.size - 1, n_train)).astype(int)]
    if train.size == 0:
        raise ValueError("block withholding must leave at least one fitting frame")
    policy = {
        "mode": "block",
        "sweep_id": str(chosen),
        "test_start": int(test_start),
        "test_frac": test_frac,
        "test_len": int(test_len),
        "buffer": int(buffer),
        "n_train": None if n_train is None else int(n_train),
    }
    fit = sweep.subset(members[train])
    fit = replace(fit, metadata={**fit.metadata, "evaluation_role": "fitting", "withheld_count": int(test.size)})
    withheld = sweep.subset(members[test])
    withheld = replace(withheld, metadata={**withheld.metadata, "evaluation_role": "withheld", **{"block": policy}})
    return fit, withheld


def _points(sweep: Sweep) -> np.ndarray:
    return np.stack(
        [frame_pixel_centers_world(pose, sweep.frame_shape_hw, sweep.spacing_rc) for pose in sweep.poses]
    ).reshape(-1, 3)


def gap_diagnostics(
    result: ReconstructionResult,
    withheld: Sweep,
    fitting: Sweep,
    *,
    rendered: np.ndarray | None = None,
    window_size: int = 7,
    fov_threshold: float = 1e-6,
    role: str = "withheld",
) -> list[MetricValue]:
    """Coverage-gap evidence from Tanish's benchmark (``bench/run.py``), block-level like his rows.

    - ``nearest_training_mm`` (mean, p95): distance from every withheld pixel centre to the
      nearest fitting pixel centre, the physical size of the gap being bridged.
    - ``fov_psnr``: PSNR restricted to pixels where the measured frame is non-zero, so the
      black region outside a resliced scan cannot inflate the score; mean over frames.
    - ``label_transfer_dice``: copy each withheld pixel's label from its nearest fitting pixel
      and score it against the withheld frame's own mask, per class then averaged. The best
      case for any 3D label step, since no segmentation error enters.
    - ``oracle_gain_*``: the best global ``a * rendered + b`` fitted on the withheld images
      themselves (an oracle, never a reported score): if PSNR/SSIM jump after it, the error
      was brightness, not structure.
    """
    metrics: list[MetricValue] = []
    prefix = f"{role}_"
    query = _points(withheld)
    tree = cKDTree(_points(fitting))
    distance, index = tree.query(query, k=1, workers=4)
    metrics.append(MetricValue(f"{prefix}nearest_training_mm", float(distance.mean()), "mm", category="coverage"))
    metrics.append(
        MetricValue(f"{prefix}nearest_training_mm_p95", float(np.quantile(distance, 0.95)), "mm", category="coverage")
    )
    if rendered is None:
        rendered = np.stack(
            [result.render_plane(pose, withheld.frame_shape_hw, withheld.spacing_rc) for pose in withheld.poses]
        )
    truth = withheld.images
    fov = [
        psnr(p, t, mask=t > fov_threshold, name=f"{prefix}fov_psnr")
        for p, t in zip(rendered, truth, strict=True)
        if (t > fov_threshold).any()
    ]
    metrics.append(mean_defined(fov, f"{prefix}fov_psnr", category="image_similarity", unit="dB"))
    if withheld.masks is not None and fitting.masks is not None:
        transferred = fitting.masks.reshape(-1)[index].reshape(withheld.masks.shape)
        classes = sorted(set(np.unique(withheld.masks).tolist()) | set(np.unique(transferred).tolist()))
        per_class = [
            dice(transferred == c, withheld.masks == c, name=f"{prefix}label_transfer_dice_class_{c}")
            for c in classes
            if c != 0
        ]
        metrics.extend(per_class)
        metrics.append(mean_defined(per_class, f"{prefix}label_transfer_dice", category="segmentation_accuracy"))
    else:
        metrics.append(
            MetricValue.undefined(f"{prefix}label_transfer_dice", "no frame masks", category="segmentation_accuracy")
        )
    flat = rendered.ravel().astype(np.float64)
    if np.ptp(flat) == 0:
        reason = "rendered planes are constant; no brightness fit possible"
        for name in ("oracle_gain_a", "oracle_gain_b", "oracle_gain_psnr", "oracle_gain_ssim"):
            unit = "dB" if name.endswith("psnr") else ""
            metrics.append(MetricValue.undefined(f"{prefix}{name}", reason, unit, "image_similarity"))
        return metrics
    a, b = np.polyfit(flat, truth.ravel().astype(np.float64), 1)
    corrected = np.clip(a * rendered + b, 0, 1)
    gain_psnr = [psnr(p, t, name="oracle") for p, t in zip(corrected, truth, strict=True)]
    gain_ssim = [ssim(p, t, window_size=window_size, name="oracle") for p, t in zip(corrected, truth, strict=True)]
    metrics.append(MetricValue(f"{prefix}oracle_gain_a", float(a), category="image_similarity"))
    metrics.append(MetricValue(f"{prefix}oracle_gain_b", float(b), category="image_similarity"))
    metrics.append(mean_defined(gain_psnr, f"{prefix}oracle_gain_psnr", category="image_similarity", unit="dB"))
    metrics.append(mean_defined(gain_ssim, f"{prefix}oracle_gain_ssim", category="image_similarity"))
    return metrics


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
    support_fractions: Sequence[float] | np.ndarray | None = None,
    inside_fraction: float = 0.95,
) -> list[MetricValue]:
    """Render withheld poses only after fitting; score whole-organ foreground as label > 0.

    ``role`` names the metric family (``withheld`` by default; ``fitting`` scores the planes the
    model was fitted on, the "training SSIM" of the reconstruction papers).

    Image metrics score the complete withheld frame, including reconstruction holes as
    zero. This deliberately penalizes missing reconstruction support. No reference 3D
    intensity, label or withheld mask is used to tune any model parameter or grid.
    If frame labels exist, consistency compares all foreground labels with the predicted
    whole-organ foreground; this is distinct from individual tissue-label accuracy.

    Two diagnostics sit beside the whole-frame scores. ``organ_psnr`` is the PSNR inside the
    frame's own organ mask (needs frame masks; undefined where the frame shows no organ).
    ``support_fractions`` (one value per frame, see :mod:`sonovision.eval.support`) splits the
    frames into those inside the fitted sweeps (fraction >= ``inside_fraction``) and those beyond
    them, scored separately as ``<role>_inside_*`` and ``<role>_beyond_*``: interpolation and
    extrapolation are different questions and their mean depends only on the geometry.
    """
    metrics: list[MetricValue] = []
    families: dict[str, list[MetricValue]] = {}
    if image_metrics:
        families.update({"psnr": [], "ssim": []})
    organ: list[MetricValue] = []
    split: dict[str, list[MetricValue]] = {
        f"{part}_{key}": [] for part in ("inside", "beyond") for key in ("psnr", "ssim")
    }
    if support_fractions is not None and withheld is not None and len(support_fractions) != withheld.n_frames:
        raise ValueError("support_fractions needs one value per withheld frame")
    if mask_metrics:
        families["dice"] = []
    if withheld is None:
        # Same names and units as a scored subject, so a run that mixes both still aggregates.
        for key in families:
            unit = "dB" if key == "psnr" else ""
            metrics.append(MetricValue.undefined(f"{role}_{key}", f"no {role} frames", unit, "consistency"))
            for count in ("defined_count", "undefined_count"):
                metrics.append(MetricValue(f"{role}_{key}_{count}", 0.0, category="consistency"))
        if image_metrics:
            metrics.append(MetricValue.undefined(f"{role}_organ_psnr", f"no {role} frames", "dB", "image_similarity"))
        if image_metrics and support_fractions is not None:
            for name in split:
                unit = "dB" if name.endswith("psnr") else ""
                metrics.append(MetricValue.undefined(f"{role}_{name}", f"no {role} frames", unit, "image_similarity"))
            for part in ("inside", "beyond"):
                metrics.append(MetricValue(f"{role}_{part}_count", 0.0, category="coverage"))
        return metrics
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
            if withheld.masks is not None:
                in_organ = withheld.masks[index] > 0
                organ_score = (
                    psnr(rendered, withheld.images[index], mask=in_organ, name=f"{prefix}organ_psnr")
                    if in_organ.any()
                    else MetricValue.undefined(
                        f"{prefix}organ_psnr", "no organ in this frame", "dB", "image_similarity"
                    )
                )
                metrics.append(organ_score)
                organ.append(organ_score)
            if support_fractions is not None:
                fraction = float(support_fractions[index])
                if np.isfinite(fraction):
                    metrics.append(MetricValue(f"{prefix}support_fraction", fraction, category="coverage"))
                    part = "inside" if fraction >= inside_fraction else "beyond"
                    split[f"{part}_psnr"].append(scores[0])
                    split[f"{part}_ssim"].append(scores[1])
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
    if image_metrics:
        # Same name for every subject: undefined, not missing, when the frames carry no masks.
        metrics.append(
            mean_defined(organ, f"{role}_organ_psnr", category="image_similarity", unit="dB")
            if withheld.masks is not None
            else MetricValue.undefined(f"{role}_organ_psnr", "no frame masks", "dB", "image_similarity")
        )
    if image_metrics and support_fractions is not None:
        for name, values in split.items():
            unit = "dB" if name.endswith("psnr") else ""
            metrics.append(mean_defined(values, f"{role}_{name}", category="image_similarity", unit=unit))
        for part in ("inside", "beyond"):
            metrics.append(MetricValue(f"{role}_{part}_count", float(len(split[f"{part}_psnr"])), category="coverage"))
    return metrics


def internal_validation_indices(extras: Mapping[str, Any], fitting: Sweep) -> list[int] | None:
    """Positions in ``fitting`` of the frames a reconstructor held out for its own validation.

    Neural reconstructors optimise on most of the frames they are given and keep the rest for
    early diagnostics; they record the split in their extras. Returns ``[]`` for a method that
    optimises on every frame and ``None`` when the split cannot be recovered: a result that
    records frame ids only (written before positions were recorded) for a sweep whose ids repeat.
    """
    if "validation_frame_indices" in extras:
        return [int(i) for i in extras["validation_frame_indices"]]
    if "validation_frame_ids" not in extras:
        return []
    ids = fitting.frame_ids
    if ids is None or len(set(ids)) != len(ids) or not set(extras["validation_frame_ids"]) <= set(ids):
        return None
    position = {frame_id: index for index, frame_id in enumerate(ids)}
    return sorted(position[frame_id] for frame_id in extras["validation_frame_ids"])


def fitting_subset_metrics(
    fitting_scores: Sequence[MetricValue], validation_indices: Sequence[int] | None, *, role: str = "fitting"
) -> list[MetricValue]:
    """Split the per-frame ``role`` scores into the planes optimised on and the internal-validation planes.

    ``{role}_psnr`` / ``{role}_ssim`` average every frame handed to the reconstructor, which for a
    neural method includes the planes it held out for its own validation. These two families report
    the parts separately, from the per-frame scores already computed (no plane is rendered twice):
    ``{role}_optimised_*`` over the planes the optimiser saw, the papers' "train" quantity, and
    ``{role}_validation_*`` over the held-out ones, which the optimiser never saw. For a method
    without an internal split the optimised family equals ``{role}_*`` and the validation family
    is undefined. ``validation_indices`` comes from :func:`internal_validation_indices`.
    """
    per_frame: dict[str, dict[int, MetricValue]] = {"psnr": {}, "ssim": {}}
    for metric in fitting_scores:
        parts = metric.name.split("/")
        if len(parts) >= 3 and parts[0] == role and parts[-1] in per_frame:  # "<role>/<index>_<frame id>/<key>"
            per_frame[parts[-1]][int(parts[1].split("_", 1)[0])] = metric
    held = None if validation_indices is None else set(validation_indices)
    metrics: list[MetricValue] = []
    for subset in ("optimised", "validation"):
        for key, scores in per_frame.items():
            name, unit = f"{role}_{subset}_{key}", "dB" if key == "psnr" else ""
            if held is None:
                reason = "internal-validation frames unknown: frame ids repeat and the result records no positions"
                chosen: list[MetricValue] = []
            else:
                reason = "the method holds out no internal-validation planes"
                chosen = [
                    score for index, score in sorted(scores.items()) if (index in held) == (subset == "validation")
                ]
            if chosen:
                metrics.append(mean_defined(chosen, name, category="consistency", unit=unit))
            else:
                metrics.append(MetricValue.undefined(name, reason, unit, "consistency"))
            for count, defined in (("defined_count", True), ("undefined_count", False)):
                metrics.append(
                    MetricValue(
                        f"{name}_{count}", float(sum(v.defined == defined for v in chosen)), category="consistency"
                    )
                )
    return metrics
