"""Synthetic/manifest pipeline with explicit model and evaluation boundaries."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from sonovision.data.datasets.base import SweepCase
from sonovision.data.io import save_sweep, save_volume
from sonovision.data.types import Sweep, Volume
from sonovision.eval.metrics import coverage_metrics, image_similarity
from sonovision.eval.protocols import (
    evaluate_withheld,
    fitting_subset_metrics,
    gap_diagnostics,
    internal_validation_indices,
    modelling_sweep,
    split_block,
    split_withheld,
)
from sonovision.eval.report import aggregate_reports as aggregate_metrics
from sonovision.eval.segmentation import frame_dice_metrics, reference_fraction_inside, score_labels
from sonovision.eval.support import (
    INSIDE_FRACTION,
    SUPPORT_GRID_MM,
    SUPPORT_KERNEL_MM,
    SUPPORT_MARGIN_MM,
    frame_support_fractions,
    observed_support,
    resample_support,
    reusable_support,
    support_grid,
)
from sonovision.eval.types import MetricReport, MetricValue
from sonovision.geometry.resample import resample_reference
from sonovision.recon.base import ReconstructionResult, Reconstructor
from sonovision.recon.cache import ReconstructionCache, reconstruct
from sonovision.seg.base import SegmentationResult, Segmenter, SweepSegmenter
from sonovision.seg.prompts import describe_prompts, prompts_from_options

DISCLAIMER = "Educational research prototype only. Not clinically validated. Never for diagnosis or commercial use."
#: Metric-name prefixes of per-frame scores (one family per ``role`` passed to ``evaluate_withheld``).
PER_FRAME_PREFIXES = ("withheld/", "fitting/")


@dataclass
class PipelineResult:
    reconstruction: ReconstructionResult
    segmentation: SegmentationResult | None
    report: MetricReport
    output_dir: Path


def run_case(
    case: SweepCase,
    reconstructor: Reconstructor,
    segmenter: Segmenter | SweepSegmenter | None,
    output_dir: Path | str,
    *,
    withheld_fraction: float = 0.1,
    withheld_sweep_ids: Sequence[str] | None = None,
    withheld_block: Mapping[str, Any] | None = None,
    seed: int = 0,
    ssim_window: int = 7,
    evaluation: Mapping[str, Any] | None = None,
    diagnostics: Mapping[str, Any] | None = None,
    cache: ReconstructionCache | None = None,
) -> PipelineResult:
    """Withhold first, fit from images/poses, then evaluate and persist physical artifacts.

    All grid selection uses fitting-frame geometry. The modelling Sweep has no masks,
    label names, phantom configuration or reference metadata. References are consumed
    only after reconstruction and segmentation. Whole-organ scores include every
    nonzero reference label (organ parenchyma, vessels and cysts in the synthetic fixture).

    ``cache`` reuses a bit-identical earlier reconstruction of the same modelling sweep when the
    method is cacheable; the report then carries that fit's original ``fit_seconds`` and
    ``reconstruction_cache_hit = 1``.

    ``segmenter`` picks the route. A :class:`Segmenter` labels the reconstructed volume (volume
    route). A :class:`SweepSegmenter` segments the modelling sweep's frames, the same images-only
    object the reconstructor saw, and fuses them onto the reconstruction grid (frames route); its
    fused probability and label support are saved beside the labels, and withheld frames are
    segmented afterwards for a direct 2D score, never fused.
    """
    options = dict(evaluation or {})
    reconstruction_options = options.get("reconstruction", {})
    segmentation_options = options.get("segmentation", {})
    images_enabled = bool(reconstruction_options.get("image_similarity", True))
    geometry_enabled = bool(reconstruction_options.get("geometric_accuracy", True))
    consistency_enabled = bool(reconstruction_options.get("consistency", True)) and bool(
        segmentation_options.get("slice_consistency", True)
    )
    ssim_window = int(reconstruction_options.get("ssim_window", ssim_window))
    gap_enabled = bool(reconstruction_options.get("gap_diagnostics", False))
    if reconstruction_options.get("surface_distance_percentile", 95) != 95:
        raise ValueError("The documented surface convention supports HD95 only (percentile=95)")
    start = time.perf_counter()
    fitting: Sweep
    withheld: Sweep | None
    if withheld_block:
        # Coverage-gap protocol (Tanish's benchmark): a contiguous block of one sweep plus a buffer
        # is withheld and the fit uses a fixed number of evenly spaced frames of that sweep only.
        block = dict(withheld_block)
        fitting, withheld = split_block(
            case.sweep,
            sweep_id=None if block.get("sweep_id") is None else str(block["sweep_id"]),
            test_start=None if block.get("test_start") is None else int(block["test_start"]),
            test_frac=None if block.get("test_frac") is None else float(block["test_frac"]),
            test_len=int(block.get("test_len", 20)),
            buffer=int(block.get("buffer", 0)),
            n_train=None if block.get("n_train") is None else int(block["n_train"]),
        )
        withheld_policy: dict[str, Any] = dict(withheld.metadata["block"])
    elif withheld_sweep_ids:
        # Whole-sweep withholding (orthogonal-view / cross-sweep protocols): the listed acquisition
        # sweeps are never seen by the model; the fraction is ignored.
        wanted = set(withheld_sweep_ids)
        present = list(case.sweep.sweep_ids or [])
        missing = sorted(wanted - set(present))
        if missing:
            raise ValueError(f"withheld_sweep_ids {missing} not present in sweep ids {sorted(set(present))}")
        indices = [i for i, sweep_id in enumerate(present) if sweep_id in wanted]
        fitting, withheld = split_withheld(case.sweep, 0.0, seed, indices=indices, allow_empty_sweeps=True)
        withheld_policy = {"mode": "sweeps", "sweep_ids": sorted(wanted)}
    else:
        fitting, withheld = split_withheld(case.sweep, withheld_fraction, seed)
        withheld_policy = {"mode": "fraction", "fraction": withheld_fraction, "seed": seed}
    model_sweep = modelling_sweep(
        fitting,
        dataset=case.sweep.metadata.get("dataset"),
        synthetic=case.sweep.metadata.get("synthetic", False),
    )
    reconstruction, cache_record = reconstruct(reconstructor, model_sweep, cache=cache)
    grid = reconstruction.volume.grid
    prompt_options = dict(segmentation_options.get("prompts", {}) or {})
    prompts = (
        prompts_from_options(prompt_options, case.reference_label_volume, grid)
        if segmenter is not None and segmenter.requires_prompts
        else []
    )
    route = None if segmenter is None else "frames" if isinstance(segmenter, SweepSegmenter) else "volume"
    segmentation: SegmentationResult | None
    label_sweep = model_sweep
    if isinstance(segmenter, SweepSegmenter):
        # Frames route: the modelling sweep (images and poses only, C3) onto the reconstruction grid,
        # with the reconstruction's final poses when the method refined them, so labels and intensity
        # stay registered.
        if not np.array_equal(reconstruction.poses, model_sweep.poses):
            label_sweep = model_sweep.with_poses(reconstruction.poses, reconstruction.pose_source)
        segmentation = segmenter.segment_sweep(label_sweep, grid, cache=cache)
    elif segmenter is not None:
        segmentation = segmenter.segment(reconstruction.volume, prompts or None)
    else:
        segmentation = None
    report = MetricReport(
        case.subject_id,
        reconstruction.method.name,
        metadata={
            "disclaimer": DISCLAIMER,
            "synthetic": bool(case.sweep.metadata.get("synthetic", False)),
            "seed": seed,
            "reconstruction": reconstruction.summary(),
            "reconstruction_cache": None if cache_record is None else cache_record.to_dict(),
            "segmentation": None if segmentation is None else segmentation.summary(),
            "segmentation_route": route,
            "frame_segmentation": None if segmentation is None else segmentation.extras.get("frame_route"),
            "frame_segmentation_poses": None
            if route != "frames"
            else ("reconstruction (refined)" if label_sweep is not model_sweep else "input"),
            "segmentation_prompts": None if not prompts else describe_prompts(prompt_options, prompts),
            "fitting_frame_ids": fitting.frame_ids,
            "withheld_frame_ids": [] if withheld is None else withheld.frame_ids,
            "withheld_policy": withheld_policy,
            "grid_source": "fitting frames only",
            "organ_semantics": "union of all foreground labels (>0)",
            "surface_convention": "6-connected boundary voxel centres; mean directed means; max directed HD95",
            "evaluation_options": options,
        },
    )
    report.add(MetricValue("reconstruction_fit_seconds", reconstruction.fit_seconds, "s", category="runtime"))
    cache_hit = cache_record is not None and cache_record.hit
    report.add(MetricValue("reconstruction_cache_hit", 1.0 if cache_hit else 0.0, category="runtime"))
    if segmentation is not None:
        report.add(
            MetricValue("segmentation_inference_seconds", segmentation.inference_seconds, "s", category="runtime")
        )
    if isinstance(segmenter, SweepSegmenter):
        # Scoring only, after fusion: the frame segmenter on withheld images (masks stripped) against their masks.
        # rigid_atol is a pose-validation tolerance, not reference data; without it admitted poses fail.
        predicted_frames = None
        if withheld is not None and withheld.masks is not None:
            images_only = replace(
                withheld,
                masks=None,
                labels=None,
                metadata={k: withheld.metadata[k] for k in ("rigid_atol",) if k in withheld.metadata},
            )
            predicted_frames = segmenter.frame_masks(images_only)
        if predicted_frames is not None and withheld is not None and withheld.masks is not None:
            report.extend(frame_dice_metrics(predicted_frames, withheld.masks, "frame_segmentation/withheld"))
        else:
            # Same names for every subject: undefined, not missing.
            no_masks = withheld is None or withheld.masks is None
            reason = "no withheld frames with masks" if no_masks else "frame segmenter gives no per-frame masks"
            report.extend(
                [
                    MetricValue.undefined(name, reason, category="segmentation_accuracy")
                    for name in (
                        "frame_segmentation/withheld_dice",
                        "frame_segmentation/withheld_dice_pooled",
                        "frame_segmentation/withheld_frames_scored",
                        "frame_segmentation/withheld_frames_empty",
                    )
                ]
            )
    observed = reconstruction.extras.get("coverage_mask")
    filled = reconstruction.extras.get("filled_mask")
    if observed is not None:
        report.extend(coverage_metrics(observed, filled))
    extrapolated = reconstruction.extras.get("idw_filled_mask")
    if extrapolated is not None:
        # Voxels a method imputed beyond the compounder's support (recon=compounding_idwfill): a separate
        # class, so observed/filled/total coverage mean the same for every method.
        report.add(
            MetricValue("idw_filled_coverage", float(np.asarray(extrapolated, dtype=bool).mean()), category="coverage")
        )
    # One observation footprint for every method (audit F-03/F-11): the voxels the locked compounding
    # baseline observes from these fitting frames. Built from the modelling sweep only, never a reference.
    # Defined once on the baseline grid; a method on another grid is scored on it resampled.
    common: np.ndarray | None = None
    fractions: np.ndarray | None = None
    if images_enabled and bool(reconstruction_options.get("common_support", True)):
        kernel_mm = float(reconstruction_options.get("support_kernel_mm", SUPPORT_KERNEL_MM))
        base_grid = support_grid(
            model_sweep,
            float(reconstruction_options.get("support_grid_mm", SUPPORT_GRID_MM)),
            float(reconstruction_options.get("support_margin_mm", SUPPORT_MARGIN_MM)),
        )
        base = reusable_support(reconstructor, reconstruction, kernel_mm, base_grid)
        if base is None:
            base = observed_support(model_sweep, base_grid, kernel_mm, cache=cache)
        common = resample_support(base, base_grid, grid)
        fractions = np.empty(0) if withheld is None else frame_support_fractions(withheld, base, base_grid)
        report.add(MetricValue("common_support_fraction", float(common.mean()), category="coverage"))
    report.extend(
        evaluate_withheld(
            reconstruction,
            withheld,
            None if segmentation is None else segmentation.labels,
            window_size=ssim_window,
            image_metrics=images_enabled,
            mask_metrics=consistency_enabled,
            support_fractions=fractions,
            inside_fraction=float(reconstruction_options.get("inside_fraction", INSIDE_FRACTION)),
        )
    )
    withheld_rendered = (
        None
        if withheld is None
        else np.stack(
            [reconstruction.render_plane(pose, withheld.frame_shape_hw, withheld.spacing_rc) for pose in withheld.poses]
        ).astype(np.float32)
    )
    if images_enabled and withheld is not None and withheld_rendered is not None and gap_enabled:
        report.extend(
            gap_diagnostics(reconstruction, withheld, fitting, rendered=withheld_rendered, window_size=ssim_window)
        )
    if images_enabled and bool(reconstruction_options.get("fitting_planes", False)):
        # "Training" similarity of the reconstruction papers: the planes the model was fitted on.
        fitting_scores = evaluate_withheld(
            reconstruction, fitting, None, window_size=ssim_window, mask_metrics=False, role="fitting"
        )
        report.extend(fitting_scores)
        # fitting_* covers every frame given to the method, including the planes a neural method holds
        # out for its own validation; these report the optimised and the held-out planes separately.
        report.extend(
            fitting_subset_metrics(fitting_scores, internal_validation_indices(reconstruction.extras, fitting))
        )
    # A 3D intensity reference is comparable only when it generated the frames: synthetic phantoms
    # and real volumes resliced into sweeps. Independently acquired references are not.
    frames_from_reference = bool(report.metadata["synthetic"]) or (
        case.sweep.metadata.get("acquisition") == "resliced_reference_volume"
    )
    if images_enabled and case.reference_intensity_volume is not None and frames_from_reference:
        reference, support = resample_reference(case.reference_intensity_volume, grid)
        report.add(MetricValue("reference_support_fraction", float(support.mean()), category="coverage"))
        report.extend(
            image_similarity(
                reconstruction.volume.array, reference.array, mask=support, prefix="reference/", window_size=ssim_window
            )
        )
        if observed is not None:
            report.extend(
                image_similarity(
                    reconstruction.volume.array,
                    reference.array,
                    mask=support & observed,
                    prefix="reference_observed/",
                    window_size=ssim_window,
                )
            )
        if common is not None:
            # The same voxels for every method, and the rest of the reference reported apart (extrapolation).
            for prefix, region in (
                ("reference_common/", support & common),
                ("reference_unobserved/", support & ~common),
            ):
                report.extend(
                    image_similarity(
                        reconstruction.volume.array,
                        reference.array,
                        mask=region,
                        prefix=prefix,
                        window_size=ssim_window,
                    )
                )
        report.metadata["intensity_reference"] = (
            "synthetic view-independent echogenicity (input frames include degradations)"
            if report.metadata["synthetic"]
            else "real 3D ultrasound volume the frames were resliced from (no acquisition physics added)"
        )
    elif images_enabled:
        report.add(
            MetricValue.undefined(
                "reference/ssim", "no intensity reference that generated the frames", category="image_similarity"
            )
        )
    if geometry_enabled and segmentation is not None and case.reference_label_volume is not None:
        reference_labels = case.reference_label_volume
        # Evaluate on the full reference lattice so missing reconstruction coverage is penalized.
        report.extend(
            score_labels(
                segmentation.labels,
                reference_labels,
                class_names=segmentation.class_names,
                options=segmentation_options,
            )
        )
        label_support = segmentation.extras.get("label_coverage_mask")
        if label_support is not None:
            support_volume = Volume(np.asarray(label_support, dtype=np.uint8), grid, "label")
            report.add(reference_fraction_inside(support_volume, reference_labels))
        report.metadata["segmentation_evaluation_grid"] = reference_labels.grid.to_dict()
    elif geometry_enabled:
        report.add(
            MetricValue.undefined(
                "whole_organ_dice", "segmentation or reference labels unavailable", category="segmentation_accuracy"
            )
        )
    report.add(MetricValue("processing_seconds", time.perf_counter() - start, "s", category="runtime"))
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    save_volume(reconstruction.volume, destination / "reconstruction.nii.gz")
    if segmentation is not None:
        save_volume(segmentation.labels, destination / "segmentation.nii.gz")
        # Fused / predicted foreground probability and label support, for threshold variants and figures.
        for key in ("foreground_probability", "label_coverage_mask"):
            array = segmentation.extras.get(key)
            if array is not None:
                save_volume(Volume(np.asarray(array, dtype=np.float32), grid), destination / f"{key}.nii.gz")
    save_sweep(model_sweep, destination / "fitting.npz")
    if withheld is not None and withheld_rendered is not None:
        save_sweep(withheld, destination / "withheld.npz")
        # The renders the withheld metrics scored (model renderer, or the volume resampled), for figures.
        np.savez_compressed(destination / "withheld_rendered.npz", images=withheld_rendered)
    for key in ("weights", "coverage_mask", "filled_mask", "filled_coverage_mask", "idw_filled_mask"):
        array = reconstruction.extras.get(key)
        if array is not None:
            save_volume(Volume(np.asarray(array, dtype=np.float32), grid), destination / f"{key}.nii.gz")
    report.save(destination / "metrics.json")
    (destination / "metadata.json").write_text(json.dumps(report.metadata, indent=2, allow_nan=False))
    if diagnostics is not None and diagnostics.get("enabled", False):
        from sonovision.viz.diagnostics import write_case_diagnostics

        write_case_diagnostics(
            reconstruction,
            withheld,
            None if segmentation is None else segmentation.labels,
            case.reference_label_volume,
            report,
            destination / "diagnostics",
            worst_frames=int(diagnostics.get("worst_frames", 4)),
            representative_frames=int(diagnostics.get("representative_frames", 3)),
            residual_max=float(diagnostics.get("residual_max", 0.25)),
        )
    return PipelineResult(reconstruction, segmentation, report, destination)


def aggregate_reports(reports: list[MetricReport]) -> dict[str, Any]:
    """Aggregate each metric with explicit defined/undefined subject counts.

    Per-frame scores (``withheld/<frame>/...`` and ``fitting/<frame>/...``) stay in each subject's
    ``metrics.json``; frame names differ between subjects, so they are not cross-subject metrics.
    """
    filtered = [
        replace(report, metrics=[m for m in report.metrics if not m.name.startswith(PER_FRAME_PREFIXES)])
        for report in reports
    ]
    aggregate = aggregate_metrics(filtered)
    return {"subjects": [r.subject_id for r in reports], "metrics": aggregate, "disclaimer": DISCLAIMER}
