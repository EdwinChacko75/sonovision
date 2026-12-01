"""Frames route: segment each fitting frame in 2D, then fuse the frames into a 3D label volume.

The fusion is known-pose compounding of per-frame foreground probabilities (soft voting where sweeps
overlap) onto the *same grid* as the intensity reconstruction, using the *same frames and poses*,
because the pipeline hands this route the very modelling sweep the reconstructor saw. A neural
intensity method therefore gets its labels compounded on its own grid; on TRUSTED every method's
grid is the compounding grid, so the label volume does not depend on the intensity method at all
(a label head inside a neural method would be a later, separate fusion).

Voxels outside the compounder's hole-filled support get probability zero and stay background. The
locked fusion's local hole filling (radius 2 voxels, one pass) does give voxels just outside the
observed footprint an averaged probability, as it does for intensities; nothing further is imputed.
The fused probability, the label support and every setting are returned for the run's artifacts.
"""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Any, Literal

import numpy as np

from sonovision.data.types import Sweep, Volume, VolumeGrid
from sonovision.recon.base import MethodInfo, ReconstructionResult
from sonovision.recon.cache import CacheRecord, ReconstructionCache, reconstruct
from sonovision.recon.compounding import CompoundingReconstructor
from sonovision.seg.base import SegmentationResult, SweepSegmenter, require_images_only
from sonovision.seg.frames import FrameSegmenter
from sonovision.seg.postprocess import keep_largest_foreground

FusionInput = Literal["probability", "hard"]
#: Cache channel of fused per-frame foreground probabilities (``recon.cache.sweep_channel``).
PROBABILITY_CHANNEL = "frame_foreground_probability"


def fuse_frame_probabilities(
    sweep: Sweep,
    probabilities: np.ndarray,
    grid: VolumeGrid,
    fusion: CompoundingReconstructor,
    *,
    fingerprint: str,
    cache: ReconstructionCache | None = None,
) -> tuple[ReconstructionResult, CacheRecord | None]:
    """Compound per-frame values in ``[0, 1]`` onto ``grid`` with ``sweep``'s poses.

    ``fingerprint`` names the model that produced ``probabilities``; with the channel it scopes the
    cache entry, so fused labels never collide with intensity entries or with another model's labels.
    """
    require_images_only(sweep, "fuse_frame_probabilities")
    values = np.asarray(probabilities, dtype=np.float32)
    if values.shape != sweep.images.shape:
        raise ValueError(f"probabilities {values.shape} must match the sweep's frames {sweep.images.shape}")
    if not np.all(np.isfinite(values)) or values.min() < 0 or values.max() > 1:
        raise ValueError("probabilities must be finite and in [0, 1]")
    channel_sweep = replace(
        sweep,
        images=values,
        metadata={**sweep.metadata, "channel": PROBABILITY_CHANNEL, "frame_segmenter_sha256": fingerprint},
    )
    return reconstruct(fusion, channel_sweep, grid, cache=cache)


class FrameRouteSegmenter(SweepSegmenter):
    """2D segmenter per fitting frame + probability compounding + threshold + largest component.

    ``fusion_input="hard"`` compounds per-frame masks (``probability > hard_threshold``) instead of the
    probabilities, an ablation. ``threshold`` applies to the fused probability; ``0.5`` is the
    untuned default and a validation-tuned value is passed explicitly. ``keep_largest_component``
    is the shared post-processing every whole-organ segmenter gets.
    """

    def __init__(
        self,
        frame_segmenter: FrameSegmenter,
        fusion: CompoundingReconstructor | None = None,
        fusion_input: FusionInput = "probability",
        threshold: float = 0.5,
        hard_threshold: float = 0.5,
        keep_largest_component: bool = True,
        class_names: dict[int, str] | None = None,
    ) -> None:
        if not isinstance(frame_segmenter, FrameSegmenter):
            raise TypeError("frame_segmenter must be a FrameSegmenter")
        fusion = CompoundingReconstructor() if fusion is None else fusion
        # Exactly the compounder: subclasses such as the IDW-backfilled one extrapolate into voxels no
        # frame observed, which would label them outside the recorded support.
        if type(fusion) is not CompoundingReconstructor:
            raise TypeError("the frames route fuses with known-pose compounding (CompoundingReconstructor itself)")
        if fusion_input not in ("probability", "hard"):
            raise ValueError("fusion_input must be 'probability' or 'hard'")
        for name, value in (("threshold", threshold), ("hard_threshold", hard_threshold)):
            if not (np.isfinite(value) and 0.0 < value < 1.0):
                raise ValueError(f"{name} must be in (0, 1)")
        names = {1: "whole_organ"} if class_names is None else {int(k): str(v) for k, v in class_names.items()}
        if list(names) != [1]:
            raise ValueError("the frames route predicts one whole-organ foreground class (label 1)")
        self.frame_segmenter = frame_segmenter
        self.fusion = fusion
        self.fusion_input: FusionInput = fusion_input
        self.threshold = float(threshold)
        self.hard_threshold = float(hard_threshold)
        self.keep_largest_component = bool(keep_largest_component)
        self.class_names = names
        frame_info = frame_segmenter.info
        self.info = MethodInfo(
            name=f"{frame_info.name}+compounding_fusion",
            status=frame_info.status,
            reference="Frames route: 2D segmentation of each fitting frame, fused into 3D by known-pose compounding",
            official_code=frame_info.official_code,
            notes=f"Frame segmenter: {frame_info.reference}. Fusion: locked compounding baseline on the run grid.",
        )

    @property
    def training_subjects(self) -> frozenset[str] | None:
        """Subjects the frame model trained on, when it knows them; the evaluation command refuses to
        score them (``cli.common.run``)."""
        subjects = getattr(self.frame_segmenter, "training_subjects", None)
        return None if subjects is None else frozenset(str(s) for s in subjects)

    def frame_masks(self, sweep: Sweep) -> np.ndarray | None:
        # Withheld frames are not neighbours of each other, so a model that reads a frame's neighbours
        # (2.5D) would be scored on input it never sees: its direct 2D score is reported as undefined.
        if not self.frame_segmenter.per_frame:
            return None
        return self.frame_segmenter.predict_frames(sweep) > self.hard_threshold

    def settings(self) -> dict[str, Any]:
        """JSON description of the route recorded in run metadata."""
        return {
            "frame_segmenter": self.frame_segmenter.describe(),
            "fusion": {"method": self.fusion.info.name, **(self.fusion.cache_params() or {})},
            "fusion_input": self.fusion_input,
            "threshold": self.threshold,
            "hard_threshold": self.hard_threshold,
            "keep_largest_component": self.keep_largest_component,
        }

    def _segment_sweep(self, sweep: Sweep, grid: VolumeGrid, cache: ReconstructionCache | None) -> SegmentationResult:
        start = time.perf_counter()
        probabilities = self.frame_segmenter.predict_frames(sweep)
        frame_seconds = time.perf_counter() - start
        values = (
            (probabilities > self.hard_threshold).astype(np.float32) if self.fusion_input == "hard" else probabilities
        )
        fused, record = fuse_frame_probabilities(
            sweep, values, grid, self.fusion, fingerprint=self.frame_segmenter.fingerprint, cache=cache
        )
        post_start = time.perf_counter()
        probability = fused.volume.array.astype(np.float32)
        support = np.asarray(fused.extras["filled_coverage_mask"], dtype=bool)
        labels = (probability > self.threshold).astype(np.uint8)
        if self.keep_largest_component:
            labels = keep_largest_foreground(labels)
        post_seconds = time.perf_counter() - post_start
        route = {
            **self.settings(),
            "frame_inputs": "fitting frames, images only",
            "n_frames_segmented": len(sweep),
            "frame_inference_seconds": frame_seconds,
            "fusion_fit_seconds": fused.fit_seconds,
            "fusion_cache": None if record is None else record.to_dict(),
            "label_support_fraction": float(support.mean()),
        }
        metadata = {
            "synthetic": bool(sweep.metadata.get("synthetic", False)),
            "segmentation_route": "frames",
            "frame_segmenter_sha256": self.frame_segmenter.fingerprint,
            "threshold": self.threshold,
            "keep_largest_component": self.keep_largest_component,
        }
        return SegmentationResult(
            labels=Volume(labels, grid, "label", dict(self.class_names), metadata),
            method=self.info,
            # Frame inference + fusion + threshold/largest component, like the volume route's segment().
            # On a fusion cache hit fit_seconds is the original fusion's, so this does not depend on
            # which run happened to compound first (the cache's runtime policy).
            inference_seconds=frame_seconds + fused.fit_seconds + post_seconds,
            class_names=dict(self.class_names),
            extras={
                "foreground_probability": probability,
                "label_coverage_mask": support,
                "frame_route": route,
                "prompts_used": False,
            },
        )
