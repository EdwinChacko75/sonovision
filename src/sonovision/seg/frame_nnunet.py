"""Frame segmenter backed by an official nnU-Net v2 ``2d`` model (``seg=frames_nnunet2d``).

The model is trained on exported frames with ``sonovision-nnunet`` (docs/nnunet.md). Inference runs
nnU-Net's own predictor in process on the mask-free frames and returns the softmax foreground on the
frame lattice. Every frame is predicted as its own case, as it was trained: nnU-Net crops and z-scores
per case, so predicting a whole sweep as one stack would normalise it with the sweep's statistics
instead of each frame's. Test-time mirroring follows the checkpoint (the lateral axis only for the
lateral-mirror trainer). nnU-Net's own post-processing is not applied; the frames route thresholds and
keeps the largest component after fusion, like every segmenter.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from sonovision.recon.base import IntegrationStatus, MethodInfo
from sonovision.seg.frames import FrameSegmenter


class NnUNetFrameSegmenter(FrameSegmenter):
    """Foreground probability per frame from a trained nnU-Net ``2d`` model folder.

    ``checkpoint`` picks ``checkpoint_final.pth`` (nnU-Net's convention) or ``checkpoint_best.pth``.
    ``predictor`` replaces the loaded model in tests; it must offer the
    :class:`~sonovision.seg.nnunet.NnUNetModel` interface.
    """

    info = MethodInfo(
        name="frame_nnunet2d",
        status=IntegrationStatus.FAITHFUL,
        reference=(
            "Isensee et al., nnU-Net, Nature Methods 18:203-211 (2021); Isensee et al., nnU-Net Revisited, MICCAI 2024"
        ),
        official_code="https://github.com/MIC-DKFZ/nnUNet (nnunetv2 2.8.1, Apache-2.0)",
        notes=(
            "Official nnU-Net v2 2d planning, preprocessing, training and inference on single frames; SonoVision "
            "writes the frame dataset and subject-grouped splits, and limits mirroring and rotation so depth is "
            "never flipped."
        ),
    )

    def __init__(
        self,
        model_dir: str | Path | None = None,
        folds: Sequence[int | str] = (0,),
        checkpoint: str = "checkpoint_final.pth",
        device: str = "cpu",
        mirror: bool = True,
        tile_step_size: float = 0.5,
        predictor: Any | None = None,
    ) -> None:
        if predictor is None:
            if model_dir is None:
                raise ValueError("nnU-Net frame inference needs model_dir: a trained nnUNet_results 2d model folder")
            from sonovision.seg.nnunet import NnUNetModel

            predictor = NnUNetModel(
                model_dir,
                folds=list(folds),
                checkpoint=checkpoint,
                device=device,
                mirror=mirror,
                tile_step_size=tile_step_size,
            )
        if not predictor.is_2d:
            raise ValueError("the frames route needs a 2d nnU-Net model; 3D models belong to seg=nnunet")
        if predictor.num_classes != 2:
            raise ValueError("the frames route fuses one foreground probability: the model must be binary")
        self.model = predictor
        self.checkpoint = str(checkpoint)
        plans = Path(predictor.model_dir) / "plans.json"
        self.plans_sha256 = hashlib.sha256(plans.read_bytes()).hexdigest() if plans.is_file() else None

    @property
    def training_subjects(self) -> frozenset[str] | None:
        """Subjects the model trained on; the evaluation command refuses to score them."""
        return self.model.training_subjects

    @property
    def fingerprint(self) -> str:
        description = self.model.describe()
        identity = {
            "class": type(self).__name__,
            "checkpoints_sha256": sorted(description["checkpoints_sha256"].values()),
            "plans_sha256": self.plans_sha256,
            "test_time_mirroring": description["test_time_mirroring"],
            "mirror_axes": description["mirror_axes"],
            "tile_step_size": description["tile_step_size"],
            "one_case_per_frame": True,
        }
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()

    def describe(self) -> dict[str, Any]:
        try:
            from importlib.metadata import version

            nnunet_version: str | None = version("nnunetv2")
        except Exception:  # the package metadata is absent when a stub predictor is used
            nnunet_version = None
        return {
            **super().describe(),
            **self.model.describe(),
            "checkpoint": self.checkpoint,
            "plans_sha256": self.plans_sha256,
            "nnunetv2": nnunet_version,
            "inference": "one nnU-Net case per frame (per-frame crop and z-score, as trained)",
        }

    def _predict(self, images: np.ndarray, spacing_rc: tuple[float, float]) -> np.ndarray:
        images = np.asarray(images, dtype=np.float32)
        out = np.empty(images.shape, dtype=np.float32)
        for index in range(len(images)):
            # A one-frame stack is one case, exactly as the frame was exported and trained.
            out[index] = self.model.predict_frame_stack(images[index : index + 1], spacing_rc)[1, 0]
        return np.clip(out, 0.0, 1.0)
