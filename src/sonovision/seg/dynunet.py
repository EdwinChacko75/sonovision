"""Physical-volume segmentation adapter for locally trained Lightning DynUNet checkpoints."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sonovision.data.types import Volume
from sonovision.seg.base import BoxPrompt, SegmentationResult, Segmenter
from sonovision.seg.postprocess import keep_largest_foreground
from sonovision.training.seg_module import SegmentationModule


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {int(k) if str(k).isdigit() else k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


class DynUNetSegmenter(Segmenter):
    """Load checkpoint hyperparameters/weights and infer with Gaussian-blended windows.

    ``model`` is the training hyperparameter mapping from Hydra. If supplied at inference,
    every configured value must agree with the checkpoint; it cannot silently change the
    learned model. Untrained random predictions require no adapter path and are not exposed.

    ``keep_largest_component`` keeps only the largest 26-connected foreground component of the
    argmax, the step MedSAM2 and the threshold baseline already apply, so every segmenter is
    scored after the same post-processing. Turn it off when the reference holds several separate
    structures (the UltraBones merged bone model).

    ``foreground_threshold`` (binary models only) labels voxels whose softmax foreground probability
    exceeds it instead of taking the argmax; ``None`` keeps the argmax. It is applied to the logit
    difference (``l1 - l0 > logit(t)``, equivalent to ``p1 > t`` without float32 softmax rounding),
    so 0.5 reproduces the argmax exactly, ties included (both give background). A validation-tuned
    value is passed explicitly, never chosen on the test split. ``save_probability`` returns the
    softmax foreground as ``extras["foreground_probability"]`` so a run can be rescored at other
    thresholds without inference.
    """

    info = SegmentationModule.info

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        device: str = "cpu",
        model: Mapping[str, Any] | None = None,
        keep_largest_component: bool = True,
        foreground_threshold: float | None = None,
        save_probability: bool = False,
    ) -> None:
        if checkpoint_path is None:
            raise ValueError("DynUNet inference requires checkpoint_path; train the adapted baseline first")
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        with path.open("rb") as stream:
            self.checkpoint_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        self.module = SegmentationModule.load_from_checkpoint(path, map_location="cpu", weights_only=True)
        if model is not None:
            for key, value in model.items():
                if key not in self.module.hparams or _plain(value) != _plain(self.module.hparams[key]):
                    raise ValueError(f"Configured model parameter {key!r} differs from checkpoint hyperparameters")
        self.module.to(torch.device(device)).eval()
        self.class_names = dict(self.module.class_names)
        self.checkpoint_path = str(path.resolve())
        self.keep_largest_component = bool(keep_largest_component)
        if (foreground_threshold is not None or save_probability) and self.module.num_classes != 2:
            raise ValueError("foreground_threshold and save_probability need a binary (num_classes=2) model")
        if foreground_threshold is not None and not (
            np.isfinite(foreground_threshold) and 0 < foreground_threshold < 1
        ):
            raise ValueError("foreground_threshold must be in (0, 1) or null")
        self.foreground_threshold = None if foreground_threshold is None else float(foreground_threshold)
        self.save_probability = bool(save_probability)

    def _segment(self, volume: Volume, prompts: list[BoxPrompt]) -> SegmentationResult:
        # Keep source/output volumes on CPU; only inference windows move to the model device.
        image = torch.from_numpy(volume.array.copy()).float()[None, None]
        logits = self.module.infer_logits(image)
        probability = None
        if self.save_probability:
            probability = torch.softmax(logits, dim=1)[0, 1].cpu().numpy().astype(np.float32)
        if self.foreground_threshold is None:
            array = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        else:
            t = self.foreground_threshold
            margin = (logits[:, 1] - logits[:, 0])[0].cpu().numpy()
            array = (margin > np.log(t / (1.0 - t))).astype(np.uint8)
        if self.keep_largest_component:
            array = keep_largest_foreground(array)
        return SegmentationResult(
            labels=Volume(
                array,
                volume.grid,
                "label",
                dict(self.class_names),
                {
                    "synthetic": bool(volume.metadata.get("synthetic", False)),
                    "checkpoint": self.checkpoint_path,
                    "checkpoint_sha256": self.checkpoint_sha256,
                    "keep_largest_component": self.keep_largest_component,
                    "foreground_threshold": self.foreground_threshold,
                },
            ),
            method=self.info,
            inference_seconds=0.0,
            class_names=dict(self.class_names),
            extras={
                "checkpoint": self.checkpoint_path,
                "checkpoint_sha256": self.checkpoint_sha256,
                "inference": "sliding_window",
                "keep_largest_component": self.keep_largest_component,
                "foreground_threshold": self.foreground_threshold,
                "prompts_used": False,
                **({} if probability is None or not self.save_probability else {"foreground_probability": probability}),
            },
        )
