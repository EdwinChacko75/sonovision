"""Frame segmenter backed by a locally trained frame-model checkpoint (``sonovision-train-frames``)."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sonovision.data.types import Sweep
from sonovision.seg.dynunet import _plain
from sonovision.seg.frame_models.neighbours import stack_neighbours
from sonovision.seg.frames import FrameSegmenter
from sonovision.training.frame_seg_module import FrameSegmentationModule

logger = logging.getLogger(__name__)


class FrameModelSegmenter(FrameSegmenter):
    """Softmax foreground probability per frame from a :class:`FrameSegmentationModule` checkpoint.

    Whatever the backbone (2D DynUNet, pretrained-encoder U-Net, SAM 2 U-Net), the checkpoint's frame
    lattice is binding: a sweep with another frame shape or pixel spacing is refused, never resampled.
    ``model``, if given, must agree with the checkpoint hyperparameters (as for the volume DynUNet), so
    configuration cannot silently change the learned model. A 2.5D model (three input channels) stacks
    each frame with its neighbours in the sweep it is given; that sweep carries no masks.

    ``training_subjects`` are the subjects the model trained on; the evaluation command refuses to score
    them. They are read from the checkpoint itself, or, for a checkpoint written before they were
    stored there, from the ``training_data.json`` of its training run (beside the checkpoint or above
    its ``checkpoints/`` folder). With neither, they are ``None``: nothing can be refused, which is
    logged as a warning and recorded in the run (``training_subjects_known: false``).
    """

    info = FrameSegmentationModule.info

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        device: str = "cpu",
        model: Mapping[str, Any] | None = None,
        batch_size: int = 64,
    ) -> None:
        if checkpoint_path is None:
            raise ValueError("Frame model inference requires checkpoint_path; train it with sonovision-train-frames")
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        with path.open("rb") as stream:
            self.checkpoint_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        self.module = FrameSegmentationModule.load_from_checkpoint(path, map_location="cpu", weights_only=True)
        if model is not None:
            for key, value in model.items():
                if key not in self.module.hparams or not _agrees(value, self.module.hparams[key]):
                    raise ValueError(f"Configured model parameter {key!r} differs from checkpoint hyperparameters")
        self.info = self.module.info
        self.device = torch.device(device)
        self.module.to(self.device).eval()
        self.batch_size = batch_size
        self.checkpoint_path = str(path.resolve())
        self.frame_shape_hw = tuple(int(n) for n in self.module.hparams["frame_shape_hw"])
        self.frame_spacing_rc = tuple(float(s) for s in self.module.hparams["frame_spacing_rc"])
        self.per_frame = self.module.in_channels == 1
        if self.module.training_subjects is not None:
            self.training_subjects: frozenset[str] | None = frozenset(self.module.training_subjects)
        else:  # Resolved: a symlink or a bare file name must still find the training run's record.
            self.training_subjects = _training_subjects(path.resolve())
        if self.training_subjects is None:
            logger.warning(
                "%s: neither the checkpoint nor a training_data.json of its run names the training subjects; "
                "scoring a subject it trained on cannot be refused",
                path,
            )

    @property
    def fingerprint(self) -> str:
        return self.checkpoint_sha256

    def describe(self) -> dict[str, Any]:
        hparams = {k: _plain(v) for k, v in self.module.hparams.items()}
        return {
            **super().describe(),
            "checkpoint": self.checkpoint_path,
            "checkpoint_sha256": self.checkpoint_sha256,
            "frame_shape_hw": list(self.frame_shape_hw),
            "frame_spacing_rc": list(self.frame_spacing_rc),
            "pretrained_weights": hparams.get("pretrained_weights"),
            "training_subjects_known": self.training_subjects is not None,
            "hparams": hparams,
        }

    def _predict_sweep(self, sweep: Sweep) -> np.ndarray:
        if self.module.in_channels == 3:
            # Neighbours come from the sweep as given: the mask-free fitting frames, in order, per sweep id.
            return self._infer(stack_neighbours(sweep.images, sweep.sweep_ids), sweep.spacing_rc)
        return self._predict(sweep.images, sweep.spacing_rc)

    def _predict(self, images: np.ndarray, spacing_rc: tuple[float, float]) -> np.ndarray:
        if self.module.in_channels != 1:
            raise ValueError("a 2.5D frame model needs the sweep (its sweep ids), not bare frames")
        return self._infer(np.asarray(images)[:, None], spacing_rc)

    def _infer(self, stack: np.ndarray, spacing_rc: tuple[float, float]) -> np.ndarray:
        shape = tuple(int(n) for n in stack.shape[2:])
        if shape != self.frame_shape_hw or not np.allclose(spacing_rc, self.frame_spacing_rc, rtol=0, atol=1e-6):
            raise ValueError(
                f"frames are {shape} px at {tuple(spacing_rc)} mm; this checkpoint was trained on "
                f"{self.frame_shape_hw} px at {self.frame_spacing_rc} mm and does not resample"
            )
        out = []
        for start in range(0, len(stack), self.batch_size):
            batch = torch.from_numpy(np.ascontiguousarray(stack[start : start + self.batch_size], np.float32))
            logits = self.module.infer_logits(batch.to(self.device))
            out.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy())
        return np.concatenate(out).astype(np.float32) if out else np.zeros((0, *shape), np.float32)


def _agrees(configured: Any, trained: Any) -> bool:
    """Whether a configured hyperparameter matches the checkpoint's. A configured mapping is compared on
    the keys it sets (``pretrained_weights`` gains the file's SHA-256 once the weights are loaded)."""
    configured, trained = _plain(configured), _plain(trained)
    if configured in ({}, None) and trained in ({}, None):
        return True  # no options, written either way
    if isinstance(configured, Mapping) and isinstance(trained, Mapping):
        return all(value is None or _agrees(value, trained.get(key)) for key, value in configured.items())
    return bool(configured == trained)


def _training_subjects(checkpoint: Path) -> frozenset[str] | None:
    """Train-split subjects of the run that wrote ``checkpoint`` (beside it, or above ``checkpoints/``)."""
    for folder in (checkpoint.parent, checkpoint.parent.parent):
        record = folder / "training_data.json"
        if record.is_file():
            subjects = json.loads(record.read_text(encoding="utf-8")).get("subjects", {})
            return frozenset(str(s) for s, entry in subjects.items() if entry.get("split") == "train")
    return None
