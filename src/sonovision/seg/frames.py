"""Per-frame 2D segmentation for the frames route.

A :class:`FrameSegmenter` maps every frame of an images-only sweep to a foreground probability map
of the same shape. It never sees masks, labels or a reference (constraint C3, checked here; the
pipeline also strips both in ``eval.protocols.modelling_sweep``). Its :attr:`fingerprint`
identifies the model in cache keys, so a retrained model can never reuse another model's fused
volumes.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from sonovision.data.types import Sweep
from sonovision.recon.base import IntegrationStatus, MethodInfo
from sonovision.seg.base import require_images_only


class FrameSegmenter(ABC):
    """Foreground probability ``[N, H, W]`` in ``[0, 1]`` for each frame of a sweep."""

    info: MethodInfo
    #: Whether a frame's probabilities depend on that frame alone. A model that also reads the frame's
    #: neighbours in the sweep (2.5D) sets this to ``False``; it cannot be scored on isolated frames.
    per_frame: bool = True

    @property
    @abstractmethod
    def fingerprint(self) -> str:
        """Identity of the model's weights and settings (for example a checkpoint SHA-256)."""

    def describe(self) -> dict[str, Any]:
        """JSON provenance recorded in run metadata."""
        return {"method": self.info.to_dict(), "fingerprint": self.fingerprint}

    def predict_frames(self, sweep: Sweep) -> np.ndarray:
        """Validated per-frame foreground probabilities for an images-only sweep."""
        require_images_only(sweep, f"{self.info.name}.predict_frames")
        probabilities = np.asarray(self._predict_sweep(sweep))
        if probabilities.shape != sweep.images.shape:
            raise RuntimeError(
                f"{self.info.name} returned probabilities of shape {probabilities.shape} "
                f"for frames {sweep.images.shape}"
            )
        if not np.all(np.isfinite(probabilities)) or probabilities.min() < 0 or probabilities.max() > 1:
            raise RuntimeError(f"{self.info.name} returned probabilities outside [0, 1] or non-finite values")
        return probabilities.astype(np.float32, copy=False)

    def _predict_sweep(self, sweep: Sweep) -> np.ndarray:
        """Inference on an images-only sweep. Models that need more than single frames override this
        (2.5D input stacks neighbours by ``sweep.sweep_ids``); the default segments frame by frame."""
        return self._predict(sweep.images, sweep.spacing_rc)

    @abstractmethod
    def _predict(self, images: np.ndarray, spacing_rc: tuple[float, float]) -> np.ndarray:
        """Method-specific inference on ``[N, H, W]`` frames with pixel spacing ``(row_mm, col_mm)``."""


class IntensityFrameSegmenter(FrameSegmenter):
    """Linear intensity ramp, ``clip((image - low) / (high - low), 0, 1)``: a deterministic, untrained baseline.

    It exists so the frames route runs end to end in CPU tests and smoke runs; it is not a kidney
    segmenter and no reported result uses it.
    """

    info = MethodInfo(
        name="frame_intensity",
        status=IntegrationStatus.SIMPLIFIED,
        reference="Per-frame linear intensity ramp (test and smoke baseline)",
        notes="Untrained; for pipeline tests only, never a reported segmentation method.",
    )

    def __init__(self, low: float = 0.25, high: float = 0.75) -> None:
        if not (np.isfinite(low) and np.isfinite(high)) or high <= low:
            raise ValueError("IntensityFrameSegmenter needs finite low < high")
        self.low, self.high = float(low), float(high)

    @property
    def fingerprint(self) -> str:
        settings = json.dumps({"class": type(self).__name__, "low": self.low, "high": self.high}, sort_keys=True)
        return hashlib.sha256(settings.encode("utf-8")).hexdigest()

    def _predict(self, images: np.ndarray, spacing_rc: tuple[float, float]) -> np.ndarray:
        return np.clip((np.asarray(images, dtype=np.float32) - self.low) / (self.high - self.low), 0.0, 1.0)
