"""MedSAM2 promptable segmentation: official fork, official weights, official 3D recipe.

Integration status: **faithful integration** of the authors' inference recipe
(``medsam2_infer_3D_CT.py`` in bowang-lab/MedSAM2 at commit ``332f30d``): slices along the
first volume axis form a "video"; a box prompt on one key slice is propagated forwards, the
state is reset, the same box is propagated backwards, the two passes are unioned, and optionally
only the largest connected component is kept. Deviations from the CT script, all explicit:

- No CT windowing. The input is an ultrasound-like intensity volume already in ``[0, 1]``; it is
  scaled to ``uint8`` ``0..255`` without data-dependent normalisation.
- The model is built from the bundled copy of the official ``sam2.1_hiera_t512.yaml`` with
  ``OmegaConf`` instead of ``hydra.compose``, because SonoVision already owns the global Hydra
  state. Overrides are identical to ``build_sam2_video_predictor_npz``.
- Masks for several labels are produced by independent runs, one per prompt; later labels
  never overwrite earlier ones.

Weights (``wanglab/MedSAM2`` on Hugging Face) are research-and-education use only per the
authors' model card; they are never committed. MedSAM2 was trained on CT/MRI/PET and cardiac
ultrasound video, not renal ultrasound: kidney results are zero-shot transfer.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from importlib import resources
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from scipy.ndimage import label as cc_label

from sonovision.data.types import Volume
from sonovision.recon.base import IntegrationStatus, MethodInfo
from sonovision.seg.base import BoxPrompt, SegmentationResult, Segmenter

UPSTREAM_COMMIT = "332f30d"
UPSTREAM_URL = "https://github.com/bowang-lab/MedSAM2"
WEIGHTS_URL = "https://huggingface.co/wanglab/MedSAM2"
IMAGE_SIZE = 512
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
NPZ_PREDICTOR = "sam2.sam2_video_predictor_npz.SAM2VideoPredictorNPZ"
# Identical to build_sam2_video_predictor_npz(apply_postprocessing=True) in the pinned fork.
POSTPROCESSING_OVERRIDES: dict[str, Any] = {
    "sam_mask_decoder_extra_args": {
        "dynamic_multimask_via_stability": True,
        "dynamic_multimask_stability_delta": 0.05,
        "dynamic_multimask_stability_thresh": 0.98,
    },
    "binarize_mask_from_pts_for_mem_enc": True,
    "fill_hole_area": 8,
}


class VideoPredictor(Protocol):
    """The subset of ``SAM2VideoPredictorNPZ`` this module relies on (also satisfied by test doubles)."""

    def init_state(self, images: torch.Tensor, video_height: int, video_width: int, **kwargs: Any) -> Any: ...
    def reset_state(self, inference_state: Any) -> None: ...
    def add_new_points_or_box(self, inference_state: Any, frame_idx: int, obj_id: int, box: np.ndarray) -> Any: ...
    def propagate_in_video(self, inference_state: Any, reverse: bool = False) -> Iterator[Any]: ...


# ----------------------------------------------------------------------------- pure helpers
def preprocess_frames(volume01: np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
    """``[D, H, W]`` floats in ``[0, 1]`` -> ImageNet-normalised ``[D, 3, 512, 512]`` float32 tensor.

    Mirrors ``resize_grayscale_to_rgb_and_resize`` in the official script (PIL ``convert("RGB")``
    then ``resize((512, 512))``), returning also the ``uint8`` slices actually fed to PIL.
    """
    if volume01.ndim != 3:
        raise ValueError("expected a [D, H, W] volume")
    uint8 = np.rint(np.clip(volume01, 0.0, 1.0) * 255.0).astype(np.uint8)
    rgb = np.stack(
        [np.asarray(Image.fromarray(s).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))) for s in uint8]
    ).transpose(0, 3, 1, 2)
    frames = torch.from_numpy(np.ascontiguousarray(rgb)).float().div_(255.0)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (frames - mean) / std, uint8


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep the largest 26-connected component (the official ``getLargestCC`` behaviour)."""
    labels, count = cc_label(mask, structure=np.ones((3, 3, 3), dtype=int))
    if count <= 1:
        return mask.astype(bool)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(np.argmax(sizes))


def propagate_box(
    predictor: VideoPredictor, state: Any, prompt: BoxPrompt, shape_dhw: tuple[int, int, int]
) -> np.ndarray:
    """Forward then backward propagation of one box from its key slice, unioned."""
    out = np.zeros(shape_dhw, dtype=bool)
    box = np.asarray([prompt.x0, prompt.y0, prompt.x1, prompt.y1], dtype=np.float32)
    for reverse in (False, True):
        predictor.reset_state(state)
        predictor.add_new_points_or_box(inference_state=state, frame_idx=prompt.key_slice_k, obj_id=1, box=box)
        for frame_idx, _obj_ids, logits in predictor.propagate_in_video(state, reverse=reverse):
            out[int(frame_idx)] |= (logits[0, 0] > 0.0).detach().cpu().numpy()
    return out


# ----------------------------------------------------------------------------- model building
def bundled_config_path() -> Path:
    return Path(str(resources.files("sonovision.seg").joinpath("medsam2_assets", "sam2.1_hiera_t512.yaml")))


def build_predictor(checkpoint_path: str | Path, device: str, config_path: str | Path | None = None) -> Any:
    """Instantiate ``SAM2VideoPredictorNPZ`` from the pinned config without touching global Hydra."""
    from hydra.utils import instantiate
    from sam2.build_sam import _load_checkpoint

    cfg = OmegaConf.load(str(config_path or bundled_config_path()))
    model_cfg = cfg.model
    model_cfg._target_ = NPZ_PREDICTOR
    model_cfg = OmegaConf.merge(model_cfg, OmegaConf.create(POSTPROCESSING_OVERRIDES))
    OmegaConf.resolve(model_cfg)
    model = instantiate(model_cfg, _recursive_=True)
    _load_checkpoint(model, str(checkpoint_path))
    return model.to(torch.device(device)).eval()


# ----------------------------------------------------------------------------- segmenter
class MedSAM2Segmenter(Segmenter):
    """Key-slice box prompt + bidirectional propagation with the official MedSAM2 fork and weights."""

    info = MethodInfo(
        "MedSAM2",
        IntegrationStatus.FAITHFUL,
        "Ma et al., MedSAM2: Segment Anything in 3D Medical Images and Videos (2025)",
        official_code=f"{UPSTREAM_URL} @ {UPSTREAM_COMMIT} (Apache-2.0); weights {WEIGHTS_URL} (research use only)",
        notes=(
            "Official fork, weights and 3D recipe (key-slice box, forward+backward propagation, largest "
            "component). No CT windowing; [0,1] intensities scaled to uint8. Hydra-free model build with "
            "the same overrides. Zero-shot on renal ultrasound; box prompts come from a user or, in "
            "evaluation, an explicitly recorded oracle."
        ),
    )

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        device: str = "auto",
        class_names: dict[int, str] | None = None,
        keep_largest_component: bool = True,
        offload_state_to_cpu: bool = False,
        autocast_bf16: bool = True,
        config_path: str | Path | None = None,
        predictor: VideoPredictor | None = None,
    ) -> None:
        self.class_names = {int(k): str(v) for k, v in (class_names or {1: "organ"}).items()}
        if any(k < 1 for k in self.class_names):
            raise ValueError("class ids must be >= 1")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.keep_largest_component = bool(keep_largest_component)
        self.offload_state_to_cpu = bool(offload_state_to_cpu)
        self.autocast_bf16 = bool(autocast_bf16) and device.startswith("cuda")
        self.config_path = Path(config_path) if config_path is not None else bundled_config_path()
        self.checkpoint_path: str | None = None
        self.checkpoint_sha256: str | None = None
        self._predictor: VideoPredictor | None = predictor
        if predictor is None:
            if checkpoint_path is None:
                raise ValueError(
                    "MedSAM2 requires checkpoint_path (e.g. weights/MedSAM2_latest.pt from wanglab/MedSAM2)"
                )
            path = Path(checkpoint_path)
            if not path.is_file():
                raise FileNotFoundError(path)
            with path.open("rb") as stream:
                self.checkpoint_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
            self.checkpoint_path = str(path.resolve())

    @property
    def requires_prompts(self) -> bool:
        return True

    @property
    def predictor(self) -> VideoPredictor:
        if self._predictor is None:
            assert self.checkpoint_path is not None
            self._predictor = build_predictor(self.checkpoint_path, self.device, self.config_path)
        return self._predictor

    def _segment(self, volume: Volume, prompts: list[BoxPrompt]) -> SegmentationResult:
        unknown = sorted({p.label for p in prompts} - set(self.class_names))
        if unknown:
            raise ValueError(f"prompts refer to labels {unknown} not in class_names {sorted(self.class_names)}")
        depth, height, width = volume.shape_zyx
        for p in prompts:
            if not (0 <= p.key_slice_k < depth and 0 <= p.x0 < p.x1 <= width and 0 <= p.y0 < p.y1 <= height):
                raise ValueError(f"prompt {p} lies outside the [{depth},{height},{width}] volume")
        frames, _ = preprocess_frames(volume.array)
        out = np.zeros(volume.shape_zyx, dtype=np.uint8)
        per_label_voxels: dict[int, int] = {}
        predictor = self.predictor
        autocast = (
            torch.autocast("cuda", dtype=torch.bfloat16) if self.autocast_bf16 else torch.autocast("cpu", enabled=False)
        )
        with torch.inference_mode(), autocast:
            state = predictor.init_state(frames, height, width, offload_state_to_cpu=self.offload_state_to_cpu)
            for prompt in prompts:
                mask = propagate_box(predictor, state, prompt, (depth, height, width))
                if self.keep_largest_component and mask.any():
                    mask = largest_component(mask)
                mask &= out == 0  # earlier prompts keep precedence
                out[mask] = prompt.label
                per_label_voxels[prompt.label] = per_label_voxels.get(prompt.label, 0) + int(mask.sum())
        return SegmentationResult(
            Volume(out, volume.grid, "label", self.class_names),
            self.info,
            0.0,
            self.class_names,
            extras={
                "checkpoint": self.checkpoint_path,
                "checkpoint_sha256": self.checkpoint_sha256,
                "upstream_commit": UPSTREAM_COMMIT,
                "device": self.device,
                "autocast_bf16": self.autocast_bf16,
                "image_size": IMAGE_SIZE,
                "keep_largest_component": self.keep_largest_component,
                "prompts": [vars(p) for p in prompts],
                "voxels_per_prompt_label": per_label_voxels,
                "slice_axis": "k (first array axis of the reconstruction grid)",
            },
        )
