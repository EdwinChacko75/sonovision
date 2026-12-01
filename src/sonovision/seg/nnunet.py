"""Official nnU-Net v2 models in the pipeline: 3D volumes (``seg=nnunet``) and 2D frame stacks.

:class:`NnUNetModel` loads a trained model folder (``nnUNet_results/Dataset.../{trainer}__{plans}__{config}``)
and predicts softmax probabilities with nnU-Net's own predictor (preprocessing, sliding window with
Gaussian blending, test-time mirroring along the axes the checkpoint allows, and the inverse of its
cropping and resampling). It builds the network itself and calls ``manual_initialization``, so trainers
defined in :mod:`sonovision.training.nnunet_trainers` load without nnU-Net's trainer discovery and
without ``nnUNet_*`` environment variables. ``nnunetv2`` is imported only when a model is constructed
(optional extra ``nnunet``).

Arrays are passed in the project's ``[z, y, x]`` order with spacing reversed to ``(sz, sy, sx)``, which
is what nnU-Net's default reader produced from the files written by
:func:`sonovision.training.nnunet_export.write_case`.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from sonovision.data.types import Volume
from sonovision.recon.base import IntegrationStatus, MethodInfo
from sonovision.seg.base import BoxPrompt, SegmentationResult, Segmenter
from sonovision.seg.postprocess import keep_largest_foreground
from sonovision.training.nnunet_export import frame_spacing_xyz, require_axis_aligned

LOGGER = logging.getLogger(__name__)

NNUNET_INFO = MethodInfo(
    name="nnunet",
    status=IntegrationStatus.FAITHFUL,
    reference=(
        "Isensee et al., nnU-Net, Nature Methods 18:203-211 (2021); Isensee et al., nnU-Net Revisited, MICCAI 2024"
    ),
    official_code="https://github.com/MIC-DKFZ/nnUNet (nnunetv2 2.8.1, Apache-2.0)",
    notes=(
        "Official nnU-Net v2 planning, preprocessing, training and inference; SonoVision only writes the raw "
        "dataset and subject-grouped splits and loads the trained folder."
    ),
)


def _skip_reloading_loaded_weights(network: Any, loaded: dict[str, Any]) -> None:
    """Make ``network.load_state_dict`` a no-op for the state dict that is already loaded.

    nnU-Net's predictor calls ``load_state_dict`` for every fold on every prediction, a full host-to-GPU
    copy of the model each time. That is invisible for one volume and dominates the frames route, which
    predicts frame by frame. With one fold the weights now load once; with several folds each call still
    loads fold after fold, as nnU-Net does. Results are unchanged: only a repeated load of the very same
    state dict object is skipped.
    """
    load = network.load_state_dict
    current: list[Any] = [loaded]

    def load_state_dict(state_dict: Any, *args: Any, **kwargs: Any) -> Any:
        if state_dict is current[0] and not args and not kwargs:
            return None
        result = load(state_dict, *args, **kwargs)
        current[0] = state_dict
        return result

    network.load_state_dict = load_state_dict


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class NnUNetModel:
    """A trained nnU-Net model folder, ready to predict probabilities.

    ``folds`` ensembles several folds (nnU-Net 2.8 averages their logits, then applies the softmax).
    ``mirror`` turns test-time mirroring on, along exactly the checkpoint's
    ``inference_allowed_mirroring_axes``. ``training_subjects`` are the subjects any loaded fold is
    known to have trained on (from ``sonovision_training.json``; ``None`` when no fold has a record).
    ``training_subjects_known`` is ``False`` when a loaded fold has no record or a record without
    subjects (trained outside ``sonovision-nnunet``, or on a dataset without the export's case-to-subject
    mapping): the list is then incomplete, and a held-out check against it does not cover that fold.

    ``arm`` names the study arm every loaded fold must have been trained as (``sonovision-nnunet train
    --arm``); a fold whose record names another arm, or none, is refused. A record that holds the hash of
    the loaded checkpoint must match the file; ``training`` lists per fold the arm, seed and status on
    record and whether the checkpoint was verified that way (records written before the hash existed, and
    checkpoints other than the final one, are loaded unverified with a warning). ``require_verified``
    turns that tolerance off: every loaded fold must then have a finished training on record, a
    checkpoint that matches the recorded hash, and recorded training subjects.
    """

    def __init__(
        self,
        model_dir: str | Path,
        folds: Sequence[int | str] = (0,),
        checkpoint: str = "checkpoint_final.pth",
        device: str = "cuda",
        mirror: bool = True,
        tile_step_size: float = 0.5,
        arm: str | None = None,
        require_verified: bool = False,
    ) -> None:
        import torch
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        from nnunetv2.utilities.label_handling.label_handling import determine_num_input_channels
        from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

        from sonovision.training.nnunet_trainers import resolve_trainer_class

        self.model_dir = Path(model_dir)
        if not self.model_dir.is_dir():
            raise FileNotFoundError(self.model_dir)
        if not folds:
            raise ValueError("at least one fold is required")
        if not 0 < tile_step_size <= 1:
            raise ValueError("tile_step_size must be in (0, 1]")
        self.dataset_json = json.loads((self.model_dir / "dataset.json").read_text(encoding="utf-8"))
        plans = json.loads((self.model_dir / "plans.json").read_text(encoding="utf-8"))
        plans_manager = PlansManager(plans)
        parameters: list[dict[str, Any]] = []
        self.checkpoints: dict[str, str] = {}
        trainer_name = configuration = None
        mirror_axes: tuple[int, ...] | None = None
        training_subjects: set[str] | None = None
        unrecorded: list[str] = []
        self.training: dict[str, dict[str, Any]] = {}
        for fold in folds:
            path = self.model_dir / f"fold_{fold}" / checkpoint
            if not path.is_file():
                raise FileNotFoundError(path)
            # nnU-Net checkpoints hold plain Python objects next to the weights (its own loader does the same).
            state = torch.load(path, map_location="cpu", weights_only=False)
            name, config = state["trainer_name"], state["init_args"]["configuration"]
            axes = state.get("inference_allowed_mirroring_axes")
            if trainer_name is None:
                trainer_name, configuration, mirror_axes = name, config, None if axes is None else tuple(axes)
            elif (name, config) != (trainer_name, configuration):
                raise ValueError(
                    f"fold {fold} was trained as {name}/{config}, fold 0 as {trainer_name}/{configuration}"
                )
            parameters.append(state["network_weights"])
            digest = _sha256(path)
            self.checkpoints[str(path.resolve())] = digest
            record_path = path.parent / "sonovision_training.json"
            record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else {}
            if arm is not None and record.get("arm") != arm:
                raise ValueError(
                    f"fold {fold} of {self.model_dir} was trained as arm {record.get('arm')!r}, not {arm!r}"
                )
            recorded_digest = (record.get("checkpoints_sha256") or {}).get(checkpoint)
            if recorded_digest is not None and recorded_digest != digest:
                raise ValueError(
                    f"{path} is not the checkpoint its training record describes (sha256 {digest[:12]}, "
                    f"recorded {recorded_digest[:12]}): the record and the model come from different trainings"
                )
            if recorded_digest is None:
                LOGGER.warning(
                    "%s: no recorded hash for this checkpoint (training status %s), so it is not verified "
                    "against its training record",
                    path,
                    record.get("status", "unknown"),
                )
            self.training[str(fold)] = {
                "arm": record.get("arm"),
                "seed": record.get("seed"),
                "status": record.get("status"),
                "checkpoint_verified": recorded_digest is not None,
            }
            trained = record.get("train_subjects")
            if trained is None:
                unrecorded.append(str(fold))
            else:
                training_subjects = (training_subjects or set()) | {str(s) for s in trained}
        if unrecorded:
            LOGGER.warning(
                "%s: the training subjects of fold(s) %s are not recorded, so the check against scoring "
                "training subjects does not cover them",
                self.model_dir,
                ", ".join(unrecorded),
            )
        assert trainer_name is not None and configuration is not None
        configuration_manager = plans_manager.get_configuration(configuration)
        label_manager = plans_manager.get_label_manager(self.dataset_json)
        network = resolve_trainer_class(trainer_name).build_network_architecture(
            plans_manager,
            configuration_manager,
            determine_num_input_channels(plans_manager, configuration_manager, self.dataset_json),
            label_manager.num_segmentation_heads,
            enable_deep_supervision=False,
        )
        network.load_state_dict(parameters[0])
        _skip_reloading_loaded_weights(network, parameters[0])
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        torch_device = torch.device(device)
        self.predictor = nnUNetPredictor(
            tile_step_size=float(tile_step_size),
            use_gaussian=True,
            use_mirroring=bool(mirror),
            perform_everything_on_device=torch_device.type == "cuda",
            device=torch_device,
            verbose=False,
            verbose_preprocessing=False,
            allow_tqdm=False,
        )
        self.predictor.manual_initialization(
            network, plans_manager, configuration_manager, parameters, self.dataset_json, trainer_name, mirror_axes
        )
        self.trainer_name = trainer_name
        self.configuration = configuration
        self.plans_name = plans_manager.plans_name
        self.folds = [str(f) for f in folds]
        self.mirror = bool(mirror)
        self.mirror_axes = mirror_axes
        self.tile_step_size = float(tile_step_size)
        self.num_classes = int(label_manager.num_segmentation_heads)
        self.is_2d = len(configuration_manager.patch_size) == 2
        self.training_subjects = None if training_subjects is None else frozenset(training_subjects)
        self.training_subjects_known = not unrecorded
        if require_verified:
            problems = [
                f"fold {fold}: {what}"
                for fold, entry in self.training.items()
                for what, bad in (
                    (f"training status is {entry['status']!r}, not 'finished'", entry["status"] != "finished"),
                    ("the checkpoint is not verified against its training record", not entry["checkpoint_verified"]),
                    ("the training subjects are not recorded", fold in unrecorded),
                )
                if bad
            ]
            if problems:
                raise ValueError(f"require_verified: {self.model_dir} is refused ({'; '.join(problems)})")

    def describe(self) -> dict[str, Any]:
        return {
            "model_dir": str(self.model_dir.resolve()),
            "trainer": self.trainer_name,
            "plans": self.plans_name,
            "configuration": self.configuration,
            "folds": self.folds,
            "checkpoints_sha256": dict(self.checkpoints),
            "test_time_mirroring": self.mirror,
            "mirror_axes": None if self.mirror_axes is None else list(self.mirror_axes),
            "tile_step_size": self.tile_step_size,
            "training_subjects_known": self.training_subjects_known,
            "training": {fold: dict(entry) for fold, entry in self.training.items()},
        }

    def _predict(self, data: np.ndarray, spacing_zyx: Sequence[float]) -> np.ndarray:
        _, probabilities = self.predictor.predict_single_npy_array(
            np.ascontiguousarray(data, dtype=np.float32),
            {"spacing": [float(s) for s in spacing_zyx]},
            None,
            None,
            True,
        )
        return np.asarray(probabilities, dtype=np.float32)

    def predict_probabilities(self, image: np.ndarray, spacing_xyz: Sequence[float]) -> np.ndarray:
        """Softmax ``[C, z, y, x]`` of a single-channel volume ``[z, y, x]`` with spacing ``(sx, sy, sz)``."""
        image = np.asarray(image)
        if image.ndim != 3 or len(spacing_xyz) != 3:
            raise ValueError("expected a [z, y, x] volume and spacing (sx, sy, sz); frames use predict_frame_stack")
        return self._predict(image[None], tuple(spacing_xyz)[::-1])

    def predict_frame_stack(self, frames: np.ndarray, spacing_rc: Sequence[float]) -> np.ndarray:
        """Softmax ``[C, N, rows, cols]`` of 2D frames ``[N, rows, cols]`` with pixel size ``(row_mm, col_mm)``.

        Every frame is predicted as its own nnU-Net case, as it was trained
        (:func:`~sonovision.training.nnunet_export.write_frame_case` writes one case per frame). nnU-Net
        crops and z-scores per case, so passing the stack as one case would normalise each frame with the
        whole sweep's statistics. A frame's result therefore never depends on the other frames in the
        call. Requires a model trained with the ``2d`` configuration.
        """
        if not self.is_2d:
            raise ValueError(f"predict_frame_stack needs a 2d model; this one is {self.configuration}")
        frames = np.asarray(frames)
        if frames.ndim != 3 or len(spacing_rc) != 2:
            raise ValueError("expected frames [N, rows, cols] and spacing (row_mm, col_mm)")
        if frames.shape[0] == 0:
            raise ValueError("expected at least one frame")
        spacing_zyx = frame_spacing_xyz(spacing_rc)[::-1]
        return np.concatenate([self._predict(frame[None, None], spacing_zyx) for frame in frames], axis=1)


class NnUNetSegmenter(Segmenter):
    """Volume-route segmenter for a trained 3D nnU-Net model (``seg=nnunet``).

    Post-processing matches :class:`~sonovision.seg.dynunet.DynUNetSegmenter`: ``foreground_threshold``
    labels voxels whose foreground probability exceeds it (``None`` keeps the argmax),
    ``keep_largest_component`` keeps the largest 26-connected foreground component, and
    ``save_probability`` returns the foreground probability for rescoring at other thresholds.
    nnU-Net's own post-processing (determined on its validation folds) is not applied, so every
    segmenter is scored after the same step.
    """

    info = NNUNET_INFO

    def __init__(
        self,
        model_dir: str | Path | None = None,
        folds: Sequence[int | str] = (0,),
        checkpoint: str = "checkpoint_final.pth",
        device: str = "cpu",
        mirror: bool = True,
        tile_step_size: float = 0.5,
        keep_largest_component: bool = True,
        foreground_threshold: float | None = None,
        save_probability: bool = False,
        class_names: Mapping[int, str] | None = None,
        arm: str | None = None,
        require_verified: bool = False,
    ) -> None:
        if model_dir is None:
            raise ValueError("nnU-Net inference needs seg.model_dir: a trained nnUNet_results model folder")
        if foreground_threshold is not None and not (
            np.isfinite(foreground_threshold) and 0 < foreground_threshold < 1
        ):
            raise ValueError("foreground_threshold must be in (0, 1) or null")
        self.model = NnUNetModel(
            model_dir,
            folds=list(folds),
            checkpoint=checkpoint,
            device=device,
            mirror=mirror,
            tile_step_size=tile_step_size,
            arm=arm,
            require_verified=require_verified,
        )
        if self.model.is_2d:
            raise ValueError("seg=nnunet segments volumes with a 3D model; 2D models belong to the frames route")
        if (foreground_threshold is not None or save_probability) and self.model.num_classes != 2:
            raise ValueError("foreground_threshold and save_probability need a binary model")
        names = class_names if class_names is not None else {1: "whole_organ"}
        self.class_names = {int(k): str(v) for k, v in names.items()}
        if len(self.class_names) != self.model.num_classes - 1:
            raise ValueError(
                f"class_names has {len(self.class_names)} classes; the model predicts {self.model.num_classes - 1}"
            )
        self.keep_largest_component = bool(keep_largest_component)
        self.foreground_threshold = None if foreground_threshold is None else float(foreground_threshold)
        self.save_probability = bool(save_probability)

    @property
    def training_subjects(self) -> frozenset[str] | None:
        """Subjects the model is known to have trained on; the evaluation CLI refuses to score them.

        Complete only when ``model.training_subjects_known`` (also written to every result's provenance).
        """
        return self.model.training_subjects

    def _segment(self, volume: Volume, prompts: list[BoxPrompt]) -> SegmentationResult:
        # nnU-Net ignores the direction: inputs must share the training images' world-aligned orientation.
        require_axis_aligned(volume, "the volume to segment")
        probabilities = self.model.predict_probabilities(volume.array, volume.grid.spacing_xyz)
        if probabilities.shape[1:] != volume.array.shape:
            raise RuntimeError(f"nnU-Net returned {probabilities.shape[1:]} for a {volume.array.shape} volume")
        if self.foreground_threshold is None:
            array = probabilities.argmax(axis=0).astype(np.uint8)
        else:
            array = (probabilities[1] > self.foreground_threshold).astype(np.uint8)
        if self.keep_largest_component:
            array = keep_largest_foreground(array)
        provenance = {
            **self.model.describe(),
            "keep_largest_component": self.keep_largest_component,
            "foreground_threshold": self.foreground_threshold,
        }
        extras: dict[str, Any] = {**provenance, "inference": "nnunet_sliding_window", "prompts_used": False}
        if self.save_probability:
            extras["foreground_probability"] = probabilities[1].astype(np.float32)
        return SegmentationResult(
            labels=Volume(
                array,
                volume.grid,
                "label",
                dict(self.class_names),
                {"synthetic": bool(volume.metadata.get("synthetic", False)), **provenance},
            ),
            method=self.info,
            inference_seconds=0.0,
            class_names=dict(self.class_names),
            extras=extras,
        )
