"""The lateral-mirror nnU-Net trainer: depth is never mirrored or rotated upside down."""

import numpy as np
import pytest

pytest.importorskip("nnunetv2")

from sonovision.training import nnunet_trainers


class _Configuration:
    def __init__(self, patch_size):
        self.patch_size = patch_size


def _trainer(patch_size):
    trainer = object.__new__(nnunet_trainers.nnUNetTrainer_250epochs_lateralMirror)
    trainer.configuration_manager = _Configuration(patch_size)
    trainer.print_to_log_file = lambda *args, **kwargs: None
    return trainer


def test_mirroring_is_lateral_only_in_training_and_at_inference():
    trainer = _trainer((160, 128))
    _, dummy_2d, initial_patch, mirror_axes = trainer.configure_rotation_dummyDA_mirroring_and_inital_patch_size()
    # Axis 0 of a 2D patch is rows (depth), axis 1 is columns (lateral).
    assert mirror_axes == (1,) and trainer.inference_allowed_mirroring_axes == (1,)
    assert dummy_2d is False and len(initial_patch) == 2


def test_rotation_is_bounded_to_fifteen_degrees_whatever_the_patch_shape():
    for patch in ((160, 128), (128, 128), (512, 64)):  # nnU-Net's own default for near-square patches is 180 deg
        rotation = _trainer(patch).configure_rotation_dummyDA_mirroring_and_inital_patch_size()[0]
        assert np.rad2deg(rotation[0]) == pytest.approx(-15.0) and np.rad2deg(rotation[1]) == pytest.approx(15.0)
    with pytest.raises(RuntimeError, match="2D frames"):
        _trainer((32, 64, 64)).configure_rotation_dummyDA_mirroring_and_inital_patch_size()


def test_trainer_is_found_by_name():
    name = "nnUNetTrainer_250epochs_lateralMirror"
    assert nnunet_trainers.resolve_trainer_class(name) is nnunet_trainers.nnUNetTrainer_250epochs_lateralMirror
    assert nnunet_trainers.resolve_trainer_class("nnUNetTrainer_250epochs").__name__ == "nnUNetTrainer_250epochs"
