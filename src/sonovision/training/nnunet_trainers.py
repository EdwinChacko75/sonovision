"""SonoVision's nnU-Net trainer variants (importing this module requires the optional ``nnunetv2``).

nnU-Net's own CLI only finds trainers inside its package tree. ``sonovision-nnunet train`` and
:class:`sonovision.seg.nnunet.NnUNetModel` resolve names here first (:func:`resolve_trainer_class`), then
in nnU-Net's tree, so nothing is copied into site-packages. 3D models use nnU-Net's built-in
``nnUNetTrainer_250epochs``.
"""

from __future__ import annotations

import numpy as np
import torch
from nnunetv2.training.data_augmentation.compute_initial_patch_size import get_patch_size
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

#: Rotation range of the lateral-mirror trainer: nnU-Net's own range for elongated 2D patches. Its
#: default for near-square 2D patches is +-180 deg, and a 180 deg rotation flips depth, which mirroring
#: along the lateral axis only is meant to prevent.
LATERAL_ROTATION_RAD = (-15.0 / 360 * 2.0 * np.pi, 15.0 / 360 * 2.0 * np.pi)


class nnUNetTrainer_250epochs_lateralMirror(nnUNetTrainer):  # noqa: N801 - nnU-Net's naming convention
    """250 epochs on 2D ultrasound frames ``[rows=depth, cols=lateral]`` that are never flipped in depth.

    Attenuation and shadowing are ordered along depth, so training mirrors only the lateral (column)
    axis and inference mirrors only that axis too (``inference_allowed_mirroring_axes = (1,)``, saved in
    every checkpoint). Rotations are limited to +-15 deg. Scaling, intensity and other augmentation stay
    nnU-Net's defaults.
    """

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),  # noqa: B008 - nnU-Net's signature
    ) -> None:
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 250

    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        patch_size = tuple(self.configuration_manager.patch_size)
        if len(patch_size) != 2:
            raise RuntimeError(f"{type(self).__name__} is for 2D frames; got a {len(patch_size)}D patch {patch_size}")
        rotation = LATERAL_ROTATION_RAD
        initial_patch_size = get_patch_size(patch_size, rotation, rotation, rotation, (0.85, 1.25))
        mirror_axes = (1,)
        self.print_to_log_file(f"lateral-only mirroring {mirror_axes}, rotation +-15 deg")
        self.inference_allowed_mirroring_axes = mirror_axes
        return rotation, False, initial_patch_size, mirror_axes


TRAINERS: dict[str, type[nnUNetTrainer]] = {cls.__name__: cls for cls in (nnUNetTrainer_250epochs_lateralMirror,)}


def resolve_trainer_class(name: str) -> type[nnUNetTrainer]:
    """A trainer class by name: SonoVision's variants first, then nnU-Net's package tree."""
    if name in TRAINERS:
        return TRAINERS[name]
    from nnunetv2.utilities.find_objects import recursive_find_trainer_class_by_name

    return recursive_find_trainer_class_by_name(name)
