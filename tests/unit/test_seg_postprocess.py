"""The shared largest-component step every whole-organ segmenter is scored after (audit F-02)."""

import numpy as np
import pytest
from omegaconf import OmegaConf

from sonovision.seg.postprocess import keep_largest_foreground, largest_component


def test_largest_foreground_component_drops_islands_and_keeps_class_ids():
    labels = np.zeros((6, 6, 6), np.uint8)
    labels[0:3, 0:3, 0:3] = 1
    labels[1, 1, 1] = 2  # a second class inside the organ stays
    labels[5, 5, 5] = 1  # a detached island goes
    kept = keep_largest_foreground(labels)
    assert kept.dtype == labels.dtype
    assert kept[5, 5, 5] == 0 and kept[1, 1, 1] == 2 and (kept[0:3, 0:3, 0:3] > 0).all()
    assert int((kept > 0).sum()) == 27


def test_components_join_through_corners_and_empty_masks_pass_through():
    labels = np.zeros((4, 4, 4), np.uint8)
    labels[0, 0, 0] = labels[1, 1, 1] = 1  # 26-connected through a corner, as MedSAM2's getLargestCC
    labels[3, 3, 3] = 1
    labels[3, 3, 2] = 1
    kept = keep_largest_foreground(labels)
    assert kept[0, 0, 0] == kept[1, 1, 1] == 1 or kept[3, 3, 3] == kept[3, 3, 2] == 1
    assert int(kept.sum()) == 2
    empty = np.zeros((3, 3, 3), np.uint8)
    assert not keep_largest_foreground(empty).any()
    assert largest_component(empty).dtype == bool and not largest_component(empty).any()


def test_medsam2_uses_the_shared_step():
    pytest.importorskip("torch")
    from sonovision.seg import medsam2

    assert medsam2.largest_component is largest_component


@pytest.mark.parametrize(
    ("config", "expected"), [("dynunet_kidney", True), ("dynunet_tiny", True), ("dynunet_bone", False)]
)
def test_kidney_configs_keep_the_largest_component_and_the_bone_config_does_not(config, expected):
    # The merged UltraBones bone model holds several separate bones, so one component would drop real bone.
    assert OmegaConf.load(f"configs/seg/{config}.yaml").keep_largest_component is expected
