import numpy as np
import pytest
from hydra.utils import instantiate
from omegaconf import OmegaConf

from sonovision.data.types import Volume, VolumeGrid
from sonovision.seg.threshold import ThresholdSegmenter


def volume(array):
    return Volume(np.asarray(array, np.float32), VolumeGrid(array.shape, (0.5, 1.0, 2.0)))


@pytest.mark.parametrize("constant", [0.0, 0.4, 1.0])
def test_constant_otsu_is_explicit_empty(constant):
    result = ThresholdSegmenter().segment(volume(np.full((5, 6, 7), constant)))
    assert not result.labels.array.any()
    assert result.extras["constant_input"]


def test_fixed_threshold_components_and_holes():
    arr = np.zeros((10, 10, 10))
    arr[2:6, 2:6, 2:6] = 0.8
    arr[3, 3, 3] = 0.0
    arr[8, 8, 8] = 1.0
    result = ThresholdSegmenter(0.5, 0, 2).segment(volume(arr))
    assert result.labels.array.sum() == 64
    assert result.labels.grid.same_geometry(volume(arr).grid)


def test_hydra_threshold_instantiation():
    segmenter = instantiate(OmegaConf.load("configs/seg/threshold.yaml"))
    assert isinstance(segmenter, ThresholdSegmenter)


@pytest.mark.parametrize("kwargs", [{"threshold": "auto"}, {"threshold": float("nan")}, {"class_names": {2: "vessel"}}])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        ThresholdSegmenter(**kwargs)
