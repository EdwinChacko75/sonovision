"""Frame backbones: every network maps frames to logits on the frame lattice, whatever its input policy."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("monai")

from sonovision.data.datasets.synthetic import SyntheticSweepDataset
from sonovision.seg.frame_model import FrameModelSegmenter
from sonovision.training.frame_seg_module import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    FrameSegmentationModule,
    normalise_frames,
)

DYNUNET = {"backbone": "dynunet2d", "filters": [4, 8, 8], "strides": [1, 2, 2]}
SMP = {"backbone": "smp_unet", "encoder": "resnet18", "normalisation": "imagenet"}
TINY_HIERA = {
    "embed_dim": 8,
    "num_heads": 1,
    "stages": [1, 1, 2, 1],
    "global_att_blocks": [3],  # not a pooling block (blocks 1, 2 and 4 pool)
    "window_pos_embed_bkg_spatial_size": [4, 4],
    "window_spec": [8, 4, 4, 2],
}
SAM2 = {
    "backbone": "sam2_unet",
    "normalisation": "imagenet",
    "input_policy": "pad_square_resize",
    "input_size": 64,
    "backbone_options": {"hiera": TINY_HIERA, "decoder_channels": 8},
}


def _models():
    models = [("dynunet2d", DYNUNET)]
    try:
        import segmentation_models_pytorch  # noqa: F401

        models.append(("smp_unet", SMP))
    except ImportError:
        pass
    import importlib.util

    if importlib.util.find_spec("sam2") is not None:  # found, not imported: importing it initialises Hydra
        models.append(("sam2_unet", SAM2))
    return models


@pytest.mark.parametrize(("name", "model"), _models(), ids=lambda value: value if isinstance(value, str) else "")
@pytest.mark.parametrize("in_channels", [1, 3])
@pytest.mark.parametrize("shape", [(160, 128), (150, 110)])
def test_logits_come_back_on_the_frame_lattice(name, model, in_channels, shape):
    torch.manual_seed(0)
    module = FrameSegmentationModule(shape, (0.6, 0.6), in_channels=in_channels, **model)
    frames = torch.rand((2, in_channels, *shape))
    logits = module.infer_logits(frames)
    assert logits.shape == (2, 2, *shape) and torch.isfinite(logits).all()
    probability = torch.softmax(logits, dim=1)[:, 1]
    assert probability.min() >= 0 and probability.max() <= 1
    torch.testing.assert_close(module.infer_logits(frames), logits, rtol=0, atol=0)  # deterministic in eval mode
    assert module.training  # infer_logits restores the mode
    with pytest.raises(ValueError, match="Expected image"):
        module.infer_logits(torch.rand((2, 2, *shape)))
    # The loss sees the lattice only: gradients flow and the padding is never a target.
    loss = module.compute_loss(module(frames), torch.randint(0, 2, (2, 1, *shape)))
    loss.backward()
    assert torch.isfinite(loss)


@pytest.mark.parametrize(("name", "model"), _models(), ids=lambda value: value if isinstance(value, str) else "")
def test_checkpoint_round_trip_and_2p5d_inference(name, model, tmp_path):
    from lightning.pytorch import Trainer

    torch.manual_seed(1)
    case = SyntheticSweepDataset(
        n_subjects=1,
        base_seed=1,
        phantom={"shape_zyx": (16, 16, 16), "organ_radii_mm": (5, 5, 5)},
        frames={"shape_hw": (18, 14), "spacing_rc": (1, 1), "probe_offset_mm": 2},
        sweeps=[{"n_frames": 4, "extent_mm": 10}, {"n_frames": 3, "extent_mm": 10, "azimuth_deg": 90.0}],
    ).load("synthetic_000001")
    sweep = replace(case.sweep, masks=None, labels=None, metadata={})
    for in_channels in (1, 3):
        module = FrameSegmentationModule((18, 14), (1.0, 1.0), in_channels=in_channels, **model)
        trainer = Trainer(accelerator="cpu", logger=False, enable_checkpointing=False, enable_progress_bar=False)
        trainer.strategy.connect(module)
        checkpoint = tmp_path / f"{name}-{in_channels}.ckpt"
        trainer.save_checkpoint(checkpoint)
        segmenter = FrameModelSegmenter(checkpoint, model={**model, "in_channels": in_channels}, batch_size=3)
        probabilities = segmenter.predict_frames(sweep)
        assert probabilities.shape == sweep.images.shape and segmenter.info.name == module.info.name
        np.testing.assert_array_equal(probabilities, segmenter.predict_frames(sweep))
        if in_channels == 3:
            from sonovision.seg.frame_models.neighbours import stack_neighbours

            stack = torch.from_numpy(stack_neighbours(sweep.images, sweep.sweep_ids).astype(np.float32))
            expected = torch.softmax(module.infer_logits(stack), dim=1)[:, 1].numpy()
            np.testing.assert_allclose(probabilities, expected, rtol=0, atol=1e-5)
            # Neighbours come from the sweep it is given: dropping a frame changes its neighbours' input.
            fewer = segmenter.predict_frames(sweep.subset([0, 2, 3, 4, 5, 6]))
            assert not np.allclose(fewer[0], probabilities[0])
            with pytest.raises(ValueError, match="needs the sweep"):
                segmenter._predict(sweep.images, sweep.spacing_rc)
        with pytest.raises(ValueError, match="C3"):
            segmenter.predict_frames(case.sweep)
        # Withheld frames are not each other's neighbours: a 2.5D model gives no direct 2D score.
        from sonovision.seg.fusion import FrameRouteSegmenter

        masks = FrameRouteSegmenter(segmenter).frame_masks(sweep)
        assert (masks is None) == (in_channels == 3) and segmenter.per_frame == (in_channels == 1)


def test_building_the_sam2_backbone_leaves_no_global_hydra_state():
    import importlib.util

    from hydra.core.global_hydra import GlobalHydra

    if importlib.util.find_spec("sam2") is None:  # found, not imported: importing it initialises Hydra
        pytest.skip("sam2 is not installed")
    # sam2/__init__ initialises Hydra on import; a later initialize_config_dir would then fail.
    GlobalHydra.instance().clear()
    FrameSegmentationModule((64, 64), (1, 1), **SAM2)
    assert not GlobalHydra.instance().is_initialized()
    # Under a SonoVision command Hydra is already initialised and must stay so.
    from hydra import initialize_config_dir

    with initialize_config_dir(version_base="1.3", config_dir=str(Path(__file__).resolve().parents[2] / "configs")):
        FrameSegmentationModule((64, 64), (1, 1), **SAM2)
        assert GlobalHydra.instance().is_initialized()


def test_settings_that_do_not_fit_the_backbone_are_refused():
    with pytest.raises(ValueError, match="backbone must be"):
        FrameSegmentationModule((16, 16), (1, 1), backbone="unet3d")
    with pytest.raises(ValueError, match="three-channel backbone"):
        FrameSegmentationModule((16, 16), (1, 1), normalisation="imagenet", **DYNUNET)
    with pytest.raises(ValueError, match="no pretrained encoder"):
        FrameSegmentationModule((16, 16), (1, 1), encoder_learning_rate=1e-4, **DYNUNET)
    with pytest.raises(ValueError, match="input_size goes with"):
        FrameSegmentationModule((16, 16), (1, 1), input_policy="pad_square_resize", **DYNUNET)
    with pytest.raises(ValueError, match="multiple of 4"):
        FrameSegmentationModule((16, 16), (1, 1), input_policy="pad_square_resize", input_size=30, **DYNUNET)
    with pytest.raises(ValueError, match="filters and strides"):
        FrameSegmentationModule((16, 16), (1, 1), backbone="dynunet2d", encoder="resnet34")
    with pytest.raises(ValueError, match="in_channels"):
        FrameSegmentationModule((16, 16), (1, 1), in_channels=2, **DYNUNET)


def test_imagenet_normalisation_and_parameter_groups():
    frames = torch.rand((2, 3, 8, 8))
    out = normalise_frames(frames, "imagenet")
    for channel in range(3):
        expected = (frames[:, channel] - IMAGENET_MEAN[channel]) / IMAGENET_STD[channel]
        torch.testing.assert_close(out[:, channel], expected)
    with pytest.raises(ValueError, match="three channels"):
        normalise_frames(frames[:, :1], "imagenet")
    pytest.importorskip("segmentation_models_pytorch")
    module = FrameSegmentationModule(
        (32, 32), (1, 1), learning_rate=1e-3, encoder_learning_rate=1e-4, weight_decay=1e-4, **SMP
    )
    optimizer = module.configure_optimizers()
    rates = sorted(group["lr"] for group in optimizer.param_groups)
    assert rates == [1e-4, 1e-3]
    counted = sum(p.numel() for group in optimizer.param_groups for p in group["params"])
    assert counted == sum(p.numel() for p in module.parameters())  # every parameter in exactly one group
    encoder_group = next(group for group in optimizer.param_groups if group["lr"] == 1e-4)
    assert sum(p.numel() for p in encoder_group["params"]) == sum(
        p.numel() for p in module.network.encoder.parameters()
    )
