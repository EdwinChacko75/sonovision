"""Pretrained weights come from local files only, and their provenance travels with the model."""

import socket

import pytest
import torch

from sonovision.seg.frame_models.weights import PretrainedWeights, file_sha256

pytest.importorskip("segmentation_models_pytorch")

from sonovision.seg.frame_model import FrameModelSegmenter
from sonovision.training.frame_seg_module import FrameSegmentationModule

SPEC = {
    "name": "resnet18.test",
    "file": "resnet18-test.pth",
    "source_url": "https://example.invalid/resnet18-test.pth",
    "licence": "BSD-3-Clause (test file)",
    "research_only": True,
    "sha256": None,
}
MODEL = {"backbone": "smp_unet", "encoder": "resnet18", "normalisation": "imagenet", "pretrained_weights": SPEC}


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a network connection was attempted")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def _weights_file(folder):
    import segmentation_models_pytorch as smp

    torch.manual_seed(3)
    encoder = smp.Unet("resnet18", encoder_weights=None).encoder
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(encoder.state_dict(), folder / SPEC["file"])
    return encoder


def test_missing_file_is_a_clear_error_and_nothing_is_downloaded(tmp_path, no_network):
    module = FrameSegmentationModule((32, 32), (1.0, 1.0), **MODEL)
    with pytest.raises(FileNotFoundError, match="never downloaded at run time") as error:
        module.load_pretrained(tmp_path)
    assert SPEC["source_url"] in str(error.value) and SPEC["file"] in str(error.value)
    with pytest.raises(FileNotFoundError, match="weights directory"):
        module.load_pretrained(None)
    assert module.hparams["pretrained_weights"] == SPEC  # still the configuration, not a loaded record
    # Never loaded: the model does not claim the initialisation, and fitting it is refused.
    assert "weights not loaded" in module.info.notes and "initialised from" not in module.info.notes
    with pytest.raises(RuntimeError, match="never loaded"):
        module.on_fit_start()


def test_loaded_weights_and_their_provenance_reach_the_checkpoint_and_metadata(tmp_path, no_network):
    encoder = _weights_file(tmp_path / "weights")
    digest = file_sha256(tmp_path / "weights" / SPEC["file"])
    module = FrameSegmentationModule((32, 32), (1.0, 1.0), **MODEL)
    record = module.load_pretrained(tmp_path / "weights")
    assert record == {**SPEC, "sha256": digest, "loaded": True}
    for name, value in encoder.state_dict().items():
        torch.testing.assert_close(module.network.encoder.state_dict()[name], value, rtol=0, atol=0)
    assert "research use only" in module.info.notes and module.info.name == "frame_resnet18_unet"
    assert "initialised from resnet18.test" in module.info.notes
    module.on_fit_start()  # loaded: nothing to refuse
    from lightning.pytorch import Trainer

    trainer = Trainer(accelerator="cpu", logger=False, enable_checkpointing=False, enable_progress_bar=False)
    trainer.strategy.connect(module)
    checkpoint = tmp_path / "model.ckpt"
    trainer.save_checkpoint(checkpoint)
    # Inference needs no weight file: the checkpoint holds the weights and the record.
    segmenter = FrameModelSegmenter(checkpoint, model=MODEL)
    described = segmenter.describe()
    assert described["pretrained_weights"] == record and described["pretrained_weights"]["research_only"] is True
    assert "research use only" in segmenter.info.notes
    with pytest.raises(ValueError, match="differs from checkpoint"):
        FrameModelSegmenter(checkpoint, model={**MODEL, "pretrained_weights": {**SPEC, "name": "another"}})


def test_pinned_hash_and_provenance_fields_are_checked(tmp_path):
    _weights_file(tmp_path)
    wrong = {**SPEC, "sha256": "0" * 64}
    module = FrameSegmentationModule((32, 32), (1.0, 1.0), **{**MODEL, "pretrained_weights": wrong})
    with pytest.raises(ValueError, match="not the expected file"):
        module.load_pretrained(tmp_path)
    for broken in ({**SPEC, "file": "../x.pth"}, {k: v for k, v in SPEC.items() if k != "licence"}, {**SPEC, "x": 1}):
        with pytest.raises(ValueError):
            PretrainedWeights.from_config(broken)
    with pytest.raises(ValueError, match="no pretrained encoder"):
        FrameSegmentationModule((32, 32), (1.0, 1.0), pretrained_weights=SPEC)
