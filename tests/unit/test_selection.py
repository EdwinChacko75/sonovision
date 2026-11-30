"""Validation-based selection: tie band, the later checkpoint and the simpler model on ties, rank correlation."""

import pytest

from sonovision.eval.selection import choose_candidate, choose_checkpoint, spearman, tie_band


def test_tie_band_is_twice_the_seed_sd_with_a_floor():
    band = tie_band([0.690, 0.750, 0.699])  # the parity run's three seeds
    assert band["seed_sd"] == pytest.approx(0.0323, abs=5e-4) and band["band"] == pytest.approx(0.0646, abs=1e-3)
    assert tie_band([0.80, 0.81])["band"] == 0.025  # the floor
    with pytest.raises(ValueError):
        tie_band([0.8])


def test_checkpoint_ties_go_to_the_later_one():
    scores = {"e004": 0.82, "e019": 0.81, "last": 0.75, "e001": 0.70}
    order = {"e001": 1, "e004": 4, "e019": 19, "last": 39}
    assert choose_checkpoint(scores, order, 0.02) == {
        "chosen": "e019",
        "best": "e004",
        "tied": ["e004", "e019"],
        "band": 0.02,
    }
    assert choose_checkpoint(scores, order, 0.0)["chosen"] == "e004"
    assert choose_checkpoint(scores, order, 0.08)["chosen"] == "last"  # a wide band reaches the last checkpoint
    with pytest.raises(ValueError):
        choose_checkpoint(scores, {"e004": 4}, 0.02)
    with pytest.raises(ValueError):
        choose_checkpoint({}, {}, 0.02)


def test_candidate_ties_go_to_the_simpler_model():
    order = ["nnunet2d", "resnet34unet", "sam2unet"]
    scores = {"nnunet2d": 0.80, "resnet34unet": 0.83, "sam2unet": 0.84}
    assert choose_candidate(scores, order, 0.064)["chosen"] == "nnunet2d"
    assert choose_candidate(scores, order, 0.02)["chosen"] == "resnet34unet"
    assert choose_candidate(scores, order, 0.0) == {
        "chosen": "sam2unet",
        "best": "sam2unet",
        "tied": ["sam2unet"],
        "band": 0.0,
    }
    with pytest.raises(ValueError):
        choose_candidate({"other": 0.9}, order, 0.02)


def test_spearman_ranks_with_ties_and_declares_too_little_data():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 2, 2, 4], [1, 3, 2, 4]) == pytest.approx(0.9486833, abs=1e-6)
    assert spearman([1, 2], [2, 1]) is None and spearman([1, 1, 1], [1, 2, 3]) is None
    with pytest.raises(ValueError):
        spearman([1, 2, 3], [1, 2])
