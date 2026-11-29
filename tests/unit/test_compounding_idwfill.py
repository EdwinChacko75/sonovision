"""Compounding with IDW backfill: observed voxels unchanged, unobserved voxels take the IDW estimate."""

from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from scipy.spatial import cKDTree

from sonovision.data.types import Sweep, VolumeGrid
from sonovision.recon.compounding import CompoundingReconstructor
from sonovision.recon.compounding_idwfill import BackfilledCompoundingReconstructor
from sonovision.recon.idw import predict, training_points

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def _two_planes(gap_mm: float = 10.0) -> Sweep:
    rng = np.random.default_rng(0)
    images = rng.uniform(0.1, 0.9, size=(2, 8, 8)).astype(np.float32)
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    poses[1, 2, 3] = gap_mm
    return Sweep(images, poses, (1.0, 1.0), "planes", pose_source="simulated")


def test_observed_voxels_equal_compounding_and_holes_take_the_idw_estimate():
    sweep = _two_planes()
    plain = CompoundingReconstructor().fit(sweep)
    hybrid = BackfilledCompoundingReconstructor().fit(sweep, plain.volume.grid)
    observed = plain.extras["filled_coverage_mask"]
    assert observed.any() and not observed.all()
    np.testing.assert_array_equal(hybrid.volume.array[observed], plain.volume.array[observed])
    assert (plain.volume.array[~observed] == 0).all()

    train_xyz, train_val = training_points(sweep)
    centres = plain.volume.grid.voxel_centers_world().reshape(-1, 3)[~observed.reshape(-1)]
    expected = np.clip(predict(cKDTree(train_xyz), train_val, centres, 4, 4)[0], 0, 1).astype(np.float32)
    np.testing.assert_allclose(hybrid.volume.array[~observed], expected, atol=1e-6)
    assert (hybrid.volume.array[~observed] > 0).all()

    np.testing.assert_array_equal(hybrid.extras["idw_filled_mask"], ~observed)
    assert hybrid.extras["idw_filled_fraction"] == pytest.approx(float((~observed).mean()))
    assert hybrid.extras["idw_training_points"] == 2 * 8 * 8
    assert hybrid.extras["idw_backfill_seconds"] >= 0
    assert hybrid.extras["coverage_fraction"] == plain.extras["coverage_fraction"]
    backfill = {"idw_k": 4, "idw_filled_fraction": hybrid.extras["idw_filled_fraction"]}
    assert hybrid.volume.metadata["idw_backfill"] == backfill
    assert hybrid.method.name == "compounding_idwfill"
    assert hybrid.plane_renderer is None
    assert hybrid.fit_seconds > 0


def test_fully_observed_grid_is_bit_identical_to_compounding():
    image = np.arange(12, dtype=np.float32).reshape(3, 4) / 12
    sweep = Sweep(image[None], np.eye(4)[None], (1.0, 1.0), "plane", pose_source="simulated")
    grid = VolumeGrid((1, 3, 4), (1, 1, 1))
    plain = CompoundingReconstructor(method="nearest", hole_fill_radius_vox=0).fit(sweep, grid)
    hybrid = BackfilledCompoundingReconstructor(method="nearest", hole_fill_radius_vox=0).fit(sweep, grid)
    np.testing.assert_array_equal(hybrid.volume.array, plain.volume.array)
    assert hybrid.extras["idw_filled_fraction"] == 0.0
    assert not hybrid.extras["idw_filled_mask"].any()
    assert hybrid.extras["idw_training_points"] == 0


def test_cache_key_carries_k_but_not_the_thread_count():
    plain = CompoundingReconstructor().cache_params()
    a = BackfilledCompoundingReconstructor(idw_k=4, idw_workers=4).cache_params()
    b = BackfilledCompoundingReconstructor(idw_k=4, idw_workers=-1).cache_params()
    c = BackfilledCompoundingReconstructor(idw_k=8).cache_params()
    assert a == b == {**plain, "idw_k": 4}
    assert c != a and "idw_workers" not in a


@pytest.mark.parametrize("kwargs", [{"idw_k": 0}, {"idw_k": True}, {"idw_workers": 0}, {"idw_workers": -2}])
def test_invalid_idw_parameters_are_rejected(kwargs):
    with pytest.raises(ValueError):
        BackfilledCompoundingReconstructor(**kwargs)


def test_k_larger_than_the_training_set_is_rejected_at_fit():
    with pytest.raises(ValueError, match="exceeds"):
        BackfilledCompoundingReconstructor(idw_k=1000).fit(_two_planes())


def test_k_check_runs_even_when_nothing_needs_backfilling():
    """A config that cannot backfill must fail on every sweep, not only on the first with a gap."""
    image = np.arange(12, dtype=np.float32).reshape(3, 4) / 12
    sweep = Sweep(image[None], np.eye(4)[None], (1.0, 1.0), "plane", pose_source="simulated")
    grid = VolumeGrid((1, 3, 4), (1, 1, 1))
    assert (
        BackfilledCompoundingReconstructor(method="nearest", hole_fill_radius_vox=0)
        .fit(sweep, grid)
        .extras["idw_filled_fraction"]
        == 0.0
    )
    with pytest.raises(ValueError, match="exceeds the 12 training points"):
        BackfilledCompoundingReconstructor(method="nearest", hole_fill_radius_vox=0, idw_k=13).fit(sweep, grid)


def test_idw_reconstructor_and_hybrid_share_the_workers_rule():
    from sonovision.recon.idw import IDWReconstructor

    for bad in (0, -2, True, 1.5):
        with pytest.raises(ValueError, match="positive integer or -1"):
            IDWReconstructor(workers=bad)
        with pytest.raises(ValueError, match="positive integer or -1"):
            BackfilledCompoundingReconstructor(idw_workers=bad)
    assert IDWReconstructor(workers=-1).workers == BackfilledCompoundingReconstructor(idw_workers=-1).idw_workers == -1


def test_config_builds_the_hybrid_with_the_compounding_defaults():
    with initialize_config_dir(config_dir=str(CONFIGS), version_base=None):
        cfg = compose(config_name="config", overrides=["recon=compounding_idwfill"])
    model = instantiate(cfg.recon)
    assert isinstance(model, BackfilledCompoundingReconstructor)
    plain = CompoundingReconstructor()
    assert model.cache_params() == {**plain.cache_params(), "idw_k": 4}
    assert model.idw_workers == 4
