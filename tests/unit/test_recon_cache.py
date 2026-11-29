"""Reconstruction cache: exact keys, lossless round trips, and every failure degrading to a recompute."""

import json
import logging
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sonovision.data.io import load_sweep, save_sweep
from sonovision.data.types import Sweep
from sonovision.recon import digest, studio
from sonovision.recon.base import ReconstructionResult
from sonovision.recon.cache import (
    CACHE_SCHEMA_VERSION,
    CacheError,
    ReconstructionCache,
    cache_key,
    reconstruct,
    sweep_channel,
)
from sonovision.recon.compounding import CompoundingReconstructor
from sonovision.recon.fourier_mlp import FourierMLPReconstructor
from sonovision.recon.idw import IDWReconstructor

COARSE = {"grid_spacing_xyz": (3.2, 3.2, 3.2), "grid_margin_mm": 1.0}


def _sweep(tiny_case):
    return replace(tiny_case.sweep, masks=None, labels=None, metadata={"dataset": "tiny", "synthetic": True})


def _recon(**overrides):
    params = {"method": "distance_weighted", "kernel_radius_mm": 2.4, **COARSE, **overrides}
    return CompoundingReconstructor(**params)


def _entry_files(cache):
    return sorted(p for p in cache.directory.rglob("*") if p.is_file())


class RecordingCompounding(CompoundingReconstructor):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.fits = 0

    def _fit(self, sweep, grid):
        self.fits += 1
        return super()._fit(sweep, grid)


def test_key_changes_with_params_revision_frames_subject_context_and_grid(tiny_case, monkeypatch):
    sweep = _sweep(tiny_case)
    base = cache_key(_recon(), sweep)
    assert base is not None and len(base.key) == 64
    assert cache_key(_recon(), sweep).key == base.key  # deterministic across instances
    assert cache_key(_recon(kernel_radius_mm=2.5), sweep).key != base.key
    assert cache_key(_recon(chunk_size=7), sweep).key != base.key
    assert cache_key(_recon(grid_margin_mm=2.0), sweep).key != base.key
    assert cache_key(_recon(grid_spacing_cap_mm=0.5), sweep).key != base.key  # changes default_grid
    images = sweep.images.copy()
    images[0, 0, 0] = 1.0 - images[0, 0, 0]
    assert cache_key(_recon(), replace(sweep, images=images)).key != base.key
    order = list(range(len(sweep)))[::-1]
    assert cache_key(_recon(), sweep.subset(order)).key != base.key
    assert cache_key(_recon(), sweep.subset(order[:5])).key != base.key
    assert cache_key(_recon(), replace(sweep, subject_id="other")).key != base.key
    assert cache_key(_recon(), replace(sweep, metadata={"dataset": "tiny", "synthetic": False})).key != base.key
    grid = _recon().default_grid(sweep)
    assert cache_key(_recon(), sweep, grid).key != base.key
    assert cache_key(_recon(), sweep, grid).payload["grid"] == grid.to_dict()
    # Metadata that does not change the output is not part of the key.
    assert cache_key(_recon(), replace(sweep, metadata={**sweep.metadata, "rigid_atol": 1e-3})).key == base.key
    monkeypatch.setattr(CompoundingReconstructor, "CACHE_REVISION", CompoundingReconstructor.CACHE_REVISION + 1)
    assert cache_key(_recon(), sweep).key != base.key


def test_renderer_methods_are_not_cached(tiny_case, tmp_path):
    sweep = _sweep(tiny_case)
    cache = ReconstructionCache(tmp_path / "cache")
    for recon in (IDWReconstructor(**COARSE), FourierMLPReconstructor(steps=3, device="cpu", **COARSE)):
        assert recon.cache_params() is None
        assert cache_key(recon, sweep) is None
        result, record = reconstruct(recon, sweep, cache=cache)
        assert record is None and result.render_mode == "model"
    assert _entry_files(cache) == []


def test_round_trip_is_bit_exact(tiny_case, tmp_path):
    sweep = _sweep(tiny_case)
    cache = ReconstructionCache(tmp_path / "cache", provenance={"experiment_name": "unit", "run_dir": "r1"})
    first_recon = RecordingCompounding(**COARSE)
    first, written = reconstruct(first_recon, sweep, cache=cache)
    assert first_recon.fits == 1 and written is not None and written.hit is False
    assert written.created_by == {"experiment_name": "unit", "run_dir": "r1"}
    files = _entry_files(cache)
    assert [p.name for p in files] == [f"tiny__{written.key[:16]}.npz", f"tiny__{written.key[:16]}.npz.json"]
    assert not any(p.suffix == ".tmp" for p in files)
    second_recon = RecordingCompounding(**COARSE)
    second, read = reconstruct(second_recon, sweep, cache=cache)
    assert second_recon.fits == 0 and read is not None and read.hit is True
    assert read.key == written.key and read.path == written.path and read.created_at == written.created_at
    assert second.render_mode == "volume"
    assert second.fit_seconds == first.fit_seconds
    assert second.pose_source == first.pose_source
    assert second.method == first.method
    assert second.volume.grid.same_geometry(first.volume.grid)
    assert second.volume.array.dtype == first.volume.array.dtype
    assert np.array_equal(second.volume.array, first.volume.array)
    assert second.volume.metadata == first.volume.metadata
    assert np.array_equal(second.poses, first.poses)
    assert set(second.extras) == set(first.extras)
    for name, value in first.extras.items():
        if isinstance(value, np.ndarray):
            assert second.extras[name].dtype == value.dtype
            assert np.array_equal(second.extras[name], value)
        else:
            assert second.extras[name] == value
    pose = tiny_case.sweep.poses[3]
    rendered = second.render_plane(pose, sweep.frame_shape_hw, sweep.spacing_rc)
    assert np.array_equal(rendered, first.render_plane(pose, sweep.frame_shape_hw, sweep.spacing_rc))
    sidecar = json.loads(files[1].read_text())
    assert sidecar["schema_version"] == CACHE_SCHEMA_VERSION
    assert sidecar["key_payload"]["params"] == first_recon.cache_params()
    assert sidecar["created_by"] == {"experiment_name": "unit", "run_dir": "r1"}


def test_modes_read_only_write_only_off(tiny_case, tmp_path):
    sweep = _sweep(tiny_case)
    directory = tmp_path / "cache"
    assert ReconstructionCache.from_config({"reconstructions": "off", "dir": str(directory)}) is None
    assert ReconstructionCache.from_config(None) is None
    with pytest.raises(ValueError, match=r"cache\.reconstructions"):
        ReconstructionCache.from_config({"reconstructions": "sometimes", "dir": str(directory)})
    read_only = ReconstructionCache.from_config({"reconstructions": "read_only", "dir": str(directory)})
    assert read_only is not None and read_only.mode == "read_only"
    recon = RecordingCompounding(**COARSE)
    _, record = reconstruct(recon, sweep, cache=read_only)
    assert recon.fits == 1 and record is not None and record.hit is False and record.created_at is None
    assert _entry_files(read_only) == []
    write_only = ReconstructionCache(directory, "write_only")
    _, written = reconstruct(recon, sweep, cache=write_only)
    assert recon.fits == 2 and written is not None and written.hit is False
    assert len(_entry_files(write_only)) == 2
    _, rewritten = reconstruct(recon, sweep, cache=write_only)
    assert recon.fits == 3 and rewritten is not None and rewritten.hit is False
    assert rewritten.created_at != written.created_at
    _, hit = reconstruct(recon, sweep, cache=read_only)
    assert recon.fits == 3 and hit is not None and hit.hit is True
    assert read_only.describe() == {"dir": str(directory), "mode": "read_only", "schema_version": CACHE_SCHEMA_VERSION}


@pytest.mark.parametrize(
    "damage",
    [
        "truncate_npz",
        "corrupt_middle",
        "foreign_key",
        "wrong_schema",
        "orphan_sidecar",
        "bad_json",
        "method_null",
        "extras_list",
    ],
)
def test_corrupt_truncated_or_foreign_entries_are_recomputed(tiny_case, tmp_path, caplog, damage):
    sweep = _sweep(tiny_case)
    cache = ReconstructionCache(tmp_path / "cache")
    recon = RecordingCompounding(**COARSE)
    _, written = reconstruct(recon, sweep, cache=cache)
    assert written is not None
    npz, sidecar = _entry_files(cache)
    if damage == "truncate_npz":
        npz.write_bytes(npz.read_bytes()[:100])
    elif damage == "corrupt_middle":  # intact zip directory, damaged deflate stream (zlib/CRC errors, not BadZipFile)
        data = npz.read_bytes()
        middle = len(data) // 2
        npz.write_bytes(data[:middle] + bytes(64) + data[middle + 64 :])
    elif damage == "foreign_key":
        record = json.loads(sidecar.read_text())
        record["key"] = "0" * 64
        sidecar.write_text(json.dumps(record))
    elif damage == "wrong_schema":
        record = json.loads(sidecar.read_text())
        record["schema_version"] = CACHE_SCHEMA_VERSION + 1
        sidecar.write_text(json.dumps(record))
    elif damage == "orphan_sidecar":
        npz.unlink()
    elif damage == "bad_json":
        sidecar.write_text("{not json")
    elif damage == "method_null":  # a sidecar whose fields have the wrong shape is a miss, never a crash
        record = json.loads(sidecar.read_text())
        record["method"] = None
        sidecar.write_text(json.dumps(record))
    elif damage == "extras_list":
        record = json.loads(sidecar.read_text())
        record["array_extras"] = [1, 2]
        sidecar.write_text(json.dumps(record))
    with caplog.at_level(logging.WARNING, logger="sonovision.recon.cache"):
        result, record = reconstruct(recon, sweep, cache=cache)
    assert recon.fits == 2 and record is not None and record.hit is False
    if damage != "orphan_sidecar":
        assert "ignoring unusable reconstruction cache entry" in caplog.text
    # The damaged entry was replaced and is usable again.
    _, again = reconstruct(recon, sweep, cache=cache)
    assert recon.fits == 2 and again is not None and again.hit is True
    assert np.array_equal(result.volume.array, reconstruct(recon, sweep, cache=cache)[0].volume.array)


def test_stale_entry_with_different_grid_is_rejected(tiny_case, tmp_path, caplog):
    sweep = _sweep(tiny_case)
    cache = ReconstructionCache(tmp_path / "cache")
    recon = RecordingCompounding(**COARSE)
    reconstruct(recon, sweep, cache=cache)
    _, sidecar = _entry_files(cache)
    record = json.loads(sidecar.read_text())
    record["grid"]["origin_xyz"][0] += 0.5
    sidecar.write_text(json.dumps(record))
    with caplog.at_level(logging.WARNING, logger="sonovision.recon.cache"):
        _, result = reconstruct(recon, sweep, cache=cache)
    assert recon.fits == 2 and result is not None and result.hit is False
    assert "grid geometry" in caplog.text


def test_store_is_atomic_and_leaves_no_tmp(tiny_case, tmp_path, monkeypatch, caplog):
    sweep = _sweep(tiny_case)
    cache = ReconstructionCache(tmp_path / "cache")
    recon = _recon()

    def explode(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("sonovision.recon.cache.np.savez_compressed", explode)
    with caplog.at_level(logging.WARNING, logger="sonovision.recon.cache"):
        result, record = reconstruct(recon, sweep, cache=cache)
    assert result.volume.array.shape == recon.default_grid(sweep).shape_zyx
    assert record is not None and record.hit is False and record.created_by == {"error": "disk full"}
    assert "could not write reconstruction cache entry" in caplog.text
    assert _entry_files(cache) == []


class ModelRendered(RecordingCompounding):
    """A cacheable method whose result carries a plane renderer (like a checkpoint-rendered neural method)."""

    def cache_params(self):
        return {**super().cache_params(), "checkpoint_sha256": "abc"}

    def _fit(self, sweep, grid):
        result = super()._fit(sweep, grid)
        return replace(
            result,
            plane_renderer=lambda pose, shape, spacing: replace(result, plane_renderer=None).render_plane(
                pose, shape, spacing
            ),
            extras={**result.extras, "checkpoint_sha256": "abc"},
        )


def test_model_rendered_entries_serve_volume_only_consumers(tiny_case, tmp_path, caplog):
    sweep = _sweep(tiny_case)
    cache = ReconstructionCache(tmp_path / "cache")
    recon = ModelRendered(**COARSE)
    first, written = reconstruct(recon, sweep, cache=cache)
    assert recon.fits == 1 and first.render_mode == "model"
    assert written is not None and written.hit is False and written.render_mode == "model"
    _, sidecar = _entry_files(cache)
    assert json.loads(sidecar.read_text())["render_mode"] == "model"
    # An evaluation (volume_only=False) never takes a volume-only entry: it renders from the model again,
    # and does not rewrite the entry it skipped.
    with caplog.at_level(logging.INFO, logger="sonovision.recon.cache"):
        again, skipped = reconstruct(recon, sweep, cache=cache)
    assert recon.fits == 2 and again.render_mode == "model"
    assert skipped is not None and skipped.hit is False and skipped.render_mode == "model"
    assert "holds only the exported volume" in caplog.text
    assert json.loads(sidecar.read_text())["created_at"] == written.created_at
    # A volume consumer (training) gets the stored volume without a refit.
    volume, served = reconstruct(recon, sweep, cache=cache, volume_only=True)
    assert recon.fits == 2 and served is not None and served.hit is True and served.render_mode == "model"
    assert volume.render_mode == "volume"
    assert np.array_equal(volume.volume.array, first.volume.array)
    assert volume.extras["checkpoint_sha256"] == "abc"
    # Compounding entries reproduce the whole result and are served either way.
    plain_recon = RecordingCompounding(**COARSE)
    reconstruct(plain_recon, sweep, cache=cache)
    _, record = reconstruct(plain_recon, sweep, cache=cache)
    assert plain_recon.fits == 1 and record is not None and record.hit is True and record.render_mode == "volume"


def test_store_refuses_callable_and_object_extras(tiny_case, tmp_path, caplog):
    sweep = _sweep(tiny_case)
    cache = ReconstructionCache(tmp_path / "cache")
    recon = _recon()
    key = cache_key(recon, sweep)
    assert key is not None
    result = recon.fit(sweep)
    with_callable = replace(result, extras={**result.extras, "nearest_distance_mm": lambda p: 0.0})
    with pytest.raises(CacheError, match="cannot be cached"):
        cache.store(recon, sweep, key, with_callable)
    with_objects = replace(result, extras={**result.extras, "labels": np.array(["a", None], dtype=object)})
    with pytest.raises(CacheError, match="losslessly"):  # savez would pickle it; allow_pickle=False never reads it
        cache.store(recon, sweep, key, with_objects)
    assert _entry_files(cache) == []

    class ObjectExtras(RecordingCompounding):
        def _fit(self, sweep, grid):
            fitted = super()._fit(sweep, grid)
            return replace(fitted, extras={**fitted.extras, "labels": np.array([None], dtype=object)})

    uncacheable = ObjectExtras(**COARSE)
    with caplog.at_level(logging.WARNING, logger="sonovision.recon.cache"):
        fitted, record = reconstruct(uncacheable, sweep, cache=cache)
    assert uncacheable.fits == 1 and fitted.extras["labels"].dtype == object
    assert record is not None and record.hit is False and "losslessly" in record.created_by["error"]
    assert "could not write reconstruction cache entry" in caplog.text and _entry_files(cache) == []


def test_tuple_extras_round_trip_as_lists(tiny_case, tmp_path):
    sweep = _sweep(tiny_case)
    cache = ReconstructionCache(tmp_path / "cache")

    class TupleExtras(RecordingCompounding):
        def _fit(self, sweep, grid):
            fitted = super()._fit(sweep, grid)
            return replace(fitted, extras={**fitted.extras, "shape_hw": tuple(sweep.frame_shape_hw)})

    recon = TupleExtras(**COARSE)
    first, written = reconstruct(recon, sweep, cache=cache)
    assert written is not None and written.hit is False and first.extras["shape_hw"] == tuple(sweep.frame_shape_hw)
    again, hit = reconstruct(recon, sweep, cache=cache)
    assert recon.fits == 1 and hit is not None and hit.hit is True
    assert again.extras["shape_hw"] == list(sweep.frame_shape_hw)


def test_unsafe_subject_and_method_names_become_portable_file_names(tiny_case, tmp_path):
    sweep = replace(_sweep(tiny_case), subject_id="site/001:left kidney")
    cache = ReconstructionCache(tmp_path / "cache")
    recon = RecordingCompounding(**COARSE)
    key = cache_key(recon, sweep)
    assert key is not None
    path = cache.entry_path(recon, replace(sweep, subject_id="../escape"), key)
    assert path.parent == cache.directory / recon.info.name and path.name == f"escape__{key.key[:16]}.npz"
    assert cache.entry_path(recon, replace(sweep, subject_id="///"), key).name == f"entry__{key.key[:16]}.npz"
    first, written = reconstruct(recon, sweep, cache=cache)
    assert written is not None and written.hit is False
    assert sorted(p.name for p in _entry_files(cache))[0] == f"site_001_left_kidney__{key.key[:16]}.npz"
    again, hit = reconstruct(recon, sweep, cache=cache)
    assert recon.fits == 1 and hit is not None and hit.hit is True
    assert np.array_equal(first.volume.array, again.volume.array)


def test_key_and_write_failures_fall_back_to_a_plain_fit(tiny_case, tmp_path, caplog):
    sweep = _sweep(tiny_case)

    class BadParams(RecordingCompounding):
        def cache_params(self):
            return {"threshold": float("inf")}  # not strict JSON: the key cannot be built

    recon = BadParams(**COARSE)
    cache = ReconstructionCache(tmp_path / "cache")
    with caplog.at_level(logging.WARNING, logger="sonovision.recon.cache"):
        result, record = reconstruct(recon, sweep, cache=cache)
    assert recon.fits == 1 and record is None and result.volume.array.size > 0
    assert "reconstruction cache skipped" in caplog.text and _entry_files(cache) == []

    recon = RecordingCompounding(**COARSE)
    unserialisable = ReconstructionCache(tmp_path / "cache", provenance={"run_dir": tmp_path})  # Path is not JSON
    with caplog.at_level(logging.WARNING, logger="sonovision.recon.cache"):
        result, record = reconstruct(recon, sweep, cache=unserialisable)
    assert recon.fits == 1 and record is not None and record.hit is False and "error" in record.created_by
    assert "could not write reconstruction cache entry" in caplog.text and _entry_files(unserialisable) == []


def test_file_sha256_is_memoised_until_the_file_changes(tmp_path, monkeypatch):
    path = tmp_path / "model.ckpt"
    path.write_bytes(b"first")
    reads = []
    real = digest.hashlib.file_digest
    monkeypatch.setattr(digest.hashlib, "file_digest", lambda stream, name: reads.append(1) or real(stream, name))
    first = digest.file_sha256(path)
    assert digest.file_sha256(str(path)) == first and len(reads) == 1
    path.write_bytes(b"second!")  # a different size is enough
    second = digest.file_sha256(path)
    assert second != first and len(reads) == 2
    path.write_bytes(b"third!!")  # same size: the mtime must move (set explicitly, timestamps are coarse)
    os.utime(path, ns=(path.stat().st_mtime_ns + 1_000_000_000,) * 2)
    assert digest.file_sha256(path) not in {first, second} and len(reads) == 3


def test_sweep_digest_relocated_unchanged_and_stable_through_save_load(tiny_case, tmp_path):
    assert studio.sweep_digest is digest.sweep_digest
    sweep = _sweep(tiny_case)
    save_sweep(sweep, tmp_path / "sweep.npz")
    assert digest.sweep_digest(load_sweep(tmp_path / "sweep.npz")) == digest.sweep_digest(sweep)
    assert digest.sweep_digest(replace(sweep, metadata={})) == digest.sweep_digest(sweep)


def test_result_dataclass_replace_keeps_cache_contract(tiny_case):
    # Guard: ReconstructionResult stays a plain dataclass whose fields the cache enumerates explicitly.
    fields = {f for f in ReconstructionResult.__dataclass_fields__}
    assert fields == {"volume", "method", "fit_seconds", "poses", "pose_source", "plane_renderer", "extras"}


#: Key of a fixed intensity sweep under schema 1 / compounding revision 1, computed before channel
#: scoping existed. It must never change: the cached TRUSTED volumes are addressed by keys like it.
GOLDEN_INTENSITY_KEY = "3eb6ba6caf75a04f7b33f4683299fa9b12a5edf3363b10a1f17ba9df25af56cd"


def _golden_sweep(**metadata):
    poses = np.repeat(np.eye(4)[None], 3, 0)
    poses[:, 2, 3] = [0.0, 1.0, 2.0]
    return Sweep(
        images=np.linspace(0, 1, 60, dtype=np.float32).reshape(3, 4, 5),
        poses=poses,
        spacing_rc=(1.0, 1.0),
        subject_id="golden",
        metadata={"dataset": "golden", "synthetic": True, **metadata},
    )


def test_intensity_keys_are_unchanged_by_channel_scoping():
    assert cache_key(CompoundingReconstructor(), _golden_sweep()).key == GOLDEN_INTENSITY_KEY
    assert cache_key(CompoundingReconstructor(), _golden_sweep(channel="intensity")).key == GOLDEN_INTENSITY_KEY
    assert sweep_channel(_golden_sweep()) is None


def test_channel_entries_have_their_own_keys_and_directory(tmp_path):
    recon = CompoundingReconstructor(grid_spacing_xyz=(1.0, 1.0, 1.0))
    intensity = _golden_sweep()
    labels = _golden_sweep(channel="frame_foreground_probability", frame_segmenter_sha256="a" * 64)
    other_model = _golden_sweep(channel="frame_foreground_probability", frame_segmenter_sha256="b" * 64)
    # Identical images and poses: only the declared channel and the producing model separate them.
    keys = {cache_key(recon, sweep).key for sweep in (intensity, labels, other_model)}
    assert len(keys) == 3
    assert cache_key(recon, labels).payload["sweep_context"]["channel"] == "frame_foreground_probability"
    cache = ReconstructionCache(tmp_path / "cache")
    _, stored = reconstruct(recon, labels, cache=cache)
    assert stored is not None and not stored.hit
    assert Path(stored.path).parent.name == "compounding.frame_foreground_probability"
    # The intensity sweep misses although the arrays are bit-identical, and lands in its own folder.
    _, intensity_record = reconstruct(recon, intensity, cache=cache)
    assert intensity_record is not None and not intensity_record.hit
    assert Path(intensity_record.path).parent.name == "compounding"
    _, again = reconstruct(recon, labels, cache=cache)
    assert again is not None and again.hit
    _, retrained = reconstruct(recon, other_model, cache=cache)
    assert retrained is not None and not retrained.hit
