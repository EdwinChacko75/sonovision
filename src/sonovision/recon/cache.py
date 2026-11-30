"""Persistent cache of deterministic reconstructions, keyed by their exact inputs and parameters.

A reconstruction is reused only when a method declares itself cacheable (:meth:`Reconstructor.cache_params`)
and the key matches exactly: method name and ``CACHE_REVISION``, every constructor parameter, the
content digest of the modelling sweep (images, poses, spacing, subject, frame and sweep IDs, so the
fitting subset of an evaluation and the full sweep of a training run never collide), its context and
the requested grid. Any drift produces a miss and a recompute, never a wrong hit. Entries hold the
whole :class:`ReconstructionResult` except a plane renderer, so a hit reproduces the original
result bit for bit, including its original ``fit_seconds``. Entries are files named after the method
and subject (sanitised to portable file names; the key suffix keeps them unique).

Methods that render planes from a model (the neural reconstructors scored from a checkpoint) are
cached as **volume-only** entries: the exported volume, poses and extras, without the renderer.
Such an entry is served only to callers that ask for ``volume_only`` (segmentation training,
figures); an evaluation keeps rendering its withheld planes from the model, so its metrics never
change because an entry exists. The device that rendered the volume is recorded in its
``render_device`` extra and is deliberately not part of the key: renders of one checkpoint on
different devices agree to floating-point precision, which is what those consumers need.

A sweep whose images are not intensities (per-frame label probabilities fused by the frames route)
declares ``metadata["channel"]``. The channel, and the frame segmenter that produced the images, join
the key context and the entry moves to ``<method>.<channel>/``, so such an entry can never be served
as an intensity reconstruction. Intensity sweeps carry no channel and keep their keys unchanged.

Cached volumes are derived from the dataset they came from and carry its licence: TRUSTED-derived
entries stay under ``data/`` and the team's private bucket, never in Git.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from sonovision.data.types import Sweep, Volume, VolumeGrid
from sonovision.recon.base import ReconstructionResult, Reconstructor
from sonovision.recon.digest import sweep_digest

CACHE_SCHEMA_VERSION = 1
CACHE_FORMAT = "sonovision.reconstruction_cache"
CacheMode = Literal["read_write", "read_only", "write_only"]
CACHE_MODES: tuple[str, ...] = ("read_write", "read_only", "write_only")
OFF_MODES: tuple[str, ...] = ("off", "none", "false")
_SCALAR_TYPES = (int, float, str, bool)
_UNSAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
_SIDECAR_OBJECTS = ("method", "grid", "volume_metadata", "scalar_extras", "array_extras", "created_by")
LOGGER = logging.getLogger("sonovision.recon.cache")


class CacheError(ValueError):
    """A cache entry cannot be used; callers treat it as a miss."""


@dataclass(frozen=True)
class CacheKey:
    key: str
    payload: dict[str, Any]


@dataclass(frozen=True)
class CacheRecord:
    """What a run records about the cache entry it read or wrote."""

    hit: bool
    key: str
    path: str
    created_at: str | None
    created_by: dict[str, Any]
    render_mode: str = "volume"
    """``"volume"`` entries reproduce the result; ``"model"`` entries hold only the exported volume."""

    def to_dict(self) -> dict[str, Any]:
        return {
            "hit": self.hit,
            "key": self.key,
            "path": self.path,
            "created_at": self.created_at,
            "created_by": self.created_by,
            "render_mode": self.render_mode,
        }


def _canonical_json(payload: Any) -> str:
    try:
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise CacheError(f"cache key payload is not strict JSON: {exc}") from exc


def _file_stem(name: str) -> str:
    """A portable file-name stem for a method or subject ID; the key suffix keeps entries unique."""
    return _UNSAFE_NAME.sub("_", name).strip("._") or "entry"


#: Sweep-metadata keys that identify a non-intensity image stack; recorded in the key only when present.
CHANNEL_CONTEXT_KEYS = ("channel", "frame_segmenter_sha256")


def sweep_channel(sweep: Sweep) -> str | None:
    """The image channel a sweep declares, or ``None`` for ordinary intensity frames."""
    channel = sweep.metadata.get("channel")
    return None if channel in (None, "intensity") else str(channel)


def _sidecar(path: Path) -> Path:
    return path.with_name(path.name + ".json")


def cache_key(reconstructor: Reconstructor, sweep: Sweep, grid: VolumeGrid | None = None) -> CacheKey | None:
    """Key for ``reconstructor.fit(sweep, grid)``; ``None`` when the method is not cacheable."""
    params = reconstructor.cache_params()
    if params is None:
        return None
    context: dict[str, Any] = {
        "dataset": sweep.metadata.get("dataset"),
        "synthetic": bool(sweep.metadata.get("synthetic", False)),
        "pose_source": sweep.pose_source,
    }
    if sweep_channel(sweep) is not None:
        # Only non-intensity sweeps add these, so every existing intensity key stays valid.
        context.update({name: sweep.metadata[name] for name in CHANNEL_CONTEXT_KEYS if sweep.metadata.get(name)})
    payload = {
        "schema": CACHE_SCHEMA_VERSION,
        "method": reconstructor.info.name,
        "revision": int(reconstructor.CACHE_REVISION),
        "params": params,
        "sweep_sha256": sweep_digest(sweep),
        "sweep_context": context,
        "grid": None if grid is None else grid.to_dict(),
    }
    return CacheKey(hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest(), payload)


def _split_extras(extras: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    scalars: dict[str, Any] = {}
    arrays: dict[str, np.ndarray] = {}
    for name, value in extras.items():
        if isinstance(value, np.ndarray):
            if not (np.issubdtype(value.dtype, np.number) or value.dtype == np.bool_):
                raise CacheError(f"extra {name!r} has dtype {value.dtype}, which cannot be stored losslessly")
            arrays[name] = value
        elif isinstance(value, np.generic):
            scalars[name] = value.item()
        elif value is None or isinstance(value, _SCALAR_TYPES):
            scalars[name] = value
        elif isinstance(value, (list, tuple, dict)):
            plain_value = list(value) if isinstance(value, tuple) else value  # JSON has no tuples; a hit returns a list
            _canonical_json(plain_value)
            scalars[name] = plain_value
        else:
            raise CacheError(f"extra {name!r} of type {type(value).__name__} cannot be cached")
    return scalars, arrays


def _atomic_write(path: Path, write: Any) -> None:
    """Write through a writer-unique temporary file and rename it into place."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, "wb") as stream:
            write(stream)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


class ReconstructionCache:
    """Directory of cached reconstructions: ``<dir>/<method>/<subject>__<key16>.npz`` plus a JSON sidecar."""

    def __init__(
        self,
        directory: str | Path,
        mode: CacheMode = "read_write",
        provenance: Mapping[str, Any] | None = None,
    ) -> None:
        if mode not in CACHE_MODES:
            raise ValueError(f"cache mode must be one of {CACHE_MODES}, got {mode!r}")
        self.directory = Path(directory)
        self.mode: CacheMode = mode
        self.provenance = dict(provenance or {})

    @classmethod
    def from_config(
        cls, cfg: Mapping[str, Any] | None, provenance: Mapping[str, Any] | None = None
    ) -> ReconstructionCache | None:
        """Build from the ``cache`` config group; ``None`` when caching is off."""
        if cfg is None:
            return None
        mode = cfg.get("reconstructions", "read_write")
        if mode is None or mode is False or str(mode).lower() in OFF_MODES:
            return None
        mode = str(mode)
        if mode not in CACHE_MODES:
            raise ValueError(f"cache.reconstructions must be one of {(*CACHE_MODES, 'off')}, got {mode!r}")
        directory = cfg.get("dir")
        if not directory:
            raise ValueError("cache.dir is required when reconstruction caching is on")
        return cls(directory, mode, provenance)  # type: ignore[arg-type]

    @property
    def readable(self) -> bool:
        return self.mode in ("read_write", "read_only")

    @property
    def writable(self) -> bool:
        return self.mode in ("read_write", "write_only")

    def describe(self) -> dict[str, Any]:
        return {"dir": str(self.directory), "mode": self.mode, "schema_version": CACHE_SCHEMA_VERSION}

    def entry_path(self, reconstructor: Reconstructor, sweep: Sweep, key: CacheKey) -> Path:
        folder = _file_stem(reconstructor.info.name)
        channel = sweep_channel(sweep)
        if channel is not None:
            folder = f"{folder}.{_file_stem(channel)}"
        return self.directory / folder / f"{_file_stem(sweep.subject_id)}__{key.key[:16]}.npz"

    def load(
        self, reconstructor: Reconstructor, sweep: Sweep, grid: VolumeGrid | None, key: CacheKey
    ) -> tuple[ReconstructionResult, CacheRecord] | None:
        """The cached result for ``key``, or ``None`` (missing, foreign, corrupt or stale entries all miss)."""
        path = self.entry_path(reconstructor, sweep, key)
        sidecar = _sidecar(path)
        if not (path.is_file() and sidecar.is_file()):
            return None
        try:
            return self._read(reconstructor, sweep, grid, key, path, sidecar)
        except Exception as exc:  # whatever is wrong with an entry (zip, zlib, JSON, shape), it is a miss
            LOGGER.warning("ignoring unusable reconstruction cache entry %s: %s", path, exc)
            return None

    def _read(
        self,
        reconstructor: Reconstructor,
        sweep: Sweep,
        grid: VolumeGrid | None,
        key: CacheKey,
        path: Path,
        sidecar: Path,
    ) -> tuple[ReconstructionResult, CacheRecord]:
        record = json.loads(sidecar.read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            raise CacheError("sidecar is not a JSON object")
        if record.get("schema_version") != CACHE_SCHEMA_VERSION or record.get("format") != CACHE_FORMAT:
            raise CacheError("unsupported schema or format")
        if record.get("key") != key.key:
            raise CacheError("sidecar key does not match the requested key")
        for field in _SIDECAR_OBJECTS:
            if not isinstance(record.get(field), dict):
                raise CacheError(f"sidecar field {field!r} is missing or not an object")
        if record["method"].get("name") != reconstructor.info.name:
            raise CacheError("sidecar method does not match the reconstructor")
        if record.get("subject_id") != sweep.subject_id:
            raise CacheError("sidecar subject does not match the sweep")
        stored_grid = VolumeGrid.from_dict(record["grid"])
        expected_grid = grid or reconstructor.default_grid(sweep)
        if not stored_grid.same_geometry(expected_grid):
            raise CacheError("stored grid geometry differs from the requested grid")
        array_specs = record["array_extras"]
        with np.load(path, allow_pickle=False) as arrays:
            if not {"volume", "poses"}.issubset(arrays.files):
                raise CacheError("entry lacks volume or poses")
            volume = arrays["volume"]
            poses = arrays["poses"]
            extras: dict[str, Any] = {}
            for name, spec in array_specs.items():
                array = arrays[f"extra__{name}"]
                if (
                    not isinstance(spec, dict)
                    or str(array.dtype) != spec["dtype"]
                    or list(array.shape) != list(spec["shape"])
                ):
                    raise CacheError(f"array extra {name!r} does not match its sidecar description")
                extras[name] = array
        if not np.issubdtype(volume.dtype, np.floating) or tuple(volume.shape) != tuple(stored_grid.shape_zyx):
            raise CacheError("cached volume has the wrong dtype or shape")
        if poses.shape != sweep.poses.shape:
            raise CacheError("cached poses do not match the sweep")
        extras.update(record["scalar_extras"])
        result = ReconstructionResult(
            volume=Volume(volume, stored_grid, kind=record["volume_kind"], metadata=dict(record["volume_metadata"])),
            method=reconstructor.info,
            fit_seconds=float(record["fit_seconds"]),
            poses=poses,
            pose_source=record["pose_source"],
            extras=extras,
        )
        render_mode = str(record.get("render_mode", "volume"))
        if render_mode not in ("volume", "model"):
            raise CacheError(f"unknown render_mode {render_mode!r}")
        return result, CacheRecord(
            True, key.key, str(path), record.get("created_at"), dict(record["created_by"]), render_mode
        )

    def store(
        self,
        reconstructor: Reconstructor,
        sweep: Sweep,
        key: CacheKey,
        result: ReconstructionResult,
        *,
        created_by_extra: Mapping[str, Any] | None = None,
    ) -> CacheRecord:
        """Persist ``result`` under ``key``.

        A result with a plane renderer is stored as a volume-only (``render_mode: model``) entry.
        """
        if result.volume.kind != "intensity":
            raise CacheError("only intensity reconstructions are cached")
        scalars, arrays = _split_extras(result.extras)
        _canonical_json(result.volume.metadata)
        path = self.entry_path(reconstructor, sweep, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        created_at = datetime.now(UTC).isoformat()
        created_by = {**self.provenance, **dict(created_by_extra or {})}
        record = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "format": CACHE_FORMAT,
            "key": key.key,
            "key_payload": key.payload,
            "subject_id": sweep.subject_id,
            "method": reconstructor.info.to_dict(),
            "grid": result.volume.grid.to_dict(),
            "volume_dtype": str(result.volume.array.dtype),
            "volume_kind": result.volume.kind,
            "volume_metadata": result.volume.metadata,
            "pose_source": result.pose_source,
            "render_mode": result.render_mode,
            "fit_seconds": float(result.fit_seconds),
            "scalar_extras": scalars,
            "array_extras": {name: {"dtype": str(a.dtype), "shape": list(a.shape)} for name, a in arrays.items()},
            "created_at": created_at,
            "created_by": created_by,
        }
        sidecar_text = json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n"
        payload: dict[str, np.ndarray] = {"volume": result.volume.array, "poses": result.poses}
        payload.update({f"extra__{name}": array for name, array in arrays.items()})
        _atomic_write(path, lambda stream: np.savez_compressed(stream, **payload))  # type: ignore[arg-type]
        _atomic_write(_sidecar(path), lambda stream: stream.write(sidecar_text.encode("utf-8")))
        return CacheRecord(False, key.key, str(path), created_at, created_by, result.render_mode)


def reconstruct(
    reconstructor: Reconstructor,
    sweep: Sweep,
    grid: VolumeGrid | None = None,
    *,
    cache: ReconstructionCache | None = None,
    volume_only: bool = False,
) -> tuple[ReconstructionResult, CacheRecord | None]:
    """``reconstructor.fit(sweep, grid)`` through ``cache`` when the method is cacheable.

    Returns the result and what the cache did (``None`` when no cache applies). Entries of
    model-rendering methods hold only the volume; they are served when ``volume_only`` is set and
    skipped otherwise (the method then renders from its model again, as evaluation requires).
    A key that cannot be built or a failed write is logged and never fails the reconstruction.
    """
    key = None
    if cache is not None:
        try:
            key = cache_key(reconstructor, sweep, grid)
        except (CacheError, OSError) as exc:
            LOGGER.warning("reconstruction cache skipped for %s: %s", sweep.subject_id, exc)
    if cache is None or key is None:
        return reconstructor.fit(sweep, grid), None
    existing = False
    if cache.readable:
        loaded = cache.load(reconstructor, sweep, grid, key)
        if loaded is not None:
            if volume_only or loaded[1].render_mode == "volume":
                return loaded
            existing = True
            LOGGER.info("cache entry %s holds only the exported volume; rendering from the model", loaded[1].path)
    result = reconstructor.fit(sweep, grid)
    path = str(cache.entry_path(reconstructor, sweep, key))
    if not cache.writable or existing:
        return result, CacheRecord(False, key.key, path, None, {}, result.render_mode)
    try:
        return result, cache.store(reconstructor, sweep, key, result)
    except (CacheError, OSError, TypeError, ValueError) as exc:
        LOGGER.warning("could not write reconstruction cache entry %s: %s", path, exc)
        return result, CacheRecord(False, key.key, path, None, {"error": str(exc)}, result.render_mode)
