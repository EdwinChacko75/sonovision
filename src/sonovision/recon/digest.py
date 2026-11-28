"""Content digests that bind fitted artifacts (checkpoints, cached volumes) to their exact inputs."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from sonovision.data.types import Sweep


def sweep_digest(sweep: Sweep) -> str:
    """Bind a checkpoint to exact input arrays, geometry and IDs (not reference metadata)."""
    result = hashlib.sha256()
    for array in (sweep.images, sweep.poses, np.asarray(sweep.spacing_rc)):
        result.update(str((array.shape, array.dtype)).encode())
        result.update(np.ascontiguousarray(array).tobytes())
    result.update(repr((sweep.subject_id, sweep.frame_ids, sweep.sweep_ids)).encode())
    return result.hexdigest()


_FILE_DIGESTS: dict[tuple[str, int, int], str] = {}


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file, memoised on its resolved path, size and mtime so repeated keys do not re-read it.

    A rewrite that keeps the size and lands within the filesystem's timestamp granularity would be
    missed; checkpoints are written once and read many times, which is the case this serves.
    """
    resolved = Path(path).resolve()
    stat = resolved.stat()
    marker = (str(resolved), stat.st_size, stat.st_mtime_ns)
    digest = _FILE_DIGESTS.get(marker)
    if digest is None:
        with open(resolved, "rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        _FILE_DIGESTS[marker] = digest
    return digest


def plain(value: Any) -> Any:
    """Hydra/OmegaConf containers, paths and NumPy scalars as strict-JSON Python values."""
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (str, bytes)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Sequence):
        return [plain(v) for v in value]
    return value
