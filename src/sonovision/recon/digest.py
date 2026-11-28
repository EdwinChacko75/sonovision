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


def file_sha256(path: str | Path) -> str:
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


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
