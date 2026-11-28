"""Content digests that bind fitted artifacts (checkpoints, cached volumes) to their exact inputs."""

from __future__ import annotations

import hashlib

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
