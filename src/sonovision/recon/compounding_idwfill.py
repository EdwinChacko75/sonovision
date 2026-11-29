"""Compounding where frames were observed, inverse-distance interpolation everywhere else.

The TRUSTED coverage-gap rows (``docs/results_trusted.md``) show conventional compounding leaving every
voxel beyond its kernel as a hole (8.8 dB on a withheld block) while Tanish's IDW baseline renders the
same block at 20-28 dB from the nearest fitted frames. This reconstructor keeps the compounded volume
wherever the kernel (plus the optional local hole fill) touched a voxel and fills every remaining
voxel with the IDW estimate of :mod:`sonovision.recon.idw` (inverse-squared-distance mean of the ``k``
nearest training pixel centres). Observed voxels are bit-identical to :class:`CompoundingReconstructor`
with the same parameters; only unobserved voxels change. Planes are resampled from the volume, as for
plain compounding, so the result is cacheable. Simplified baseline: no acoustic model, no physics.

Coverage keeps its meaning across methods: ``coverage_mask`` and ``filled_mask`` are the compounder's
observed and locally hole-filled voxels, exactly as for :class:`CompoundingReconstructor`. The voxels
imputed by IDW are a third, disjoint class, ``idw_filled_mask``, which the pipeline reports as
``idw_filled_coverage`` and saves as ``idw_filled_mask.nii.gz``; ``total_coverage`` plus
``idw_filled_coverage`` is 1 for this method.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from sonovision.data.types import Sweep, VolumeGrid
from sonovision.recon.base import IntegrationStatus, MethodInfo, ReconstructionResult
from sonovision.recon.compounding import CompoundingReconstructor
from sonovision.recon.idw import positive_int, predict, query_workers, training_points


class BackfilledCompoundingReconstructor(CompoundingReconstructor):
    """Compounding with IDW backfill of the voxels no kernel reached.

    ``idw_k`` nearest training pixels and ``idw_workers`` KD-tree query threads as in
    :class:`~sonovision.recon.idw.IDWReconstructor`; every other parameter is the compounding one.
    """

    info = MethodInfo(
        name="compounding_idwfill",
        status=IntegrationStatus.SIMPLIFIED,
        reference="Compounding baseline with inverse-squared-distance backfill of unobserved voxels "
        "(hybrid of CompoundingReconstructor and Tanish's benchmark idw)",
        notes="Observed voxels equal plain compounding; voxels outside the kernel and the local hole fill take "
        "the IDW mean of the k nearest training pixel centres. No support limit, no physics.",
    )
    CACHE_REVISION = 1

    def __init__(self, *, idw_k: int = 4, idw_workers: int = 4, **compounding: Any) -> None:
        super().__init__(**compounding)
        self.idw_k = positive_int("idw_k", idw_k)
        self.idw_workers = query_workers("idw_workers", idw_workers)

    def cache_params(self) -> dict[str, Any]:
        # idw_workers is a thread count: it changes nothing numerically, so it stays out of the key.
        return {**super().cache_params(), "idw_k": self.idw_k}

    def _fit(self, sweep: Sweep, grid: VolumeGrid) -> ReconstructionResult:
        # Same check as IDWReconstructor, before any work: a config that cannot backfill fails on every
        # sweep, not only on the first one whose grid the kernel leaves partly unobserved.
        n_pixels = len(sweep) * sweep.frame_shape_hw[0] * sweep.frame_shape_hw[1]
        if self.idw_k > n_pixels:
            raise ValueError(f"idw_k={self.idw_k} exceeds the {n_pixels} training points")
        result = super()._fit(sweep, grid)
        unobserved = ~np.asarray(result.extras["filled_coverage_mask"], dtype=bool)
        start = time.perf_counter()
        n_training = 0
        if unobserved.any():
            train_xyz, train_val = training_points(sweep)
            n_training = len(train_xyz)
            tree = cKDTree(train_xyz)
            # Centres of the unobserved voxels only (C order, as the boolean assignment below); no dense grid.
            centres = grid.index_to_world(np.argwhere(unobserved)[:, ::-1])
            predicted, _ = predict(tree, train_val, centres, self.idw_k, self.idw_workers)
            values = result.volume.array
            values[unobserved] = np.clip(predicted, 0.0, 1.0).astype(np.float32)
        backfill = {"idw_k": self.idw_k, "idw_filled_fraction": float(unobserved.mean())}
        result.volume.metadata["idw_backfill"] = backfill
        result.method = self.info
        result.extras.update(
            {
                **backfill,
                "idw_filled_mask": unobserved,
                "idw_training_points": n_training,
                "idw_backfill_seconds": time.perf_counter() - start,
            }
        )
        return result
