"""Realism scorecard: acquisition statistics that separate real freehand sweeps from resliced ones.

Every function works on a plain :class:`~sonovision.data.types.Sweep`, so the same numbers are
computed for real tracked sweeps (UltraBones100k) and for sweeps resliced from a 3D volume
(TRUSTED, legacy or freehand). Three families:

* **trajectory** (poses only): frame count, path length and extent, out-of-plane step,
  inter-frame rotation, plane-normal and beam-axis wobble, direction reversals, frame gaps;
* **consistency** (images + poses): normalised cross-correlation between frames whose planes
  nearly coincide, after warping one frame onto the other's pixel lattice. ``same`` pairs come
  from one pass (close in time), ``revisit`` pairs from different passes, well apart in time. A resliced
  sweep with exact poses gives revisit NCC close to its same-pass NCC because both frames are
  cut from one volume; on real sweeps the tracker error, tissue motion and view-dependent
  speckle drop it far lower;
* **pose error** (freehand sweeps only): distance between observed and true poses.

The scorecard is descriptive, not a quality metric for reconstructions; ``docs/realism.md``
lists the reference values measured on UltraBones100k.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import Any

import numpy as np
from scipy.ndimage import map_coordinates, uniform_filter1d

from sonovision.data.types import Sweep
from sonovision.geometry.transforms import invert_pose

DECORRELATION_BINS_MM = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0)
# Sweep metadata flag: the frame ids are tracker timestamps in milliseconds (set by UltraBones).
TIMESTAMP_IDS_KEY = "frame_ids_are_timestamps_ms"


# ----------------------------------------------------------------------------- geometry helpers
def frame_centres(poses: np.ndarray, shape_hw: tuple[int, int], spacing_rc: tuple[float, float]) -> np.ndarray:
    """World position ``[N, 3]`` of each frame's image centre."""
    centre = np.array([(shape_hw[1] - 1) * spacing_rc[1] / 2.0, (shape_hw[0] - 1) * spacing_rc[0] / 2.0, 0.0, 1.0])
    return np.einsum("nij,j->ni", poses, centre)[:, :3]


def rotation_angle_deg(rot_a: np.ndarray, rot_b: np.ndarray) -> np.ndarray:
    """Geodesic angle in degrees between rotation stacks ``[N, 3, 3]``."""
    rel = np.einsum("nji,njk->nik", rot_a, rot_b)
    cos = (np.trace(rel, axis1=1, axis2=2) - 1.0) / 2.0
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def _spread_deg(vectors: np.ndarray) -> np.ndarray:
    mean = vectors.mean(axis=0)
    mean = mean / max(float(np.linalg.norm(mean)), 1e-12)
    return np.degrees(np.arccos(np.clip(vectors @ mean, -1.0, 1.0)))


def principal_progress(centres: np.ndarray) -> np.ndarray:
    """Signed position of each frame centre along the sweep's principal direction (mm)."""
    centred = centres - centres.mean(axis=0)
    if len(centres) < 2:
        return np.zeros(len(centres))
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    return centred @ vt[0]


def pass_index(progress: np.ndarray, hysteresis_mm: float = 15.0, smooth_frames: int = 9) -> np.ndarray:
    """Pass number of every frame: increments when the progress reverses by ``hysteresis_mm``.

    The progress is box-smoothed first so tracker jitter cannot fake reversals; a reversal is
    assigned to the frame where the previous pass reached its extreme.
    """
    n = len(progress)
    if n == 0:
        return np.zeros(0, dtype=int)
    smoothed = uniform_filter1d(progress.astype(np.float64), size=max(1, min(smooth_frames, n)), mode="nearest")
    passes = np.zeros(n, dtype=int)
    direction, extreme_value, extreme_index, current = 0, smoothed[0], 0, 0
    for i in range(1, n):
        value = smoothed[i]
        if direction == 0:
            if abs(value - smoothed[0]) >= hysteresis_mm:
                direction = 1 if value > smoothed[0] else -1
                extreme_value, extreme_index = value, i
            continue
        if (value - extreme_value) * direction > 0:
            extreme_value, extreme_index = value, i
        elif abs(value - extreme_value) >= hysteresis_mm:
            current += 1
            passes[extreme_index + 1 :] = current
            direction = -direction
            extreme_value, extreme_index = value, i
    return passes


def sweep_frame_times(sweep: Sweep) -> np.ndarray | None:
    """Acquisition time (s) of each frame when the sweep records it, else ``None``.

    Freehand sweeps keep it in ``metadata["frames"][id]["time_s"]``. UltraBones frame ids are the
    tracker timestamps in milliseconds, which the sweep declares with ``metadata[TIMESTAMP_IDS_KEY]``.
    Ids are never read as times without that flag: a subset of default ids (``0000, 0003, 0007``)
    is all digits and increasing too.
    """
    frames = sweep.metadata.get("frames")
    ids = sweep.frame_ids or []
    if isinstance(frames, Mapping) and ids and all(fid in frames for fid in ids):
        return np.array([float(frames[fid]["time_s"]) for fid in ids])
    if ids and sweep.metadata.get(TIMESTAMP_IDS_KEY) and all(str(fid).isdigit() for fid in ids):
        stamps = np.array([int(fid) for fid in ids], dtype=np.float64)
        if np.all(np.diff(stamps) > 0):
            return stamps / 1000.0
    return None


def _groups(values: Sequence[str] | None, n: int) -> list[np.ndarray]:
    labels = list(values) if values is not None else ["0"] * n
    return [np.flatnonzero(np.asarray(labels) == key) for key in dict.fromkeys(labels)]


# ----------------------------------------------------------------------------- trajectory
def trajectory_stats(
    poses: np.ndarray,
    shape_hw: tuple[int, int],
    spacing_rc: tuple[float, float],
    times_s: np.ndarray | None = None,
    *,
    hysteresis_mm: float = 15.0,
) -> dict[str, float]:
    """Acquisition statistics of one sweep (frames in acquisition order)."""
    n = len(poses)
    centres = frame_centres(poses, shape_hw, spacing_rc)
    normals, beams = poses[:, :3, 2], poses[:, :3, 1]
    stats: dict[str, float] = {"n_frames": float(n)}
    if n < 2:
        return stats
    step = np.diff(centres, axis=0)
    step_len = np.linalg.norm(step, axis=1)
    out_of_plane = np.abs(np.einsum("ni,ni->n", step, normals[:-1]))
    in_plane = np.sqrt(np.maximum(step_len**2 - out_of_plane**2, 0.0))
    rotation = rotation_angle_deg(poses[:-1, :3, :3], poses[1:, :3, :3])
    progress = principal_progress(centres)
    passes = pass_index(progress, hysteresis_mm)
    stats.update(
        {
            "path_mm": float(step_len.sum()),
            "extent_mm": float(progress.max() - progress.min()),
            "step_mm_median": float(np.median(step_len)),
            "out_of_plane_mm_median": float(np.median(out_of_plane)),
            "out_of_plane_mm_p95": float(np.percentile(out_of_plane, 95)),
            "out_of_plane_cv": float(np.std(out_of_plane) / max(float(np.mean(out_of_plane)), 1e-12)),
            "in_plane_mm_median": float(np.median(in_plane)),
            "rotation_deg_median": float(np.median(rotation)),
            "rotation_deg_p95": float(np.percentile(rotation, 95)),
            "normal_tilt_deg_p95": float(np.percentile(_spread_deg(normals), 95)),
            "beam_tilt_deg_p95": float(np.percentile(_spread_deg(beams), 95)),
            "reversals": float(passes.max()),
        }
    )
    if times_s is not None and len(times_s) == n:
        dt = np.diff(np.asarray(times_s, dtype=np.float64))
        duration = float(times_s[-1] - times_s[0])
        # Hand speed over ~0.25 s windows: long enough to average tracker jitter, short enough not
        # to straddle many reversals; a plain per-frame difference would mostly measure jitter.
        lag = int(np.clip(round(0.25 / max(float(np.median(dt)), 1e-9)), 1, n - 1))
        times = np.asarray(times_s, dtype=np.float64)
        speed = np.abs(progress[lag:] - progress[:-lag]) / np.maximum(times[lag:] - times[:-lag], 1e-9)
        stats.update(
            {
                "duration_s": duration,
                "frame_interval_ms_median": float(1000.0 * np.median(dt)),
                "gaps_200ms_per_s": float((dt > 0.2).sum() / max(duration, 1e-9)),
                "speed_mm_s_median": float(np.median(speed)),
            }
        )
    return stats


# ----------------------------------------------------------------------------- consistency
def _warp_onto(
    image_j: np.ndarray, pose_i: np.ndarray, pose_j: np.ndarray, spacing_rc: tuple[float, float]
) -> np.ndarray:
    """Frame ``j`` resampled on frame ``i``'s pixel lattice (planes assumed nearly coincident).

    Pixels of ``i`` are mapped to ``j``'s plane coordinates; the out-of-plane component is
    ignored (pairs are selected to be within a fraction of a millimetre). Outside ``j``: NaN.
    """
    h, w = image_j.shape
    rows, cols = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    plane = np.stack([cols * spacing_rc[1], rows * spacing_rc[0], np.zeros_like(rows), np.ones_like(rows)], axis=-1)
    in_j = np.einsum("ij,hwj->hwi", invert_pose(pose_j) @ pose_i, plane)
    coords = np.stack([in_j[..., 1] / spacing_rc[0], in_j[..., 0] / spacing_rc[1]])
    return map_coordinates(image_j.astype(np.float64), coords, order=1, mode="constant", cval=np.nan)


def _ncc(a: np.ndarray, b: np.ndarray, valid: np.ndarray, min_pixels: int) -> float | None:
    if int(valid.sum()) < min_pixels:
        return None
    x = a[valid] - a[valid].mean()
    y = b[valid] - b[valid].mean()
    denom = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return None if denom == 0 else float((x * y).sum() / denom)


def pair_geometry(
    poses: np.ndarray, shape_hw: tuple[int, int], spacing_rc: tuple[float, float]
) -> dict[str, np.ndarray]:
    """All-pairs ``[N, N]`` out-of-plane offset, plane angle and in-plane offset (image centres)."""
    centres = frame_centres(poses, shape_hw, spacing_rc)
    normals = poses[:, :3, 2]
    delta = centres[None, :, :] - centres[:, None, :]
    out_of_plane = np.einsum("ijk,ik->ij", delta, normals)
    in_plane = np.sqrt(np.maximum((delta**2).sum(-1) - out_of_plane**2, 0.0))
    angle = np.degrees(np.arccos(np.clip(np.abs(normals @ normals.T), 0.0, 1.0)))
    return {"out_of_plane": out_of_plane, "in_plane": in_plane, "angle": angle}


def consistency_stats(
    sweep: Sweep,
    *,
    max_out_of_plane_mm: float = 0.5,
    max_angle_deg: float = 3.0,
    max_in_plane_mm: float = 15.0,
    same_pass_window_s: float = 3.0,
    depth_window_mm: tuple[float, float] | None = None,
    max_pairs: int = 300,
    min_overlap: float = 0.5,
    hysteresis_mm: float = 15.0,
    seed: int = 0,
) -> dict[str, Any]:
    """NCC of nearly coincident frame pairs: same pass vs revisits, and an elevation curve.

    Pairs: ``same`` (same sweep and pass, within ``same_pass_window_s`` or 60 frames when the
    sweep has no clock) and ``revisit`` (a different sweep, or a different pass of the same sweep
    more than that window apart). Passes are split at the extreme frame, so the frames on either
    side of a turnaround are in different passes but only a few frames apart: they still share
    their speckle and count as neither. Only pixels inside ``depth_window_mm`` (if given) that are
    non-zero in both frames count, so zero-filled outside-volume regions of resliced frames do not
    inflate the score.
    The decorrelation curve uses same-pass pairs with plane angle under 1.5 degrees, binned by
    out-of-plane distance.
    """
    n = len(sweep)
    shape_hw, spacing = sweep.frame_shape_hw, sweep.spacing_rc
    rng = np.random.default_rng(seed)
    times = sweep_frame_times(sweep)
    sweep_of = np.empty(n, dtype=int)
    pass_of = np.empty(n, dtype=int)
    for k, idx in enumerate(_groups(sweep.sweep_ids, n)):
        sweep_of[idx] = k
        pass_of[idx] = pass_index(principal_progress(frame_centres(sweep.poses[idx], shape_hw, spacing)), hysteresis_mm)
    geom = pair_geometry(sweep.poses, shape_hw, spacing)
    upper = np.triu(np.ones((n, n), dtype=bool), 1)
    if times is not None:
        close_in_time = np.abs(times[None, :] - times[:, None]) <= same_pass_window_s
    else:
        index = np.arange(n)
        close_in_time = np.abs(index[None, :] - index[:, None]) <= 60
    same_sweep = sweep_of[:, None] == sweep_of[None, :]
    same_track = same_sweep & (pass_of[:, None] == pass_of[None, :])
    revisit = ~same_track & ~(same_sweep & close_in_time)
    coplanar = (
        (np.abs(geom["out_of_plane"]) < max_out_of_plane_mm)
        & (geom["angle"] < max_angle_deg)
        & (geom["in_plane"] < max_in_plane_mm)
    )
    rows = np.arange(shape_hw[0]) * spacing[0]
    window = np.ones(shape_hw, dtype=bool)
    if depth_window_mm is not None:
        window[(rows < depth_window_mm[0]) | (rows > depth_window_mm[1]), :] = False
    min_pixels = int(min_overlap * window.sum())

    def score(pairs: np.ndarray) -> list[float]:
        values = []
        for i, j in pairs:
            warped = _warp_onto(sweep.images[j], sweep.poses[i], sweep.poses[j], spacing)
            image_i = sweep.images[i].astype(np.float64)
            valid = window & np.isfinite(warped) & (image_i > 0) & (np.nan_to_num(warped) > 0)
            value = _ncc(image_i, np.nan_to_num(warped), valid, min_pixels)
            if value is not None:
                values.append(value)
        return values

    def sample(mask: np.ndarray) -> np.ndarray:
        pairs = np.argwhere(mask & upper)
        if len(pairs) > max_pairs:
            pairs = pairs[rng.choice(len(pairs), max_pairs, replace=False)]
        return pairs

    result: dict[str, Any] = {}
    for name, mask in (("same", coplanar & same_track & close_in_time), ("revisit", coplanar & revisit)):
        values = score(sample(mask))
        result[f"{name}_pairs"] = len(values)
        result[f"{name}_ncc_median"] = float(np.median(values)) if values else None
    flat = (geom["angle"] < 1.5) & same_track & close_in_time & (geom["in_plane"] < max_in_plane_mm)
    curve = {}
    for lo, hi in pairwise(DECORRELATION_BINS_MM):
        in_bin = flat & (np.abs(geom["out_of_plane"]) >= lo) & (np.abs(geom["out_of_plane"]) < hi)
        values = score(sample(in_bin))
        curve[f"{lo:g}-{hi:g}"] = float(np.median(values)) if values else None
    result["same_pass_ncc_by_elevation_mm"] = curve
    if result["same_ncc_median"] and result["revisit_ncc_median"] is not None:
        result["revisit_to_same_ratio"] = result["revisit_ncc_median"] / result["same_ncc_median"]
    else:
        result["revisit_to_same_ratio"] = None
    return result


# ----------------------------------------------------------------------------- pose error and texture
def pose_error_stats(observed: np.ndarray, true: np.ndarray, shape_hw: tuple[int, int], spacing_rc) -> dict[str, float]:
    """Median and 95th-percentile distance between observed and true image centres, and angle."""
    distance = np.linalg.norm(
        frame_centres(observed, shape_hw, spacing_rc) - frame_centres(true, shape_hw, spacing_rc), axis=1
    )
    angle = rotation_angle_deg(observed[:, :3, :3], true[:, :3, :3])
    return {
        "pose_error_mm_median": float(np.median(distance)),
        "pose_error_mm_p95": float(np.percentile(distance, 95)),
        "pose_error_deg_median": float(np.median(angle)),
    }


def texture_stats(images: np.ndarray, spacing_rc: tuple[float, float], patch_mm: float = 7.0) -> dict[str, float]:
    """Patch SNR (mean / SD over square patches inside the imaged region) and zero fraction."""
    size = max(4, round(patch_mm / min(spacing_rc)))
    snr = []
    step = max(1, len(images) // 40)
    for image in images[::step]:
        h, w = image.shape
        for r in range(0, h - size + 1, size):
            for c in range(0, w - size + 1, size):
                patch = image[r : r + size, c : c + size]
                if (patch > 0).all() and patch.std() > 0:
                    snr.append(patch.mean() / patch.std())
    return {
        "patch_snr_median": float(np.median(snr)) if snr else float("nan"),
        "zero_fraction": float((images == 0).mean()),
        "mean_intensity": float(images.mean()),
    }


def sweep_scorecard(
    sweep: Sweep,
    *,
    true_poses: np.ndarray | None = None,
    consistency: bool = True,
    consistency_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Every scorecard family for one subject; trajectory stats are per acquisition sweep."""
    shape_hw, spacing = sweep.frame_shape_hw, sweep.spacing_rc
    times = sweep_frame_times(sweep)
    per_sweep = {}
    for idx in _groups(sweep.sweep_ids, len(sweep)):
        sweep_id = (sweep.sweep_ids or ["0"])[int(idx[0])]
        per_sweep[sweep_id] = trajectory_stats(
            sweep.poses[idx], shape_hw, spacing, None if times is None else times[idx]
        )
    card: dict[str, Any] = {
        "subject_id": sweep.subject_id,
        "n_frames": len(sweep),
        "n_sweeps": len(per_sweep),
        "trajectory": per_sweep,
        "texture": texture_stats(sweep.images, spacing),
    }
    if true_poses is not None:
        card["pose_error"] = pose_error_stats(sweep.poses, true_poses, shape_hw, spacing)
    if consistency:
        card["consistency"] = consistency_stats(sweep, **dict(consistency_options or {}))
    return card
