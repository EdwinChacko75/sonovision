"""Hand-held (freehand) acquisition model for sweeps resliced from a 3D reference volume.

:func:`~sonovision.data.reslice.reslice_sweep` samples idealised sweeps: uniform frame spacing,
one pass, a fixed plane orientation and exact poses. Real tracked freehand sweeps differ in
ways that matter for 2D-to-3D reconstruction even before any acoustics are considered.
Measured on 93 tibia and fibula records of UltraBones100k (``docs/realism.md``):

* the probe passes back and forth over the anatomy (2 to 4 reversals per record), so the same
  tissue is imaged again from slightly different poses;
* frames arrive at 20 Hz (median interval 50 ms) but gaps are heavy-tailed (12 % of intervals
  are at least 100 ms, 1 % at least a second), so records average about 10 frames per second
  and out-of-plane steps are irregular (median 0.8 mm, 95th percentile 3.5 mm) at a hand speed
  of about 15 mm/s;
* the hand rocks slowly: over a 130 mm stretch the plane normal tilts by up to about 8 degrees
  and the beam axis by up to about 24 degrees (95th percentiles), while consecutive frames
  differ by only 0.14 degrees (median);
* tracked poses carry error: tracked and intensity-refined poses differ by 1.5 mm at the image
  centre (median), a constant part of about 0.7 mm plus a time-varying part of about 1.4 mm
  RMS (about 0.55 degrees) with a correlation time under one second.

This module reproduces those statistics on top of the reslicer. Images and masks are sampled
at the **true** poses; the sweep carries the **observed** (perturbed) poses, as a real tracker
would deliver them, and the true poses travel in ``metadata["frames"]`` for diagnostics only.
No acoustic effect is simulated: speckle, shadows and specular reflections stay frozen to the
source volume. That is the next tier (``docs/realism.md``).
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d

from sonovision.data.types import Sweep, Volume
from sonovision.geometry.transforms import make_pose, resample_plane, rotation_matrix

ACQUISITION_MODEL = "freehand"


# ----------------------------------------------------------------------------- specifications
@dataclass(frozen=True)
class FreehandSpec:
    """One hand-held sweep: ``n_passes`` passes back and forth with smooth hand wobble.

    Angles rotate the probe about its contact point (top centre of the frame): ``tilt`` about
    the lateral axis (heel-toe, the plane normal tilts toward the beam), ``rock`` about the
    elevation axis (side to side, the beam tilts within the image plane) and ``yaw`` about the
    beam axis (the plane twists). Each angle has two zero-mean smooth Gaussian parts:

    * ``surface_*``: a function of the position along the sweep with correlation length
      ``surface_scale_mm``, the probe following the skin, identical on every pass, so a revisit
      sees nearly the same orientation (as on real records);
    * ``*_sd_deg``: hand wobble in time with time scale ``smoothness_s``.

    Real tracked poses change orientation slowly (0.14 degrees per frame on UltraBones tibia and
    fibula records) while spanning a wide range over a sweep, which a single fast time process
    cannot reproduce.
    """

    n_passes: int = 4
    extent_mm: float = 130.0
    azimuth_deg: float = 0.0
    frame_rate_hz: float = 20.0
    speed_mm_s: float = 17.0
    speed_cv: float = 0.5
    surface_tilt_sd_deg: float = 3.5
    surface_rock_sd_deg: float = 8.0
    surface_yaw_sd_deg: float = 3.0
    surface_scale_mm: float = 40.0
    tilt_sd_deg: float = 3.5
    rock_sd_deg: float = 16.0
    yaw_sd_deg: float = 2.5
    lateral_sd_mm: float = 3.0
    pressure_sd_mm: float = 1.0
    smoothness_s: float = 5.0
    turn_s: float = 0.6
    dropout_per_s: float = 2.4
    dropout_median_frames: float = 1.3
    dropout_log_sd: float = 1.7
    dropout_max_frames: int = 60

    def __post_init__(self) -> None:
        if not isinstance(self.n_passes, int) or isinstance(self.n_passes, bool) or self.n_passes < 1:
            raise ValueError("n_passes must be a positive integer")
        positive = (
            "extent_mm",
            "frame_rate_hz",
            "speed_mm_s",
            "surface_scale_mm",
            "smoothness_s",
            "dropout_median_frames",
        )
        for name in positive:
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite, got {value!r}")
        non_negative = (
            "speed_cv",
            "surface_tilt_sd_deg",
            "surface_rock_sd_deg",
            "surface_yaw_sd_deg",
            "tilt_sd_deg",
            "rock_sd_deg",
            "yaw_sd_deg",
            "lateral_sd_mm",
            "pressure_sd_mm",
            "turn_s",
            "dropout_per_s",
            "dropout_log_sd",
        )
        for name in non_negative:
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be non-negative and finite, got {value!r}")
        if not np.isfinite(self.azimuth_deg):
            raise ValueError("azimuth_deg must be finite")
        if not isinstance(self.dropout_max_frames, int) or self.dropout_max_frames < 1:
            raise ValueError("dropout_max_frames must be a positive integer")


@dataclass(frozen=True)
class PoseErrorSpec:
    """Tracking and calibration error added to the true poses, in the frame's own axes.

    Translations are ``(lateral, axial, elevation)`` standard deviations in mm and act at the
    image centre (rotations turn about it, so no lever arm is implied). ``calibration_*`` is one
    constant draw per sweep (a probe calibration that is slightly wrong); ``drift_*`` is a smooth
    process with time scale ``drift_s``; ``jitter_*`` is white per-frame noise.

    Defaults come from the tracked-vs-refined pose differences of UltraBones100k tibia and fibula
    records: a constant part of about 0.7 mm and 0.2 degrees, and a time-varying part of about
    1.4 mm and 0.55 degrees RMS. The tracked poses themselves are smooth (0.14 degrees and
    0.2 mm in-plane per frame), so the per-frame jitter in that difference belongs to the
    refinement, not the tracker: the error here is a smooth drift plus tracker-level jitter.
    """

    calibration_mm: float = 0.4
    calibration_deg: float = 0.15
    drift_mm: tuple[float, float, float] = (0.9, 0.35, 1.1)
    drift_deg: float = 0.4
    drift_s: float = 1.0
    jitter_mm: tuple[float, float, float] = (0.1, 0.1, 0.1)
    jitter_deg: float = 0.03

    def __post_init__(self) -> None:
        for name in ("calibration_mm", "calibration_deg", "drift_deg", "jitter_deg"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be non-negative and finite, got {value!r}")
        if not np.isfinite(self.drift_s) or self.drift_s <= 0:
            raise ValueError("drift_s must be positive and finite")
        for name in ("drift_mm", "jitter_mm"):
            value = getattr(self, name)
            if len(value) != 3 or any(not np.isfinite(v) or v < 0 for v in value):
                raise ValueError(f"{name} must be three non-negative finite values (lateral, axial, elevation)")
        object.__setattr__(self, "drift_mm", tuple(float(v) for v in self.drift_mm))
        object.__setattr__(self, "jitter_mm", tuple(float(v) for v in self.jitter_mm))


@dataclass
class FreehandTrajectory:
    """True poses of one sweep plus per-frame acquisition time and pass index."""

    poses: np.ndarray
    times_s: np.ndarray
    pass_index: np.ndarray


# ----------------------------------------------------------------------------- random processes
def subject_rng(seed: int, subject_id: str, stream: int) -> np.random.Generator:
    """Deterministic generator per (seed, subject, stream); independent of processing order."""
    return np.random.default_rng([int(seed), zlib.crc32(subject_id.encode("utf-8")), int(stream)])


def smooth_noise(rng: np.random.Generator, n: int, sigma_samples: float, sd: float = 1.0) -> np.ndarray:
    """Zero-mean Gaussian process of ``n`` samples, Gaussian autocorrelation, empirical SD ``sd``."""
    if n < 1:
        return np.zeros(0)
    if sd == 0:
        return np.zeros(n)
    pad = int(np.ceil(4 * sigma_samples)) + 1
    white = rng.standard_normal(n + 2 * pad)
    smooth = gaussian_filter1d(white, sigma_samples, mode="wrap")[pad : pad + n] if sigma_samples > 0 else white[:n]
    # Normalise by the filter's gain, not the sample SD: short sequences keep their natural
    # sample-to-sample variation instead of being forced to exactly ``sd``. The gain is that of the
    # discrete kernel actually applied (the continuous 1 / sqrt(2 sqrt(pi) sigma) is wrong below
    # about one sample, where the kernel collapses to the identity).
    if sigma_samples > 0:
        radius = int(4.0 * sigma_samples + 0.5)  # gaussian_filter1d's default truncation
        impulse = np.zeros(2 * radius + 1)
        impulse[radius] = 1.0
        kernel = gaussian_filter1d(impulse, sigma_samples, mode="constant")
        smooth = smooth / np.sqrt(np.sum(kernel**2))
    return sd * smooth


def _local_rotation(tilt: float, rock: float, yaw: float) -> np.ndarray:
    """Rotation in the probe frame: yaw about the beam (y), then tilt (x), then rock (z)."""
    return rotation_matrix("z", rock) @ rotation_matrix("x", tilt) @ rotation_matrix("y", yaw)


# ----------------------------------------------------------------------------- geometry
def nominal_axes(azimuth_deg: float) -> np.ndarray:
    """Columns (lateral, beam, normal) of the unperturbed probe, beam along world +y.

    Identical to the legacy sweep convention of :func:`sonovision.data.synthetic.make_sweep_poses`
    with zero tilt, so that ``beam_world`` handling is shared with the reslicer.
    """
    return rotation_matrix("y", np.deg2rad(azimuth_deg))


def beam_alignment(beam_world: Sequence[float] | None, center_mm: np.ndarray) -> np.ndarray:
    """Rigid world transform moving the legacy probe (looking down world +y) to look along ``beam_world``.

    Only world +y and -y are accepted. Sweeps are placed with the contact line ``probe_offset_mm``
    beyond the organ box along y and sized from the box's x and z extents; a rotation that keeps
    the probe outside the box and the sweep spans on the box keeps the y axis. For -y the
    transform is 180 degrees about world x through ``center_mm`` (the organ box centre), so the
    probe moves to the opposite face of the box. ``None`` or +y gives the identity, which keeps
    every legacy sweep bit-for-bit unchanged.
    """
    if beam_world is None:
        return np.eye(4)
    target = np.asarray(beam_world, dtype=np.float64)
    norm = np.linalg.norm(target)
    if target.shape != (3,) or not np.isfinite(norm) or norm == 0:
        raise ValueError(f"beam_world must be a non-zero 3-vector, got {beam_world!r}")
    cos = float(np.clip(target[1] / norm, -1.0, 1.0))
    if cos > 1.0 - 1e-9:
        return np.eye(4)
    if cos < -1.0 + 1e-9:
        rot = rotation_matrix("x", np.pi)
        center = np.asarray(center_mm, dtype=np.float64)
        return make_pose(rot, center - rot @ center)
    raise ValueError(
        f"beam_world must point along world +y or -y, got {beam_world!r}: the probe stand-off and the "
        "sweep extents are measured along the organ box's y axis"
    )


def freehand_trajectory(
    spec: FreehandSpec,
    shape_hw: tuple[int, int],
    spacing_rc: tuple[float, float],
    top_center_mm: np.ndarray,
    rng: np.random.Generator,
) -> FreehandTrajectory:
    """True poses of a hand-held sweep around ``top_center_mm`` (legacy +y beam convention).

    Progress along the plane normal follows a smoothed triangle wave over ``extent_mm`` driven by
    a log-normal smooth hand speed, so passes reverse with a short deceleration. Wobble rotates
    the probe about its contact point; dropout bursts remove frames but keep their timestamps'
    gaps, like a frame grabber missing frames.
    """
    dt = 1.0 / spec.frame_rate_hz
    total_mm = spec.n_passes * spec.extent_mm
    # Over-provision samples, then cut where the travelled distance completes the last pass.
    n_max = int(np.ceil(4.0 * total_mm / (spec.speed_mm_s * dt))) + 8
    log_sd = float(np.sqrt(np.log1p(spec.speed_cv**2)))
    log_speed = smooth_noise(rng, n_max, 1.0 / dt, log_sd) - log_sd**2 / 2.0  # hand speed varies over ~1 s
    speed = spec.speed_mm_s * np.exp(log_speed)
    travelled = np.concatenate([[0.0], np.cumsum(speed[:-1] * dt)])
    n = int(np.searchsorted(travelled, total_mm, side="right"))
    n = max(n, 2)
    travelled = np.minimum(travelled[:n], total_mm)
    phase = np.mod(travelled, 2.0 * spec.extent_mm)
    position = np.where(phase <= spec.extent_mm, phase, 2.0 * spec.extent_mm - phase) - spec.extent_mm / 2.0
    if spec.turn_s > 0:
        position = gaussian_filter1d(position, spec.turn_s / dt / 2.0, mode="nearest")
    pass_index = np.minimum((travelled // spec.extent_mm).astype(int), spec.n_passes - 1)

    # Orientation that follows the skin: a smooth random function of the position along the sweep
    # (sampled on a 0.5 mm lattice spanning the extent with margin), read at every frame.
    lattice_mm = 0.5
    lattice = np.arange(-spec.extent_mm, spec.extent_mm + lattice_mm, lattice_mm)
    sigma_mm = spec.surface_scale_mm / lattice_mm

    def surface(sd_deg: float) -> np.ndarray:
        return np.interp(position, lattice, smooth_noise(rng, len(lattice), sigma_mm, sd_deg))

    sigma_t = spec.smoothness_s / dt
    tilt = np.deg2rad(surface(spec.surface_tilt_sd_deg) + smooth_noise(rng, n, sigma_t, spec.tilt_sd_deg))
    rock = np.deg2rad(surface(spec.surface_rock_sd_deg) + smooth_noise(rng, n, sigma_t, spec.rock_sd_deg))
    yaw = np.deg2rad(surface(spec.surface_yaw_sd_deg) + smooth_noise(rng, n, sigma_t, spec.yaw_sd_deg))
    lateral = smooth_noise(rng, n, sigma_t, spec.lateral_sd_mm)
    pressure = smooth_noise(rng, n, sigma_t, spec.pressure_sd_mm)

    rot0 = nominal_axes(spec.azimuth_deg)
    x_axis, y_axis, z_axis = rot0[:, 0], rot0[:, 1], rot0[:, 2]
    width_mm = shape_hw[1] * spacing_rc[1]
    local_top_center = np.array([width_mm / 2.0 - spacing_rc[1] / 2.0, 0.0, 0.0])
    poses = np.zeros((n, 4, 4))
    for i in range(n):
        contact = top_center_mm + z_axis * position[i] + x_axis * lateral[i] + y_axis * pressure[i]
        rot = rot0 @ _local_rotation(tilt[i], rock[i], yaw[i])
        poses[i] = make_pose(rot, contact - rot @ local_top_center)
    times = np.arange(n) * dt

    keep = np.ones(n, dtype=bool)
    if spec.dropout_per_s > 0:
        n_events = rng.poisson(spec.dropout_per_s * n * dt)
        starts = rng.integers(1, max(n - 1, 2), size=n_events)
        # Heavy-tailed gap lengths (log-normal frame counts): real records lose about half of the
        # 20 Hz frame slots, mostly one or two at a time, sometimes for a second or more.
        lengths = np.ceil(spec.dropout_median_frames * np.exp(spec.dropout_log_sd * rng.standard_normal(n_events)))
        lengths = np.clip(lengths, 1, spec.dropout_max_frames).astype(int)
        for start, length in zip(starts, lengths, strict=True):
            keep[start : min(start + length, n - 1)] = False
    keep[0] = keep[-1] = True
    return FreehandTrajectory(poses[keep], times[keep], pass_index[keep])


def perturb_poses(
    true_poses: np.ndarray,
    times_s: np.ndarray,
    spec: PoseErrorSpec,
    shape_hw: tuple[int, int],
    spacing_rc: tuple[float, float],
    rng: np.random.Generator,
) -> np.ndarray:
    """Observed poses ``P_obs = P_true @ E_cal @ E_track(t)``, errors about the image centre."""
    n = len(true_poses)
    centre = np.array([(shape_hw[1] - 1) * spacing_rc[1] / 2.0, (shape_hw[0] - 1) * spacing_rc[0] / 2.0, 0.0])
    to_centre = make_pose(np.eye(3), centre)
    from_centre = make_pose(np.eye(3), -centre)

    def about_centre(rotvec_rad: np.ndarray, translation: np.ndarray) -> np.ndarray:
        angle = float(np.linalg.norm(rotvec_rad))
        rot = np.eye(3) if angle == 0 else rotation_matrix(rotvec_rad / angle, angle)
        return to_centre @ make_pose(rot, translation) @ from_centre

    calibration = about_centre(
        np.deg2rad(spec.calibration_deg) * rng.standard_normal(3), spec.calibration_mm * rng.standard_normal(3)
    )
    # The drift is sampled on a uniform clock and read at the frame times, so dropouts keep the
    # error continuous across gaps exactly as a real tracker's would be.
    span = float(times_s[-1] - times_s[0]) if n > 1 else 0.0
    step = float(np.median(np.diff(times_s))) if n > 1 else 1.0
    clock = np.arange(int(np.ceil(span / step)) + 2) * step + float(times_s[0])
    sigma = spec.drift_s / step
    drift_t = np.stack([smooth_noise(rng, len(clock), sigma, sd) for sd in spec.drift_mm], axis=1)
    drift_r = np.stack([smooth_noise(rng, len(clock), sigma, spec.drift_deg) for _ in range(3)], axis=1)
    index = np.clip(np.rint((np.asarray(times_s) - clock[0]) / step).astype(int), 0, len(clock) - 1)
    jitter_t = rng.standard_normal((n, 3)) * np.asarray(spec.jitter_mm)
    jitter_r = rng.standard_normal((n, 3)) * spec.jitter_deg
    observed = np.empty_like(true_poses)
    for i in range(n):
        tracking = about_centre(np.deg2rad(drift_r[index[i]] + jitter_r[i]), drift_t[index[i]] + jitter_t[i])
        observed[i] = true_poses[i] @ calibration @ tracking
    # Re-orthonormalise so float drift never trips the strict rigidity check downstream.
    u, _, vt = np.linalg.svd(observed[:, :3, :3])
    observed[:, :3, :3] = u @ vt
    return observed


# ----------------------------------------------------------------------------- sweep
def freehand_sweep(
    intensity: Volume,
    labels: Volume | None,
    specs: Sequence[FreehandSpec],
    shape_hw: tuple[int, int],
    spacing_rc: tuple[float, float],
    probe_offset_mm: float,
    subject_id: str,
    *,
    dataset: str,
    beam_world: Sequence[float] | None = None,
    pose_error: PoseErrorSpec | None = None,
    seed: int = 0,
    metadata: dict[str, Any] | None = None,
) -> Sweep:
    """Resample hand-held sweeps of ``intensity`` at the true poses; return observed poses.

    Placement matches :func:`~sonovision.data.reslice.reslice_sweep`: every sweep is centred on
    the label box, the contact line ``probe_offset_mm`` outside it along y. ``beam_world`` (world
    +y or -y only, see :func:`beam_alignment`) picks the face: for TRUSTED, ``[0, -1, 0]`` puts the
    probe on the side of the original 3D probe so the beam travels the way the sound did.
    """
    from sonovision.data.reslice import foreground_bounds_mm, frame_validity  # avoid an import cycle

    if not specs:
        raise ValueError("At least one freehand sweep specification is required")
    if labels is not None:
        lo, hi = foreground_bounds_mm(labels)
    else:
        corners = intensity.grid.corners_world()
        lo, hi = corners.min(axis=0), corners.max(axis=0)
    center = (lo + hi) / 2.0
    radii = np.maximum((hi - lo) / 2.0, 1e-3)
    alignment = beam_alignment(beam_world, center)
    top_center = np.array([center[0], center[1] - radii[1] - probe_offset_mm, center[2]])

    images, masks, poses, frame_ids, sweep_ids, valid_fraction = [], [], [], [], [], []
    frames: dict[str, dict[str, Any]] = {}
    for index, spec in enumerate(specs):
        trajectory = freehand_trajectory(spec, shape_hw, spacing_rc, top_center, subject_rng(seed, subject_id, index))
        true_poses = np.einsum("ij,njk->nik", alignment, trajectory.poses)
        observed = (
            true_poses
            if pose_error is None
            else perturb_poses(
                true_poses,
                trajectory.times_s,
                pose_error,
                shape_hw,
                spacing_rc,
                subject_rng(seed, subject_id, 1000 + index),
            )
        )
        sweep_id = f"{ACQUISITION_MODEL}{index}"
        for i, (true_pose, observed_pose) in enumerate(zip(true_poses, observed, strict=True)):
            images.append(resample_plane(intensity, true_pose, shape_hw, spacing_rc, mode="linear", fill_value=0.0))
            if labels is not None:
                masks.append(resample_plane(labels, true_pose, shape_hw, spacing_rc, mode="nearest", fill_value=0))
            valid_fraction.append(float(frame_validity(intensity.grid, true_pose, shape_hw, spacing_rc).mean()))
            frame_id = f"{sweep_id}/{i:04d}"
            frames[frame_id] = {
                "time_s": float(trajectory.times_s[i]),
                "pass": int(trajectory.pass_index[i]),
                "true_pose": np.round(true_pose[:3], 9).tolist(),
            }
            poses.append(observed_pose)
            frame_ids.append(frame_id)
            sweep_ids.append(sweep_id)
    stacked = np.clip(np.stack(images).astype(np.float32), 0.0, 1.0)
    return Sweep(
        stacked,
        np.stack(poses),
        spacing_rc,
        subject_id,
        masks=None if labels is None else np.stack(masks).astype(np.uint8),
        labels=None if labels is None else dict(labels.labels or {}),
        frame_ids=frame_ids,
        sweep_ids=sweep_ids,
        pose_source="simulated",
        metadata={
            "dataset": dataset,
            "synthetic": False,
            # Frames are still resampled from the reference volume (at the true poses), so the
            # volume remains a valid intensity reference for the reconstruction.
            "acquisition": "resliced_reference_volume",
            "acquisition_model": ACQUISITION_MODEL,
            "acquisition_note": (
                "hand-held trajectories resliced from one real 3D volume at the true poses; the sweep "
                "carries observed (tracking-error) poses; no view-dependent acoustics are simulated"
            ),
            "frame": {"shape_hw": list(shape_hw), "spacing_rc": list(spacing_rc), "probe_offset_mm": probe_offset_mm},
            "beam_world": None if beam_world is None else [float(v) for v in beam_world],
            "freehand": [asdict(spec) for spec in specs],
            "pose_error": None if pose_error is None else asdict(pose_error),
            "seed": int(seed),
            "placement_bounds_mm": {"min_xyz": lo.tolist(), "max_xyz": hi.tolist()},
            "frame_valid_fraction": valid_fraction,
            "frames": frames,
            **(metadata or {}),
        },
    )


def true_poses_of(sweep: Sweep) -> np.ndarray | None:
    """True poses ``[N, 4, 4]`` of a freehand sweep (or any subset of it), else ``None``."""
    frames = sweep.metadata.get("frames")
    if not isinstance(frames, dict) or sweep.frame_ids is None:
        return None
    if any(fid not in frames for fid in sweep.frame_ids):
        return None
    out = np.tile(np.eye(4), (len(sweep), 1, 1))
    for i, fid in enumerate(sweep.frame_ids):
        out[i, :3] = np.asarray(frames[fid]["true_pose"], dtype=np.float64)
    return out
