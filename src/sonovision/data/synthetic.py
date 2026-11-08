"""Synthetic ultrasound phantom generation for deterministic development and testing.

The generator is **not** a physically accurate ultrasound simulator. It produces a
self-consistent synthetic case that exercises every stage of the pipeline:

1. a 3D integer *label volume* (synthetic organ, tubular vessels, an anechoic cyst),
2. a 3D *echogenicity volume* derived from the labels (tissue base intensity, smooth 3D texture,
   bright interfaces) that is identical for every viewing direction, so that reconstruction from
   the frames is well-posed and the volume can serve as a reference,
3. 2D frames obtained by slicing the echogenicity volume at known rigid poses, then applying
   ultrasound-like degradations: view-dependent interface brightness, depth attenuation,
   anisotropic point-spread blur, multiplicative (speckle-like) noise, additive noise and an
   optional sector mask,
4. per-frame label masks obtained by nearest-neighbour slicing of the label volume.

Synthetic results validate software behaviour only; they must never be reported as experimental
results on real ultrasound data (see ``docs/assumptions.md``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter

from sonovision.data.types import Sweep, Volume, VolumeGrid
from sonovision.geometry.transforms import frame_depth_mm, make_pose, resample_plane, rotation_matrix

PHANTOM_LABELS: dict[int, str] = {1: "organ", 2: "vessel", 3: "cyst"}
"""Label names of the synthetic phantom (0 is background tissue). Names are deliberately
generic: the phantom is liver-*like* in layout but is not an anatomical model."""

SweepKind = Literal["linear", "fan", "rotational"]


@dataclass
class PhantomConfig:
    """Geometry and appearance of the synthetic phantom volume."""

    shape_zyx: tuple[int, int, int] = (80, 80, 80)
    spacing_xyz: tuple[float, float, float] = (1.0, 1.0, 1.0)
    organ_radii_mm: tuple[float, float, float] = (28.0, 18.0, 22.0)
    organ_center_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    organ_surface_wobble: float = 0.08
    n_vessels: int = 3
    vessel_radius_mm: float = 2.5
    cyst_radii_mm: tuple[float, float, float] = (5.0, 7.0, 5.0)
    cyst_center_mm: tuple[float, float, float] = (12.0, 3.0, 6.0)
    base_intensity: dict[int, float] = field(default_factory=lambda: {0: 0.30, 1: 0.52, 2: 0.06, 3: 0.04})
    texture_sigma_mm: float = 1.5
    texture_strength: float = 0.12
    interface_strength: float = 0.30
    interface_sigma_mm: float = 0.8


@dataclass
class SweepSpec:
    """One acquisition sweep of the synthetic probe."""

    kind: SweepKind = "linear"
    n_frames: int = 32
    extent_mm: float = 50.0
    angle_deg: float = 40.0
    azimuth_deg: float = 0.0
    tilt_deg: float = 0.0
    lateral_offset_mm: float = 0.0
    elevation_offset_mm: float = 0.0


@dataclass
class FrameSimConfig:
    """Frame geometry and ultrasound-like degradation parameters."""

    shape_hw: tuple[int, int] = (64, 80)
    spacing_rc: tuple[float, float] = (1.0, 1.0)
    probe_offset_mm: float = 8.0
    attenuation_per_mm: float = 0.006
    view_dependent_interface: float = 0.35
    psf_sigma_rc_px: tuple[float, float] = (0.6, 1.2)
    speckle_shape: float = 12.0
    speckle_sigma_px: float = 0.7
    noise_std: float = 0.01
    sector: bool = False
    sector_half_angle_deg: float = 35.0


@dataclass
class SyntheticCase:
    """A generated subject: frames with poses plus reference volumes for evaluation only."""

    sweep: Sweep
    label_volume: Volume
    intensity_volume: Volume
    config: dict[str, Any]


# --------------------------------------------------------------------------- label volume
def _centered_grid(cfg: PhantomConfig) -> VolumeGrid:
    shape_xyz = np.array(cfg.shape_zyx[::-1], dtype=np.float64)
    spacing = np.array(cfg.spacing_xyz, dtype=np.float64)
    origin = -(shape_xyz - 1.0) * spacing / 2.0
    return VolumeGrid(shape_zyx=cfg.shape_zyx, spacing_xyz=cfg.spacing_xyz, origin_xyz=tuple(origin.tolist()))


def _smooth_noise(rng: np.random.Generator, shape: tuple[int, ...], sigma_vox: float) -> np.ndarray:
    noise = rng.standard_normal(shape)
    if sigma_vox > 0:
        noise = gaussian_filter(noise, sigma=sigma_vox)
    std = noise.std()
    return noise / std if std > 0 else noise


def make_label_volume(cfg: PhantomConfig, rng: np.random.Generator) -> Volume:
    """Build the synthetic label volume (0 background, 1 organ, 2 vessel, 3 cyst)."""
    grid = _centered_grid(cfg)
    coords = grid.voxel_centers_world()  # [D, H, W, 3]
    rel = (coords - np.asarray(cfg.organ_center_mm)) / np.asarray(cfg.organ_radii_mm)
    radial = np.sqrt((rel**2).sum(axis=-1))
    wobble = 1.0 + cfg.organ_surface_wobble * _smooth_noise(rng, grid.shape_zyx, sigma_vox=6.0 / min(cfg.spacing_xyz))
    organ = radial <= wobble
    labels = np.zeros(grid.shape_zyx, dtype=np.uint8)
    labels[organ] = 1

    # Tubular vessels: straight segments through random interior points.
    for _ in range(cfg.n_vessels):
        point = np.asarray(cfg.organ_center_mm) + rng.uniform(-0.4, 0.4, size=3) * np.asarray(cfg.organ_radii_mm)
        direction = rng.standard_normal(3)
        direction /= np.linalg.norm(direction)
        offset = coords - point
        along = offset @ direction
        perp = offset - along[..., None] * direction
        dist = np.linalg.norm(perp, axis=-1)
        labels[(dist <= cfg.vessel_radius_mm) & organ] = 2

    cyst_rel = (coords - np.asarray(cfg.cyst_center_mm)) / np.asarray(cfg.cyst_radii_mm)
    cyst = (cyst_rel**2).sum(axis=-1) <= 1.0
    labels[cyst & organ] = 3
    return Volume(array=labels, grid=grid, kind="label", labels=dict(PHANTOM_LABELS))


def make_intensity_volume(labels: Volume, cfg: PhantomConfig, rng: np.random.Generator) -> Volume:
    """Derive the view-independent echogenicity volume from the labels."""
    arr = labels.array
    spacing = np.asarray(labels.grid.spacing_xyz)
    base = np.zeros(arr.shape, dtype=np.float32)
    for value, base_value in cfg.base_intensity.items():
        base[arr == value] = base_value
    texture = _smooth_noise(rng, arr.shape, sigma_vox=cfg.texture_sigma_mm / float(spacing.mean()))
    tissue = np.isin(arr, [0, 1])
    intensity = base * (1.0 + cfg.texture_strength * texture * tissue)
    # Interfaces: morphological gradient of the label map, smoothed to a thin bright band.
    boundary = np.zeros(arr.shape, dtype=np.float32)
    for value in np.unique(arr):
        region = arr == value
        edge = region & ~binary_erosion(region)
        boundary = np.maximum(boundary, edge.astype(np.float32))
    boundary = gaussian_filter(boundary, sigma=cfg.interface_sigma_mm / float(spacing.mean()))
    if boundary.max() > 0:
        boundary /= boundary.max()
    intensity = intensity + cfg.interface_strength * boundary
    intensity = np.clip(intensity, 0.0, 1.0).astype(np.float32)
    return Volume(
        array=intensity, grid=labels.grid, kind="intensity", metadata={"boundary_strength": cfg.interface_strength}
    )


def _interface_fields(labels: Volume, cfg: PhantomConfig) -> tuple[Volume, Volume]:
    """Boundary strength (scalar) and unit normal field (3 channels stacked as separate volumes)."""
    arr = labels.array
    spacing = np.asarray(labels.grid.spacing_xyz)
    sigma_vox = max(cfg.interface_sigma_mm, 1.0) / float(spacing.mean())
    indicator = gaussian_filter((arr > 0).astype(np.float32), sigma=sigma_vox)
    gz, gy, gx = np.gradient(indicator, *labels.grid.spacing_zyx)
    grad = np.stack([gx, gy, gz], axis=-1)
    mag = np.linalg.norm(grad, axis=-1)
    normal = grad / np.maximum(mag[..., None], 1e-8)
    strength = mag / max(float(mag.max()), 1e-8)
    strength_vol = Volume(array=strength.astype(np.float32), grid=labels.grid)
    normal_vol = Volume(array=np.ascontiguousarray(normal.astype(np.float32)[..., 0]), grid=labels.grid)
    # Pack the three normal components into metadata to avoid a multi-channel Volume type.
    normal_vol.metadata["components"] = [np.ascontiguousarray(normal.astype(np.float32)[..., i]) for i in range(3)]
    return strength_vol, normal_vol


# --------------------------------------------------------------------------- poses
def _frame_axes(azimuth_deg: float, tilt_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lateral (x), depth (y) and normal (z) world axes of a probe rotated about the depth axis."""
    r_az = rotation_matrix("y", np.deg2rad(azimuth_deg))
    r_tilt = rotation_matrix(r_az @ np.array([1.0, 0, 0]), np.deg2rad(tilt_deg))
    rot = r_tilt @ r_az
    return rot[:, 0], rot[:, 1], rot[:, 2]


def make_sweep_poses(spec: SweepSpec, frame_cfg: FrameSimConfig, phantom_cfg: PhantomConfig) -> np.ndarray:
    """Poses ``[N, 4, 4]`` (frame mm -> world mm) of one synthetic sweep.

    The probe sits above the organ (negative world y) looking down (+y is depth). ``azimuth_deg``
    rotates the whole sweep about the depth axis so that several sweeps intersect at angles.
    """
    _h, w = frame_cfg.shape_hw
    width_mm = w * frame_cfg.spacing_rc[1]
    x_axis, y_axis, z_axis = _frame_axes(spec.azimuth_deg, spec.tilt_deg)
    rot0 = np.stack([x_axis, y_axis, z_axis], axis=1)
    y_top = phantom_cfg.organ_center_mm[1] - phantom_cfg.organ_radii_mm[1] - frame_cfg.probe_offset_mm
    top_center = np.array([phantom_cfg.organ_center_mm[0], y_top, phantom_cfg.organ_center_mm[2]], dtype=np.float64)
    top_center = top_center + x_axis * spec.lateral_offset_mm + z_axis * spec.elevation_offset_mm
    local_top_center = np.array([width_mm / 2.0 - frame_cfg.spacing_rc[1] / 2.0, 0.0, 0.0])
    n = spec.n_frames
    if n < 1:
        raise ValueError("n_frames must be >= 1")
    poses = np.zeros((n, 4, 4))
    if spec.kind == "linear":
        offsets = np.linspace(-spec.extent_mm / 2.0, spec.extent_mm / 2.0, n) if n > 1 else np.zeros(1)
        for i, off in enumerate(offsets):
            center = top_center + z_axis * off
            poses[i] = make_pose(rot0, center - rot0 @ local_top_center)
    elif spec.kind in ("fan", "rotational"):
        angles = np.deg2rad(np.linspace(-spec.angle_deg / 2.0, spec.angle_deg / 2.0, n)) if n > 1 else np.zeros(1)
        axis = x_axis if spec.kind == "fan" else y_axis
        for i, ang in enumerate(angles):
            rot = rotation_matrix(axis, ang) @ rot0
            poses[i] = make_pose(rot, top_center - rot @ local_top_center)
    else:
        raise ValueError(f"unknown sweep kind {spec.kind!r}")
    return poses


# --------------------------------------------------------------------------- frame simulation
def _sector_mask(shape_hw: tuple[int, int], spacing_rc: tuple[float, float], half_angle_deg: float) -> np.ndarray:
    h, w = shape_hw
    rows, cols = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    x = (cols - (w - 1) / 2.0) * spacing_rc[1]
    y = (rows + 1.0) * spacing_rc[0]
    angle = np.degrees(np.arctan2(np.abs(x), y))
    return angle <= half_angle_deg


def simulate_frame(
    intensity: Volume,
    labels: Volume,
    pose: np.ndarray,
    frame_cfg: FrameSimConfig,
    rng: np.random.Generator,
    interface_fields: tuple[Volume, Volume] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Render one ultrasound-like frame and its label mask at ``pose``."""
    shape_hw, spacing_rc = frame_cfg.shape_hw, frame_cfg.spacing_rc
    img: np.ndarray = resample_plane(intensity, pose, shape_hw, spacing_rc, mode="linear", fill_value=0.0)
    mask = resample_plane(labels, pose, shape_hw, spacing_rc, mode="nearest", fill_value=0).astype(np.uint8)
    if interface_fields is not None and frame_cfg.view_dependent_interface > 0:
        strength_vol, normal_vol = interface_fields
        from sonovision.geometry.transforms import frame_pixel_centers_world, sample_volume_at_world_points

        pts = frame_pixel_centers_world(pose, shape_hw, spacing_rc)
        strength = sample_volume_at_world_points(strength_vol, pts, mode="linear")
        comps = normal_vol.metadata["components"]
        normal = np.stack(
            [sample_volume_at_world_points(Volume(c, labels.grid), pts, mode="linear") for c in comps], axis=-1
        )
        beam = np.asarray(pose)[:3, 1]
        alignment = np.abs(normal @ beam)
        img = img + frame_cfg.view_dependent_interface * strength * alignment
    depth = frame_depth_mm(shape_hw, spacing_rc)
    img = img * np.exp(-frame_cfg.attenuation_per_mm * depth)
    if any(s > 0 for s in frame_cfg.psf_sigma_rc_px):
        img = gaussian_filter(img, sigma=frame_cfg.psf_sigma_rc_px)
    if frame_cfg.speckle_shape > 0:
        speckle = rng.gamma(frame_cfg.speckle_shape, 1.0 / frame_cfg.speckle_shape, size=img.shape)
        if frame_cfg.speckle_sigma_px > 0:
            speckle = gaussian_filter(speckle, sigma=frame_cfg.speckle_sigma_px)
            speckle = speckle / max(float(speckle.mean()), 1e-8)
        img = img * speckle
    if frame_cfg.noise_std > 0:
        img = img + rng.normal(0.0, frame_cfg.noise_std, size=img.shape)
    if frame_cfg.sector:
        sector = _sector_mask(shape_hw, spacing_rc, frame_cfg.sector_half_angle_deg)
        img = img * sector
        mask = mask * sector
    return np.clip(img, 0.0, 1.0).astype(np.float32), mask.astype(np.uint8)


def generate_synthetic_case(
    phantom_cfg: PhantomConfig | None = None,
    sweeps: list[SweepSpec] | None = None,
    frame_cfg: FrameSimConfig | None = None,
    seed: int = 0,
    subject_id: str | None = None,
) -> SyntheticCase:
    """Generate a complete synthetic subject deterministically from ``seed``."""
    phantom_cfg = phantom_cfg or PhantomConfig()
    frame_cfg = frame_cfg or FrameSimConfig()
    sweeps = sweeps or [
        SweepSpec(kind="linear", n_frames=32, azimuth_deg=0.0),
        SweepSpec(kind="linear", n_frames=32, azimuth_deg=90.0),
    ]
    rng = np.random.default_rng(seed)
    labels = make_label_volume(phantom_cfg, rng)
    intensity = make_intensity_volume(labels, phantom_cfg, rng)
    fields = _interface_fields(labels, phantom_cfg) if frame_cfg.view_dependent_interface > 0 else None
    images, masks, poses, sweep_ids = [], [], [], []
    for s_idx, spec in enumerate(sweeps):
        sweep_poses = make_sweep_poses(spec, frame_cfg, phantom_cfg)
        for pose in sweep_poses:
            img, mask = simulate_frame(intensity, labels, pose, frame_cfg, rng, fields)
            images.append(img)
            masks.append(mask)
            poses.append(pose)
            sweep_ids.append(f"{spec.kind}{s_idx}")
    subject = subject_id or f"synthetic_{seed:04d}"
    config = {
        "seed": seed,
        "phantom": asdict(phantom_cfg),
        "frames": asdict(frame_cfg),
        "sweeps": [asdict(s) for s in sweeps],
    }
    sweep = Sweep(
        images=np.stack(images).astype(np.float32),
        poses=np.stack(poses),
        spacing_rc=frame_cfg.spacing_rc,
        subject_id=subject,
        masks=np.stack(masks).astype(np.uint8),
        labels=dict(PHANTOM_LABELS),
        sweep_ids=sweep_ids,
        pose_source="simulated",
        metadata={
            "dataset": "synthetic",
            "synthetic": True,
            "generator": "sonovision.data.synthetic",
            "config": config,
        },
    )
    return SyntheticCase(sweep=sweep, label_volume=labels, intensity_volume=intensity, config=config)
