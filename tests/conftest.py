"""Shared fixtures: small deterministic synthetic cases that run quickly on CPU."""

from __future__ import annotations

import numpy as np
import pytest

from sonovision.data.synthetic import FrameSimConfig, PhantomConfig, SweepSpec, SyntheticCase, generate_synthetic_case


@pytest.fixture(scope="session")
def tiny_phantom_cfg() -> PhantomConfig:
    return PhantomConfig(shape_zyx=(40, 48, 48), spacing_xyz=(1.6, 1.6, 1.6), organ_radii_mm=(26.0, 17.0, 20.0))


@pytest.fixture(scope="session")
def tiny_frame_cfg() -> FrameSimConfig:
    return FrameSimConfig(shape_hw=(40, 48), spacing_rc=(1.6, 1.6))


@pytest.fixture(scope="session")
def tiny_case(tiny_phantom_cfg: PhantomConfig, tiny_frame_cfg: FrameSimConfig) -> SyntheticCase:
    sweeps = [
        SweepSpec(kind="linear", n_frames=12, extent_mm=48.0),
        SweepSpec(kind="linear", n_frames=12, extent_mm=48.0, azimuth_deg=90.0),
    ]
    return generate_synthetic_case(tiny_phantom_cfg, sweeps, tiny_frame_cfg, seed=7, subject_id="tiny")


@pytest.fixture(scope="session")
def small_case() -> SyntheticCase:
    """Default-sized phantom (80 mm cube at 1 mm) with three sweeps; ~0.5 s to generate."""
    sweeps = [
        SweepSpec(kind="linear", n_frames=24, extent_mm=50.0),
        SweepSpec(kind="linear", n_frames=24, extent_mm=50.0, azimuth_deg=90.0),
        SweepSpec(kind="fan", n_frames=12, angle_deg=50.0, azimuth_deg=45.0),
    ]
    return generate_synthetic_case(seed=3, sweeps=sweeps, subject_id="small")


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)
