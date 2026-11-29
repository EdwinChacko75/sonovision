"""Shared fixtures: small deterministic synthetic cases that run quickly on CPU."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from sonovision.data.synthetic import FrameSimConfig, PhantomConfig, SweepSpec, SyntheticCase, generate_synthetic_case

#: One-subject synthetic dataset config shared by the viewer tests (runs, references and cohort).
VIEWER_DATA = {
    "_target_": "sonovision.data.datasets.synthetic.SyntheticSweepDataset",
    "n_subjects": 1,
    "base_seed": 1000,
    "phantom": {"shape_zyx": [40, 48, 48], "spacing_xyz": [1.6, 1.6, 1.6], "organ_radii_mm": [26.0, 17.0, 20.0]},
    "frames": {"shape_hw": [40, 48], "spacing_rc": [1.6, 1.6]},
    "sweeps": [
        {"kind": "linear", "n_frames": 12, "extent_mm": 48.0},
        {"kind": "linear", "n_frames": 12, "extent_mm": 48.0, "azimuth_deg": 90.0},
    ],
}
VIEWER_SUBJECT = "synthetic_001000"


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


FAKE_AWS = """import json, os, sys, time
with open(os.environ["FAKE_AWS_LOG"], "a") as log:
    log.write(json.dumps(sys.argv[1:]) + "\\n")
time.sleep(float(os.environ.get("FAKE_AWS_SLEEP", "0")))
sys.exit(int(os.environ.get("FAKE_AWS_EXIT", "0")))
"""


def install_fake_aws(bin_dir: Path) -> Path:
    """An ``aws`` in ``bin_dir`` that appends its arguments to ``$FAKE_AWS_LOG`` instead of talking to S3.

    A ``/bin/sh`` wrapper runs the Python stub, so an interpreter path with spaces works; the stub is
    executed once as a probe and the test is skipped where the temporary filesystem forbids execution.
    """
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / "aws_stub.py"
    script.write_text(FAKE_AWS)
    stub = bin_dir / "aws"
    stub.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    probe = bin_dir / "probe.log"
    env = {k: v for k, v in os.environ.items() if not k.startswith("FAKE_AWS_")}  # a developer's shell must not skip us
    try:
        subprocess.run([str(stub), "probe"], env={**env, "FAKE_AWS_LOG": str(probe)}, check=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        pytest.skip(f"cannot execute a stub under {bin_dir}: {exc}")
    probe.unlink()
    return stub


@pytest.fixture
def fake_aws_installer():
    return install_fake_aws


def make_viewer_run(root: Path, name: str, reconstructor, seed: int = 0, segmenter=None) -> Path:
    """A finished run directory (pipeline outputs + resolved config) of the viewer test subject.

    ``segmenter`` defaults to the threshold baseline (volume route); pass a ``SweepSegmenter`` for the
    frames route.
    """
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    from sonovision.pipeline import run_case
    from sonovision.seg.threshold import ThresholdSegmenter

    case = instantiate(OmegaConf.create(VIEWER_DATA)).load(VIEWER_SUBJECT)
    run = root / name
    run_case(
        case,
        reconstructor,
        ThresholdSegmenter(min_component_voxels=20) if segmenter is None else segmenter,
        run / VIEWER_SUBJECT,
        withheld_fraction=0.25,
        seed=seed,
    )
    OmegaConf.save(OmegaConf.create({"data": VIEWER_DATA}), run / "config.yaml")
    return run


@pytest.fixture(scope="session")
def viewer_runs(tmp_path_factory) -> dict[str, Path]:
    """A volume-rendered (compounding) and a model-rendered (IDW) run of the same subject and frames."""
    from sonovision.recon.compounding import CompoundingReconstructor
    from sonovision.recon.idw import IDWReconstructor

    root = tmp_path_factory.mktemp("viewer_runs")
    return {
        "compounding": make_viewer_run(
            root, "compounding", CompoundingReconstructor(grid_spacing_xyz=(1.6, 1.6, 1.6), kernel_radius_mm=2.4)
        ),
        "idw": make_viewer_run(root, "idw", IDWReconstructor(grid_spacing_xyz=(1.6, 1.6, 1.6))),
    }
