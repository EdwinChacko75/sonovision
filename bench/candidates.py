"""Candidate datasets for SonoVision, loaded into ONE common form so they can be screened fairly.

Common form = the team repo's `sonovision.data.types.Sweep` (frames, poses, pixel spacing,
optional per-frame masks, sweep ids) plus an optional 3D reference label `Volume`.
Using the team types means whatever dataset wins can drop straight into Edwin's pipeline.

Each candidate also has a CARD: facts that cannot be computed from the files (organ, motion,
license, access, size). Cards come from the dataset pages; re-check them before citing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DATA_ROOT = Path("/datasets")  # mounted on the DGX; each downloaded dataset gets a subfolder


@dataclass
class Subject:
    name: str
    sweep: object  # sonovision.data.types.Sweep
    reference_labels: object | None = None  # sonovision.data.types.Volume, evaluation only


@dataclass
class Card:
    organ: str
    real_or_simulated: str
    intrinsic_motion: str  # proposal constraint C1
    healthy_subjects: str  # C2
    license: str  # C4
    access: str
    approx_size: str
    labels_claimed: str
    source: str
    notes: str = ""


CARDS: dict[str, Card] = {
    "ultranerf_studio_bundled": Card(
        organ="liver (simulated from CT)", real_or_simulated="simulated",
        intrinsic_motion="none (simulation)", healthy_subjects="n/a (one simulated volume)",
        license="MIT (software); data terms unverified", access="already on DGX",
        approx_size="110 MB", labels_claimed="none",
        source="https://github.com/mfazampour/UltraNeRF-Studio (commit ec78eac)",
        notes="2 sweeps (l2, r2), 200 frames each, different beam tilt.",
    ),
    "team_phantom": Card(
        organ="generic ellipsoid organ + vessels + cyst", real_or_simulated="synthetic (team generator)",
        intrinsic_motion="none", healthy_subjects="n/a", license="team code",
        access="generated on the fly", approx_size="generated",
        labels_claimed="frame masks + 3D reference label volume",
        source="EdwinChacko75/sonovision data/synthetic.py",
        notes="Software check only. Never report as anatomy.",
    ),
    "ultranerf_liver_full": Card(
        organ="liver (simulated from CT with ImFusion)", real_or_simulated="simulated",
        intrinsic_motion="none (simulation)", healthy_subjects="unknown",
        license="unverified", access="Google Drive folder linked in the proposal (ref [4])",
        approx_size="unknown until listed", labels_claimed="unverified (CT source suggests labels may exist)",
        source="https://drive.google.com/drive/folders/1aDc3wA2gugUKS6IABsH_TNWQ5Ijk7tmi",
        notes="Proposal cites 1,400 frames; UlRe-NeRF describes 7 sweeps x 200 frames.",
    ),
    "segthy_us": Card(
        organ="thyroid (+ carotid, jugular)", real_or_simulated="real, healthy volunteers",
        intrinsic_motion="minimal (thyroid); vessels pulsate", healthy_subjects="yes (sub-dataset 1, 28 volunteers)",
        license="CC BY", access="public download (TUM CAMP page / Academic Torrents)",
        approx_size="US_data.zip ~18.6 GB", labels_claimed="thyroid, carotid artery, jugular vein",
        source="https://www.cs.cit.tum.de/camp/publications/segthy-dataset/ (Krönke et al., PLOS ONE 2022)",
        notes="Downloaded 2026-11-25 (19.7 GB). Release has compounded 3D volumes only (0.12 mm), "
              "33 expert-labelled scans + 505 network-labelled. We reslice volumes into 2 perpendicular "
              "sweeps; frames are cleaner than raw freehand frames. Labels: 1 thyroid, 2/3 vessels.",
    ),
    "liverusrecon": Card(
        organ="liver", real_or_simulated="real, healthy", intrinsic_motion="respiratory",
        healthy_subjects="yes (134)", license="academic, on request", access="email the authors",
        approx_size="unknown", labels_claimed="CT-derived liver masks (radiologist)",
        source="MICCAI 2024, Sivayogaraj et al.",
        notes="Only 3 partial 2D views per subject; few-view, not dense sweeps.",
    ),
    "tus_rec_2024": Card(
        organ="forearm", real_or_simulated="real", intrinsic_motion="none",
        healthy_subjects="yes (volunteers)", license="challenge research use only, no commercial",
        access="Zenodo", approx_size=">45 GB", labels_claimed="none",
        source="https://github-pages.ucl.ac.uk/tus-rec-challenge/TUS-REC2024",
        notes="Optical-tracked poses, but not an organ and no labels.",
    ),
}


# ----------------------------------------------------------------------------- adapters
def _relaxed_team_types():
    from bench.methods.team_compounding import _relax_rigidity_check

    _relax_rigidity_check()
    import sonovision.data.types as t

    return t


def load_ultranerf_studio(data_root="/data", downsample=4) -> list[Subject]:
    """Both bundled sweeps as one subject, converted to the team pixel convention."""
    from bench.data import load_sweep
    from bench.methods.team_compounding import plane_geometry, shifted_poses

    t = _relaxed_team_types()
    spacing, _ = plane_geometry(downsample)
    parts = [load_sweep(data_root, s, downsample) for s in ("l2", "r2")]
    sweep = t.Sweep(
        images=np.concatenate([p.images for p in parts]).astype(np.float32),
        poses=np.concatenate([shifted_poses(p.poses, downsample) for p in parts]),
        spacing_rc=spacing, subject_id="ultranerf_studio_liver_sim",
        sweep_ids=[p.name for p in parts for _ in range(p.n_frames)],
        pose_source="simulated", metadata={"synthetic": True},
    )
    return [Subject("ultranerf_studio_liver_sim", sweep)]


def load_team_phantom(n_subjects=3, base_seed=1000) -> list[Subject]:
    from sonovision.data.synthetic import SweepSpec, generate_synthetic_case

    sweeps = [SweepSpec(kind="linear", n_frames=32, azimuth_deg=0.0),
              SweepSpec(kind="linear", n_frames=32, azimuth_deg=90.0),
              SweepSpec(kind="fan", n_frames=16, angle_deg=50.0, azimuth_deg=45.0)]
    out = []
    for i in range(n_subjects):
        case = generate_synthetic_case(sweeps=sweeps, seed=base_seed + i)
        out.append(Subject(case.sweep.subject_id, case.sweep, case.label_volume))
    return out


def load_segthy(max_cases: int = 6) -> list[Subject]:
    """Expert-labelled SegThy volumes, one subject per lobe scan. Spread picks across volunteers."""
    from bench.segthy import list_cases, load_case

    cases = list_cases()
    picks = cases[:: max(1, len(cases) // max_cases)][:max_cases]
    out = []
    for case in picks:
        sweep, ref = load_case(case)
        out.append(Subject(case, sweep, ref))
    return out


def _needs_download(name: str):
    def load(**_):
        raise FileNotFoundError(f"{name}: not downloaded yet (expected under {DATA_ROOT / name}). "
                                f"Adapter is written after the files are inspected.")
    return load


ADAPTERS = {
    "ultranerf_studio_bundled": load_ultranerf_studio,
    "team_phantom": load_team_phantom,
    "ultranerf_liver_full": _needs_download("ultranerf_liver_full"),
    "segthy_us": load_segthy,
    "liverusrecon": _needs_download("liverusrecon"),
    "tus_rec_2024": _needs_download("tus_rec_2024"),
}
