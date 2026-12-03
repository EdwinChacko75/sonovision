#!/usr/bin/env python3
"""Write a finished run of the synthetic phantom, for trying the export and the page without patient data.

It is the same kind of run the pipeline writes (compounding, threshold segmentation, withheld frames,
metrics.json, config.yaml), made from the synthetic phantom (organ, vessel, cyst), so every layer of
the page can be checked on a laptop. Needs no GPU and no torch:

    python web/scripts/make_demo_run.py /tmp/sv-demo
    python web/scripts/export_run.py /tmp/sv-demo/compounding --subject synthetic_001000 --mask expert -o demo.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

from hydra.utils import instantiate
from omegaconf import OmegaConf

from sonovision.pipeline import run_case
from sonovision.recon.compounding import CompoundingReconstructor
from sonovision.seg.threshold import ThresholdSegmenter

SUBJECT = "synthetic_001000"
DATA = {
    "_target_": "sonovision.data.datasets.synthetic.SyntheticSweepDataset",
    "n_subjects": 1,
    "base_seed": 1000,
    "phantom": {"shape_zyx": [64, 80, 80], "spacing_xyz": [1.0, 1.0, 1.0]},
    "frames": {"shape_hw": [64, 80], "spacing_rc": [1.0, 1.0]},
    "sweeps": [
        {"kind": "linear", "n_frames": 40, "extent_mm": 60.0},
        {"kind": "linear", "n_frames": 40, "extent_mm": 60.0, "azimuth_deg": 90.0},
        {"kind": "fan", "n_frames": 20, "angle_deg": 50.0, "azimuth_deg": 45.0},
    ],
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="Folder to write the run into (as <root>/compounding).")
    args = parser.parse_args()
    run = args.root / "compounding"
    case = instantiate(OmegaConf.create(DATA)).load(SUBJECT)
    run_case(
        case,
        CompoundingReconstructor(grid_spacing_xyz=(1.0, 1.0, 1.0), kernel_radius_mm=2.0),
        ThresholdSegmenter(threshold=0.4, smoothing_sigma_vox=2.0, min_component_voxels=50),
        run / SUBJECT,
        withheld_fraction=0.2,
        seed=0,
    )
    OmegaConf.save(OmegaConf.create({"data": DATA}), run / "config.yaml")
    print(f"wrote {run} (subject {SUBJECT})")


if __name__ == "__main__":
    main()
