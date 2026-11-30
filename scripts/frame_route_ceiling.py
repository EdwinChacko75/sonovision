"""Frames-route ceiling: a perfect 2D segmenter (the expert frame masks) fused like the route.

EVALUATION ONLY, never a method row: it uses expert masks of the scored subjects. For each subject of
a finished evaluation run, the fitting frames' expert masks are compounded with the locked fusion
compounder onto that run's grid (the same fitting frames, re-derived from the run's withheld policy
and checked against its recorded frame ids), thresholded, optionally reduced to the largest
component, and scored with the pipeline's scorer against the run's reference labels. Also reports
the share of reference organ inside the fused support and the run's own recorded Dice.

    python scripts/frame_route_ceiling.py outputs/trusted-dynunet-v1-test --out outputs/frame-route-ceiling
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from hydra.utils import instantiate
from omegaconf import OmegaConf

from sonovision.data.types import Volume
from sonovision.eval.protocols import split_withheld
from sonovision.eval.segmentation import reference_fraction_inside, score_labels
from sonovision.eval.thresholds import WHOLE_ORGAN, case_dirs, reference_labels, threshold_probability
from sonovision.eval.types import MetricReport
from sonovision.recon.compounding import CompoundingReconstructor
from sonovision.seg.fusion import fuse_frame_probabilities
from sonovision.viz.scene import load_viewer_run


def _fitting(cfg, case, metadata):
    policy = metadata.get("withheld_policy") or {
        "mode": "fraction",
        "fraction": float(cfg.withheld_fraction),
        "seed": int(metadata["seed"]),
    }
    if policy.get("mode", "fraction") != "fraction":
        raise SystemExit(f"withheld policy {policy} is not supported here (fraction protocol only)")
    fitting, _ = split_withheld(case.sweep, float(policy["fraction"]), int(policy["seed"]))
    if list(fitting.frame_ids or []) != list(metadata["fitting_frame_ids"]):
        raise SystemExit(f"{case.subject_id}: re-derived fitting frames differ from the scored run's")
    return fitting


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="finished evaluation run (its grid and fitting frames are used)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--thresholds", default="0.3,0.5")
    parser.add_argument("--subjects", help="comma-separated subset")
    args = parser.parse_args(argv)
    cfg = OmegaConf.load(args.run / "config.yaml")
    thresholds = [float(t) for t in args.thresholds.split(",")]
    wanted = None if not args.subjects else set(args.subjects.split(","))
    fusion = CompoundingReconstructor()  # the locked baseline the frames route fuses with
    rows = []
    for case_dir in case_dirs(args.run):
        subject = case_dir.name
        if wanted is not None and subject not in wanted:
            continue
        data = OmegaConf.to_container(cfg.data, resolve=True)
        if "subjects" in data:  # adapters that take a subject filter load one kidney instead of all
            data["subjects"] = [subject]
        case = instantiate(OmegaConf.create(data)).load(subject)
        metadata = json.loads((case_dir / "metadata.json").read_text())
        fitting = _fitting(cfg, case, metadata)
        masks = (np.asarray(fitting.masks) > 0).astype(np.float32)
        images_only = replace(
            fitting, masks=None, labels=None, metadata={"dataset": case.sweep.metadata.get("dataset")}
        )
        grid = load_viewer_run(args.run, subject).volume.grid
        fused, _ = fuse_frame_probabilities(images_only, masks, grid, fusion, fingerprint="expert-frame-masks")
        reference = reference_labels(args.run, subject)
        support = Volume(np.asarray(fused.extras["filled_coverage_mask"], dtype=np.uint8), grid, "label")
        recorded = MetricReport.load(case_dir / "metrics.json").get("whole_organ_dice")
        row: dict = {
            "subject": subject,
            "run_whole_organ_dice": None if recorded is None else recorded.value,
            "label_support_reference_fraction": reference_fraction_inside(support, reference).value,
        }
        for t in thresholds:
            for lcc in (False, True):
                labels = threshold_probability(fused.volume, t, keep_largest_component=lcc)
                scores = {m.name: m.value for m in score_labels(labels, reference, class_names=WHOLE_ORGAN)}
                key = f"t{t:g}{'_lcc' if lcc else ''}"
                row[f"ceiling_{key}"] = scores["whole_organ_dice"]
                row[f"false_positive_volume_ml_{key}"] = scores["false_positive_volume_ml"]
                row[f"false_negative_volume_ml_{key}"] = scores["false_negative_volume_ml"]
        rows.append(row)
        print(json.dumps(row), flush=True)
    if not rows:
        raise SystemExit(f"{args.run}: no subjects")
    keys = [k for k in rows[0] if k != "subject" and all(r[k] is not None for r in rows)]
    mean = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    args.out.mkdir(parents=True, exist_ok=True)
    record = {
        "evaluation_only": "expert frame masks of the scored subjects; a ceiling, never a method row",
        "run": str(args.run),
        "fusion": fusion.cache_params(),
        "rows": rows,
        "mean": mean,
    }
    (args.out / "ceiling.json").write_text(json.dumps(record, indent=2, allow_nan=False))
    print("MEAN", json.dumps(mean))


if __name__ == "__main__":
    main()
