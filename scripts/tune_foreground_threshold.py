"""Choose the fused-probability threshold on VALIDATION subjects only.

Reads ``foreground_probability.nii.gz`` of every subject of one evaluation run (frames route, or the
volume DynUNet with ``seg.save_probability=true``), scores each threshold of the grid with the
pipeline's scorer (``whole_organ_dice`` on the reference lattice, after the largest-component step
unless ``--lcc off``), and writes ``<run>/threshold.json``. Ties go to the threshold closest to 0.5.
A run whose subjects are not all in its ``splits.json`` validation split is refused: a threshold is
never tuned on test subjects.

    python scripts/tune_foreground_threshold.py outputs/frames-compounding-dynunet2d-val --lcc on
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from sonovision.data.io import load_volume
from sonovision.eval.segmentation import score_labels
from sonovision.eval.thresholds import (
    case_dirs,
    choose_threshold,
    reference_labels,
    run_splits,
    threshold_grid,
    threshold_probability,
)

DICE_ONLY = {"surface_distances": False, "per_class_dice": False, "label_errors": False}


def _commit() -> str | None:
    result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return result.stdout.strip() or None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="evaluation run on the validation split")
    parser.add_argument("--lcc", choices=("on", "off"), default="on", help="largest component after the threshold")
    parser.add_argument("--grid", default="0.20:0.80:0.05", help="start:stop:step, inclusive")
    parser.add_argument("--data-root", help="where the dataset lives on this machine (default: the run's paths)")
    args = parser.parse_args(argv)
    start, stop, step = (float(x) for x in args.grid.split(":"))
    thresholds = threshold_grid(start, stop, step)
    cases = case_dirs(args.run)
    if not cases:
        raise SystemExit(f"{args.run}: no finished subjects")
    validation = set(run_splits(args.run)["val"])
    outside = sorted(c.name for c in cases if c.name not in validation)
    if outside:
        raise SystemExit(
            f"{args.run}: subjects {outside} are not validation subjects; thresholds are tuned on val only"
        )
    scores: dict[float, list[float]] = {t: [] for t in thresholds}
    per_subject: dict[str, dict[str, float | None]] = {}
    for case in cases:
        path = case / "foreground_probability.nii.gz"
        if not path.is_file():
            raise SystemExit(f"{case}: no foreground_probability.nii.gz (frames route, or seg.save_probability=true)")
        probability = load_volume(path)
        reference = reference_labels(args.run, case.name, args.data_root)
        per_subject[case.name] = {}
        for t in thresholds:
            labels = threshold_probability(probability, t, keep_largest_component=args.lcc == "on")
            dice = score_labels(labels, reference, class_names={1: "whole_organ"}, options=DICE_ONLY)[0]
            value = 0.0 if dice.value is None else float(dice.value)
            scores[t].append(value)
            per_subject[case.name][f"{t:.2f}"] = dice.value
        print(case.name, " ".join(f"{t:.2f}:{per_subject[case.name][f'{t:.2f}']:.3f}" for t in thresholds), flush=True)
    choice = choose_threshold(scores)
    record = {
        "threshold": choice["threshold"],
        "mean_whole_organ_dice": choice["mean_score"],
        "mean_whole_organ_dice_by_threshold": {f"{t:.2f}": v for t, v in choice["mean_score_by_threshold"].items()},
        "whole_organ_dice_by_subject": per_subject,
        "keep_largest_component": args.lcc == "on",
        "grid": thresholds,
        "subjects": [c.name for c in cases],
        "split": "val",
        "run": str(args.run),
        "rule": "max mean val whole_organ_dice; ties to the threshold closest to 0.5",
        "source": "scripts/tune_foreground_threshold.py",
        "commit": _commit(),
    }
    out = args.run / "threshold.json"
    out.write_text(json.dumps(record, indent=2, allow_nan=False))
    print(f"threshold {record['threshold']:.2f} (mean val Dice {record['mean_whole_organ_dice']:.4f}) -> {out}")


if __name__ == "__main__":
    main()
