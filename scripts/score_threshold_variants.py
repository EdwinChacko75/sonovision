"""Score saved probabilities at the validation-tuned threshold and without the largest component.

For every subject of each run with ``foreground_probability.nii.gz`` this adds to ``rescored.json``:

- ``tuned/*``: the pipeline's label scores at the threshold (and LCC setting) chosen on validation
  subjects by ``scripts/tune_foreground_threshold.py`` (``--tau-from``);
- ``nolcc/*``: the scores at 0.5 without the largest-component step.

It also re-derives each run's own labels from the saved probability. For frames-route runs this must
reproduce ``segmentation.nii.gz`` exactly or the script stops. Volume-route runs label by the logit
margin, so a softmax threshold can differ at near-ties; their mismatch count is recorded instead.
A threshold tuned on any subject of a run being scored is refused, and so is a threshold tuned for
another model (``threshold.json`` records the model's hash; an older file without one is applied with
a warning).

``--check-identical`` also checks that the frames-route labels are bit-identical across the given
runs per subject (they are, on one grid, whatever the intensity method). It fails when a subject is in
only one of the runs, since nothing was compared for it.

    python scripts/score_threshold_variants.py outputs/frames-*-dynunet2d \\
        --tau-from outputs/frames-compounding-dynunet2d-val/threshold.json --check-identical
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from sonovision.data.io import load_volume
from sonovision.eval.segmentation import score_labels
from sonovision.eval.thresholds import (
    WHOLE_ORGAN,
    case_dirs,
    format_score,
    merge_rescored,
    prefixed,
    reference_labels,
    run_model_fingerprint,
    threshold_probability,
)

SOURCE = "scripts/score_threshold_variants.py"


def _recorded_rule(metadata: dict) -> tuple[str, float, bool] | None:
    """(route, threshold, LCC) the run labelled with, when it labelled from this probability."""
    route = metadata.get("segmentation_route")
    if route == "frames":
        frames = metadata["frame_segmentation"]
        return "frames", float(frames["threshold"]), bool(frames["keep_largest_component"])
    return None  # the volume route's rule is in segmentation.nii.gz's own metadata


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--tau-from", type=Path, required=True, help="threshold.json from the validation run")
    parser.add_argument("--data-root", help="where the dataset lives on this machine (default: the run's paths)")
    parser.add_argument("--check-identical", action="store_true", help="frames-route labels equal across runs")
    args = parser.parse_args(argv)
    tuned = json.loads(args.tau_from.read_text())
    tau, tuned_lcc = float(tuned["threshold"]), bool(tuned["keep_largest_component"])
    tuned_on = set(tuned["subjects"])
    tau_sha = hashlib.sha256(args.tau_from.read_bytes()).hexdigest()
    frames_labels: dict[str, list[tuple[Path, np.ndarray, dict]]] = defaultdict(list)
    tuned_model = tuned.get("model_fingerprint")
    if tuned_model is None:
        print(f"warning: {args.tau_from} records no model hash; cannot check it was tuned for these runs' model")
    for run in args.runs:
        cases = case_dirs(run)
        run_model = run_model_fingerprint(cases) if cases else None
        if tuned_model is not None and run_model != tuned_model:
            raise SystemExit(
                f"{run}: labelled by a different model than the one {args.tau_from} was tuned for; "
                "a threshold applies only to the model it was tuned on"
            )
        overlap = sorted(tuned_on & {c.name for c in cases})
        if overlap:
            raise SystemExit(f"{run}: subjects {overlap} were used to tune {args.tau_from}; refusing to score them")
        for case in cases:
            path = case / "foreground_probability.nii.gz"
            if not path.is_file():
                print(f"skip {case}: no foreground_probability.nii.gz")
                continue
            probability = load_volume(path)
            reference = reference_labels(run, case.name, args.data_root)
            metadata = json.loads((case / "metadata.json").read_text())
            saved = load_volume(case / "segmentation.nii.gz")
            notes: dict = {"tuned_threshold": tau, "tuned_lcc": tuned_lcc, "tau_from": str(args.tau_from)}
            notes["tau_from_sha256"] = tau_sha
            notes["tau_model_checked"] = tuned_model is not None
            rule = _recorded_rule(metadata)
            if rule is not None:
                _, threshold, lcc = rule
                again = threshold_probability(probability, threshold, keep_largest_component=lcc)
                if not np.array_equal(again.array, saved.array):
                    raise SystemExit(f"{case}: the saved probability does not reproduce segmentation.nii.gz")
                notes["recorded_labels_reproduced"] = True
                frames_labels[case.name].append((run, saved.array, saved.grid.to_dict()))
            else:
                lcc = bool(saved.metadata.get("keep_largest_component", True))
                threshold = saved.metadata.get("foreground_threshold") or 0.5
                again = threshold_probability(probability, float(threshold), keep_largest_component=lcc)
                notes["recorded_label_mismatch_voxels"] = int(np.count_nonzero(again.array != saved.array))
            metrics = prefixed(
                score_labels(
                    threshold_probability(probability, tau, keep_largest_component=tuned_lcc),
                    reference,
                    class_names=WHOLE_ORGAN,
                ),
                "tuned/",
            )
            metrics += prefixed(
                score_labels(
                    threshold_probability(probability, 0.5, keep_largest_component=False),
                    reference,
                    class_names=WHOLE_ORGAN,
                ),
                "nolcc/",
            )
            merge_rescored(case, metrics, source=SOURCE, notes=notes)
            values = {m.name: m.value for m in metrics}
            print(
                f"{run.name}/{case.name}: tuned Dice {format_score(values['tuned/whole_organ_dice'])}, "
                f"no-LCC Dice {format_score(values['nolcc/whole_organ_dice'])}",
                flush=True,
            )
    if args.check_identical:
        differing = []
        compared = 0
        alone = sorted(subject for subject, entries in frames_labels.items() if len(entries) < 2)
        for subject, entries in sorted(frames_labels.items()):
            first_run, first, first_grid = entries[0]
            for run, array, grid in entries[1:]:
                compared += 1
                if grid != first_grid or not np.array_equal(array, first):
                    differing.append(f"{subject}: {run} differs from {first_run}")
        if alone:
            differing.append(f"in one frames-route run only, so not compared: {alone}")
        if not compared:
            differing.append("no subject is in two frames-route runs: nothing was compared")
        print(
            f"frames-route labels identical across runs: {not differing} "
            f"({len(frames_labels) - len(alone)} subjects, {compared} comparisons)"
        )
        if differing:
            raise SystemExit("\n".join(differing))


if __name__ == "__main__":
    main()
