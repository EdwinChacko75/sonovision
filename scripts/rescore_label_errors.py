"""Add label-error metrics to finished runs from their saved labels, checking the recorded Dice first.

For each ``<run>/<subject>/segmentation.nii.gz`` this rescores the saved labels with the pipeline's
scorer (``eval.segmentation.score_labels``) against the run's own reference labels. It stops if the
recomputed ``whole_organ_dice`` differs from the one the run recorded, so a rescored run is known to
be the run that was scored. It then adds what the run did not record (``false_positive_volume_ml``,
``false_negative_volume_ml``, ``predicted_volume_ml``, ``reference_volume_ml``,
``false_positive_beyond_10mm_fraction``, ``predicted_components``) to ``rescored.json``, merged with
what other scripts wrote there.

    python scripts/rescore_label_errors.py outputs/trusted-dynunet-v1-test outputs/postseg-*-dynunet{,-lcc}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sonovision.data.io import load_volume
from sonovision.eval.segmentation import score_labels
from sonovision.eval.thresholds import case_dirs, format_score, merge_rescored, reference_labels
from sonovision.eval.types import MetricReport

SOURCE = "scripts/rescore_label_errors.py"
DICE_TOLERANCE = 1e-12


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--data-root", help="where the dataset lives on this machine (default: the run's paths)")
    args = parser.parse_args(argv)
    for run in args.runs:
        for case in case_dirs(run):
            path = case / "segmentation.nii.gz"
            if not path.is_file():
                print(f"skip {case}: no segmentation.nii.gz")
                continue
            metadata = json.loads((case / "metadata.json").read_text())
            names = (metadata.get("segmentation") or {}).get("class_names") or {"1": "whole_organ"}
            class_names = {int(k): str(v) for k, v in names.items()}
            options = dict(((metadata.get("evaluation_options") or {}).get("segmentation")) or {})
            options["label_errors"] = True
            metrics = score_labels(
                load_volume(path),
                reference_labels(run, case.name, args.data_root),
                class_names=class_names,
                options=options,
            )
            recorded = MetricReport.load(case / "metrics.json").get("whole_organ_dice")
            recomputed = next(m for m in metrics if m.name == "whole_organ_dice")
            if recorded is None or recorded.value is None or recomputed.value is None:
                raise SystemExit(f"{case}: whole_organ_dice missing or undefined; cannot verify the saved labels")
            if abs(recorded.value - recomputed.value) > DICE_TOLERANCE:
                raise SystemExit(
                    f"{case}: recomputed whole_organ_dice {recomputed.value!r} != recorded {recorded.value!r}"
                )
            merge_rescored(case, metrics, source=SOURCE, notes={"whole_organ_dice_reproduced": True})
            values = {m.name: m.value for m in metrics}
            print(
                f"{run.name}/{case.name}: Dice {format_score(values['whole_organ_dice'])} "
                f"FP {format_score(values['false_positive_volume_ml'], 1)} ml "
                f"FN {format_score(values['false_negative_volume_ml'], 1)} ml",
                flush=True,
            )


if __name__ == "__main__":
    main()
