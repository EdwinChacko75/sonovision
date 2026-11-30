"""Add label-error metrics to finished runs from their saved labels, checking the recorded Dice first.

For each ``<run>/<subject>/segmentation.nii.gz`` this rescores the saved labels with the pipeline's
scorer (``eval.segmentation.score_labels``) against the run's own reference labels. It stops if the
recomputed ``whole_organ_dice`` differs from the one the run recorded, so a rescored run is known to
be the run that was scored. It then adds what the run did not record (``false_positive_volume_ml``,
``false_negative_volume_ml``, ``predicted_volume_ml``, ``reference_volume_ml``,
``false_positive_beyond_10mm_fraction``, ``false_positive_within_3mm_fraction``,
``predicted_components``) to ``rescored.json``, merged with what other scripts wrote there.

Two optional families say where a route's false positives sit:

- ``--shared-fp-with RUN``: ``false_positive_shared_fraction``, the share of each subject's
  false-positive voxels that ``RUN`` (for example the 3D DynUNet run of the same kidneys) also labels
  falsely.
- ``--empty-frames``: false positives on the fitting frames whose expert mask is empty, the frames past
  the kidney's poles (``empty_frame_false_positive_pixel_fraction``,
  ``empty_frames_with_false_positives_fraction``, ``empty_fitting_frames``). This reloads each subject's
  frames from the dataset (about a minute per TRUSTED kidney).

    python scripts/rescore_label_errors.py outputs/trusted-dynunet-v1-test outputs/postseg-*-dynunet{,-lcc}
    python scripts/rescore_label_errors.py outputs/frames-compounding-nnunet2d \\
        --shared-fp-with outputs/trusted-dynunet-v1-test-lcc --empty-frames
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sonovision.data.io import load_volume
from sonovision.eval.segmentation import empty_frame_false_positives, score_labels, shared_false_positive_fraction
from sonovision.eval.thresholds import case_dirs, format_score, merge_rescored, reference_labels
from sonovision.eval.types import MetricReport
from sonovision.viz.scene import build_run_dataset

SOURCE = "scripts/rescore_label_errors.py"
DICE_TOLERANCE = 1e-12


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--data-root", help="where the dataset lives on this machine (default: the run's paths)")
    parser.add_argument("--shared-fp-with", type=Path, help="run whose false positives are compared per subject")
    parser.add_argument("--empty-frames", action="store_true", help="false positives on empty-mask fitting frames")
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
            notes: dict = {"whole_organ_dice_reproduced": True}
            labels = load_volume(path)
            if args.shared_fp_with is not None:
                other = args.shared_fp_with / case.name / "segmentation.nii.gz"
                if not other.is_file():
                    raise SystemExit(f"{other} is missing: --shared-fp-with needs the same subjects")
                metrics.append(
                    shared_false_positive_fraction(
                        labels, load_volume(other), reference_labels(run, case.name, args.data_root)
                    )
                )
                notes["false_positive_shared_with"] = str(args.shared_fp_with)
            if args.empty_frames:
                if metadata.get("frame_segmentation_poses") == "reconstruction (refined)":
                    raise SystemExit(
                        f"{case}: labels were fused with refined poses; --empty-frames samples at the input poses"
                    )
                # Scoring only: the expert masks say which fitting frames lie past the poles.
                sweep = build_run_dataset(run, case.name, args.data_root).load(case.name).sweep
                metrics.extend(empty_frame_false_positives(labels, sweep, metadata.get("fitting_frame_ids")))
            merge_rescored(case, metrics, source=SOURCE, notes=notes)
            values = {m.name: m.value for m in metrics}
            print(
                f"{run.name}/{case.name}: Dice {format_score(values['whole_organ_dice'])} "
                f"FP {format_score(values['false_positive_volume_ml'], 1)} ml "
                f"FN {format_score(values['false_negative_volume_ml'], 1)} ml",
                flush=True,
            )


if __name__ == "__main__":
    main()
