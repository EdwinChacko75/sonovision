"""Paired per-subject difference of one metric between two runs, with a bootstrap 95% interval.

Both runs must score the same subjects (the 8 test kidneys, or the 9 validation kidneys). The metric
can be one the run recorded or one a rescoring script added (``tuned/whole_organ_dice``...). The
result is printed as a table row and, with ``--out``, kept in a JSON file that collects every
comparison of a study under its ``first vs second: metric`` name.

``--groups SPLITS_JSON`` resamples patients instead of kidneys: the file's ``groups`` map (a split file
written by the training commands has one) names each subject's patient, and both kidneys of a drawn
patient stay together. Such a comparison is kept under ``first vs second: metric (clustered)``, beside
the ungrouped one. ``--sign-flip`` adds the exact two-sided sign-flip test over the same units
(kidneys, or patients with ``--groups``). With ``--groups`` it tests the mean over patients, each
weighted once, which is printed with the p-value; the table row's difference weights each kidney once.

    python scripts/paired_bootstrap.py outputs/frames-compounding-nnunet2d outputs/trusted-nnunet3d-test \\
        --metric whole_organ_dice --out outputs/frame-route-comparison/paired.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sonovision.eval.paired import format_difference, paired_bootstrap, sign_flip_test
from sonovision.eval.results_table import load_run


def scores(run: Path, metric: str, subjects: list[str] | None) -> dict[str, float | None]:
    """Each subject's value of ``metric`` in ``run`` (``None`` when the run scored it as undefined)."""
    reports = load_run(run).reports
    chosen = sorted(reports) if subjects is None else subjects
    missing = [s for s in chosen if s not in reports or reports[s].get(metric) is None]
    if missing:
        raise SystemExit(f"{run}: no {metric} for subjects {missing}")
    out: dict[str, float | None] = {}
    for subject in chosen:
        value = reports[subject].get(metric)
        assert value is not None
        out[subject] = float(value.value) if value.defined and value.value is not None else None
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--metric", action="append", help="metric name (repeatable; default whole_organ_dice)")
    parser.add_argument("--subjects", help="comma-separated subjects (default: every subject of each run)")
    parser.add_argument("--labels", nargs=2, metavar=("FIRST", "SECOND"), help="names for the two runs")
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--groups", type=Path, help="splits.json whose 'groups' map clusters the subjects (resample patients)"
    )
    parser.add_argument(
        "--sign-flip", action="store_true", help="also the exact sign-flip test over subjects (or clusters)"
    )
    parser.add_argument("--out", type=Path, help="JSON file collecting the comparisons")
    args = parser.parse_args(argv)
    subjects = None if args.subjects is None else [s for s in args.subjects.split(",") if s]
    first_label, second_label = args.labels or (args.first.name, args.second.name)
    collected = json.loads(args.out.read_text()) if args.out is not None and args.out.is_file() else {}
    groups = None
    if args.groups is not None:
        try:
            loaded = json.loads(args.groups.read_text())
        except (OSError, json.JSONDecodeError) as error:
            raise SystemExit(f"{args.groups}: cannot read the groups file ({error})") from error
        groups = loaded.get("groups") if isinstance(loaded, dict) else None
        if not isinstance(groups, dict) or not groups:
            raise SystemExit(f"{args.groups}: no 'groups' map of subject to cluster")
    suffix = "" if groups is None else " (clustered)"
    notes: list[str] = []
    print(
        "| Comparison | Metric | n | Clusters | First | Second | Difference [95% CI] | Excludes 0 |\n"
        "|---|---|---|---|---|---|---|---|"
    )
    for metric in args.metric or ["whole_organ_dice"]:
        try:
            first, second = scores(args.first, metric, subjects), scores(args.second, metric, subjects)
            result = paired_bootstrap(first, second, resamples=args.resamples, seed=args.seed, groups=groups)
            if args.sign_flip:
                try:
                    result["sign_flip"] = sign_flip_test(first, second, groups=groups)
                except ValueError as error:  # too many units to enumerate: the bootstrap row is still kept
                    result["sign_flip"] = {"skipped": str(error)}
        except ValueError as error:
            raise SystemExit(f"{first_label} vs {second_label}, {metric}: {error}") from error
        result = {"first": str(args.first), "second": str(args.second), "metric": metric, **result}
        if groups is not None:
            result["groups_file"] = str(args.groups)
        collected[f"{first_label} vs {second_label}: {metric}{suffix}"] = result
        verdict = "yes" if result["excludes_zero"] else "no"
        print(
            f"| {first_label} vs {second_label}{suffix} | {metric} | {result['n']} | "
            f"{result.get('clusters', 'n/a')} | {result['mean_first']:.3f} | "
            f"{result['mean_second']:.3f} | {format_difference(result)} | {verdict} |"
        )
        if args.sign_flip:
            flip = result["sign_flip"]
            if "skipped" in flip:
                notes.append(f"{metric}: exact sign-flip test skipped: {flip['skipped']}")
            else:
                # The test's own statistic is printed with it: over clusters it is not the row's difference.
                notes.append(
                    f"{metric}: exact sign-flip p = {flip['p_value']:.3f} for a mean difference of "
                    f"{flip['mean_unit_difference']:+.3f} over {flip['units']} {flip['unit']}, each weighted once "
                    f"(smallest attainable {flip['smallest_attainable_p']:.3f})"
                )
    for note in notes:
        print(note)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(collected, indent=2) + "\n", encoding="utf-8")
        print(f"\n{args.out}")


if __name__ == "__main__":
    main()
