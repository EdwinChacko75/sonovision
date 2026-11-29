"""Build a method x metric comparison table from one or more run directories.

sonovision-results outputs/run-a outputs/run-b --out outputs/tables/ab
sonovision-results outputs/run-a --split outputs/run-a/splits.json:test --metrics whole_organ_dice,mssd_mm
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sonovision.eval.results_table import DEFAULT_METRICS, build_table, load_run, to_markdown, write_outputs


def _subjects_from_split(spec: str) -> set[str]:
    path, _, name = spec.partition(":")
    record = json.loads(Path(path).read_text())
    splits = record.get("splits", record)
    if name not in splits:
        raise SystemExit(f"split {name!r} not in {path}; available: {sorted(splits)}")
    return set(splits[name])


def _split_run(item: str) -> tuple[str, str | None]:
    """``(path, label)`` of one RUN argument: a run directory, optionally written ``LABEL=path``.

    Hydra sweep directories carry ``=`` in their own names (``outputs/sweep/recon=idw``), so an
    argument that is itself a directory is a path; otherwise the label ends at the first ``=``.
    """
    if "=" not in item or Path(item).is_dir():
        return item, None
    label, _, path = item.partition("=")
    return path, label or None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="run directories, optionally LABEL=path")
    parser.add_argument("--out", help="directory for results.md / results.csv / results.json (default: print only)")
    parser.add_argument("--metrics", default=",".join(DEFAULT_METRICS), help="comma-separated metric names")
    parser.add_argument("--subjects", help="comma-separated subject ids to keep")
    parser.add_argument("--split", help="splits.json:NAME to keep only that split's subjects")
    parser.add_argument("--all-subjects", action="store_true", help="union of subjects instead of common subset")
    args = parser.parse_args(argv)
    runs = []
    for item in args.runs:
        runs.append(load_run(*_split_run(item)))
    subjects: set[str] | None = None
    if args.subjects:
        subjects = {s for s in args.subjects.split(",") if s}
    if args.split:
        chosen = _subjects_from_split(args.split)
        subjects = chosen if subjects is None else subjects & chosen
    table = build_table(
        runs, tuple(m for m in args.metrics.split(",") if m), subjects, common_only=not args.all_subjects
    )
    print(to_markdown(table))
    if args.out:
        paths = write_outputs(table, args.out)
        print("wrote", ", ".join(str(p) for p in paths.values()))


if __name__ == "__main__":
    main()
