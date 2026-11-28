#!/usr/bin/env python
"""E7: how sparse can a sweep be before 3D reconstruction error exceeds physician variability?

Port of Tanish's ``bench/volumetry.py`` onto the package's SegThy adapter. For every SegThy scan:

  1. reference thyroid volume (mL) from the full 3D label
  2. keep only sagittal frames every ``gap`` mm, rebuild the 3D label between them by
     (a) nearest frame, (b) shape-based interpolation of the two neighbouring masks
  3. record volume error (%) and 3D Dice against the full label

Then, from the case names (volunteer_physician_repeat_lobe), measure how much the reference volume
itself varies between physicians and repeat scans of the same lobe. That spread is the clinical
tolerance: a reconstruction is "good enough" when its error is below it.

Labels: ``--source network`` uses the authors' QuickNAT thyroid labels (505 scans, all volunteers);
``--source expert`` uses the 32 hand-labelled scans. The report says which. Rows are appended to
``results.jsonl`` and a run resumes after the cases already there (same layout as his results).

Usage::

  python scripts/segthy_volumetry.py --source network --gaps 1,2,4,6,8,12 --out results/e7_volumetry
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sonovision.data.datasets.segthy import SegThyDataset
from sonovision.eval.volumetry import volumetry_report, volumetry_row

DEFAULT_ROOT = "data/raw/segthy/US_volunteer_dataset"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="network", choices=["network", "expert"])
    ap.add_argument("--gaps", default="1,2,4,6,8,12", help="frame spacing in mm")
    ap.add_argument("--downsample", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--root", default=DEFAULT_ROOT, help="SegThy dataset root (holds ground_truth_data/, network_results/)"
    )
    ap.add_argument("--cache-dir", default=None, help="NPZ cache of the downsampled volumes (SegThyDataset cache_dir)")
    return ap.parse_args(argv)


def read_rows(path: Path) -> list[dict]:
    """Complete rows of a results.jsonl; a truncated or malformed line (interrupted write) is skipped."""
    rows: list[dict] = []
    if not path.exists():
        return rows
    with path.open() as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and "case" in row:
                rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "results.jsonl"
    kept = read_rows(rows_path)
    if rows_path.exists():
        # Rewrite only the complete rows so a truncated last line from an interrupted run is redone
        # instead of being appended to.
        rows_path.write_text("".join(json.dumps(row) + "\n" for row in kept))
    done = {row["case"] for row in kept}
    # Only the reference label volume is scored; the sagittal sweep is the one whose frames are thinned.
    dataset = SegThyDataset(
        args.root, source=args.source, downsample=args.downsample, sweeps=["sagittal"], cache_dir=args.cache_dir
    )
    cases = dataset.subject_ids
    if args.limit:
        cases = cases[: args.limit]
    gaps = [float(g) for g in args.gaps.split(",")]

    with rows_path.open("a") as rows:
        for i, case in enumerate(cases):
            if case in done:
                continue
            try:
                labels = dataset.load(case).reference_label_volume
            except Exception as exc:  # one broken file must not stop a 505-scan run
                print(f"{case}: FAILED {exc!r}", flush=True)
                continue
            assert labels is not None
            row = volumetry_row(case, args.source, labels, gaps)
            rows.write(json.dumps(row) + "\n")
            rows.flush()
            print(f"[{i + 1}/{len(cases)}] {case}: {row['reference_ml']:.2f} mL", flush=True)

    (out / "VOLUMETRY.md").write_text(volumetry_report(read_rows(rows_path), gaps))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
