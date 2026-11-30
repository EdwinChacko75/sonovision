"""Aggregate per-subject metric reports from several runs into one comparison table.

A *run* is an output directory produced by a SonoVision CLI: ``<run>/<subject>/metrics.json``
per subject plus ``config.yaml``. Runs are compared on their **common subjects** by default so
that means are paired; undefined metrics are counted, never imputed.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from sonovision.eval.types import MetricReport

DEFAULT_METRICS = (
    "whole_organ_dice",
    "mssd_mm",
    "hd95_mm",
    "withheld_psnr",
    "withheld_ssim",
    "reference/ssim",
    "reconstruction_fit_seconds",
    "reconstruction_cache_hit",
    "segmentation_inference_seconds",
)


RESCORED_FILE = "rescored.json"
"""Metrics a later script computed from a finished run's saved files (``scripts/rescore_common_support.py``)."""

logger = logging.getLogger(__name__)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _merge_rescored(report: MetricReport, metrics_path: Path) -> None:
    """Append rescored metrics the run did not record itself; a recorded metric is never replaced.

    The file must name the exact ``metrics.json`` it was computed beside (``metrics_sha256``): a
    subject re-run into the same directory leaves a stale file, which is then skipped with a warning.
    """
    path = metrics_path.parent / RESCORED_FILE
    if not path.is_file():
        return
    rescored = MetricReport.load(path)
    if rescored.subject_id != report.subject_id:
        raise ValueError(f"{path}: subject id {rescored.subject_id!r} disagrees with metrics.json")
    if rescored.metadata.get("metrics_sha256") != file_sha256(metrics_path):
        logger.warning("%s: computed for a different metrics.json (re-run since?); not merged", path)
        return
    present = {m.name for m in report.metrics}
    report.metrics.extend(m for m in rescored.metrics if m.name not in present)


@dataclass
class RunRecord:
    label: str
    directory: Path
    reports: dict[str, MetricReport] = field(default_factory=dict)

    @property
    def subjects(self) -> set[str]:
        return set(self.reports)

    @property
    def methods(self) -> str:
        first = next(iter(self.reports.values()), None)
        if first is None:
            return "?"
        recon = (first.metadata.get("reconstruction") or {}).get("method", {}).get("name", "?")
        seg = (first.metadata.get("segmentation") or {}).get("method", {}).get("name")
        prompts = (first.metadata.get("segmentation_prompts") or {}).get("source")
        text = recon if seg is None else f"{recon} + {seg}"
        return text if not prompts else f"{text} ({prompts} prompts)"


def load_run(directory: str | Path, label: str | None = None) -> RunRecord:
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    run = RunRecord(label or directory.name, directory)
    for metrics_path in sorted(directory.glob("*/metrics.json")):
        report = MetricReport.load(metrics_path)
        if report.subject_id != metrics_path.parent.name:
            raise ValueError(f"{metrics_path}: subject id {report.subject_id!r} disagrees with its directory")
        _merge_rescored(report, metrics_path)
        run.reports[report.subject_id] = report
    if not run.reports:
        raise ValueError(f"{directory}: no <subject>/metrics.json found")
    return run


def sample_std(values: np.ndarray | list[float]) -> float | None:
    """Sample standard deviation (``ddof=1``); ``None`` with fewer than two values."""
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.std(ddof=1)) if arr.size >= 2 else None


@dataclass
class Cell:
    n: int
    undefined: int
    mean: float | None
    std: float | None

    def text(self, digits: int = 3) -> str:
        if self.mean is None:
            return f"undefined ({self.undefined})"
        note = f", {self.undefined} undefined" if self.undefined else ""
        spread = "n/a" if self.std is None else f"{self.std:.{digits}f}"
        return f"{self.mean:.{digits}f} ± {spread} (n={self.n}{note})"


def summarise(run: RunRecord, metric: str, subjects: set[str]) -> Cell:
    values, undefined = [], 0
    for subject in sorted(subjects):
        report = run.reports.get(subject)
        if report is None:
            continue
        match = [m for m in report.metrics if m.name == metric]
        if not match or not match[0].defined or match[0].value is None:
            undefined += 1
            continue
        values.append(float(match[0].value))
    if not values:
        return Cell(0, undefined, None, None)
    arr = np.asarray(values, dtype=np.float64)
    # Sample standard deviation (ddof=1): the spread of the subjects as a sample of the population.
    return Cell(len(values), undefined, float(arr.mean()), sample_std(arr))


def build_table(
    runs: list[RunRecord],
    metrics: tuple[str, ...] | list[str] = DEFAULT_METRICS,
    subjects: set[str] | None = None,
    common_only: bool = True,
) -> dict[str, Any]:
    if not runs:
        raise ValueError("at least one run is required")
    pool = set.intersection(*(r.subjects for r in runs)) if common_only else set.union(*(r.subjects for r in runs))
    if subjects is not None:
        pool &= set(subjects)
    if not pool:
        raise ValueError("no subjects in common between the selected runs (and the subject filter)")
    rows = []
    for run in runs:
        rows.append(
            {
                "run": run.label,
                "methods": run.methods,
                "directory": str(run.directory),
                "cells": {metric: summarise(run, metric, pool) for metric in metrics},
            }
        )
    return {"subjects": sorted(pool), "metrics": list(metrics), "rows": rows, "common_only": common_only}


def to_markdown(table: dict[str, Any]) -> str:
    metrics = table["metrics"]
    lines = [
        f"Subjects: {len(table['subjects'])} ({'common to all runs' if table['common_only'] else 'union of runs'}). "
        "Cells are mean ± sample std (ddof=1) over defined subjects (n); undefined metrics are counted, not imputed.",
        "",
        "| run | methods | " + " | ".join(metrics) + " |",
        "|---|---|" + "---|" * len(metrics),
    ]
    for row in table["rows"]:
        lines.append(
            f"| {row['run']} | {row['methods']} | " + " | ".join(row["cells"][m].text() for m in metrics) + " |"
        )
    return "\n".join(lines) + "\n"


def write_outputs(table: dict[str, Any], out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    md = out / "results.md"
    md.write_text(to_markdown(table))
    csv_path = out / "results.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "methods", "metric", "n", "undefined", "mean", "std"])
        for row in table["rows"]:
            for metric, cell in row["cells"].items():
                writer.writerow([row["run"], row["methods"], metric, cell.n, cell.undefined, cell.mean, cell.std])
    json_path = out / "results.json"
    json_path.write_text(
        json.dumps(
            {
                "subjects": table["subjects"],
                "common_only": table["common_only"],
                "rows": [
                    {
                        **{k: v for k, v in row.items() if k != "cells"},
                        "cells": {m: vars(c) for m, c in row["cells"].items()},
                    }
                    for row in table["rows"]
                ],
            },
            indent=2,
        )
    )
    return {"markdown": md, "csv": csv_path, "json": json_path}
