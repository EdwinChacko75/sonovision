"""Cross-subject summaries that preserve missing/undefined metric counts."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from sonovision.eval.types import MetricReport, MetricValue


def aggregate_reports(reports: list[MetricReport]) -> dict[str, dict[str, Any]]:
    """Summarize each metric over subjects, counting absent metrics as missing.

    Means and sample standard deviations (ddof=1, undefined below two values) use defined
    values only. The report exposes the contributing count alongside undefined and missing
    counts; undefined observations are never imputed as zeros or silently included in the
    denominator.
    """
    grouped: dict[str, list[MetricValue]] = defaultdict(list)
    for report in reports:
        names: set[str] = set()
        for metric in report.metrics:
            if metric.name in names:
                raise ValueError(f"duplicate metric {metric.name!r} in subject report {report.subject_id!r}")
            names.add(metric.name)
            grouped[metric.name].append(metric)
    result = {}
    for name, metrics in sorted(grouped.items()):
        values = [m.value for m in metrics if m.defined and m.value is not None]
        units = {m.unit for m in metrics}
        if len(units) != 1:
            raise ValueError(f"inconsistent units for metric {name!r}")
        result[name] = {
            "mean": float(np.mean(values)) if values else None,
            "std": float(np.std(values, ddof=1)) if len(values) >= 2 else None,  # sample std
            "defined_count": len(values),
            "undefined_count": len(metrics) - len(values),
            "missing_count": len(reports) - len(metrics),
            "unit": metrics[0].unit,
        }
    return result
