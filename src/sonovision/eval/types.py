"""Result containers that report undefined metrics honestly instead of substituting values."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class MetricValue:
    """One metric. ``value`` is ``None`` and ``defined`` is False when it cannot be computed."""

    name: str
    value: float | None
    unit: str = ""
    defined: bool = True
    reason: str | None = None
    category: str = "other"  # image_similarity | geometric_accuracy | segmentation_accuracy | consistency | runtime

    def __post_init__(self) -> None:
        if self.defined and (self.value is None or not math.isfinite(self.value)):
            raise ValueError("defined metric values must be finite numbers")
        if not self.defined and (self.value is not None or not self.reason):
            raise ValueError("undefined metrics require a null value and an explanatory reason")

    @classmethod
    def undefined(cls, name: str, reason: str, unit: str = "", category: str = "other") -> MetricValue:
        return cls(name=name, value=None, unit=unit, defined=False, reason=reason, category=category)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "defined": self.defined,
            "reason": self.reason,
            "category": self.category,
        }


@dataclass
class MetricReport:
    """A named collection of metrics with provenance, serialisable to JSON."""

    subject_id: str
    method: str
    metrics: list[MetricValue] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add(self, metric: MetricValue) -> None:
        self.metrics.append(metric)

    def extend(self, metrics: list[MetricValue]) -> None:
        self.metrics.extend(metrics)

    def get(self, name: str) -> MetricValue | None:
        for m in self.metrics:
            if m.name == name:
                return m
        return None

    def defined_values(self) -> dict[str, float]:
        return {m.name: float(m.value) for m in self.metrics if m.defined and m.value is not None}

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject_id": self.subject_id,
            "method": self.method,
            "metrics": [m.to_dict() for m in self.metrics],
            "metadata": self.metadata,
        }

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str, allow_nan=False))
        return path

    @classmethod
    def load(cls, path: Path | str) -> MetricReport:
        data = json.loads(Path(path).read_text())
        metrics = [MetricValue(**m) for m in data["metrics"]]
        return cls(
            subject_id=data["subject_id"], method=data["method"], metrics=metrics, metadata=data.get("metadata", {})
        )
