"""Dataset adapter interface and subject-level splitting.

Every adapter exposes subjects by id and loads a :class:`SweepCase`: the model-facing
:class:`~sonovision.data.types.Sweep` plus *evaluation-only* reference volumes. Code paths that
fit models receive only ``case.sweep``; reference volumes never flow into reconstruction or
segmentation inputs (constraint C3).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sonovision.data.types import Sweep, Volume


@dataclass
class SweepCase:
    """One subject: frames for modelling and optional references for evaluation only."""

    sweep: Sweep
    reference_label_volume: Volume | None = None
    reference_intensity_volume: Volume | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def subject_id(self) -> str:
        return self.sweep.subject_id

    @property
    def has_reference_labels(self) -> bool:
        return self.reference_label_volume is not None


class SweepDataset(ABC):
    """Abstract dataset of subjects, each yielding a :class:`SweepCase`."""

    name: str = "abstract"
    is_synthetic: bool = False
    labels: dict[int, str] | None = None

    @property
    @abstractmethod
    def subject_ids(self) -> list[str]:
        """Stable, sorted list of subject identifiers."""

    @abstractmethod
    def load(self, subject_id: str) -> SweepCase:
        """Load one subject. Raises ``KeyError`` for unknown ids and ``SweepValidationError`` for bad data."""

    def __len__(self) -> int:
        return len(self.subject_ids)

    def __iter__(self) -> Iterator[SweepCase]:
        for subject_id in self.subject_ids:
            yield self.load(subject_id)

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "n_subjects": len(self), "synthetic": self.is_synthetic, "labels": self.labels}


def subject_level_split(
    subject_ids: list[str],
    fractions: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 0,
) -> dict[str, list[str]]:
    """Deterministically split subject ids into train/val/test without subject overlap.

    Subjects are shuffled with ``seed`` and assigned by cumulative fractions; every split is
    non-empty when there are at least three subjects. With one or two subjects, all go to
    ``test`` (train/val empty) so that nothing is silently evaluated on training subjects.
    """
    if len(fractions) != 3 or any(f < 0 for f in fractions) or not np.isclose(sum(fractions), 1.0):
        raise ValueError(f"fractions must be three non-negative numbers summing to 1, got {fractions}")
    ids = sorted(set(subject_ids))
    if len(ids) != len(subject_ids):
        raise ValueError("subject_ids contains duplicates")
    rng = np.random.default_rng(seed)
    order = [ids[i] for i in rng.permutation(len(ids))]
    n = len(order)
    if n < 3:
        return {"train": [], "val": [], "test": order}
    n_train = max(1, int(round(fractions[0] * n)))
    n_val = max(1, int(round(fractions[1] * n)))
    if n_train + n_val >= n:
        n_val = max(1, n - n_train - 1)
        n_train = n - n_val - 1
    split = {"train": order[:n_train], "val": order[n_train : n_train + n_val], "test": order[n_train + n_val :]}
    assert not (set(split["train"]) & set(split["val"]) & set(split["test"]))
    return split
