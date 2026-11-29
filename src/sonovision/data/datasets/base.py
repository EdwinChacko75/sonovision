"""Dataset adapter interface and subject-level splitting.

Every adapter exposes subjects by id and loads a :class:`SweepCase`: the model-facing
:class:`~sonovision.data.types.Sweep` plus *evaluation-only* reference volumes. Code paths that
fit models receive only ``case.sweep``; reference volumes never flow into reconstruction or
segmentation inputs (constraint C3).
"""

from __future__ import annotations

import os
import uuid
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from sonovision.data.types import Sweep, Volume


def save_npz_atomically(path: Path, *, compressed: bool = False, **arrays: Any) -> None:
    """Write an NPZ cache entry through a writer-unique temporary file and rename it into place.

    Two processes filling the same entry on a cold cache each write their own temporary file, so
    neither can rename or remove the other's; the last complete entry wins. The temporary file is
    removed when the write fails.
    """
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp.open("wb") as stream:
            (np.savez_compressed if compressed else np.savez)(stream, **arrays)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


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
    #: Real reference labels are evaluation-only unless a dataset was released for supervised
    #: segmentation research and the adapter explicitly opts in (see ``docs/assumptions.md``).
    reference_labels_trainable: bool = False
    #: Optional subject -> group id (e.g. patient) so that linked subjects never straddle splits.
    groups: dict[str, str] | None = None

    @property
    @abstractmethod
    def subject_ids(self) -> list[str]:
        """Stable, sorted list of subject identifiers."""

    @abstractmethod
    def load(self, subject_id: str) -> SweepCase:
        """Load one subject. Raises ``KeyError`` for unknown ids and ``SweepValidationError`` for bad data."""

    def reference_volumes(self, subject_id: str) -> tuple[Volume | None, Volume | None]:
        """Evaluation references ``(intensity, labels)`` of one subject, for display and analysis.

        Never an input to reconstruction or segmentation (constraint C3). The default loads the
        whole case; adapters whose sweep is expensive to build next to the references (e.g.
        resliced from them) override this to skip the sweep.
        """
        case = self.load(subject_id)
        return case.reference_intensity_volume, case.reference_label_volume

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
    groups: dict[str, str] | None = None,
) -> dict[str, list[str]]:
    """Deterministically split subject ids into train/val/test without subject overlap.

    Subjects are shuffled with ``seed`` and assigned by cumulative fractions; every split with a
    positive fraction is non-empty when there are at least three subjects, and a zero fraction
    yields an empty split (``(0, 0, 1)`` sends everything to ``test``). With one or two subjects,
    all go to ``test`` (train/val empty) so that nothing is silently evaluated on training subjects.

    With ``groups`` (subject -> group id, e.g. both kidneys of one patient), whole groups are
    shuffled and assigned instead, so linked subjects never straddle splits. Fractions then
    apply to the number of groups; the one/two-group fallback likewise sends everything to test.
    """
    if len(fractions) != 3 or any(f < 0 for f in fractions) or not np.isclose(sum(fractions), 1.0):
        raise ValueError(f"fractions must be three non-negative numbers summing to 1, got {fractions}")
    if fractions[2] == 0:
        raise ValueError("the test fraction must be positive; nothing may be evaluated on training subjects")
    ids = sorted(set(subject_ids))
    if len(ids) != len(subject_ids):
        raise ValueError("subject_ids contains duplicates")
    if groups is None:
        units: dict[str, list[str]] = {subject: [subject] for subject in ids}
    else:
        missing = set(ids) - set(groups)
        if missing:
            raise ValueError(f"groups must cover every subject; missing {sorted(missing)}")
        units = {}
        for subject in ids:
            units.setdefault(str(groups[subject]), []).append(subject)
    keys = sorted(units)
    rng = np.random.default_rng(seed)
    order = [keys[i] for i in rng.permutation(len(keys))]
    n = len(order)
    if n < 3:
        chosen = {"train": [], "val": [], "test": order}
    else:
        # A zero fraction means "no such split" (evaluation-only protocols); otherwise every split
        # gets at least one group.
        n_train = 0 if fractions[0] == 0 else max(1, round(fractions[0] * n))
        n_val = 0 if fractions[1] == 0 else max(1, round(fractions[1] * n))
        if n_train + n_val >= n:
            n_val = 0 if fractions[1] == 0 else max(1, n - n_train - 1)
            n_train = n - n_val - 1
        chosen = {"train": order[:n_train], "val": order[n_train : n_train + n_val], "test": order[n_train + n_val :]}
    split = {name: [subject for key in keys_ for subject in units[key]] for name, keys_ in chosen.items()}
    assert not (set(split["train"]) & set(split["val"]) & set(split["test"]))
    return split
