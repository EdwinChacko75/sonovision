"""Explicit persisted dataset manifests and exhaustive, disjoint subject splits."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from sonovision.data.datasets.base import SweepCase, SweepDataset, subject_level_split
from sonovision.data.io import SCHEMA_VERSION, _inside, _read_record, load_case, save_case, write_json
from sonovision.data.types import SweepValidationError


def write_manifest(cases: Iterable[SweepCase], directory: str | Path, name: str = "dataset") -> Path:
    """Persist cases and a versioned inventory; subject ids must be safe and unique."""
    directory = Path(directory)
    entries = []
    seen = set()
    for case in cases:
        subject = case.subject_id
        if not subject or Path(subject).name != subject or subject in {".", ".."} or subject in seen:
            raise SweepValidationError(f"Unsafe or duplicate subject id: {subject!r}")
        seen.add(subject)
        save_case(case, directory / "subjects" / subject)
        entries.append({"subject_id": subject, "case_directory": f"subjects/{subject}"})
    if not entries:
        raise SweepValidationError("Cannot write an empty dataset manifest")
    path = directory / "manifest.json"
    write_json(
        path,
        {
            "schema_version": SCHEMA_VERSION,
            "format": "sonovision.dataset",
            "name": name,
            "subjects": sorted(entries, key=lambda entry: entry["subject_id"]),
        },
    )
    return path


class ManifestSweepDataset(SweepDataset):
    """Load only explicitly inventoried cases, validating all referenced files on request."""

    def __init__(self, manifest_path: str | Path, validate: bool = True) -> None:
        self.manifest_path = Path(manifest_path)
        record = _read_record(self.manifest_path, "sonovision.dataset")
        self.name = record["name"]
        self._paths: dict[str, Path] = {}
        for entry in record["subjects"]:
            subject = entry["subject_id"]
            if not subject or subject in self._paths:
                raise SweepValidationError("Manifest has missing/duplicate subject ids")
            self._paths[subject] = _inside(self.manifest_path.parent, entry["case_directory"])
        if not self._paths:
            raise SweepValidationError("Dataset manifest is empty")
        if validate:
            cases = [self.load(subject) for subject in self.subject_ids]
            flags = {bool(case.sweep.metadata.get("synthetic", False)) for case in cases}
            if len(flags) > 1:
                raise SweepValidationError("Manifest mixes synthetic and real cases")
            self.is_synthetic = flags.pop()
            self.labels = cases[0].sweep.labels
            if any(case.sweep.labels != self.labels for case in cases):
                raise SweepValidationError("Dataset subjects have inconsistent label semantics")

    @property
    def subject_ids(self) -> list[str]:
        return sorted(self._paths)

    def load(self, subject_id: str) -> SweepCase:
        case = load_case(self._paths[subject_id])
        if case.subject_id != subject_id:
            raise SweepValidationError("Manifest subject id disagrees with persisted case")
        return case


def validate_split(split: dict[str, Any], subject_ids: list[str]) -> dict[str, list[str]]:
    if set(split) != {"train", "val", "test"} or any(not isinstance(v, list) for v in split.values()):
        raise SweepValidationError("Split must contain train, val and test subject lists")
    flattened = [s for ids in split.values() for s in ids]
    if len(flattened) != len(set(flattened)) or set(flattened) != set(subject_ids):
        raise SweepValidationError("Splits must cover every subject exactly once, without overlap")
    return split


def save_split(
    path: str | Path,
    subject_ids: list[str],
    fractions: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 0,
    groups: dict[str, str] | None = None,
) -> dict[str, list[str]]:
    split = subject_level_split(subject_ids, fractions, seed, groups)
    validate_split(split, subject_ids)
    write_json(
        path,
        {
            "schema_version": SCHEMA_VERSION,
            "format": "sonovision.split",
            "seed": seed,
            "fractions": list(fractions),
            "subjects": sorted(subject_ids),
            "groups": None if groups is None else {s: str(groups[s]) for s in sorted(subject_ids)},
            "splits": split,
        },
    )
    return split


def load_split(path: str | Path, subject_ids: list[str]) -> dict[str, list[str]]:
    record = _read_record(Path(path), "sonovision.split")
    if record["subjects"] != sorted(subject_ids):
        raise SweepValidationError("Split subject inventory disagrees with dataset")
    return validate_split(record["splits"], subject_ids)
