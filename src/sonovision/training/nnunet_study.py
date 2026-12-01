"""Study datasets: several training arms over one common case pool (pure Python, no ``nnunetv2``).

A controlled comparison of training data (for example reconstructions only against reconstructions plus
source volumes) needs everything else equal. :func:`derive_study_dataset` copies an exported dataset
unchanged into a new one, so nnU-Net extracts the same fingerprint, makes the same plans and
preprocesses the same arrays for every arm, and writes one entry of ``splits_final.json`` per arm.
An arm is a selection of the base export's cases by image source: its training cases come from the
base export's training subjects, its validation cases from the base export's validation subjects. Cases
that no arm uses stay in the pool for planning only.

The base dataset is only read. Every arm trains into its own fold folder (``fold_<index>``); the
arm-to-fold mapping is part of the study dataset's manifest and of every training record.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sonovision.training.nnunet_export import FILE_ENDING, write_splits

MANIFEST = "sonovision_export.json"


@dataclass(frozen=True)
class Arm:
    """One training arm: the image sources of its training cases and of its validation cases."""

    name: str
    train_sources: tuple[str, ...]
    val_sources: tuple[str, ...]


def parse_arm(text: str) -> Arm:
    """``NAME:TRAIN[+TRAIN...]:VAL[+VAL...]``, e.g. ``mixed:reconstruction+reference:reconstruction``."""
    parts = text.split(":")
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"arm {text!r}: expected NAME:TRAIN_SOURCES:VAL_SOURCES, sources joined by '+'")
    name, train, val = parts
    if not name.replace("_", "").replace("-", "").isalnum():
        raise ValueError(f"arm name {name!r}: use letters, digits, '_' and '-'")
    train_sources, val_sources = tuple(train.split("+")), tuple(val.split("+"))
    for sources in (train_sources, val_sources):
        if not all(sources) or len(set(sources)) != len(sources):
            raise ValueError(f"arm {text!r}: sources must be distinct and non-empty")
    return Arm(name, train_sources, val_sources)


def case_list_sha256(cases: Sequence[str]) -> str:
    """Digest of a case list, independent of its order."""
    return hashlib.sha256("\n".join(sorted(cases)).encode()).hexdigest()


def arm_folds(manifest: Mapping[str, Any], arms: Sequence[Arm]) -> list[dict[str, Any]]:
    """One description per arm, in fold order: its cases, their digests and the subjects behind them.

    Raises unless the base export has exactly one fold, every arm name is unique, every source exists in
    the export, and every arm has a training case for every training subject and a validation case for
    every validation subject (so all arms train on the same subjects and validate on the same subjects).
    """
    folds = manifest.get("folds_subjects") or []
    cases = manifest.get("cases") or {}
    if len(folds) != 1:
        raise ValueError(f"a study needs a base export with exactly one fold; this one has {len(folds)}")
    if not arms:
        raise ValueError("a study needs at least one arm")
    if len({arm.name for arm in arms}) != len(arms):
        raise ValueError("arm names must be unique")
    train_subjects, val_subjects = sorted(folds[0]["train"]), sorted(folds[0]["val"])
    if set(train_subjects) & set(val_subjects):
        raise ValueError("the base export has subjects in both train and val")
    available = {str(entry.get("source")) for entry in cases.values()}
    described = []
    for index, arm in enumerate(arms):
        unknown = (set(arm.train_sources) | set(arm.val_sources)) - available
        if unknown:
            raise ValueError(f"arm {arm.name}: unknown source(s) {sorted(unknown)}; the export has {sorted(available)}")
        selected: dict[str, list[str]] = {}
        for part, subjects, sources in (
            ("train", train_subjects, arm.train_sources),
            ("val", val_subjects, arm.val_sources),
        ):
            chosen = sorted(
                case for case, entry in cases.items() if entry["subject"] in subjects and entry["source"] in sources
            )
            covered = {cases[case]["subject"] for case in chosen}
            missing = sorted(set(subjects) - covered)
            if missing:
                raise ValueError(f"arm {arm.name}: no {part} case for subject(s) {missing}")
            selected[part] = chosen
        described.append(
            {
                "name": arm.name,
                "fold": index,
                "train_sources": list(arm.train_sources),
                "val_sources": list(arm.val_sources),
                "train": selected["train"],
                "val": selected["val"],
                "train_cases_sha256": case_list_sha256(selected["train"]),
                "val_cases_sha256": case_list_sha256(selected["val"]),
                "train_subjects": train_subjects,
                "val_subjects": val_subjects,
            }
        )
    return described


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pool_sha256(dataset_dir: Path, cases: Sequence[str]) -> str:
    """Digest of every image and label file of ``cases`` (names and contents)."""
    digest = hashlib.sha256()
    for case in sorted(cases):
        for relative in (f"imagesTr/{case}_0000{FILE_ENDING}", f"labelsTr/{case}{FILE_ENDING}"):
            digest.update(relative.encode() + b"\0" + _file_sha256(dataset_dir / relative).encode() + b"\n")
    return digest.hexdigest()


def derive_study_dataset(
    base_dir: str | Path,
    target_dir: str | Path,
    arms: Sequence[Arm],
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Copy the export in ``base_dir`` to ``target_dir`` with one fold per arm; returns the new manifest.

    The copy is complete (every case of the base export, its ``dataset.json`` settings), written to a
    staging folder and swapped in at the end. The manifest keeps the base export's content, names the
    base dataset and the digest of its manifest, lists the arms and the cases no arm uses, and holds a
    digest of the copied files. Nothing is added that depends on the time or the machine, so deriving
    twice from equal base data gives equal manifests.
    """
    base, target = Path(base_dir), Path(target_dir)
    if base.resolve() == target.resolve():
        raise ValueError("the study dataset must not be the base dataset")
    manifest_path = base / MANIFEST
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{manifest_path}: a study is derived from a sonovision-nnunet-export dataset")
    base_bytes = manifest_path.read_bytes()
    base_manifest = json.loads(base_bytes)
    if base_manifest.get("derived_from"):
        raise ValueError("the base dataset is itself a study dataset; derive from the original export")
    described = arm_folds(base_manifest, arms)
    cases = sorted(base_manifest["cases"])
    used = {case for arm in described for part in ("train", "val") for case in arm[part]}
    if target.exists() and any(target.iterdir()) and not overwrite:
        raise FileExistsError(f"{target} is not empty; pass --overwrite to replace it")
    staging = target.with_name(f".{target.name}.staging-{os.getpid()}")
    try:
        for folder in ("imagesTr", "labelsTr"):
            (staging / folder).mkdir(parents=True)
        for case in cases:
            for relative in (f"imagesTr/{case}_0000{FILE_ENDING}", f"labelsTr/{case}{FILE_ENDING}"):
                shutil.copyfile(base / relative, staging / relative)
        digest = pool_sha256(staging, cases)
        if digest != pool_sha256(base, cases):
            raise RuntimeError("the copied files differ from the base dataset")
        dataset_json = json.loads((base / "dataset.json").read_text(encoding="utf-8"))
        dataset_json["name"] = target.name
        dataset_json["description"] = (
            f"SonoVision study dataset derived from {base.name} (arms {', '.join(a['name'] for a in described)}); "
            "DUA-bound data"
        )
        (staging / "dataset.json").write_text(json.dumps(dataset_json, indent=2) + "\n", encoding="utf-8")
        write_splits(staging, [{"train": arm["train"], "val": arm["val"]} for arm in described])
        manifest = {
            **base_manifest,
            "protocol": "study_arms",
            "derived_from": {
                "dataset": base.name,
                "manifest_sha256": hashlib.sha256(base_bytes).hexdigest(),
                "protocol": base_manifest.get("protocol"),
            },
            "arms": described,
            "folds_subjects": [{"train": arm["train_subjects"], "val": arm["val_subjects"]} for arm in described],
            # In the pool for nnU-Net's fingerprint and plans (as in the base dataset), used by no arm.
            "unused_cases": sorted(set(cases) - used),
            "pool": {"cases": len(cases), "files_sha256": digest},
        }
        (staging / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        retired = target.with_name(f".{target.name}.retired-{os.getpid()}")
        if target.exists():
            target.rename(retired)
        staging.rename(target)
        shutil.rmtree(retired, ignore_errors=True)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return manifest
