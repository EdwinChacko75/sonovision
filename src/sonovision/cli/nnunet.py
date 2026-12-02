"""nnU-Net v2 commands: export a dataset (Hydra), then plan, preprocess and train (``sonovision-nnunet``).

``sonovision-nnunet-export`` composes the usual config (``data=``, ``recon=``, ``nnunet.*``) and writes
an nnU-Net raw dataset plus subject-grouped splits. ``sonovision-nnunet prepare`` runs nnU-Net's planner
and preprocessing and installs those splits; ``sonovision-nnunet train`` instantiates the trainer
class directly (SonoVision's variants or nnU-Net's own) and refuses to train without the splits.
See docs/nnunet.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from sonovision.cli.common import build_reconstruction_cache, prepare_run, run_provenance, sync_run_outputs
from sonovision.data.datasets.manifest import load_split
from sonovision.data.io import write_json
from sonovision.pipeline import DISCLAIMER
from sonovision.training.nnunet_export import (
    NnUNetPaths,
    dataset_dir_name,
    foreground_label_name,
    grouped_splits,
    read_splits,
    write_dataset_json,
    write_splits,
)
from sonovision.utils.hydra import config_directory

PROTOCOLS = ("fixed", "trusted_cv")

log = logging.getLogger(__name__)


def protocol_folds(
    dataset: Any, protocol: str, splits_file: str | None
) -> tuple[list[str], list[tuple[list[str], list[str]]]]:
    """Subjects to export and ``(train, val)`` folds for ``protocol``.

    ``fixed`` exports only the train and val subjects of ``splits_file`` (one fold); its test subjects are
    never read. ``trusted_cv`` exports every subject with the dataset's published folds, each fold's test
    kidneys as nnU-Net's validation set.
    """
    if protocol == "fixed":
        if not splits_file:
            raise ValueError("protocol=fixed needs nnunet.splits_file (a sonovision.split file)")
        split = load_split(splits_file, list(dataset.subject_ids))
        # A file written by save_split is grouped; a hand-made one may put one patient's kidneys on two sides.
        groups = getattr(dataset, "groups", None)
        if groups is not None:
            owners: dict[str, str] = {}
            for part, ids in split.items():
                for subject in ids:
                    if subject not in groups:
                        raise ValueError(f"the dataset's groups do not cover subject {subject}")
                    group = str(groups[subject])
                    if owners.setdefault(group, part) != part:
                        raise ValueError(f"{splits_file}: group {group!r} is in both {owners[group]} and {part}")
        subjects = sorted([*split["train"], *split["val"]])
        return subjects, [(list(split["train"]), list(split["val"]))]
    if protocol == "trusted_cv":
        if not hasattr(dataset, "cv_folds"):
            raise ValueError("protocol=trusted_cv needs a dataset with published folds (data=trusted)")
        folds = dataset.cv_folds()
        subjects = sorted(dataset.subject_ids)
        if sorted(s for fold in folds for s in fold) != subjects:
            raise ValueError(
                "the published folds do not cover exactly this dataset's subjects (use data.subjects=null)"
            )
        return subjects, [(sorted(set(subjects) - set(fold)), sorted(fold)) for fold in folds]
    raise ValueError(f"nnunet.protocol must be one of {PROTOCOLS}")


def export_label_name(settings: DictConfig) -> str:
    """``nnunet.organ_name`` checked: the name of label 1 in ``dataset.json`` (``kidney`` when the key is absent)."""
    return foreground_label_name(settings.get("organ_name", "kidney"))


def export_data_terms(settings: DictConfig) -> str | None:
    """``nnunet.data_terms`` checked: a string with surrounding whitespace removed, or ``None`` for no note.

    ``DUA-bound data`` when the key is absent; null or a blank string turn the note off. Anything else
    (``false``, a number) raises, so it is never written into ``dataset.json`` as text.
    """
    terms = settings.get("data_terms", "DUA-bound data")
    if terms is None:
        return None
    if not isinstance(terms, str):
        raise ValueError(f"nnunet.data_terms must be a string or null, got {terms!r}")
    return terms.strip() or None


def export_description(settings: DictConfig, sources: list[str]) -> str:
    """``dataset.json``'s description: protocol and sources, then ``nnunet.data_terms`` when it is set.

    nnU-Net copies ``dataset.json`` into every model folder, so the data-terms note travels with the model.
    """
    description = f"SonoVision export ({settings.protocol}; sources {', '.join(sources)})"
    terms = export_data_terms(settings)
    return description if terms is None else f"{description}; {terms}"


def check_export_labelling(settings: DictConfig, dataset_description: Mapping[str, Any]) -> list[str]:
    """Check ``nnunet.organ_name`` and ``nnunet.data_terms`` against what the dataset says about itself.

    Both settings come from the experiment or the defaults, not from the dataset, so a config composed for
    one dataset can label another. Raises ``ValueError`` when the dataset's licence names a DUA and the
    terms do not: ``dataset.json`` travels with every model, and would describe DUA-bound data as free of
    it. Returns warnings for the other mismatches (terms that name a DUA the licence does not have, and a
    label name other than the dataset's own single foreground label).
    """
    organ, terms = export_label_name(settings), export_data_terms(settings)
    licence = str(dataset_description.get("licence") or "")
    name = dataset_description.get("name", "the dataset")
    if "DUA" in licence and "DUA" not in (terms or ""):
        raise ValueError(
            f"{name} is under a data use agreement ({licence!r}), but nnunet.data_terms is {terms!r}; "
            "it must name the DUA (default: 'DUA-bound data')"
        )
    warnings = []
    if licence and "DUA" in (terms or "") and "DUA" not in licence:
        warnings.append(f"nnunet.data_terms is {terms!r}, but the licence of {name} is {licence!r}")
    labels = {str(value) for value in (dataset_description.get("labels") or {}).values()}
    if len(labels) == 1 and organ not in labels:
        warnings.append(f"nnunet.organ_name is {organ!r}, but {name} names its foreground label {labels.pop()!r}")
    return warnings


def checked_export_settings(settings: DictConfig, dataset_description: Mapping[str, Any]) -> None:
    """Validate the label name and data terms and log their mismatches with the dataset, before any case is written."""
    for warning in check_export_labelling(settings, dataset_description):
        log.warning("%s (dataset.json is copied into every model folder)", warning)


@hydra.main(version_base="1.3", config_path=config_directory(), config_name="config")
def export_main(cfg: DictConfig) -> None:
    from sonovision.training.nnunet_volumes import export_volume_cases

    if cfg.subjects is not None:
        raise ValueError("the export takes its subjects from nnunet.protocol; configure the dataset via data.*")
    settings = cfg.nnunet
    export_label_name(settings)  # a bad label name or data-terms value fails here, before any case is written
    export_data_terms(settings)
    output = prepare_run(cfg)
    paths = NnUNetPaths.under(settings.root, settings.results)
    dataset_dir = paths.raw_dataset(int(settings.dataset_id), str(settings.dataset_name))
    replacing = dataset_dir.exists() and any(dataset_dir.iterdir())
    if replacing and not bool(settings.overwrite):
        raise FileExistsError(f"{dataset_dir} is not empty; set nnunet.overwrite=true to replace it")
    # Validate every input before touching an existing export; write beside it and swap at the end.
    dataset = instantiate(cfg.data)
    checked_export_settings(settings, dataset.describe())
    subjects, folds = protocol_folds(dataset, str(settings.protocol), settings.splits_file)
    sources = [str(s) for s in OmegaConf.to_container(settings.sources, resolve=True)]  # type: ignore[union-attr]
    staging = dataset_dir.with_name(f".{dataset_dir.name}.staging-{os.getpid()}")
    try:
        manifest = export_volume_cases(
            dataset,
            instantiate(cfg.recon),
            subjects,
            staging,
            sources=sources,
            reference_spacing_mm=float(settings.reference_spacing_mm),
            cache=build_reconstruction_cache(cfg, output),
            workers=int(settings.workers),
        )
        finish_export(cfg, output, staging, dataset_dir, manifest, folds, sources, dataset.describe())
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    if replacing:
        print(f"Replaced {dataset_dir}; rerun `sonovision-nnunet prepare` before training (train checks this).")
    sync_run_outputs(cfg, output)
    print(
        f"{DISCLAIMER}\nnnU-Net dataset: {dataset_dir} ({len(manifest['cases'])} cases, {len(folds)} fold(s))\n"
        f"Next: sonovision-nnunet prepare --root {paths.raw.parent} --dataset {settings.dataset_id}"
    )


def finish_export(
    cfg: DictConfig,
    output: Path,
    staging: Path,
    dataset_dir: Path,
    manifest: dict[str, Any],
    folds: list[tuple[list[str], list[str]]],
    sources: list[str],
    dataset_description: dict[str, Any],
    *,
    has_ignore: bool = True,
) -> None:
    """Complete an export written into ``staging`` and swap it in as ``dataset_dir``.

    Shared by the volume export here and the 2D frames export. ``manifest`` needs ``cases`` and
    ``case_to_subject``; ``folds`` are ``(train subjects, val subjects)`` pairs. Writes ``dataset.json``,
    the subject-grouped ``splits_final.json`` and ``sonovision_export.json``, then replaces any previous
    export. ``has_ignore=False`` leaves nnU-Net's ignore label undeclared, for exports that never write it.
    """
    settings = cfg.nnunet
    check_export_labelling(settings, dataset_description)  # raises before anything is written or swapped
    splits = grouped_splits(manifest["case_to_subject"], folds)
    record = {
        "protocol": str(settings.protocol),
        "splits_file": None if settings.splits_file is None else str(Path(settings.splits_file).resolve()),
        "folds_subjects": [{"train": train, "val": val} for train, val in folds],
        "dataset": dataset_description,
        "provenance": run_provenance(cfg, output),
        **manifest,
    }
    write_dataset_json(
        staging,
        num_training=len(manifest["cases"]),
        has_ignore=has_ignore,
        organ_name=export_label_name(settings),
        extra={
            "name": dataset_dir_name(int(settings.dataset_id), str(settings.dataset_name)),
            "description": export_description(settings, sources),
        },
    )
    write_splits(staging, splits)
    write_json(staging / "sonovision_export.json", record)
    # Swap the finished export in; the previous one (if any) is removed only after the swap.
    retired = dataset_dir.with_name(f".{dataset_dir.name}.retired-{os.getpid()}")
    if dataset_dir.exists():
        dataset_dir.rename(retired)
    staging.rename(dataset_dir)
    shutil.rmtree(retired, ignore_errors=True)
    write_json(output / "nnunet_export.json", {**record, "dataset_dir": str(dataset_dir)})


# --------------------------------------------------------------------------------------- argparse CLI
def _paths(args: argparse.Namespace) -> NnUNetPaths:
    return NnUNetPaths.under(args.root, args.results)


def _dataset_name(paths: NnUNetPaths, dataset_id: int) -> str:
    matches = sorted(p.name for p in paths.raw.glob(f"Dataset{dataset_id:03d}_*") if p.is_dir())
    if len(matches) != 1:
        raise SystemExit(f"expected one raw dataset Dataset{dataset_id:03d}_* under {paths.raw}, found {matches}")
    return matches[0]


def _nnunet_script(name: str) -> str:
    local = Path(sys.executable).with_name(name)
    found = str(local) if local.is_file() else shutil.which(name)
    if not found:
        raise SystemExit(f"{name} not found: install the nnunet extra (pip install -e '.[nnunet]')")
    return found


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


#: Digest of the export that preprocessed data was made from. ``prepare`` writes it twice: in the
#: preprocessed dataset folder (everything in it derives from that export) and for each data folder it
#: finished preprocessing (see :func:`_data_stamp`).
EXPORT_STAMP = "sonovision_export.sha256"
#: Written by ``train`` into the fold folder before the first epoch and again at the end.
TRAINING_RECORD = "sonovision_training.json"
#: What ``train --continue`` resumes from, in nnU-Net's order of preference.
CHECKPOINTS = ("checkpoint_final.pth", "checkpoint_latest.pth", "checkpoint_best.pth")
#: JSON files in a preprocessed dataset folder that are not plans.
_NOT_PLANS = ("dataset.json", "dataset_fingerprint.json", "splits_final.json")


def _export_digest(raw_dataset: Path) -> str:
    """Digest of an export: its manifest (cases, sources, settings, provenance), else its splits and dataset.json."""
    names = ("sonovision_export.json",) if (raw_dataset / "sonovision_export.json").is_file() else ()
    digest = hashlib.sha256()
    for name in (*names, "dataset.json", "splits_final.json"):
        digest.update(name.encode() + b"\0" + (raw_dataset / name).read_bytes())
    return digest.hexdigest()


def _read_stamp(path: Path) -> str | None:
    return path.read_text(encoding="utf-8").strip() if path.is_file() else None


def _data_stamp(data_folder: Path) -> Path:
    """Where a preprocessed data folder's stamp lives: in a subfolder of the data folder.

    Inside the data folder, because nnU-Net deletes that folder before it rebuilds it, and the stamp of
    an interrupted rebuild goes with it. In a subfolder, because nnU-Net infers the array format from
    the file endings directly in the data folder and refuses a folder with any other file.
    """
    return data_folder / "sonovision" / EXPORT_STAMP


def _plans_mtimes(preprocessed: Path) -> dict[Path, int]:
    return {p: p.stat().st_mtime_ns for p in preprocessed.glob("*.json") if p.name not in _NOT_PLANS}


def _data_folder(preprocessed: Path, plans: dict[str, Any], configuration: str) -> Path | None:
    """The preprocessed data folder of ``configuration`` (its ``data_identifier``, possibly inherited)."""
    configurations = plans.get("configurations", {})
    seen: set[str] = set()
    current: Any = configuration
    while isinstance(current, str) and current in configurations and current not in seen:
        seen.add(current)
        entry = configurations[current]
        if "data_identifier" in entry:
            return preprocessed / str(entry["data_identifier"])
        current = entry.get("inherits_from")
    return None


def prepare(args: argparse.Namespace) -> None:
    """nnU-Net fingerprint, plans and preprocessing, then the export's subject-grouped splits.

    Preprocessed data of another export (or of unknown origin) is removed first, so the fingerprint, the
    plans, the splits and every configuration's arrays always derive from the current export.
    """
    paths = _paths(args)
    name = _dataset_name(paths, args.dataset)
    raw, preprocessed = paths.raw / name, paths.preprocessed / name
    raw_splits = read_splits(raw)
    digest = _export_digest(raw)
    command = [
        _nnunet_script("nnUNetv2_plan_and_preprocess"),
        "-d",
        str(args.dataset),
        "-pl",
        args.planner,
        "-c",
        *args.configurations,
        "-np",
        *[str(args.processes)] * len(args.configurations),
        "-npfp",
        str(args.processes),
        "--verify_dataset_integrity",
        # Always re-extract the fingerprint: nnU-Net otherwise plans from an existing one.
        "--clean",
    ]
    memory_target = getattr(args, "gpu_memory_target", None)
    plans_name = getattr(args, "plans_name", None)
    if memory_target is not None:
        if not memory_target > 0:
            raise SystemExit("--gpu-memory-target must be positive (GB)")
        if not plans_name:
            # nnU-Net would otherwise overwrite the planner's default plans with a different network.
            raise SystemExit("--gpu-memory-target needs --plans-name, so the planner's default plans keep their name")
        command += ["-gpu_memory_target", f"{memory_target:g}"]
    if plans_name:
        command += ["-overwrite_plans_name", plans_name]
    if preprocessed.exists() and _read_stamp(preprocessed / EXPORT_STAMP) != digest:
        # nnU-Net would reuse the old fingerprint and plans, and its planner asserts that the old splits
        # equal the new ones. Nothing in the folder is valid for this export, so start clean.
        print(f"Removing {preprocessed}: it was not prepared from the current export of {name}.", flush=True)
        shutil.rmtree(preprocessed)
    preprocessed.mkdir(parents=True, exist_ok=True)
    (preprocessed / EXPORT_STAMP).write_text(digest + "\n", encoding="utf-8")
    before = _plans_mtimes(preprocessed)
    print(" ".join(command), flush=True)
    subprocess.run(command, check=True, env={**os.environ, **paths.environ()})
    if _export_digest(raw) != digest:
        raise SystemExit(f"the export of {name} changed while prepare ran; rerun prepare")
    written = write_splits(preprocessed, raw_splits)
    print(f"splits: {written} ({len(raw_splits)} fold(s), grouped by subject)")
    # Stamp the data folders this run finished; train refuses a configuration without a current stamp.
    planned = [path for path, mtime in _plans_mtimes(preprocessed).items() if before.get(path) != mtime]
    if not planned:
        raise SystemExit(f"nnUNetv2_plan_and_preprocess wrote no plans file into {preprocessed}")
    for plans_file in planned:
        plans = json.loads(plans_file.read_text(encoding="utf-8"))
        for configuration in args.configurations:
            folder = _data_folder(preprocessed, plans, configuration)
            if folder is None or not folder.is_dir():
                print(f"{plans_file.stem}: configuration {configuration} was not preprocessed (not in the plans)")
                continue
            _data_stamp(folder).parent.mkdir(exist_ok=True)
            _data_stamp(folder).write_text(digest + "\n", encoding="utf-8")
            print(f"prepared: {plans_file.stem} / {configuration} ({folder.name})")


def _require_prepared(paths: NnUNetPaths, name: str, plans_name: str, configuration: str) -> tuple[str, dict[str, Any]]:
    """The current export's digest and the plans, or ``SystemExit`` if their data is not from that export."""
    preprocessed = paths.preprocessed / name
    digest = _export_digest(paths.raw / name)
    if _read_stamp(preprocessed / EXPORT_STAMP) != digest:
        raise SystemExit(f"{preprocessed} was not prepared from the current export of {name}; rerun prepare")
    plans_file = preprocessed / f"{plans_name}.json"
    if not plans_file.is_file():
        raise SystemExit(f"no plans {plans_name} in {preprocessed}; run prepare (with --plans-name for custom plans)")
    plans = json.loads(plans_file.read_text(encoding="utf-8"))
    # prepare rebuilds only the configurations it is given, so each data folder carries its own stamp.
    data_folder = _data_folder(preprocessed, plans, configuration)
    if data_folder is None or _read_stamp(_data_stamp(data_folder)) != digest:
        raise SystemExit(
            f"{plans_name}/{configuration} of {name} was not prepared from the current export; "
            f"rerun prepare --configurations {configuration}"
        )
    return digest, plans


def _require_resumable(fold_folder: Path, record: dict[str, Any]) -> None:
    """``SystemExit`` unless the checkpoint in ``fold_folder`` (if any) was trained on ``record``'s export and split.

    The results folder is keyed by dataset, trainer, plans and configuration only, so a checkpoint from
    another export or split would otherwise be resumed and recorded with the current split's subjects.
    """
    if not any((fold_folder / checkpoint).is_file() for checkpoint in CHECKPOINTS):
        return  # nothing to resume: nnU-Net starts a new training
    if not (fold_folder / TRAINING_RECORD).is_file():
        raise SystemExit(
            f"{fold_folder} holds a checkpoint but no {TRAINING_RECORD}, so nothing ties it to this export; "
            "train without --continue or move the folder away"
        )
    previous = json.loads((fold_folder / TRAINING_RECORD).read_text(encoding="utf-8"))
    changed = [key for key in ("export_sha256", "splits_sha256") if previous.get(key) != record[key]]
    if changed:
        raise SystemExit(
            f"the checkpoint in {fold_folder} was trained on another export or split ({', '.join(changed)} differ); "
            "train without --continue to start over on the current export"
        )


def train(args: argparse.Namespace) -> None:
    """Train one fold with the trainer class instantiated directly; validation predictions at the end."""
    paths = _paths(args)
    paths.apply()
    name = _dataset_name(paths, args.dataset)
    preprocessed = paths.preprocessed / name
    digest, plans = _require_prepared(paths, name, args.plans, args.configuration)
    splits = read_splits(preprocessed)
    if not 0 <= args.fold < len(splits):
        raise SystemExit(f"fold {args.fold} is not defined: the splits have {len(splits)} fold(s)")

    import torch
    from nnunetv2.run.run_training import maybe_load_checkpoint

    from sonovision.training.nnunet_trainers import resolve_trainer_class

    dataset_json = json.loads((preprocessed / "dataset.json").read_text(encoding="utf-8"))
    plans["continue_training"] = bool(args.continue_training)
    trainer_class = resolve_trainer_class(args.trainer)
    trainer = trainer_class(
        plans=plans,
        configuration=args.configuration,
        fold=args.fold,
        dataset_json=dataset_json,
        device=torch.device(args.device),
    )
    record = _training_record(args, name, paths.raw / name, preprocessed, splits[args.fold], digest)
    out = Path(trainer.output_folder)
    if args.continue_training:
        _require_resumable(out, record)
    elif (out / "validation").is_dir():
        # A new training replaces the fold's checkpoints. nnU-Net scores every prediction in the fold's
        # validation folder at the end, so an earlier run's predictions must not stay there.
        print(f"Removing {out / 'validation'}: validation predictions of the training this one replaces.")
        shutil.rmtree(out / "validation")
    maybe_load_checkpoint(trainer, bool(args.continue_training), False, None)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    # Written before the first epoch: every checkpoint of this run, also checkpoint_best mid-run or after
    # a crash, then has its training subjects on record, and a record of an earlier run is replaced.
    _write_training_record(out, {**record, "status": "running"})
    trainer.run_training()
    trainer.perform_actual_validation(False)
    _write_training_record(out, {**record, "status": "finished"})
    print(f"{DISCLAIMER}\nModel folder: {trainer.output_folder_base}")


def _training_record(
    args: argparse.Namespace, name: str, raw: Path, preprocessed: Path, fold: dict[str, list[str]], digest: str
) -> dict[str, Any]:
    import importlib.metadata

    export_path = raw / "sonovision_export.json"
    export = json.loads(export_path.read_text(encoding="utf-8")) if export_path.is_file() else {}
    case_to_subject = export.get("case_to_subject") or {}

    def subjects(cases: list[str]) -> list[str] | None:
        # Without the export's mapping the subjects are unknown: null, never the case names.
        if not all(case in case_to_subject for case in cases):
            return None
        return sorted({str(case_to_subject[case]) for case in cases})

    return {
        "trainer": args.trainer,
        "plans": args.plans,
        "configuration": args.configuration,
        "fold": args.fold,
        "dataset": name,
        "nnunetv2": importlib.metadata.version("nnunetv2"),
        "splits_sha256": _sha256(preprocessed / "splits_final.json"),
        "export_sha256": digest,
        "train_cases": len(fold["train"]),
        "val_cases": len(fold["val"]),
        # Subjects behind the cases (frames or volumes); evaluation refuses to score train subjects.
        "train_subjects": subjects(fold["train"]),
        "val_subjects": subjects(fold["val"]),
        "export": export.get("provenance"),
        "disclaimer": DISCLAIMER,
    }


def _write_training_record(folder: Path, record: dict[str, Any]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder / f"{TRAINING_RECORD}.{os.getpid()}.tmp"
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(folder / TRAINING_RECORD)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sonovision-nnunet", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    data_root = os.environ.get("SONOVISION_DATA_ROOT", str(Path.cwd() / "data"))
    output_root = os.environ.get("SONOVISION_OUTPUT_ROOT", str(Path.cwd() / "outputs"))
    common.add_argument("--root", default=str(Path(data_root) / "nnunet"), help="nnUNet_raw/preprocessed parent")
    common.add_argument("--results", default=str(Path(output_root) / "nnunet"), help="nnUNet_results")
    common.add_argument("--dataset", type=int, required=True, help="nnU-Net dataset id (e.g. 501)")
    p = sub.add_parser("prepare", parents=[common], help="plan and preprocess, then install the grouped splits")
    p.add_argument("--planner", default="nnUNetPlannerResEncM")
    p.add_argument("--configurations", nargs="+", default=["3d_fullres"])
    p.add_argument("--processes", type=int, default=4)
    p.add_argument(
        "--gpu-memory-target",
        type=float,
        default=None,
        help="planner GPU memory target in GB (default: the planner's own); requires --plans-name",
    )
    p.add_argument("--plans-name", default=None, help="custom plans identifier; pass the same name to train --plans")
    p.set_defaults(func=prepare)
    t = sub.add_parser("train", parents=[common], help="train one fold (direct trainer instantiation)")
    t.add_argument("--configuration", default="3d_fullres")
    t.add_argument("--fold", type=int, default=0)
    t.add_argument("--trainer", default="nnUNetTrainer_250epochs")
    t.add_argument("--plans", default="nnUNetResEncUNetMPlans")
    t.add_argument("--device", default="cuda")
    t.add_argument(
        "--continue",
        dest="continue_training",
        action="store_true",
        help="resume from the latest checkpoint (refused if it was trained on another export or split)",
    )
    t.set_defaults(func=train)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
