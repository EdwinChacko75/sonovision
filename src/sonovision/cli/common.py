"""Shared command orchestration; commands use the same scientific pipeline."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any

from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from sonovision.cli.sync import sync_after_run
from sonovision.data.datasets.base import SweepDataset
from sonovision.data.datasets.manifest import save_split, write_manifest
from sonovision.data.io import write_json
from sonovision.pipeline import DISCLAIMER, aggregate_reports, run_case
from sonovision.recon.cache import ReconstructionCache
from sonovision.utils.env import save_environment_info
from sonovision.utils.seed import seed_everything


def prepare_run(cfg: DictConfig) -> Path:
    """Record the resolved experiment, software environment and deterministic seed."""
    seed_everything(int(cfg.seed), deterministic=bool(cfg.deterministic))
    output = Path(HydraConfig.get().runtime.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output / "config.yaml", resolve=True)
    save_environment_info(output, Path(__file__).resolve().parents[3])
    return output


def run_provenance(cfg: DictConfig, output: Path) -> dict[str, Any]:
    """Who produced an artifact: experiment, run directory, Git state and key package versions."""
    environment: dict[str, Any] = {}
    with contextlib.suppress(OSError, ValueError):
        environment = json.loads((output / "environment.json").read_text(encoding="utf-8"))
    git = environment.get("git") or {}
    packages = environment.get("packages") or {}
    return {
        "experiment_name": str(cfg.get("experiment_name", "default")),
        "run_dir": str(output),
        "git_commit": git.get("commit"),
        "git_dirty": git.get("dirty"),
        "packages": {name: packages.get(name) for name in ("sonovision", "numpy", "scipy", "torch")},
    }


def build_reconstruction_cache(cfg: DictConfig, output: Path) -> ReconstructionCache | None:
    """The reconstruction cache configured under ``cache``, or ``None`` when it is off or absent."""
    if cfg.get("cache") is None:
        return None
    raw = OmegaConf.to_container(cfg.cache, resolve=True)
    if not isinstance(raw, dict):
        raise TypeError("cache configuration must be a mapping")
    return ReconstructionCache.from_config({str(k): v for k, v in raw.items()}, provenance=run_provenance(cfg, output))


def run(cfg: DictConfig, *, stage: str = "evaluate", sync: bool = True) -> Path:
    """Run ``stage`` for the selected subjects; ``sync=False`` leaves the post-run push to the caller."""
    output = prepare_run(cfg)
    dataset: SweepDataset = instantiate(cfg.data)
    write_json(output / "dataset.json", dataset.describe())
    splits = save_split(
        output / "splits.json", dataset.subject_ids, tuple(cfg.split_fractions), int(cfg.split_seed), dataset.groups
    )
    if cfg.subjects is not None:
        subjects = [str(s) for s in cfg.subjects]
    elif str(cfg.split) == "all":
        subjects = list(dataset.subject_ids)  # evaluation-only protocols: every subject, no cohort separation
    elif str(cfg.split) in splits:
        subjects = splits[str(cfg.split)]
    else:
        raise ValueError(f"split must be one of train, val, test or all; got {cfg.split!r}")
    if not subjects:
        raise ValueError(f"no subjects selected for split {cfg.split!r}; use subjects=[id] or a nonempty split")
    if len(set(subjects)) != len(subjects) or not set(subjects) <= set(dataset.subject_ids):
        raise ValueError("subjects must be unique IDs from the selected dataset")
    if any(Path(subject).name != subject or subject in {".", ".."} for subject in subjects):
        raise ValueError("subject IDs used for artifacts must be safe directory names")
    if stage == "synth":
        write_manifest((dataset.load(subject) for subject in subjects), output / "dataset", name=dataset.name)
    else:
        reports = []
        raw_evaluation = OmegaConf.to_container(cfg.eval, resolve=True)
        if not isinstance(raw_evaluation, dict):
            raise TypeError("eval configuration must be a mapping")
        evaluation = {str(key): value for key, value in raw_evaluation.items()}
        raw_diagnostics = OmegaConf.to_container(cfg.diagnostics, resolve=True)
        if not isinstance(raw_diagnostics, dict):
            raise TypeError("diagnostics configuration must be a mapping")
        diagnostics = {str(key): value for key, value in raw_diagnostics.items()}
        cache = build_reconstruction_cache(cfg, output)
        # Check every selected subject against the model's training subjects before any case runs.
        first_segmenter = None if stage == "reconstruct" else instantiate(cfg.seg)
        trained_on = getattr(first_segmenter, "training_subjects", None) or ()
        overlap = [subject for subject in subjects if subject in trained_on]
        if overlap:
            raise ValueError(
                f"{', '.join(overlap)}: training subject(s) of this segmenter's model; score held-out subjects only"
            )
        for index, subject in enumerate(subjects):
            reconstructor = instantiate(cfg.recon)
            # One segmenter per case, as before; the first case uses the instance checked above.
            segmenter = first_segmenter if index == 0 or stage == "reconstruct" else instantiate(cfg.seg)
            result = run_case(
                dataset.load(subject),
                reconstructor,
                segmenter,
                output / subject,
                withheld_fraction=float(cfg.withheld_fraction),
                withheld_sweep_ids=[str(s) for s in cfg.withheld_sweep_ids] if cfg.get("withheld_sweep_ids") else None,
                withheld_block=OmegaConf.to_container(cfg.withheld_block, resolve=True)  # type: ignore[arg-type]
                if cfg.get("withheld_block")
                else None,
                seed=int(cfg.seed),
                ssim_window=int(cfg.eval.reconstruction.ssim_window),
                evaluation=evaluation,
                diagnostics=diagnostics,
                cache=cache,
            )
            reports.append(result.report)
        (output / "summary.json").write_text(json.dumps(aggregate_reports(reports), indent=2, allow_nan=False))
    if sync and stage != "synth":  # a dataset manifest is not a run; see configs/sync/default.yaml
        sync_run_outputs(cfg, output)
    print(f"{DISCLAIMER}\nOutputs: {output}")
    return output


def sync_run_outputs(cfg: DictConfig, output: Path) -> None:
    """Push the finished run at the tier configured under ``sync.after_run`` (logged, never fatal)."""
    if cfg.get("sync") is None:
        return
    raw = OmegaConf.to_container(cfg.sync, resolve=True)
    if not isinstance(raw, dict):
        raise TypeError("sync configuration must be a mapping")
    sync_after_run({str(k): v for k, v in raw.items()}, output, Path(str(cfg.paths.output_root)))
