"""Choose a frame model's checkpoint from its validation runs through the frames route.

Each ``NAME=RUN`` is a ``sonovision-evaluate ... split=val`` run of one kept checkpoint (threshold 0.5,
largest component kept; anything else is refused). The script reads each run's mean validation 3D Dice
and the checkpoint it used, takes the checkpoint's epoch and 2D proxy from the training run's
``training_curve.json`` when there is one, and writes the choice: the latest checkpoint within the tie
band of the best (``eval.selection``). It also reports the Spearman correlation between the 2D proxy and
the 3D score across the checkpoints.

The checkpoints must come from one training run, and ``--curve`` must be that run's own
``training_curve.json``: runs of two seeds, or another run's curve, are refused.

Validation subjects only, and of the split the model trained on: each run's ``splits.json`` must equal
the model's (the ``splits.json`` of its training run, or ``--model-splits`` for nnU-Net models), and
runs that score different subjects are refused. Checkpoints are ordered by epoch (``epochNNN.ckpt``;
``last.ckpt`` needs ``--curve`` to know its epoch). Without any epoch (nnU-Net's final and best
checkpoints) the order is the order given; mixing the two is refused.

    python scripts/select_frame_checkpoint.py --tie-band 0.064 \\
        --curve outputs/trusted-frames-resnet34unet/training_curve.json \\
        epoch004=outputs/frames-compounding-resnet34unet-val-epoch004 \\
        last=outputs/frames-compounding-resnet34unet-val-last \\
        --out outputs/trusted-frames-resnet34unet/checkpoint_selection.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from sonovision.eval.results_table import load_run
from sonovision.eval.selection import choose_checkpoint, spearman
from sonovision.eval.thresholds import case_dirs, require_validation_run

METRIC = "whole_organ_dice"
PROXY = "val/dice2d_pooled"


def read_run(run: Path, model_splits: Path | None) -> dict:
    """Mean validation Dice of one checkpoint's run, its per-subject scores and the checkpoint it used."""
    cases = case_dirs(run)
    require_validation_run(run, cases, model_splits)
    reports = load_run(run).reports
    scores: dict[str, float] = {}
    checkpoints: dict[str, str] = {}
    for case in cases:
        metadata = json.loads((case / "metadata.json").read_text())
        frames = metadata.get("frame_segmentation")
        if metadata.get("segmentation_route") != "frames" or frames is None:
            raise SystemExit(f"{case}: not a frames-route run")
        if float(frames["threshold"]) != 0.5 or not frames["keep_largest_component"]:
            raise SystemExit(f"{case}: selection is at threshold 0.5 with the largest component kept")
        model = frames["frame_segmenter"]
        # A Lightning model records its checkpoint path, an nnU-Net model its folder and checkpoint name.
        checkpoints[model["fingerprint"]] = str(model.get("checkpoint") or model.get("checkpoint_name") or "")
        value = reports[case.name].get(METRIC)
        if value is None or not value.defined or value.value is None:
            raise SystemExit(f"{case}: {METRIC} is undefined")
        scores[case.name] = float(value.value)
    if len(checkpoints) != 1:
        raise SystemExit(f"{run}: its subjects were scored with different checkpoints")
    (checkpoint,) = checkpoints.values()
    return {
        "run": str(run),
        "checkpoint": checkpoint,
        "mean": float(np.mean(list(scores.values()))),
        "subjects": scores,
    }


def training_run_folder(checkpoint: str) -> Path | None:
    """The training run a Lightning checkpoint path belongs to (``None`` for an nnU-Net checkpoint name)."""
    path = Path(checkpoint)
    if path.suffix != ".ckpt" or not path.is_absolute():
        return None
    return path.parent.parent if path.parent.name == "checkpoints" else path.parent


def _require_one_training_run(rows: dict[str, dict], curve: Path | None) -> None:
    """Epochs and the 2D proxy are comparable only within one training run, and only with its own curve."""
    folders = {name: training_run_folder(row["checkpoint"]) for name, row in rows.items()}
    known = {str(folder.resolve()) for folder in folders.values() if folder is not None}
    if len(known) > 1:
        listing = ", ".join(f"{name}: {folder}" for name, folder in folders.items())
        raise SystemExit(f"the checkpoints come from different training runs ({listing}); select within one run")
    if curve is not None:
        if not known:
            raise SystemExit("--curve needs checkpoints that record their training run (Lightning .ckpt files)")
        if str(curve.resolve().parent) not in known:
            raise SystemExit(
                f"{curve} is not the training_curve.json of the checkpoints' training run {next(iter(known))}"
            )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", help="NAME=RUN validation runs, one per checkpoint")
    parser.add_argument("--tie-band", type=float, required=True, help="B: scores within it of the best are ties")
    parser.add_argument("--curve", type=Path, help="training_curve.json of the training run (epochs and the 2D proxy)")
    parser.add_argument("--model-splits", type=Path, help="splits.json the model trained on (nnU-Net models)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    curve = {} if args.curve is None else {e["epoch"]: e for e in json.loads(args.curve.read_text())["epochs"]}
    last_epoch = max(curve) if curve else None
    rows: dict[str, dict] = {}
    for position, item in enumerate(args.runs):
        name, _, run = item.partition("=")
        if not name or not run or name in rows:
            raise SystemExit(f"runs are NAME=RUN with distinct names, got {item!r}")
        row = read_run(Path(run), args.model_splits)
        file_name = Path(row["checkpoint"]).name
        match = re.fullmatch(r"epoch(\d+)\.ckpt", file_name)
        row["epoch"] = int(match.group(1)) if match else last_epoch if file_name == "last.ckpt" else None
        row["position"] = position
        entry = curve.get(row["epoch"], {}) if row["epoch"] is not None else {}
        row["proxy"], row["empty_frame_fp_rate"] = entry.get(PROXY), entry.get("val/empty_frame_fp_rate")
        rows[name] = row
    _require_one_training_run(rows, args.curve)
    with_epoch = [name for name, row in rows.items() if row["epoch"] is not None]
    if with_epoch and len(with_epoch) != len(rows):
        unknown = sorted(set(rows) - set(with_epoch))
        raise SystemExit(
            f"cannot order {unknown} against checkpoints with an epoch: pass --curve so last.ckpt has one, "
            "or give only checkpoints without epochs (their order is then the order given)"
        )
    for row in rows.values():
        row["order"] = row["epoch"] if with_epoch else row["position"]
    subject_sets = {frozenset(row["subjects"]) for row in rows.values()}
    if len(subject_sets) != 1:
        raise SystemExit("the validation runs score different subjects")
    choice = choose_checkpoint(
        {name: row["mean"] for name, row in rows.items()},
        {name: row["order"] for name, row in rows.items()},
        args.tie_band,
    )
    with_proxy = [row for row in rows.values() if row["proxy"] is not None]
    rho = spearman([row["proxy"] for row in with_proxy], [row["mean"] for row in with_proxy])
    record = {
        "metric": f"mean validation {METRIC} at threshold 0.5, largest component kept",
        "subjects": sorted(next(iter(subject_sets))),
        "rule": "the latest checkpoint within the tie band of the best",
        **choice,
        "chosen_checkpoint": rows[choice["chosen"]]["checkpoint"],
        "proxy": PROXY,
        "proxy_spearman_rho": rho,
        "proxy_checkpoints": len(with_proxy),
        "checkpoints": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print("| Checkpoint | Epoch | 2D proxy | Val 3D Dice |\n|---|---|---|---|")
    for name, row in sorted(rows.items(), key=lambda item: item[1]["order"]):
        proxy = "n/a" if row["proxy"] is None else f"{row['proxy']:.4f}"
        mark = " (chosen)" if name == choice["chosen"] else " (best)" if name == choice["best"] else ""
        print(f"| {name}{mark} | {'n/a' if row['epoch'] is None else row['epoch']} | {proxy} | {row['mean']:.4f} |")
    print(f"\nproxy vs 3D Spearman rho: {'n/a' if rho is None else f'{rho:.2f}'} over {len(with_proxy)} checkpoints")
    print(f"chosen: {choice['chosen']} ({record['chosen_checkpoint']}); tied within {args.tie_band}: {choice['tied']}")
    print(args.out)


if __name__ == "__main__":
    main()
