"""Choose a frame model's checkpoint from its validation runs through the frames route.

Each ``NAME=RUN`` is a ``sonovision-evaluate ... split=val`` run of one kept checkpoint (threshold 0.5,
largest component kept; anything else is refused). The script reads each run's mean validation 3D Dice
and the checkpoint it used, takes the checkpoint's epoch and 2D proxy from the training run's
``training_curve.json`` when there is one, and writes the choice: the latest checkpoint within the tie
band of the best (``eval.selection``). It also reports the Spearman correlation between the 2D proxy and
the 3D score across the checkpoints. Validation subjects only: a run that scored anything else, or
subjects the runs do not share, is refused.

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
from sonovision.eval.thresholds import case_dirs, run_splits

METRIC = "whole_organ_dice"
PROXY = "val/dice2d_pooled"


def read_run(run: Path) -> dict:
    """Mean validation Dice of one checkpoint's run, its per-subject scores and the checkpoint it used."""
    cases = case_dirs(run)
    if not cases:
        raise SystemExit(f"{run}: no finished subjects")
    subjects = {case.name for case in cases}
    if subjects - set(run_splits(run)["val"]):
        raise SystemExit(f"{run}: selection uses validation subjects only")
    reports = load_run(run).reports
    scores: dict[str, float] = {}
    checkpoints = set()
    for case in cases:
        metadata = json.loads((case / "metadata.json").read_text())
        frames = metadata.get("frame_segmentation")
        if metadata.get("segmentation_route") != "frames" or frames is None:
            raise SystemExit(f"{case}: not a frames-route run")
        if float(frames["threshold"]) != 0.5 or not frames["keep_largest_component"]:
            raise SystemExit(f"{case}: selection is at threshold 0.5 with the largest component kept")
        model = frames["frame_segmenter"]
        checkpoints.add(model.get("checkpoint_sha256") or model["fingerprint"])
        value = reports[case.name].get(METRIC)
        if value is None or not value.defined or value.value is None:
            raise SystemExit(f"{case}: {METRIC} is undefined")
        scores[case.name] = float(value.value)
        path = model.get("checkpoint") or ""
    if len(checkpoints) != 1:
        raise SystemExit(f"{run}: its subjects were scored with different checkpoints")
    return {"run": str(run), "checkpoint": path, "mean": float(np.mean(list(scores.values()))), "subjects": scores}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", help="NAME=RUN validation runs, one per checkpoint")
    parser.add_argument("--tie-band", type=float, required=True, help="B: scores within it of the best are ties")
    parser.add_argument("--curve", type=Path, help="training_curve.json of the training run (epochs and the 2D proxy)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    curve = {} if args.curve is None else {e["epoch"]: e for e in json.loads(args.curve.read_text())["epochs"]}
    last_epoch = max(curve) if curve else None
    rows: dict[str, dict] = {}
    for position, item in enumerate(args.runs):
        name, _, run = item.partition("=")
        if not name or not run or name in rows:
            raise SystemExit(f"runs are NAME=RUN with distinct names, got {item!r}")
        row = read_run(Path(run))
        match = re.fullmatch(r"epoch(\d+)\.ckpt", Path(row["checkpoint"]).name)
        epoch = int(match.group(1)) if match else last_epoch if Path(row["checkpoint"]).name == "last.ckpt" else None
        # Without an epoch (nnU-Net's final and best checkpoints) the order is the order given.
        row["epoch"], row["order"] = epoch, position if epoch is None else epoch
        row["proxy"] = curve.get(epoch, {}).get(PROXY) if epoch is not None else None
        row["empty_frame_fp_rate"] = curve.get(epoch, {}).get("val/empty_frame_fp_rate") if epoch is not None else None
        rows[name] = row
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
