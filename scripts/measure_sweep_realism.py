"""Realism scorecard of any dataset config: real tracked sweeps vs resliced ones, same numbers.

Loads subjects through the Hydra data config (``configs/data/<name>.yaml`` plus overrides),
computes :func:`sonovision.eval.realism.sweep_scorecard` per subject and writes one JSON with
every subject and an aggregate (median, 10th and 90th percentile over subjects; trajectory
statistics over every acquisition sweep). Examples::

    # Real reference: UltraBones tibia/fibula at TRUSTED's 0.6 mm pixel (downsample 11)
    python scripts/measure_sweep_realism.py --data ultrabones --out outputs/realism/ultrabones_ds11.json \\
        --override data.anatomies=[fibula,tibia] data.downsample=11 data.specimens=[specimen01,specimen02] \\
        --depth-window 5 22

    # Every UltraBones record, poses only (no image decoding)
    python scripts/measure_sweep_realism.py --data ultrabones --trajectory-only --out outputs/realism/ub_traj.json

    # Resliced TRUSTED as benchmarked, and the freehand variant
    python scripts/measure_sweep_realism.py --data trusted --subjects 206L 263L --out outputs/realism/trusted.json
    python scripts/measure_sweep_realism.py --data trusted_freehand --subjects 206L 263L --out outputs/realism/fh.json

Paths resolve through ``configs/paths`` (set ``SONOVISION_DATA_ROOT`` when running outside the
repository root). Nothing is written except ``--out`` and the datasets' own caches.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from sonovision.data.datasets.ultrabones import PIXEL_MM
from sonovision.data.freehand import true_poses_of
from sonovision.eval.realism import sweep_scorecard, trajectory_stats

REPO = Path(__file__).resolve().parents[1]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="data config name (configs/data/<name>.yaml)")
    ap.add_argument("--override", nargs="*", default=[], help="extra Hydra overrides, e.g. data.downsample=11")
    ap.add_argument("--subjects", nargs="*", default=None, help="subject ids (default: all of the dataset)")
    ap.add_argument("--limit", type=int, default=None, help="at most this many subjects (after --subjects)")
    ap.add_argument("--trajectory-only", action="store_true", help="poses only; UltraBones skips image decoding")
    ap.add_argument("--no-consistency", action="store_true", help="skip the frame-pair NCC family")
    ap.add_argument("--depth-window", nargs=2, type=float, default=None, metavar=("LO_MM", "HI_MM"))
    ap.add_argument("--max-pairs", type=int, default=300)
    ap.add_argument("--out", required=True, type=Path)
    return ap.parse_args(argv)


def load_dataset(name: str, overrides: list[str]) -> Any:
    # The compose API has no Hydra runtime, so the ${hydra:runtime.cwd} defaults of configs/paths
    # cannot resolve; pin every path key the same way the defaults would (environment first).
    paths = [
        f"paths.data_root={os.environ.get('SONOVISION_DATA_ROOT', Path.cwd() / 'data')}",
        f"paths.weights_dir={os.environ.get('SONOVISION_WEIGHTS_DIR', Path.cwd() / 'weights')}",
        f"paths.output_root={os.environ.get('SONOVISION_OUTPUT_ROOT', Path.cwd() / 'outputs')}",
    ]
    with initialize_config_dir(version_base=None, config_dir=str(REPO / "configs")):
        cfg = compose(config_name="config", overrides=[f"data={name}", *paths, *overrides])
    return instantiate(cfg.data)


def _leaves(tree: Any, prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(tree, dict):
        for key, value in tree.items():
            out.update(_leaves(value, f"{prefix}{key}/"))
    elif isinstance(tree, (int, float)) and not isinstance(tree, bool) and np.isfinite(tree):
        out[prefix.rstrip("/")] = float(tree)
    return out


def _clean(tree: Any) -> Any:
    """JSON-safe copy: non-finite floats become null."""
    if isinstance(tree, dict):
        return {k: _clean(v) for k, v in tree.items()}
    if isinstance(tree, list):
        return [_clean(v) for v in tree]
    if isinstance(tree, float) and not np.isfinite(tree):
        return None
    return tree


def aggregate(cards: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Median / p10 / p90 of every numeric leaf; trajectory leaves pooled over all sweeps."""
    pooled: dict[str, list[float]] = {}
    for card in cards:
        for sweep_stats in card.get("trajectory", {}).values():
            for key, value in _leaves(sweep_stats).items():
                pooled.setdefault(f"trajectory/{key}", []).append(value)
        for family in ("texture", "pose_error", "consistency"):
            for key, value in _leaves(card.get(family, {})).items():
                pooled.setdefault(f"{family}/{key}", []).append(value)
    return {
        key: {
            "median": float(np.median(v)),
            "p10": float(np.percentile(v, 10)),
            "p90": float(np.percentile(v, 90)),
            "n": len(v),
        }
        for key, v in sorted(pooled.items())
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    dataset = load_dataset(args.data, args.override)
    subjects = list(args.subjects) if args.subjects else list(dataset.subject_ids)
    if args.limit is not None:
        subjects = subjects[: args.limit]
    options = {"max_pairs": args.max_pairs}
    if args.depth_window is not None:
        options["depth_window_mm"] = tuple(args.depth_window)
    cards = []
    for subject in subjects:
        start = time.perf_counter()
        if args.trajectory_only and hasattr(dataset, "tracked_poses"):
            times, poses = dataset.tracked_poses(subject)
            spacing = (dataset.downsample * PIXEL_MM,) * 2
            card = {
                "subject_id": subject,
                "trajectory": {"0": trajectory_stats(poses, dataset.frame_shape_hw, spacing, times)},
            }
        else:
            sweep = dataset.load(subject).sweep
            card = sweep_scorecard(
                sweep,
                true_poses=true_poses_of(sweep),
                consistency=not (args.no_consistency or args.trajectory_only),
                consistency_options=options,
            )
            if args.trajectory_only:
                card.pop("texture", None)
        cards.append(card)
        print(f"{subject}: {time.perf_counter() - start:.1f} s", file=sys.stderr, flush=True)
    summary = aggregate(cards)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "data": args.data,
        "overrides": args.override,
        "options": {k: list(v) if isinstance(v, tuple) else v for k, v in options.items()},
        "subjects": cards,
        "aggregate": summary,
    }
    args.out.write_text(json.dumps(_clean(record), indent=1, allow_nan=False))
    width = max((len(k) for k in summary), default=10)
    print(f"| {'metric':<{width}} | median | p10 | p90 | n |")
    print(f"|{'-' * (width + 2)}|---|---|---|---|")
    for key, row in summary.items():
        print(f"| {key:<{width}} | {row['median']:.3g} | {row['p10']:.3g} | {row['p90']:.3g} | {row['n']} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
