#!/usr/bin/env python
"""Check that pipeline runs reproduce Tanish's benchmark rows (results/*/results.jsonl) number for number.

Walks a Hydra run or multirun directory, reads each job's ``config.yaml`` and ``<subject>/metrics.json``,
maps it to the benchmark's (mode, sweep/case, test_start, buffer, method, seed) key and compares the
withheld-plane PSNR / SSIM and the gap diagnostics with his row. Exit status 1 when any difference
exceeds the tolerances, so the script doubles as the acceptance test for retiring ``bench/``.

Usage::

  python scripts/compare_bench_results.py outputs/multirun/bench_e1_simulated results/e1_benchmark/results.jsonl
  python scripts/compare_bench_results.py outputs/multirun/bench_e1_segthy results/e1_segthy_all/results.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from omegaconf import OmegaConf

METHOD_BY_TARGET = {
    "sonovision.recon.idw.IDWReconstructor": None,  # k decides: 1 -> nearest, else idw
    "sonovision.recon.fourier_mlp.FourierMLPReconstructor": "fourier_mlp",
    "sonovision.recon.hashgrid.HashGridReconstructor": "hashgrid",
    "sonovision.recon.gaussian_field.GaussianFieldReconstructor": "gaussian_field",
}
COMPOUNDING = "sonovision.recon.compounding.CompoundingReconstructor"
DETERMINISTIC = {"nearest", "idw", "compounding_gaussian", "compounding_idw"}
#: Learned methods ran on a different GPU (his GB10, our RTX), so their rows agree only to floating-point
#: order; they pass when the difference is within --learned-tol or within his own seed-to-seed spread.
LEARNED_COLUMNS = {"mean_psnr_db", "mean_ssim", "fov_psnr_db", "oracle_gain_psnr_db", "oracle_gain_ssim"}
# (bench column, our metric name, tolerance)
COLUMNS = [
    ("mean_psnr_db", "withheld_psnr", 0.01),
    ("mean_ssim", "withheld_ssim", 1e-3),
    ("fov_psnr_db", "withheld_fov_psnr", 0.01),
    ("nearest_mm_mean", "withheld_nearest_training_mm", 1e-4),
    ("nearest_mm_p95", "withheld_nearest_training_mm_p95", 1e-4),
    ("label_transfer_mean_dice", "withheld_label_transfer_dice", 1e-4),
    ("oracle_gain_psnr_db", "withheld_oracle_gain_psnr", 0.01),
    ("oracle_gain_ssim", "withheld_oracle_gain_ssim", 1e-3),
]


def bench_method(recon) -> str:
    target = recon["_target_"]
    if target == COMPOUNDING:
        name = {"gaussian": "compounding_gaussian", "distance_weighted": "compounding_idw"}.get(recon.get("method"))
        if name is None:
            raise SystemExit(
                f"no benchmark row for compounding method {recon.get('method')!r} (gaussian or distance_weighted)"
            )
        return name
    if target not in METHOD_BY_TARGET:
        raise SystemExit(f"no benchmark method for {target}")
    name = METHOD_BY_TARGET[target]
    if name is None:
        return "nearest" if int(recon.get("k", 4)) == 1 else "idw"
    return name


def our_rows(root: Path) -> list[dict]:
    rows = []
    for config_path in sorted(root.rglob("config.yaml")):
        if ".hydra" in config_path.parts:
            continue  # Hydra's own copy keeps unresolved interpolations; the pipeline saves a resolved one
        job = config_path.parent
        cfg = OmegaConf.to_container(OmegaConf.load(config_path), resolve=False)
        assert isinstance(cfg, dict)
        method = bench_method(cfg["recon"])
        seed = None if method in DETERMINISTIC else int(cfg["seed"])
        for metrics_path in sorted(job.glob("*/metrics.json")):
            report = json.loads(metrics_path.read_text())
            values = {m["name"]: m["value"] for m in report["metrics"] if m.get("defined")}
            policy = report["metadata"]["withheld_policy"]
            if policy["mode"] == "block":
                key = (
                    "block",
                    metrics_path.parent.name,
                    policy["sweep_id"],
                    policy["test_start"],
                    policy["buffer"],
                    method,
                    seed,
                )
            elif policy["mode"] == "sweeps":
                fitted = sorted(set(cfg["data"].get("sweeps", [])) - set(policy["sweep_ids"]))
                key = ("cross", "+".join(fitted), "+".join(policy["sweep_ids"]), None, None, method, seed)
            else:
                continue
            rows.append({"key": key, "values": values, "path": str(metrics_path)})
    return rows


def his_rows(path: Path) -> dict[tuple, dict]:
    out: dict[tuple, dict] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "error" in row:
            continue
        seed = row.get("seed")
        if row["mode"] == "within":
            key = (
                "block",
                "ultra_nerf_simulated_liver_example",
                row["sweep"],
                row["test_start"],
                row["buffer"],
                row["method"],
                seed,
            )
        elif row["mode"] == "segthy":
            key = ("block", row["case"], "sagittal", row["test_start"], row["buffer"], row["method"], seed)
        elif row["mode"] == "cross":
            key = ("cross", row["train_sweep"], row["test_sweep"], None, None, row["method"], seed)
        else:
            continue
        out[key] = row
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_root", type=Path, help="Hydra run or multirun directory")
    parser.add_argument("results_jsonl", type=Path, help="bench results.jsonl to compare against")
    parser.add_argument("--all-columns", action="store_true", help="print every compared column, not only PSNR/SSIM")
    parser.add_argument("--learned-tol", type=float, default=0.3, help="dB tolerance for learned methods (SSIM: /100)")
    args = parser.parse_args(argv)
    ours, his = our_rows(args.run_root), his_rows(args.results_jsonl)
    spread: dict[tuple, dict[str, list[float]]] = {}
    for key, row in his.items():
        if key[6] is None:
            continue
        family = spread.setdefault(key[:6], {})
        for column in LEARNED_COLUMNS:
            # A nonfinite seed (the legacy PSNR is infinite at zero error) must not widen the spread:
            # an infinite range would accept any difference for the family's other seeds.
            if row.get(column) is not None and math.isfinite(float(row[column])):
                values = family.setdefault(column, [float("inf"), float("-inf")])
                values[0], values[1] = min(values[0], float(row[column])), max(values[1], float(row[column]))
    if not ours:
        raise SystemExit(f"no metrics.json under {args.run_root}")
    matched, missing, worst = 0, [], {column: 0.0 for column, _, _ in COLUMNS}
    compared = dict.fromkeys(worst, 0)
    failures = []
    print(
        f"{'subject':<28}{'sweep':<10}{'start':>6}{'buf':>5}  {'method':<21}{'seed':>5}  "
        f"{'his dB':>8}{'ours dB':>9}{'dPSNR':>8}{'dSSIM':>9}"
    )
    for row in sorted(ours, key=lambda r: tuple(str(k) for k in r["key"])):
        key = row["key"]
        theirs = his.get(key)
        if theirs is None:
            missing.append(key)
            continue
        matched += 1
        diffs = {}
        for column, name, exact_tol in COLUMNS:
            if theirs.get(column) is None or name not in row["values"]:
                if column in {"mean_psnr_db", "mean_ssim"}:
                    failures.append((key, column, theirs.get(column), row["values"].get(name)))
                continue
            expected, actual = float(theirs[column]), float(row["values"][name])
            if not (math.isfinite(expected) and math.isfinite(actual)):
                failures.append((key, column, expected, actual))
                continue
            compared[column] += 1
            d = abs(expected - actual)
            diffs[column] = d
            worst[column] = max(worst[column], d)
            tol = exact_tol
            if key[6] is not None and column in LEARNED_COLUMNS:
                lo, hi = spread.get(key[:6], {}).get(column, [0.0, 0.0])
                tol = max(args.learned_tol if "psnr" in column else args.learned_tol / 100, hi - lo)
            if d > tol:
                failures.append((key, column, theirs[column], row["values"][name]))
        _mode, subject, sweep, start, buf, method, seed = key
        their_psnr = theirs.get("mean_psnr_db")
        their_psnr = float("nan") if their_psnr is None else their_psnr
        print(
            f"{subject:<28}{sweep:<10}{start!s:>6}{buf!s:>5}  {method:<21}{seed!s:>5}  "
            f"{their_psnr:>8.3f}{row['values'].get('withheld_psnr', float('nan')):>9.3f}"
            f"{diffs.get('mean_psnr_db', float('nan')):>8.4f}{diffs.get('mean_ssim', float('nan')):>9.5f}"
        )
        if args.all_columns:
            for column, name, _ in COLUMNS[2:]:
                if column in diffs:
                    print(
                        f"{'':<28}  {column:<26} his {theirs[column]:.5f}  ours {row['values'][name]:.5f}  "
                        f"d {diffs[column]:.6f}"
                    )
    print(
        f"\nmatched {matched} of {len(ours)} runs against {len(his)} benchmark rows; "
        f"{len(missing)} without a benchmark row"
    )
    for key in missing[:10]:
        print("  no benchmark row for", key)
    print("worst absolute difference per column:")
    for column, _, tol in COLUMNS:
        value = f"{worst[column]:.6f}" if compared[column] else "not compared"
        print(f"  {column:<26} {value}  (tolerance {tol})")
    if failures:
        print(f"\n{len(failures)} comparisons failed (missing/nonfinite values or exceeded tolerance):")
        for key, column, a, b in failures[:20]:
            print(f"  {key} {column}: his {a} ours {b}")
        return 1
    return 0 if matched else 1


if __name__ == "__main__":
    sys.exit(main())
