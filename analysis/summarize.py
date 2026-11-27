"""Turn results.jsonl files into markdown tables (numpy only, so it runs in the DGX container).

E1: PSNR / SSIM per method x buffer, averaged over seeds within each test block, then a 95%
bootstrap CI that resamples TEST BLOCKS (the independent unit), not frames.
E3: one row per method for each cross-sweep direction, with the oracle-gain numbers.

Usage: python -m analysis.summarize results/e1_benchmark results/e3_l2_to_r2 results/e3_r2_to_l2 > results/SUMMARY.md
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(folder: str) -> list[dict]:
    path = Path(folder) / "results.jsonl"
    return [json.loads(line) for line in path.open()] if path.exists() else []


def boot_ci(values: np.ndarray, n: int = 5000, seed: int = 0) -> tuple[float, float]:
    if len(values) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n, len(values)), replace=True).mean(1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def summarize_within(rows: list[dict]) -> str:
    ok = [r for r in rows if "error" not in r]
    failed = [r for r in rows if "error" in r]
    # method -> buffer -> test_start -> [psnr over seeds]
    psnr = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    ssim = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    dist = defaultdict(lambda: defaultdict(list))
    secs = defaultdict(list)
    fov = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    label = defaultdict(dict)
    for r in ok:
        block = (r.get("case"), r["test_start"])  # independent unit: one test block of one scan
        psnr[r["method"]][r["buffer"]][block].append(r["mean_psnr_db"])
        ssim[r["method"]][r["buffer"]][block].append(r["mean_ssim"])
        if "fov_psnr_db" in r:
            fov[r["method"]][r["buffer"]][block].append(r["fov_psnr_db"])
        if r.get("label_transfer_mean_dice") is not None:
            label[r["buffer"]][block] = r["label_transfer_mean_dice"]
        dist[r["buffer"]][block].append(r["nearest_mm_mean"])
        secs[r["method"]].append(r.get("fit_seconds", float("nan")))

    buffers = sorted({r["buffer"] for r in ok})
    lines = ["## E1: within-sweep coverage benchmark", "",
             "PSNR (dB), mean over test blocks of the seed-averaged value, with 95% bootstrap CI over test blocks.", ""]
    header = "| Method | " + " | ".join(f"buffer {b} ({np.mean([np.mean(v) for v in dist[b].values()]):.1f} mm)" for b in buffers) + " | mean fit time (s) |"
    lines += [header, "|---|" + "---:|" * (len(buffers) + 1)]
    for m in psnr:
        cells = []
        for b in buffers:
            per_block = np.array([np.mean(v) for v in psnr[m][b].values()])
            lo, hi = boot_ci(per_block)
            cells.append(f"{per_block.mean():.2f} [{lo:.2f}, {hi:.2f}]" if len(per_block) else "–")
        lines.append(f"| {m} | " + " | ".join(cells) + f" | {np.nanmean(secs[m]):.1f} |")
    lines += ["", "SSIM, same aggregation:", "", header.replace(" mean fit time (s) |", ""),
              "|---|" + "---:|" * len(buffers)]
    for m in ssim:
        cells = []
        for b in buffers:
            per_block = np.array([np.mean(v) for v in ssim[m][b].values()])
            cells.append(f"{per_block.mean():.3f}" if len(per_block) else "–")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    if any(fov.values()):
        lines += ["", "PSNR inside the scanned field of view only (dB), 95% bootstrap CI over test blocks:", "",
                  header.replace(" mean fit time (s) |", ""), "|---|" + "---:|" * len(buffers)]
        for m in fov:
            cells = []
            for b in buffers:
                per_block = np.array([np.mean(v) for v in fov[m][b].values()])
                lo, hi = boot_ci(per_block)
                cells.append(f"{per_block.mean():.2f} [{lo:.2f}, {hi:.2f}]" if len(per_block) else "–")
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
    if label:
        lines += ["", "Label transfer at withheld frames (expert labels on training frames, mean Dice over classes):", "",
                  "| | " + " | ".join(f"buffer {b}" for b in buffers) + " |", "|---|" + "---:|" * len(buffers),
                  "| nearest-label Dice | " + " | ".join(
                      f"{np.mean(list(label[b].values())):.3f}" if label[b] else "–" for b in buffers) + " |"]
    n_blocks = len({(r.get("case"), r["test_start"]) for r in ok})
    lines += ["", f"Test blocks: {n_blocks}. Rows: {len(ok)} ok, {len(failed)} failed."]
    for r in failed[:10]:
        lines.append(f"- FAILED {r['method']} start {r['test_start']} buffer {r['buffer']} seed {r['seed']}: {r['error'][:200]}")
    return "\n".join(lines)


def summarize_cross(rows: list[dict]) -> str:
    ok = [r for r in rows if "error" not in r]
    if not ok:
        return "\n".join(f"- FAILED {r['method']}: {r['error'][:200]}" for r in rows)
    t = f"{ok[0]['train_sweep']} → {ok[0]['test_sweep']}"
    lines = [f"## E3: cross-sweep, fit on all of {t}", "",
             f"Mean nearest training sample: {ok[0]['nearest_mm_mean']:.2f} mm (p95 {ok[0]['nearest_mm_p95']:.2f} mm).", "",
             "| Method | PSNR (dB) | SSIM | PSNR after oracle gain | SSIM after oracle gain | fit time (s) |",
             "|---|---:|---:|---:|---:|---:|"]
    by = defaultdict(list)
    for r in ok:
        by[r["method"]].append(r)
    for m, rs in by.items():
        f = lambda k: np.mean([r[k] for r in rs])
        lines.append(f"| {m} | {f('mean_psnr_db'):.2f} | {f('mean_ssim'):.3f} | {f('oracle_gain_psnr_db'):.2f} | "
                     f"{f('oracle_gain_ssim'):.3f} | {f('fit_seconds'):.1f} |")
    for r in rows:
        if "error" in r:
            lines.append(f"- FAILED {r['method']} seed {r['seed']}: {r['error'][:200]}")
    return "\n".join(lines)


def main(folders: list[str]) -> None:
    parts = []
    for folder in folders:
        rows = load(folder)
        if not rows:
            parts.append(f"## {folder}\n\nNo results yet.")
        elif rows[0].get("mode") == "cross":
            parts.append(summarize_cross(rows))
        else:
            parts.append(summarize_within(rows))
    print("\n\n".join(parts))


if __name__ == "__main__":
    main(sys.argv[1:])
