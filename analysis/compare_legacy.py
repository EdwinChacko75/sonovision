"""E0 check: do the new harness numbers match the Nov 5 coverage study?

Usage: python -m analysis.compare_legacy results/e0_reproduce/results.jsonl legacy_coverage_results.json
"""
from __future__ import annotations

import json
import sys

LEGACY_KEY = {"idw": "spatial_idw", "fourier_mlp": "coordinate_mlp"}


def main(new_path: str, legacy_path: str) -> None:
    legacy = json.load(open(legacy_path))["results"]
    rows = [json.loads(line) for line in open(new_path)]
    print(f"{'run':<22}{'method':<13}{'legacy dB':>10}{'new dB':>10}{'diff':>9}{'legacy SSIM':>13}{'new SSIM':>10}")
    worst = {}
    for r in rows:
        # Deterministic methods (idw) are stored once with seed None; legacy repeated them per seed.
        name = f"buffer_{r['buffer']}_seed_{r['seed'] if r['seed'] is not None else 0}"
        old = legacy[name][LEGACY_KEY[r["method"]]]
        diff = r["mean_psnr_db"] - old["mean_psnr_db"]
        worst[r["method"]] = max(worst.get(r["method"], 0.0), abs(diff))
        print(f"{name:<22}{r['method']:<13}{old['mean_psnr_db']:>10.4f}{r['mean_psnr_db']:>10.4f}{diff:>+9.4f}"
              f"{old['mean_ssim']:>13.4f}{r['mean_ssim']:>10.4f}")
    print()
    for method, w in worst.items():
        tol = 1e-6 if method == "idw" else 0.1
        status = "PASS" if w <= tol else "FAIL"
        print(f"{method}: max |diff| = {w:.6f} dB (tolerance {tol}) -> {status}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
