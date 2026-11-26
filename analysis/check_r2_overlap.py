"""E0 check: does sweep r2 image the same region as l2 from another direction?

If r2's pixels lie close to l2's pixels in world space, we can fit on l2 and test on r2
(a novel-sweep test, experiment E3). If they are far apart, E3 is not possible with this data.

Usage: python -m analysis.check_r2_overlap /data/UltraNeRF-Studio results/e0_r2_overlap
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from bench.data import load_sweep, pose_audit
from bench.metrics import image_metrics
from bench.methods import idw


def summarize(s):
    r = s.poses[:, :3, :3]
    return {
        "frames": int(s.n_frames),
        "working_shape": list(s.images.shape),
        "pose_audit": pose_audit(s.poses),
        "mean_lateral_axis": r[:, :, 0].mean(0).round(3).tolist(),
        "mean_depth_axis": r[:, :, 1].mean(0).round(3).tolist(),
        "mean_sweep_normal": r[:, :, 2].mean(0).round(3).tolist(),
        "pixel_bbox_min_mm": s.world.reshape(-1, 3).min(0).round(1).tolist(),
        "pixel_bbox_max_mm": s.world.reshape(-1, 3).max(0).round(1).tolist(),
        "mean_intensity": float(s.images.mean()),
    }


def main(root: str, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    l2, r2 = load_sweep(root, "l2"), load_sweep(root, "r2")
    report = {"l2": summarize(l2), "r2": summarize(r2)}

    # Angle between the two sweeps' imaging planes.
    n_l, n_r = np.array(report["l2"]["mean_sweep_normal"]), np.array(report["r2"]["mean_sweep_normal"])
    cos = abs(n_l @ n_r) / (np.linalg.norm(n_l) * np.linalg.norm(n_r))
    report["angle_between_sweep_normals_deg"] = float(np.degrees(np.arccos(np.clip(cos, -1, 1))))

    # Every r2 pixel: distance to the nearest l2 pixel, and IDW prediction from all of l2.
    pred, nearest = idw.predict(l2.world.reshape(-1, 3), l2.images.ravel(), r2.world.reshape(-1, 3))
    pred = pred.reshape(r2.images.shape)
    near = nearest.reshape(r2.images.shape[0], -1)
    report["r2_to_l2_nearest_mm"] = {
        "mean": float(nearest.mean()), "median": float(np.median(nearest)),
        "p95": float(np.quantile(nearest, 0.95)),
        "fraction_within_2mm": float((nearest < 2).mean()), "fraction_within_5mm": float((nearest < 5).mean()),
        "per_frame_mean": near.mean(1).round(2).tolist(),
    }
    m = image_metrics(pred, r2.images)
    report["idw_from_l2_on_r2"] = {k: m[k] for k in ("mean_psnr_db", "std_psnr_db", "mean_ssim")}

    # Reference point: a mean-intensity guess, so the PSNR above has something to compare with.
    flat = np.full_like(r2.images, l2.images.mean())
    report["constant_mean_baseline_on_r2"] = {k: v for k, v in image_metrics(flat, r2.images).items() if k in ("mean_psnr_db", "mean_ssim")}

    np.savez_compressed(out / "r2_from_l2_idw.npz", pred=pred, truth=r2.images, nearest_mm=nearest.reshape(r2.images.shape))
    (out / "r2_overlap.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k not in ("l2", "r2")}, indent=2))
    print("l2 bbox", report["l2"]["pixel_bbox_min_mm"], report["l2"]["pixel_bbox_max_mm"])
    print("r2 bbox", report["r2"]["pixel_bbox_min_mm"], report["r2"]["pixel_bbox_max_mm"])


if __name__ == "__main__":
    main(*sys.argv[1:3])
