"""Dataset screening: run the same checks on every candidate and say which proposal goals each
dataset can actually measure.

Checks per subject (all in the team pixel convention, world mm):
  inventory    frames, sweeps, frame size, pixel spacing, label classes
  poses        rigidity error, median frame step (mm), number of distinct beam directions
  coverage     fraction of the enclosing 1 mm grid that compounding observes
  recon        withhold a contiguous 10% block of the first sweep: IDW and team compounding PSNR/SSIM
  O2 (labels)  if frame masks exist: nearest-label transfer to the withheld frames, mean Dice
  O1 (3D)      if a 3D reference label volume exists: labels compounded into 3D vs reference, Dice

Usage (DGX container):
  python -m bench.screen --candidates all --out results/screening
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from bench.candidates import ADAPTERS, CARDS
from bench.metrics import image_metrics


def world_points(sweep, idx):
    from sonovision.geometry.transforms import frame_pixel_centers_world

    return np.stack([frame_pixel_centers_world(sweep.poses[i], sweep.frame_shape_hw, sweep.spacing_rc) for i in idx])


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else float("nan")


def direction_count(poses: np.ndarray, tol_deg: float = 10.0) -> int:
    """How many distinct beam directions (clusters of the beam axis within tol_deg)."""
    beams = poses[:, :3, 1] / np.linalg.norm(poses[:, :3, 1], axis=1, keepdims=True)
    centres: list[np.ndarray] = []
    for b in beams:
        if not any(np.degrees(np.arccos(np.clip(abs(b @ c), -1, 1))) < tol_deg for c in centres):
            centres.append(b)
    return len(centres)


def screen_subject(sub) -> dict:
    from bench.methods.idw import predict as idw_predict
    from sonovision.recon.compounding import CompoundingReconstructor

    sw = sub.sweep
    n = len(sw)
    sweep_ids = np.array(sw.sweep_ids)
    first = np.flatnonzero(sweep_ids == sweep_ids[0])
    k = max(2, len(first) // 10)
    start = first[len(first) // 2 - k // 2]
    test = np.arange(start, start + k)
    train = np.setdiff1d(np.arange(n), test)

    rot = sw.poses[:, :3, :3]
    steps = [np.linalg.norm(sw.poses[i + 1, :3, 3] - sw.poses[i, :3, 3]) for i in first[:-1]]
    row = {
        "subject": sub.name, "frames": n, "sweeps": len(set(sw.sweep_ids)),
        "frame_hw": list(sw.frame_shape_hw), "spacing_rc_mm": [round(s, 4) for s in sw.spacing_rc],
        "label_classes": sw.labels or {}, "has_frame_masks": sw.masks is not None,
        "has_3d_reference": sub.reference_labels is not None,
        "max_rigidity_error": float(np.abs(np.einsum("nij,nik->njk", rot, rot) - np.eye(3)).max()),
        "median_frame_step_mm": float(np.median(steps)) if steps else float("nan"),
        "beam_directions": direction_count(sw.poses),
        "test_frames": test.tolist(),
    }

    # Reconstruction: IDW on points, team compounding on a grid.
    tr_xyz = world_points(sw, train).reshape(-1, 3)
    te_xyz = world_points(sw, test).reshape(-1, 3)
    truth = sw.images[test]
    pred, nearest = idw_predict(tr_xyz, sw.images[train].ravel(), te_xyz)
    row["nearest_mm_mean"] = float(nearest.mean())
    m = image_metrics(pred.reshape(truth.shape).astype(np.float32), truth)
    row["idw_psnr_db"], row["idw_ssim"] = m["mean_psnr_db"], m["mean_ssim"]

    t0 = time.perf_counter()
    result = CompoundingReconstructor(method="gaussian").fit(sw.subset(train))
    row["compounding_seconds"] = time.perf_counter() - t0
    row["grid_coverage_fraction"] = result.extras["coverage_fraction"]
    comp = np.stack([result.render_plane(sw.poses[i], sw.frame_shape_hw, sw.spacing_rc) for i in test]).astype(np.float32)
    m = image_metrics(comp, truth)
    row["compounding_psnr_db"], row["compounding_ssim"] = m["mean_psnr_db"], m["mean_ssim"]

    # O2: label consistency at withheld planes (needs frame masks).
    if sw.masks is not None:
        tree = cKDTree(tr_xyz)
        _, ix = tree.query(te_xyz, k=1, workers=4)
        lab_pred = sw.masks[train].ravel()[ix].reshape(sw.masks[test].shape)
        classes = [c for c in np.unique(sw.masks) if c != 0]
        per = {int(c): dice(lab_pred == c, sw.masks[test] == c) for c in classes}
        row["o2_dice_per_class"] = per
        row["o2_mean_dice"] = float(np.nanmean(list(per.values()))) if per else float("nan")

    # O1: compound labels into 3D and compare with the reference volume (needs both).
    if sw.masks is not None and sub.reference_labels is not None:
        ref = sub.reference_labels
        zz, yy, xx = np.meshgrid(*[np.arange(s) for s in ref.grid.shape_zyx], indexing="ij")
        ijk = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], 1).astype(np.float64)
        vox_xyz = ref.grid.index_to_world(ijk)
        all_xyz = world_points(sw, np.arange(n)).reshape(-1, 3)
        d, ix = cKDTree(all_xyz).query(vox_xyz, k=1, workers=4)
        supported = d <= 2.0  # only judge voxels within 2 mm of an observed pixel
        lab3d = sw.masks.ravel()[ix]
        ref_flat = np.asarray(ref.array).ravel()
        per = {int(c): dice((lab3d == c) & supported, (ref_flat == c) & supported)
               for c in np.unique(ref_flat) if c != 0}
        row["o1_dice_per_class_supported"] = per
        row["o1_mean_dice_supported"] = float(np.nanmean(list(per.values())))
        row["o1_supported_fraction"] = float(supported.mean())
    return row


def verdict(card, rows) -> dict:
    """Good-enough rules, decided BEFORE seeing results:

    PRIMARY    real data, academic-use license, loads with poses, frame labels (O2/O3 measurable),
               poses near-rigid (error < 0.02), baseline reconstruction sane (IDW PSNR > 20 dB).
    SECONDARY  simulated ultrasound with poses and more than one beam direction:
               image agreement and cross-sweep tests only.
    SOFTWARE   synthetic generator: checks code, never reported as anatomy.
    PENDING    not downloaded yet: card facts only.
    REJECT     loads but fails a PRIMARY/SECONDARY rule, or license forbids our use.
    """
    ok = [r for r in rows if "error" not in r]
    has_masks = any(r.get("has_frame_masks") for r in ok)
    has_3d = any(r.get("has_3d_reference") for r in ok)
    real = card.real_or_simulated.startswith("real")
    multi = any(r.get("beam_directions", 1) > 1 for r in ok)
    rigid = all(r.get("max_rigidity_error", 1) < 0.02 for r in ok) if ok else False
    sane = all(r.get("idw_psnr_db", 0) > 20 for r in ok) if ok else False
    license_ok = not any(w in card.license.lower() for w in ("no academic", "forbid"))
    reasons = []
    if not ok:
        tier = "PENDING"
    elif card.real_or_simulated.startswith("synthetic"):
        tier = "SOFTWARE"
    elif real and has_masks and rigid and sane and license_ok:
        tier = "PRIMARY"
    elif not real and multi and rigid and sane:
        tier = "SECONDARY"
    else:
        tier = "REJECT"
        reasons = [n for n, good in (("no frame labels", has_masks), ("poses not rigid", rigid),
                                     ("baseline PSNR <= 20 dB", sane), ("single beam direction", multi),
                                     ("license", license_ok)) if not good]
    return {
        "tier": tier, "reasons": reasons, "loaded": bool(ok),
        "can_measure_O1_anatomy": has_3d,
        "can_measure_O2_input_consistency": has_masks,
        "can_measure_O3_labels": has_masks,
        "can_measure_image_agreement": bool(ok),
        "multi_direction": multi, "real_data": real,
    }


def render_markdown(results: dict) -> str:
    lines = ["# Dataset screening", "",
             "| Candidate | Verdict | Real | O1 anatomy | O2/O3 labels | Multi-direction | IDW PSNR | Compounding PSNR | O2 Dice | O1 Dice | License | Size |",
             "|---|---|---|---|---|---|---:|---:|---:|---:|---|---|"]
    yes = lambda b: "yes" if b else "no"
    for name, res in results.items():
        c, v, rows = res["card"], res["verdict"], [r for r in res["subjects"] if "error" not in r]
        avg = lambda k: f"{np.nanmean([r[k] for r in rows if k in r]):.2f}" if any(k in r for r in rows) else "–"
        tier = v["tier"] + (f" ({', '.join(v['reasons'])})" if v["reasons"] else "")
        lines.append(f"| {name} | {tier} | {yes(v['real_data'])} | {yes(v['can_measure_O1_anatomy'])} | "
                     f"{yes(v['can_measure_O2_input_consistency'])} | {yes(v['multi_direction'])} | {avg('idw_psnr_db')} | "
                     f"{avg('compounding_psnr_db')} | {avg('o2_mean_dice')} | {avg('o1_mean_dice_supported')} | "
                     f"{c['license']} | {c['approx_size']} |")
    lines += ["", "Not loaded = not downloaded yet; the card facts come from the dataset pages.", ""]
    for name, res in results.items():
        for r in res["subjects"]:
            if "error" in r:
                lines.append(f"- {name}: {r['error'].splitlines()[0][:220]}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="all")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    names = list(ADAPTERS) if args.candidates == "all" else args.candidates.split(",")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in names:
        print(f"== {name}", flush=True)
        rows = []
        try:
            subjects = ADAPTERS[name]()
            for sub in subjects:
                try:
                    r = screen_subject(sub)
                    print(json.dumps({k: v for k, v in r.items() if not isinstance(v, (list, dict))}), flush=True)
                    rows.append(r)
                except Exception:
                    rows.append({"subject": sub.name, "error": traceback.format_exc()})
                    print(rows[-1]["error"], flush=True)
        except Exception as exc:
            rows.append({"error": f"{type(exc).__name__}: {exc}"})
            print(rows[-1]["error"], flush=True)
        card = CARDS[name]
        results[name] = {"card": card.__dict__, "subjects": rows, "verdict": verdict(card, rows)}
    (out / "screening.json").write_text(json.dumps(results, indent=2, default=str))
    (out / "SCREENING.md").write_text(render_markdown(results))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
