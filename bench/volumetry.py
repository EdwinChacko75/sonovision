"""E7: how sparse can a sweep be before 3D reconstruction error exceeds physician variability?

For every SegThy scan:
  1. reference thyroid volume (mL) from the full 3D label
  2. keep only sagittal frames every `gap` mm, rebuild the 3D label between them by
     (a) nearest frame, (b) linear blending of the two neighbouring masks (threshold 0.5)
  3. record volume error (%) and 3D Dice against the full label

Then, from the file names (volunteer_physician_repeat_lobe), measure how much the reference
volume itself varies between physicians and repeat scans of the same lobe. That spread is the
clinical tolerance: a reconstruction is "good enough" when its error is below it.

Labels: source=network uses the authors' QuickNAT thyroid labels (505 scans, all volunteers);
source=expert uses the 32 hand-labelled scans. Say which in the report.

Usage: python -m bench.volumetry --source network --gaps 1,2,4,6,8,12 --out results/e7_volumetry
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from bench.segthy import list_cases, load_volumes

NAME = re.compile(r"(\d{3})_(P\d)_(\d)_(left|right)")


def signed_distance(slice_mask: np.ndarray) -> np.ndarray:
    """Distance to the outline: negative inside the thyroid, positive outside (in pixels)."""
    from scipy.ndimage import distance_transform_edt

    return distance_transform_edt(~slice_mask) - distance_transform_edt(slice_mask)


def rebuild(mask: np.ndarray, step: int, mode: str) -> np.ndarray:
    """mask [x, y, z] bool. Keep only frames x = 0, step, 2*step, ... and fill in the rest.

    nearest: copy the closest kept frame (simple, blocky).
    shape:   shape-based interpolation (Raya & Udupa 1990): blend the two neighbouring frames'
             signed distance maps and keep where the blend is negative. The outline morphs
             smoothly from one frame to the next instead of jumping.
    """
    nx = mask.shape[0]
    kept = np.arange(0, nx, step)
    if kept[-1] != nx - 1:
        kept = np.append(kept, nx - 1)  # the sweep's last frame is always acquired
    out = np.zeros_like(mask)
    for a, b in zip(kept[:-1], kept[1:]):
        # At the ends of the thyroid one neighbour is empty and there is no outline to morph,
        # so that segment falls back to the nearest frame.
        use_shape = mode == "shape" and mask[a].any() and mask[b].any()
        if use_shape:
            da, db = signed_distance(mask[a]), signed_distance(mask[b])
        for x in range(a, b + 1):
            t = (x - a) / (b - a)
            if not use_shape:
                out[x] = mask[a] if t <= 0.5 else mask[b]
            else:
                out[x] = ((1 - t) * da + t * db) < 0
    return out


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="network", choices=["network", "expert"])
    ap.add_argument("--gaps", default="1,2,4,6,8,12", help="frame spacing in mm")
    ap.add_argument("--downsample", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "results.jsonl"
    done = {json.loads(l)["case"] for l in rows_path.open()} if rows_path.exists() else set()
    cases = list_cases(args.source)
    if args.limit:
        cases = cases[: args.limit]
    gaps = [float(g) for g in args.gaps.split(",")]

    with rows_path.open("a") as rows:
        for i, case in enumerate(cases):
            if case in done:
                continue
            try:
                _, lab, vox = load_volumes(case, args.source, args.downsample)
            except Exception as exc:
                print(f"{case}: FAILED {exc!r}", flush=True)
                continue
            mask = lab == 1
            ml = float(mask.sum() * vox**3 / 1000.0)
            row = {"case": case, "source": args.source, "voxel_mm": vox, "reference_ml": ml, "gaps": {}}
            m = NAME.match(case)
            if m:
                row.update(volunteer=m.group(1), physician=m.group(2), repeat=int(m.group(3)), lobe=m.group(4))
            for g in gaps:
                step = max(1, int(round(g / vox)))
                for mode in ("nearest", "shape"):
                    rec = rebuild(mask, step, mode)
                    rml = float(rec.sum() * vox**3 / 1000.0)
                    row["gaps"][f"{g:g}_{mode}"] = {
                        "volume_ml": rml, "volume_error_pct": 100 * (rml - ml) / ml if ml else None,
                        "dice": dice(rec, mask),
                    }
            rows.write(json.dumps(row) + "\n")
            rows.flush()
            print(f"[{i + 1}/{len(cases)}] {case}: {ml:.2f} mL", flush=True)

    summarize(rows_path, gaps, out / "VOLUMETRY.md")
    print("DONE", flush=True)


def summarize(rows_path: Path, gaps, md_path: Path) -> None:
    rows = [json.loads(l) for l in rows_path.open()]
    rows = [r for r in rows if r["reference_ml"] > 0]
    lines = [f"# E7: sparse-sweep thyroid volumetry ({len(rows)} scans, labels: {rows[0]['source'] if rows else '?'})", ""]

    # Physician/repeat variability of the reference volume for the same lobe of the same volunteer.
    groups = defaultdict(list)
    for r in rows:
        if "volunteer" in r:
            groups[(r["volunteer"], r["lobe"])].append(r["reference_ml"])
    cvs = [100 * np.std(v, ddof=1) / np.mean(v) for v in groups.values() if len(v) >= 2 and np.mean(v) > 0]
    tol = float(np.median(cvs)) if cvs else float("nan")
    lines += [f"Between-scan variability of the same lobe (different physicians / repeats): median CV "
              f"**{tol:.1f}%** over {len(cvs)} lobes (IQR {np.percentile(cvs, 25):.1f}–{np.percentile(cvs, 75):.1f}%)." if cvs else
              "Not enough repeat scans to estimate between-scan variability.", ""]

    lines += ["| Frame gap (mm) | Fill | Median abs. volume error (%) | 90th pct error (%) | Median 3D Dice | Within physician variability? |",
              "|---:|---|---:|---:|---:|---|"]
    for g in gaps:
        for mode in ("nearest", "shape"):
            k = f"{g:g}_{mode}"
            err = np.array([abs(r["gaps"][k]["volume_error_pct"]) for r in rows if k in r["gaps"]])
            dsc = np.array([r["gaps"][k]["dice"] for r in rows if k in r["gaps"]])
            if np.isnan(tol):
                ok = "n/a (no repeat scans)"
            else:
                ok = "yes" if np.median(err) < tol else "no"
            lines.append(f"| {g:g} | {mode} | {np.median(err):.2f} | {np.percentile(err, 90):.2f} | {np.median(dsc):.3f} | {ok} |")
    lines += ["", "Volume error and Dice compare the rebuilt label with the full label of the SAME scan, so they isolate "
              "the effect of frame spacing. The variability column compares against between-scan spread, the "
              "clinically relevant tolerance."]
    md_path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
