"""Sparse-sweep thyroid volumetry: rebuild a 3D label from every k-th frame and score it (E7).

Ported from Tanish's benchmark harness, ``bench/volumetry.py``, computation for computation so that
``scripts/segthy_volumetry.py`` writes the same ``results.jsonl`` rows and ``VOLUMETRY.md`` as
``python -m bench.volumetry`` did. The experiment, in his words: how sparse can a sweep be before the
3D reconstruction error exceeds physician variability?

1. reference thyroid volume (mL) from the full 3D label and the voxel size;
2. keep only the frames every ``gap`` mm along the sweep axis and fill in between by the nearest kept
   frame or by shape-based interpolation (Raya & Udupa 1990);
3. volume error (%) and 3D Dice of the rebuilt label against the full label of the same scan;
4. between-scan variability of the reference volume for the same lobe of the same volunteer
   (different physicians / repeats, read from the SegThy case name) as the clinical tolerance.

Arrays passed to :func:`rebuild` are indexed ``[sweep, row, col]``: the first axis is the sweep axis
(bench's ``mask[x]`` on its ``[x, y, z]`` volumes). The package :class:`~sonovision.data.types.Volume`
is ``[z, y, x]``, so :func:`volumetry_row` transposes the label volume before rebuilding along x,
the axis of the SegThy sagittal sweep.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from itertools import pairwise
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt

from sonovision.data.types import Volume

#: SegThy case name ``volunteer_physician_repeat_lobe`` (bench's ``NAME``; a prefix match like his).
CASE_NAME = re.compile(r"(\d{3})_(P\d)_(\d)_(left|right)")
FILL_MODES = ("nearest", "shape")


def signed_distance(slice_mask: np.ndarray) -> np.ndarray:
    """Distance to the outline: negative inside the structure, positive outside (in pixels)."""
    slice_mask = np.asarray(slice_mask, dtype=bool)
    return distance_transform_edt(~slice_mask) - distance_transform_edt(slice_mask)


def rebuild(mask: np.ndarray, step: int, mode: str) -> np.ndarray:
    """Keep only frames ``0, step, 2*step, ...`` of a bool stack ``[sweep, row, col]`` and fill in the rest.

    nearest: copy the closest kept frame (simple, blocky).
    shape:   shape-based interpolation (Raya & Udupa 1990): blend the two neighbouring frames'
             signed distance maps and keep where the blend is negative. The outline morphs
             smoothly from one frame to the next instead of jumping.

    The sweep's last frame is always acquired, so it is kept even when it is not a multiple of
    ``step``. Where one neighbour of a segment is empty there is no outline to morph, so that
    segment falls back to the nearest frame (as in bench).
    """
    if mode not in FILL_MODES:
        raise ValueError(f"mode must be one of {FILL_MODES}, got {mode!r}")
    if step < 1:
        raise ValueError("step must be a positive integer")
    mask = np.asarray(mask, dtype=bool)
    nx = mask.shape[0]
    kept = np.arange(0, nx, step)
    if kept[-1] != nx - 1:
        kept = np.append(kept, nx - 1)
    out = np.zeros_like(mask)
    out[kept] = mask[kept]  # a single kept frame (nx == 1) has no pair to interpolate from
    for a, b in pairwise(int(k) for k in kept):
        use_shape = mode == "shape" and bool(mask[a].any()) and bool(mask[b].any())
        if use_shape:
            da, db = signed_distance(mask[a]), signed_distance(mask[b])
        for x in range(a, b + 1):
            t = (x - a) / (b - a)
            if not use_shape:
                out[x] = mask[a] if t <= 0.5 else mask[b]
            else:
                out[x] = ((1 - t) * da + t * db) < 0
    return out


def rebuild_stack(masks: np.ndarray, step: int) -> np.ndarray:
    """Keep every ``step``-th frame of a sweep and fill the others with the nearest kept frame.

    Bench's ``segment2d.rebuild_stack``: unlike :func:`rebuild` the last frame is not forced to be
    kept and ties go to the earlier frame; the 3D test of E8 uses this variant.
    """
    kept = np.arange(0, len(masks), step)
    nearest = kept[np.abs(np.arange(len(masks))[:, None] - kept[None]).argmin(1)]
    return masks[nearest]


def dice(a: np.ndarray, b: np.ndarray) -> float:
    """Plain binary Dice of two masks; NaN when both are empty (bench's ``dice``)."""
    a, b = np.asarray(a).astype(bool), np.asarray(b).astype(bool)
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else float("nan")


def parse_case_name(case: str) -> dict[str, Any]:
    """``volunteer``, ``physician``, ``repeat`` (int) and ``lobe`` of a SegThy case name; empty if it does not match."""
    m = CASE_NAME.match(case)
    if not m:
        return {}
    return {"volunteer": m.group(1), "physician": m.group(2), "repeat": int(m.group(3)), "lobe": m.group(4)}


def volumetry_row(
    case: str, source: str, labels: Volume, gaps: Sequence[float], thyroid_label: int = 1
) -> dict[str, Any]:
    """One ``results.jsonl`` row of E7 for a scan: reference volume and every (gap, fill mode) rebuild.

    ``labels`` is the full-resolution reference label volume (``[z, y, x]``, isotropic voxels); the
    sweep axis is x. Row keys as in bench: ``case``, ``source``, ``voxel_mm``, ``reference_ml``,
    ``gaps[f"{gap:g}_{mode}"] = {volume_ml, volume_error_pct, dice}`` plus the case-name fields.
    """
    vox = float(labels.grid.spacing_xyz[0])
    if not np.allclose(labels.grid.spacing_xyz, vox):
        raise ValueError(f"volumetry expects isotropic voxels, got spacing {labels.grid.spacing_xyz}")
    mask = (np.asarray(labels.array) == thyroid_label).transpose(2, 1, 0)  # [x, y, z] as in bench
    ml = float(mask.sum() * vox**3 / 1000.0)
    row: dict[str, Any] = {"case": case, "source": source, "voxel_mm": vox, "reference_ml": ml, "gaps": {}}
    row.update(parse_case_name(case))
    for g in gaps:
        step = max(1, round(g / vox))
        for mode in FILL_MODES:
            rec = rebuild(mask, step, mode)
            rml = float(rec.sum() * vox**3 / 1000.0)
            row["gaps"][f"{g:g}_{mode}"] = {
                "volume_ml": rml,
                "volume_error_pct": 100 * (rml - ml) / ml if ml else None,
                "dice": dice(rec, mask),
            }
    return row


def between_scan_cv(rows: Sequence[dict[str, Any]]) -> list[float]:
    """Coefficient of variation (%) of the reference volume per (volunteer, lobe) with at least two scans.

    The spread between physicians and repeat scans of the same lobe is the clinical tolerance: a
    reconstruction is "good enough" when its volume error is below it.
    """
    groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in rows:
        if "volunteer" in r:
            groups[(r["volunteer"], r["lobe"])].append(r["reference_ml"])
    return [float(100 * np.std(v, ddof=1) / np.mean(v)) for v in groups.values() if len(v) >= 2 and np.mean(v) > 0]


def volumetry_report(rows: Sequence[dict[str, Any]], gaps: Sequence[float]) -> str:
    """The ``VOLUMETRY.md`` text of bench's ``summarize`` for the given rows (scans with an empty label are dropped)."""
    rows = [r for r in rows if r["reference_ml"] > 0]
    source = rows[0]["source"] if rows else "?"
    lines = [f"# E7: sparse-sweep thyroid volumetry ({len(rows)} scans, labels: {source})", ""]
    cvs = between_scan_cv(rows)
    tol = float(np.median(cvs)) if cvs else float("nan")
    if cvs:
        lines.append(
            "Between-scan variability of the same lobe (different physicians / repeats): median CV "
            f"**{tol:.1f}%** over {len(cvs)} lobes (IQR {np.percentile(cvs, 25):.1f}–{np.percentile(cvs, 75):.1f}%)."  # noqa: RUF001
        )
    else:
        lines.append("Not enough repeat scans to estimate between-scan variability.")
    lines += [
        "",
        "| Frame gap (mm) | Fill | Median abs. volume error (%) | 90th pct error (%) | Median 3D Dice | "
        "Within physician variability? |",
        "|---:|---|---:|---:|---:|---|",
    ]
    for g in gaps:
        for mode in FILL_MODES:
            k = f"{g:g}_{mode}"
            err = np.array([abs(r["gaps"][k]["volume_error_pct"]) for r in rows if k in r["gaps"]])
            dsc = np.array([r["gaps"][k]["dice"] for r in rows if k in r["gaps"]])
            if not err.size:  # nothing scored (every scan failed to load): bench would crash here
                lines.append(f"| {g:g} | {mode} | nan | nan | nan | n/a (no scans) |")
                continue
            within = "yes" if np.median(err) < tol else "no"
            ok = "n/a (no repeat scans)" if np.isnan(tol) else within
            lines.append(
                f"| {g:g} | {mode} | {np.median(err):.2f} | {np.percentile(err, 90):.2f} | "
                f"{np.median(dsc):.3f} | {ok} |"
            )
    lines += [
        "",
        "Volume error and Dice compare the rebuilt label with the full label of the SAME scan, so they isolate "
        "the effect of frame spacing. The variability column compares against between-scan spread, the "
        "clinically relevant tolerance.",
    ]
    return "\n".join(lines) + "\n"
