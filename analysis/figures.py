"""Report assets that need no plotting library: PNG montages (PIL) and CSV tables for charts.

Output folder results/figures/:
  e3_cross_sweep_<method>.png   truth | prediction | absolute error, middle r2 frame (l2 -> r2)
  e8_segmentation_<case>.png    frame | expert outline (green) | U-Net outline (red)
  e1_segthy_fov_psnr.csv        method, gap (mm), in-scan PSNR   -> line chart
  e1_segthy_label_dice.csv      gap (mm), label-transfer Dice     -> line chart
  e7_volumetry.csv              gap, fill, volume error, Dice      -> line chart + tolerance line
  e8_segmentation.csv           per-scan 2D Dice, U-Net vs Otsu    -> box plot

Usage: python -m analysis.figures
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

RES = Path("results")
OUT = RES / "figures"


def to_gray(a: np.ndarray, scale: int = 3) -> Image.Image:
    a = np.clip(a, 0, 1)
    img = Image.fromarray((a * 255).astype(np.uint8))
    return img.resize((img.width * scale, img.height * scale), Image.NEAREST)


def side_by_side(images: list[Image.Image], gap: int = 6) -> Image.Image:
    w = sum(i.width for i in images) + gap * (len(images) - 1)
    h = max(i.height for i in images)
    canvas = Image.new("RGB", (w, h), "white")
    x = 0
    for i in images:
        canvas.paste(i.convert("RGB"), (x, 0))
        x += i.width + gap
    return canvas


def outline(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(bool)
    inner = m.copy()
    inner[1:-1, 1:-1] = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
    return m & ~inner


def overlay(image: np.ndarray, masks_colors, scale: int = 3) -> Image.Image:
    rgb = np.stack([np.clip(image, 0, 1)] * 3, -1)
    for mask, color in masks_colors:
        rgb[outline(mask)] = color
    img = Image.fromarray((rgb * 255).astype(np.uint8))
    return img.resize((img.width * scale, img.height * scale), Image.NEAREST)


def write_csv(path: Path, header, rows) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print("wrote", path)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    # E3 montages: same r2 frame predicted by each method from l2
    for f in sorted((RES / "e3_l2_to_r2").glob("*_seed_*.npz")):
        if "seed_None" not in f.name and "seed_0" not in f.name:
            continue
        d = np.load(f)
        mid = len(d["truth"]) // 2
        err = np.abs(d["pred"][mid] - d["truth"][mid])
        method = f.name.replace("l2_to_r2_", "").split("_seed")[0]
        side_by_side([to_gray(d["truth"][mid]), to_gray(d["pred"][mid]), to_gray(err * 3)]).save(OUT / f"e3_cross_sweep_{method}.png")

    # E8 montages
    for f in sorted((RES / "e8_segmentation").glob("example_*.npz")):
        d = np.load(f)
        case = f.stem.replace("example_", "")
        side_by_side([
            to_gray(d["image"]),
            overlay(d["image"], [(d["truth"], (0, 1, 0))]),
            overlay(d["image"], [(d["truth"], (0, 1, 0)), (d["pred"], (1, 0, 0))]),
        ]).save(OUT / f"e8_segmentation_{case}.png")

    # E1 SegThy: in-scan PSNR and label Dice against gap size
    path = RES / "e1_segthy_all" / "results.jsonl"
    if not path.exists():
        path = RES / "e1_segthy" / "results.jsonl"
    if path.exists():
        rows = [json.loads(l) for l in path.open()]
        rows = [r for r in rows if "error" not in r]
        psnr, dist, label = defaultdict(list), defaultdict(list), defaultdict(list)
        for r in rows:
            psnr[(r["method"], r["buffer"])].append(r["fov_psnr_db"])
            dist[r["buffer"]].append(r["nearest_mm_mean"])
            if r.get("label_transfer_mean_dice") is not None and r["method"] == "idw":
                label[r["buffer"]].append(r["label_transfer_mean_dice"])
        write_csv(OUT / "e1_segthy_fov_psnr.csv", ["method", "buffer_frames", "mean_gap_mm", "fov_psnr_db"],
                  [[m, b, round(np.mean(dist[b]), 2), round(np.mean(v), 3)] for (m, b), v in sorted(psnr.items())])
        write_csv(OUT / "e1_segthy_label_dice.csv", ["buffer_frames", "mean_gap_mm", "label_transfer_dice"],
                  [[b, round(np.mean(dist[b]), 2), round(np.mean(v), 4)] for b, v in sorted(label.items())])

    # E7 volumetry
    path = RES / "e7_volumetry_network" / "results.jsonl"
    if path.exists():
        rows = [json.loads(l) for l in path.open()]
        rows = [r for r in rows if r["reference_ml"] > 0]
        keys = sorted(rows[0]["gaps"], key=lambda k: (float(k.split("_")[0]), k))
        write_csv(OUT / "e7_volumetry.csv", ["gap_mm", "fill", "median_abs_volume_error_pct", "median_dice_3d"],
                  [[k.split("_")[0], k.split("_")[1],
                    round(float(np.median([abs(r["gaps"][k]["volume_error_pct"]) for r in rows])), 3),
                    round(float(np.median([r["gaps"][k]["dice"] for r in rows])), 4)] for k in keys])

    # E8 per-scan Dice
    path = RES / "e8_segmentation" / "results.jsonl"
    if path.exists():
        rows = [json.loads(l) for l in path.open()]
        write_csv(OUT / "e8_segmentation.csv", ["case", "dice_2d_unet", "dice_2d_otsu", "volume_ml_expert"],
                  [[r["case"], round(r["dice_2d_unet"], 4), round(r["dice_2d_otsu"], 4), round(r["volume_ml_expert"], 3)] for r in rows])
    print("DONE")


if __name__ == "__main__":
    main()
