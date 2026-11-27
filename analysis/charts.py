"""Line and dot charts for the report, as SVG files. Standard library only (no matplotlib needed),
so it runs on a Mac or in the DGX container. SVGs open in any browser and show on GitHub.

Output folder results/figures/:
  chart1_simulated_psnr_vs_gap.svg   E1 simulated: image quality vs distance to nearest frame
  chart2_segthy_psnr_vs_gap.svg      E1 SegThy (32 expert scans): same, real thyroid, in-scan PSNR
  chart3_label_dice_vs_gap.svg       E1 SegThy: labels copied from the nearest frame
  chart4_volume_error_vs_gap.svg     E7: thyroid volume error vs frame spacing, with the 12% tolerance
  chart5_segmentation_dice.svg       E8: 2D Dice per scan, U-Net vs Otsu threshold

Usage: python -m analysis.charts
"""
from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT = RESULTS / "figures"

# Colours: validated categorical palette, fixed order. Text never uses series colours.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"

# One colour per method, the same in every chart. The two compounding kernels score almost the
# same, so they are shown as one line (the Gaussian kernel).
METHODS = [
    ("idw", "IDW (spatial baseline)", BLUE),
    ("compounding_gaussian", "Team compounding", ORANGE),
    ("fourier_mlp", "Fourier MLP", AQUA),
    ("hashgrid", "Hash-grid", YELLOW),
    ("gaussian_field", "Gaussian field", MAGENTA),
]

W, H = 720, 420
LEFT, RIGHT, TOP, BOTTOM = 64, 170, 64, 56  # right margin holds the end-of-line labels


def esc(text) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    raw = (hi - lo) / n
    step = min((s * 10 ** e for e in range(-3, 4) for s in (1, 2, 2.5, 5) if s * 10 ** e >= raw))
    start = int(lo // step) * step
    ticks, t = [], start
    while t <= hi + 1e-9:
        if t >= lo - 1e-9:
            ticks.append(round(t, 6))
        t += step
    return ticks


class Chart:
    """A minimal SVG line chart: one y axis, light grid, legend on top, labels at line ends."""

    def __init__(self, title: str, subtitle: str, xlabel: str, ylabel: str, xlim, ylim):
        self.title, self.subtitle, self.xlabel, self.ylabel = title, subtitle, xlabel, ylabel
        self.x0, self.x1 = xlim
        self.y0, self.y1 = ylim
        self.body: list[str] = []
        self.legend: list[tuple[str, str, str]] = []  # (label, colour, dash)
        self.end_labels: list[list] = []  # [y_px, label, colour]

    def px(self, x: float) -> float:
        return LEFT + (x - self.x0) / (self.x1 - self.x0) * (W - LEFT - RIGHT)

    def py(self, y: float) -> float:
        return H - BOTTOM - (y - self.y0) / (self.y1 - self.y0) * (H - TOP - BOTTOM)

    def line(self, xs, ys, colour, label, dash="", unit="", end_label=True):
        pts = " ".join(f"{self.px(x):.1f},{self.py(y):.1f}" for x, y in zip(xs, ys))
        self.body.append(f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="2" '
                         f'stroke-linejoin="round" stroke-linecap="round" stroke-dasharray="{dash}"/>')
        for x, y in zip(xs, ys):  # markers with a surface ring, and a hover tooltip
            self.body.append(f'<circle cx="{self.px(x):.1f}" cy="{self.py(y):.1f}" r="4.5" fill="{colour}" '
                             f'stroke="{SURFACE}" stroke-width="2"><title>{esc(label)}: {y:.2f}{unit} at '
                             f'{x:.1f} mm</title></circle>')
        self.legend.append((label, colour, dash))
        if end_label:
            self.end_labels.append([self.py(ys[-1]), label, colour])

    def hline(self, y, text):
        self.body.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{self.py(y):.1f}" y2="{self.py(y):.1f}" '
                         f'stroke="{INK2}" stroke-width="1.5" stroke-dasharray="6 4"/>')
        self.body.append(f'<text x="{LEFT + 6}" y="{self.py(y) - 6:.1f}" font-size="12" fill="{INK2}">{esc(text)}</text>')

    def svg(self) -> str:
        out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
               f'font-family="Helvetica, Arial, sans-serif">',
               f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>',
               f'<text x="{LEFT}" y="24" font-size="16" font-weight="600" fill="{INK}">{esc(self.title)}</text>',
               f'<text x="{LEFT}" y="42" font-size="12" fill="{INK2}">{esc(self.subtitle)}</text>']
        for t in nice_ticks(self.y0, self.y1):  # recessive grid and axis labels
            out.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{self.py(t):.1f}" y2="{self.py(t):.1f}" stroke="{GRID}"/>')
            out.append(f'<text x="{LEFT - 8}" y="{self.py(t) + 4:.1f}" font-size="11" fill="{INK2}" text-anchor="end">{t:g}</text>')
        for t in nice_ticks(self.x0, self.x1, 6):
            out.append(f'<text x="{self.px(t):.1f}" y="{H - BOTTOM + 18}" font-size="11" fill="{INK2}" text-anchor="middle">{t:g}</text>')
        out.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{H - BOTTOM}" y2="{H - BOTTOM}" stroke="{INK2}"/>')
        out.append(f'<text x="{(LEFT + W - RIGHT) / 2}" y="{H - 14}" font-size="12" fill="{INK2}" text-anchor="middle">{esc(self.xlabel)}</text>')
        out.append(f'<text transform="translate(16 {(TOP + H - BOTTOM) / 2}) rotate(-90)" font-size="12" fill="{INK2}" '
                   f'text-anchor="middle">{esc(self.ylabel)}</text>')
        out += self.body
        # end-of-line labels, nudged apart so they never overlap
        labels = sorted(self.end_labels)
        for i in range(1, len(labels)):
            labels[i][0] = max(labels[i][0], labels[i - 1][0] + 15)
        for y, label, colour in labels:
            out.append(f'<rect x="{W - RIGHT + 8}" y="{y - 5:.1f}" width="10" height="10" rx="2" fill="{colour}"/>')
            out.append(f'<text x="{W - RIGHT + 24}" y="{y + 4:.1f}" font-size="12" fill="{INK}">{esc(label)}</text>')
        if len(self.legend) >= 2 and not self.end_labels:  # legend row (only when lines are not labelled)
            x = LEFT
            for label, colour, dash in self.legend:
                out.append(f'<line x1="{x}" x2="{x + 18}" y1="54" y2="54" stroke="{colour}" stroke-width="2" stroke-dasharray="{dash}"/>')
                out.append(f'<text x="{x + 24}" y="58" font-size="12" fill="{INK}">{esc(label)}</text>')
                x += 34 + 7 * len(label)
        out.append("</svg>")
        return "\n".join(out)

    def save(self, name: str) -> None:
        (OUT / name).write_text(self.svg())
        print("wrote", OUT / name)


def chart1_simulated() -> None:
    """E1 on simulated l2: mean PSNR per method and buffer, x = mean distance to nearest frame."""
    psnr, gap = defaultdict(list), defaultdict(list)
    for line in open(RESULTS / "e1_benchmark" / "results.jsonl"):
        r = json.loads(line)
        if "error" in r:
            continue
        psnr[(r["method"], r["buffer"])].append(r["mean_psnr_db"])
        gap[r["buffer"]].append(r["nearest_mm_mean"])
    buffers = sorted(gap)
    xs = [statistics.mean(gap[b]) for b in buffers]
    c = Chart("Simulated sweep: image quality at withheld frames",
              "E1, UltraNeRF-Studio l2, mean of 5 test blocks x 3 seeds. Higher is better.",
              "Mean distance from a withheld pixel to the nearest training pixel (mm)", "PSNR (dB)",
              (0, 12), (12, 34))
    for key, label, colour in METHODS:
        c.line(xs, [statistics.mean(psnr[(key, b)]) for b in buffers], colour, label, unit=" dB")
    c.save("chart1_simulated_psnr_vs_gap.svg")


def chart2_segthy() -> None:
    rows = list(csv.DictReader(open(OUT / "e1_segthy_fov_psnr.csv")))
    c = Chart("Real thyroid (SegThy): image quality at withheld frames",
              "E1, 32 expert-labelled scans, PSNR inside the scanned area only. Higher is better.",
              "Mean distance to the nearest training frame (mm)", "In-scan PSNR (dB)", (0, 12), (12, 26))
    for key, label, colour in METHODS:
        mine = sorted((float(r["mean_gap_mm"]), float(r["fov_psnr_db"])) for r in rows if r["method"] == key)
        c.line([m[0] for m in mine], [m[1] for m in mine], colour, label, unit=" dB")
    c.save("chart2_segthy_psnr_vs_gap.svg")


def chart3_labels() -> None:
    rows = list(csv.DictReader(open(OUT / "e1_segthy_label_dice.csv")))
    c = Chart("Real thyroid: anatomy labels copied from the nearest frame",
              "E1 SegThy, mean Dice over thyroid, carotid and jugular. 1 = perfect overlap.",
              "Mean distance to the nearest training frame (mm)", "Dice", (0, 12), (0, 1))
    c.line([float(r["mean_gap_mm"]) for r in rows], [float(r["label_transfer_dice"]) for r in rows],
           BLUE, "Nearest-frame labels", end_label=False)
    c.save("chart3_label_dice_vs_gap.svg")


def chart4_volume() -> None:
    rows = list(csv.DictReader(open(OUT / "e7_volumetry.csv")))
    c = Chart("Thyroid volume error when frames are spaced further apart",
              "E7, 501 scans (network labels). Median absolute error. Lower is better.",
              "Spacing between kept frames (mm)", "Volume error (%)", (0, 13), (0, 32))
    c.hline(12.0, "Physician-to-physician variation (median 12%)")
    for key, label, colour, dash in [("nearest", "Nearest-frame fill", BLUE, ""),
                                     ("shape", "Shape blending", ORANGE, "6 4")]:
        mine = sorted((float(r["gap_mm"]), float(r["median_abs_volume_error_pct"])) for r in rows if r["fill"] == key)
        c.line([m[0] for m in mine], [m[1] for m in mine], colour, label, dash=dash, unit="%")
    c.save("chart4_volume_error_vs_gap.svg")


def chart5_segmentation() -> None:
    """Dot plot: one dot per test scan, U-Net vs Otsu, with the median as a bar."""
    rows = list(csv.DictReader(open(OUT / "e8_segmentation.csv")))
    groups = [("2D U-Net", [float(r["dice_2d_unet"]) for r in rows], BLUE),
              ("Otsu threshold", [float(r["dice_2d_otsu"]) for r in rows], ORANGE)]
    w, h, left = 720, 260, 150
    px = lambda v: left + v * (w - left - 40)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="Helvetica, Arial, sans-serif">',
           f'<rect width="{w}" height="{h}" fill="{SURFACE}"/>',
           f'<text x="24" y="24" font-size="16" font-weight="600" fill="{INK}">Segmenting the thyroid from the images (E8)</text>',
           f'<text x="24" y="42" font-size="12" fill="{INK2}">2D Dice vs expert labels, one dot per test scan ({len(rows)} scans, volunteers unseen in training). Bar = median.</text>']
    for t in [0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        out.append(f'<line x1="{px(t):.1f}" x2="{px(t):.1f}" y1="64" y2="{h - 44}" stroke="{GRID}"/>')
        out.append(f'<text x="{px(t):.1f}" y="{h - 26}" font-size="11" fill="{INK2}" text-anchor="middle">{t:g}</text>')
    out.append(f'<text x="{(left + w - 40) / 2}" y="{h - 8}" font-size="12" fill="{INK2}" text-anchor="middle">Dice (1 = perfect overlap)</text>')
    for i, (label, vals, colour) in enumerate(groups):
        y = 100 + i * 70
        med = statistics.median(vals)
        out.append(f'<text x="{left - 14}" y="{y + 4}" font-size="13" fill="{INK}" text-anchor="end">{esc(label)}</text>')
        for j, v in enumerate(sorted(vals)):
            jitter = (j % 5 - 2) * 4
            out.append(f'<circle cx="{px(v):.1f}" cy="{y + jitter}" r="4.5" fill="{colour}" fill-opacity="0.85" '
                       f'stroke="{SURFACE}" stroke-width="1.5"><title>{esc(label)}: {v:.3f}</title></circle>')
        out.append(f'<line x1="{px(med):.1f}" x2="{px(med):.1f}" y1="{y - 18}" y2="{y + 18}" stroke="{INK}" stroke-width="2.5"/>')
        out.append(f'<text x="{px(med):.1f}" y="{y - 24}" font-size="12" fill="{INK}" text-anchor="middle">median {med:.2f}</text>')
    out.append("</svg>")
    (OUT / "chart5_segmentation_dice.svg").write_text("\n".join(out))
    print("wrote", OUT / "chart5_segmentation_dice.svg")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    chart1_simulated()
    chart2_segthy()
    chart3_labels()
    chart4_volume()
    chart5_segmentation()
