"""Figure: reconstruction accuracy per method on the TRUSTED test split, plus one withheld plane per method.

Row 1: withheld-plane PSNR and SSIM per kidney (dots) with the mean (diamond) per method, and the
UltraGauss wall-clock curve against the compounding mean (the first method's when no label starts
with "compounding"; the line is labelled with the method it shows). Row 2: one withheld frame of one kidney as
measured and as each method rendered it, with absolute-error maps on a shared scale.

usage: plot_reconstruction_accuracy.py --out FIG.png \\
         --method "compounding=<run dir with <subject>/metrics.json>" --method "Ultra-NeRF=..." ... \\
         --curve "UltraGauss-100k=<root>/trusted_ultragauss" [--curve "UltraGauss-300k=..."] \\
         --example "compounding=<dir>/<subject>" --example "Ultra-NeRF=..." --subjects 263L,263R,...
Run directories follow the pipeline layout; the UltraGauss curve root holds <subject>_{t05,t20,final}.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
DISCLAIMER = "Educational research prototype only. Not clinically validated."


def metric(path: Path, name: str) -> float:
    for m in json.loads(path.read_text())["metrics"]:
        if m["name"] == name:
            return float(m["value"]) if m["defined"] else float("nan")
    return float("nan")


def per_subject(run: Path, subjects: list[str], name: str, suffix: str = "") -> np.ndarray:
    # A multi-subject run (<run>/<subject>/metrics.json) or per-subject runs (<run>/<subject><suffix>/<subject>/).
    paths = [
        next(
            (
                c
                for c in (run / f"{s}{suffix}" / s / "metrics.json", run / f"{s}{suffix}" / "metrics.json")
                if c.exists()
            ),
            None,
        )
        for s in subjects
    ]
    return np.array([metric(path, name) if path is not None else np.nan for path in paths])


def style(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def dot_panel(ax: plt.Axes, rows: list[tuple[str, np.ndarray]], label: str, digits: int) -> None:
    style(ax)
    for i, (_, values) in enumerate(rows):
        y = len(rows) - 1 - i
        ok = values[np.isfinite(values)]
        ax.scatter(ok, np.full(ok.shape, y), s=22, facecolor="none", edgecolor=MUTED, linewidth=0.9, zorder=2)
        ax.scatter([ok.mean()], [y], marker="D", s=46, color=BLUE, zorder=3)
        spread = ok.std(ddof=1) if ok.size >= 2 else 0.0  # sample std, as in the tables
        ax.plot([ok.mean() - spread, ok.mean() + spread], [y, y], color=BLUE, linewidth=2, zorder=1)
        text = f" {ok.mean():.{digits}f} (n={ok.size})"
        ax.text(ax.get_xlim()[1], y, text, va="center", ha="left", fontsize=9, color=INK, clip_on=False)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=9, color=INK)
    ax.set_xlabel(label, fontsize=9, color=MUTED)
    ax.grid(axis="y", visible=False)


def reference_row(rows: list[tuple[str, np.ndarray]]) -> tuple[str, np.ndarray]:
    """The method the wall-clock curve is compared against: compounding when plotted, else the first method."""
    return next((row for row in rows if row[0].lower().startswith("compounding")), rows[0])


def example_caption(subject: str, frame_id: str, frame_was_chosen: bool) -> str:
    how = "chosen with --frame" if frame_was_chosen else "the frame with the median score of the first method"
    return f"One withheld plane ({subject}, frame {frame_id}; {how})"


def curve_panel(
    ax: plt.Axes, curves: dict[str, Path], subjects: list[str], reference: float, reference_name: str = "compounding"
) -> None:
    style(ax)
    minutes = [5, 20, 60]
    for (name, root), colour in zip(curves.items(), (BLUE, ORANGE), strict=False):
        means, stds = [], []
        for suffix in ("_t05", "_t20", "_final"):
            v = per_subject(root, subjects, "withheld_psnr", suffix)
            means.append(np.nanmean(v))
            stds.append(np.nanstd(v))
        means_a, stds_a = np.array(means), np.array(stds)
        final_n = int(np.isfinite(per_subject(root, subjects, "withheld_psnr", "_final")).sum())
        label = name if final_n == len(subjects) else f"{name} (n={final_n} at 60 min)"
        ax.fill_between(minutes, means_a - stds_a, means_a + stds_a, color=colour, alpha=0.12, linewidth=0)
        ax.plot(minutes, means_a, color=colour, linewidth=2, marker="o", markersize=5, label=label)
        ax.text(minutes[-1] + 1.5, means_a[-1], name, va="center", fontsize=9, color=INK)
    ax.axhline(reference, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)))
    ax.text(
        77,
        reference - 0.12,
        f"{reference_name} mean {reference:.2f} dB",
        fontsize=8.5,
        color=MUTED,
        va="top",
        ha="right",
    )
    ax.set_xticks(minutes, ["5 min", "20 min", "60 min"])
    ax.set_xlim(2, 78)
    ax.set_xlabel("wall-clock fit time per kidney (one RTX 2070)", fontsize=9, color=MUTED)
    ax.set_ylabel("withheld PSNR, mean ± std (dB)", fontsize=9, color=MUTED)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")


def example_panels(axes: np.ndarray, examples: dict[str, Path], frame: int | None) -> str:
    first = next(iter(examples.values()))
    truth_all = np.load(first / "withheld.npz")["images"]
    ids = json.loads((first / "withheld.npz.json").read_text())["frame_ids"]
    if frame is None:  # the frame whose first-method PSNR is the median one: representative, not cherry-picked
        scores = [metric(first / "metrics.json", f"withheld/{i:04d}_{fid}/psnr") for i, fid in enumerate(ids)]
        frame = int(np.argsort(scores)[len(scores) // 2])
    truth = truth_all[frame]
    vmax = float(np.percentile(truth, 99.5))
    axes[0, 0].imshow(truth, cmap="gray", vmin=0, vmax=vmax)
    axes[0, 0].set_title(f"measured frame {ids[frame]}", fontsize=9, color=INK)
    axes[1, 0].axis("off")
    for column, (name, run) in enumerate(examples.items(), start=1):
        rendered = np.load(run / "withheld_rendered.npz")["images"][frame]
        psnr = metric(run / "metrics.json", f"withheld/{frame:04d}_{ids[frame]}/psnr")
        ssim = metric(run / "metrics.json", f"withheld/{frame:04d}_{ids[frame]}/ssim")
        axes[0, column].imshow(rendered, cmap="gray", vmin=0, vmax=vmax)
        axes[0, column].set_title(f"{name}\n{psnr:.1f} dB, SSIM {ssim:.2f}", fontsize=9, color=INK)
        image = axes[1, column].imshow(np.abs(rendered - truth), cmap="Blues", vmin=0, vmax=0.25)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
    axes[1, 1].set_ylabel("|render - measured|", fontsize=9, color=MUTED)
    colour_bar = plt.colorbar(image, ax=axes[1, -1], fraction=0.05, pad=0.03)
    colour_bar.ax.tick_params(labelsize=8, colors=MUTED)
    colour_bar.outline.set_visible(False)
    return ids[frame]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--subjects", required=True, help="comma-separated kidney ids of the split")
    parser.add_argument("--method", action="append", default=[], help="LABEL=run dir (per-subject metrics)")
    parser.add_argument("--curve", action="append", default=[], help="LABEL=UltraGauss outputs root")
    parser.add_argument("--example", action="append", default=[], help="LABEL=<run>/<subject> with withheld renders")
    parser.add_argument("--frame", type=int, default=None, help="withheld frame index for row 2 (default: median)")
    parser.add_argument(
        "--title", default="Reconstruction accuracy on the TRUSTED test split (8 kidneys, 10 % withheld planes)"
    )
    args = parser.parse_args()
    subjects = [s for s in args.subjects.split(",") if s]
    methods = {k: Path(v) for k, v in (m.split("=", 1) for m in args.method)}
    curves = {k: Path(v) for k, v in (m.split("=", 1) for m in args.curve)}
    examples = {k: Path(v) for k, v in (m.split("=", 1) for m in args.example)}

    figure = plt.figure(figsize=(15, 9.2), facecolor="white")
    grid = figure.add_gridspec(
        2, 3, height_ratios=[1, 1.25], hspace=0.42, wspace=0.55, left=0.11, right=0.96, top=0.9, bottom=0.06
    )
    psnr_rows = [(name, per_subject(run, subjects, "withheld_psnr")) for name, run in methods.items()]
    ssim_rows = [(name, per_subject(run, subjects, "withheld_ssim")) for name, run in methods.items()]
    ax = figure.add_subplot(grid[0, 0])
    ax.set_xlim(24, 38)
    dot_panel(ax, psnr_rows, "withheld-plane PSNR (dB); circles = kidneys, diamond = mean ± std", 2)
    ax.set_title("Accuracy per kidney", fontsize=10, color=INK, loc="left")
    ax = figure.add_subplot(grid[0, 1])
    ax.set_xlim(0.5, 0.95)
    dot_panel(ax, ssim_rows, "withheld-plane SSIM", 3)
    ax.set_yticklabels([])
    ax = figure.add_subplot(grid[0, 2])
    reference_name, reference_values = reference_row(psnr_rows)
    curve_panel(ax, curves, subjects, float(np.nanmean(reference_values)), reference_name)
    ax.set_title("UltraGauss against its wall-clock budget", fontsize=10, color=INK, loc="left")

    sub = grid[1, :].subgridspec(2, len(examples) + 1, hspace=0.08, wspace=0.08)
    axes = np.array([[figure.add_subplot(sub[r, c]) for c in range(len(examples) + 1)] for r in range(2)])
    frame_id = example_panels(axes, examples, args.frame)
    subject = next(iter(examples.values())).name
    caption = example_caption(subject, frame_id, frame_was_chosen=args.frame is not None)
    figure.text(0.11, 0.015, caption, fontsize=9, color=INK, va="bottom")
    figure.suptitle(args.title, fontsize=12, color=INK, x=0.11, ha="left")
    figure.text(0.96, 0.955, DISCLAIMER, fontsize=8, color=MUTED, ha="right")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=200)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
