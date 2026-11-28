#!/usr/bin/env python
"""E8: segment the thyroid from the ultrasound frames themselves, then rebuild it in 3D.

Port of Tanish's ``bench/segment2d.py`` onto the package's SegThy adapter and
:mod:`sonovision.seg.unet2d`. Every label so far came from somebody else (experts or the SegThy
authors' network); the proposal (F1, O3) needs the system to PREDICT labels from images. Plan:

  train   a small 2D U-Net on network-labelled frames (both sweeps) from the volunteers who are NOT
          in the expert set (``--val-volunteers`` held out for validation)
  test    on the expert-labelled scans (different volunteers, so no person is in both)
  report  1. 2D Dice per scan (prediction vs expert mask, all sagittal frames)
          2. 3D: keep every k-th predicted frame, fill the gaps with the nearest frame, and compare
             with the expert 3D label (Dice and volume error). Same with the expert masks as input
             = best case, so the gap between the two is the cost of segmenting.
          3. a weak baseline: Otsu threshold per frame

Outputs in ``--out`` (same files as his run): ``data_stats.csv``, ``training_log.csv``,
``samples/epoch_XX.npz``, ``unet_best.pt``, ``example_<case>.npz``, ``results.jsonl``,
``training.json`` and ``SEGMENTATION.md``.

Usage::

  python scripts/segthy_segment2d.py --out results/e8_segmentation
  python scripts/segthy_segment2d.py --out results/smoke_seg --max-train-scans 6 --max-test-scans 2 --epochs 1
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sonovision.data.datasets.segthy import SegThyDataset
from sonovision.data.types import Sweep
from sonovision.eval.volumetry import rebuild_stack
from sonovision.seg.unet2d import SIZE, UNet, dice, loss_fn, otsu, pad_frames, predict
from sonovision.utils.env import collect_environment_info

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = "data/raw/segthy/US_volunteer_dataset"
VAL_VOLUNTEERS = "025,027"
BATCH = 32


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--max-train-scans", type=int, default=0, help="0 = all")
    ap.add_argument("--max-test-scans", type=int, default=0, help="0 = all")
    ap.add_argument("--gaps-mm", default="1,2,4,8")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--root", default=DEFAULT_ROOT, help="SegThy dataset root (holds ground_truth_data/, network_results/)"
    )
    ap.add_argument("--cache-dir", default=None, help="NPZ cache of the downsampled volumes (SegThyDataset cache_dir)")
    ap.add_argument("--downsample", type=int, default=4, help="volume downsampling before reslicing (4 -> 0.48 mm)")
    ap.add_argument(
        "--size",
        type=int,
        default=SIZE,
        help="square frame window in px (multiple of 8); frames larger than this are rejected, never cropped",
    )
    ap.add_argument("--val-volunteers", default=VAL_VOLUNTEERS, help="training volunteers held out for validation")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--no-cudnn",
        action="store_true",
        help="disable cuDNN (his DGX vLLM container lacked cuDNN's convolution training kernels)",
    )
    return ap.parse_args(argv)


# ----------------------------------------------------------------------------- data
FRAME_SIZE = SIZE  # set from --size in main()


def frames_of(dataset: SegThyDataset, case: str) -> tuple[np.ndarray, np.ndarray, Sweep]:
    """Images and thyroid masks (label 1) of one scan, padded to FRAME_SIZE, plus the sweep itself."""
    sweep = dataset.load(case).sweep
    assert sweep.masks is not None
    return pad_frames(sweep.images, FRAME_SIZE), pad_frames((sweep.masks == 1).astype(np.uint8), FRAME_SIZE), sweep


class ScanStats:
    """``data_stats.csv``: one row per scan so silent data problems (empty labels, NaNs, odd brightness) show."""

    COLUMNS = (
        "case",
        "split",
        "frames",
        "load_seconds",
        "mean_intensity",
        "max_intensity",
        "thyroid_pixel_fraction",
        "frames_with_thyroid",
        "nan_pixels",
    )

    def __init__(self, path: Path) -> None:
        self.file = path.open("w", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(self.COLUMNS)

    def log(self, case: str, split: str, images: np.ndarray, masks: np.ndarray, seconds: float) -> None:
        self.writer.writerow(
            [
                case,
                split,
                len(images),
                round(seconds, 2),
                round(float(images.mean()), 4),
                round(float(images.max()), 4),
                round(float(masks.mean()), 5),
                int((masks.sum((1, 2)) > 0).sum()),
                int(np.isnan(images).sum()),
            ]
        )
        self.file.flush()

    def close(self) -> None:
        self.file.close()


def load_training_frames(
    dataset: SegThyDataset, train_cases: list[str], val_volunteers: set[str], stats: ScanStats
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Training and validation frames (both sweep directions), split by volunteer."""
    tr_x, tr_y, va_x, va_y = [], [], [], []
    for i, case in enumerate(train_cases):
        t0 = time.time()
        images, masks, _ = frames_of(dataset, case)
        split = "val" if dataset.groups[case] in val_volunteers else "train"
        stats.log(case, split, images, masks, time.time() - t0)
        if split == "val":
            va_x.append(images)
            va_y.append(masks)
        else:
            tr_x.append(images)
            tr_y.append(masks)
        if i % 20 == 0:
            print(f"  loaded {i + 1}/{len(train_cases)} training scans", flush=True)
    if not tr_x:
        raise SystemExit("every training scan belongs to a validation volunteer; nothing left to train on")
    train_x, train_y = np.concatenate(tr_x), np.concatenate(tr_y)
    if not va_x:  # tiny smoke runs may not include a validation volunteer
        va_x, va_y = [train_x[:64]], [train_y[:64]]
    return train_x, train_y, np.concatenate(va_x), np.concatenate(va_y)


# ----------------------------------------------------------------------------- training
def train(
    model: UNet,
    tr_x: np.ndarray,
    tr_y: np.ndarray,
    va_x: np.ndarray,
    va_y: np.ndarray,
    epochs: int,
    device: torch.device,
    out: Path,
) -> tuple[float, list[dict[str, float]], float]:
    """Adam, BCE + soft Dice, left-right flips; keeps the best validation-Dice weights in ``unet_best.pt``.

    Returns (best validation Dice, per-epoch history, training minutes). ``training_log.csv`` has one
    row per epoch: gradient size shows unstable training (spikes) or a learning rate that is too
    small (tiny values); epoch time and GPU memory show cost. One fixed validation frame (the one
    with the most thyroid) is predicted every epoch into ``samples/`` so the model can be SEEN improving.
    """
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_dice, history = -1.0, []
    sample_dir = out / "samples"
    sample_dir.mkdir(exist_ok=True)
    sample = int(np.argmax(va_y.sum((1, 2))))
    start = time.time()
    with (out / "training_log.csv").open("w", newline="") as train_log:
        tlog = csv.writer(train_log)
        tlog.writerow(
            [
                "epoch",
                "train_loss",
                "val_dice",
                "learning_rate",
                "grad_norm_mean",
                "grad_norm_max",
                "epoch_seconds",
                "gpu_memory_mb",
                "best_so_far",
            ]
        )
        for epoch in range(epochs):
            model.train()
            t_epoch = time.time()
            order = np.random.permutation(len(tr_x))
            total, grad_norms = 0.0, []
            for i in range(0, len(order), BATCH):
                idx = order[i : i + BATCH]
                x = torch.tensor(tr_x[idx, None], device=device)
                y = torch.tensor(tr_y[idx, None], dtype=torch.float32, device=device)
                if np.random.rand() < 0.5:  # left-right flip is a safe augmentation for a lobe scan
                    x, y = x.flip(-1), y.flip(-1)
                loss = loss_fn(model(x), y)
                opt.zero_grad()
                loss.backward()
                # clip_grad_norm_ with an infinite limit only MEASURES the total gradient size
                grad_norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))))
                opt.step()
                total += float(loss.detach()) * len(idx)
                if not np.isfinite(float(loss.detach())):
                    raise RuntimeError(f"loss became {float(loss)} at epoch {epoch}, batch {i // BATCH}")
            val = dice(predict(model, va_x, device), va_y)
            # NaN (no validation foreground) counts as 0 so a checkpoint is always written.
            if epoch == 0 or np.nan_to_num(val) > best_dice:
                best_dice = float(np.nan_to_num(val))
                torch.save(model.state_dict(), out / "unet_best.pt")
            history.append({"epoch": epoch, "train_loss": total / len(tr_x), "val_dice": val})
            gpu_mb = round(torch.cuda.max_memory_allocated() / 1e6) if device.type == "cuda" else 0
            tlog.writerow(
                [
                    epoch,
                    round(total / len(tr_x), 5),
                    round(val, 5),
                    opt.param_groups[0]["lr"],
                    round(float(np.mean(grad_norms)), 4),
                    round(float(np.max(grad_norms)), 4),
                    round(time.time() - t_epoch, 1),
                    gpu_mb,
                    round(best_dice, 5),
                ]
            )
            train_log.flush()
            np.savez_compressed(
                sample_dir / f"epoch_{epoch:02d}.npz",
                image=va_x[sample],
                truth=va_y[sample],
                pred=predict(model, va_x[sample : sample + 1], device)[0],
            )
            print(
                f"epoch {epoch}: loss {total / len(tr_x):.4f}, val Dice {val:.4f}, "
                f"grad {np.mean(grad_norms):.3f}, {time.time() - t_epoch:.0f}s",
                flush=True,
            )
    return best_dice, history, (time.time() - start) / 60


# ----------------------------------------------------------------------------- test
def test_scan(
    model: UNet, dataset: SegThyDataset, case: str, gaps: list[float], device: torch.device, stats: ScanStats
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """One ``results.jsonl`` row: 2D Dice (U-Net, Otsu) and the 3D rebuild from every k-th sagittal frame."""
    t0 = time.time()
    images, truth, sweep = frames_of(dataset, case)
    stats.log(case, "test", images, truth, time.time() - t0)
    step_mm = float(np.linalg.norm(sweep.poses[1, :3, 3] - sweep.poses[0, :3, 3]))
    pixel_mm2 = sweep.spacing_rc[0] * sweep.spacing_rc[1]
    t0 = time.time()
    pred = predict(model, images, device)
    row: dict[str, Any] = {
        "case": case,
        "frames": len(images),
        "seconds_to_segment": time.time() - t0,
        "dice_2d_unet": dice(pred, truth),
        "dice_2d_otsu": dice(otsu(images), truth),
        "volume_ml_expert": float(truth.sum() * pixel_mm2 * step_mm / 1000),
        "gaps": {},
    }
    for g in gaps:
        k = max(1, round(g / step_mm))
        for name, masks in (("expert_masks", truth), ("unet_masks", pred)):
            rebuilt = rebuild_stack(masks, k)
            ml = float(rebuilt.sum() * pixel_mm2 * step_mm / 1000)
            row["gaps"][f"{g:g}_{name}"] = {
                "dice_3d": dice(rebuilt, truth),
                "volume_error_pct": (
                    100 * (ml - row["volume_ml_expert"]) / row["volume_ml_expert"] if row["volume_ml_expert"] else None
                ),
            }
    return row, images, truth, pred


def environment(device: torch.device) -> dict[str, Any]:
    """Python / numpy / torch / GPU versions and the code commit, as ``bench.run.environment`` recorded them."""
    info = collect_environment_info(REPO)
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "code": info["git"] or {"commit": "unknown"},
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "device": str(device),
    }


def hardware_name(device: torch.device) -> str:
    return torch.cuda.get_device_name(device) if device.type == "cuda" else f"CPU ({platform.processor() or 'unknown'})"


def write_summary(
    rows: list[dict[str, Any]],
    gaps: list[float],
    best_val: float,
    n_train: int,
    minutes: float,
    hardware: str,
    path: Path,
) -> None:
    def med(key: str) -> float:
        return float(np.nanmedian([r[key] for r in rows]))

    lines = [
        "# E8: thyroid segmentation from the images, then 3D",
        "",
        f"Trained on {n_train} network-labelled scans from volunteers not in the test set "
        f"({minutes:.0f} min on the {hardware}); best validation Dice {best_val:.3f}.",
        f"Tested on {len(rows)} expert-labelled scans (sagittal sweep, 1 mm frames).",
        "",
        "| Method | Median 2D Dice vs expert |",
        "|---|---:|",
        f"| Otsu threshold (no learning) | {med('dice_2d_otsu'):.3f} |",
        f"| 2D U-Net | {med('dice_2d_unet'):.3f} |",
        "",
        "3D thyroid rebuilt from every k-th frame (nearest-frame fill), compared with the expert 3D label:",
        "",
        "| Frame gap (mm) | Input masks | Median 3D Dice | Median abs. volume error (%) |",
        "|---:|---|---:|---:|",
    ]
    for g in gaps:
        for name, label in (("expert_masks", "expert (best case)"), ("unet_masks", "U-Net predictions")):
            k = f"{g:g}_{name}"
            d = np.nanmedian([r["gaps"][k]["dice_3d"] for r in rows])
            errors = [r["gaps"][k]["volume_error_pct"] for r in rows]
            e = (
                np.nanmedian([abs(v) for v in errors if v is not None])
                if any(v is not None for v in errors)
                else float("nan")
            )
            lines.append(f"| {g:g} | {label} | {d:.3f} | {e:.1f} |")
    lines += [
        "",
        "Median segmentation time per scan: "
        f"{np.median([r['seconds_to_segment'] for r in rows]):.2f} s (objective O4).",
    ]
    path.write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.no_cudnn:
        torch.backends.cudnn.enabled = False
    device = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    global FRAME_SIZE
    FRAME_SIZE = int(args.size)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    val_volunteers = {v.strip() for v in args.val_volunteers.split(",") if v.strip()}

    expert = SegThyDataset(
        args.root, source="expert", downsample=args.downsample, sweeps=["sagittal"], cache_dir=args.cache_dir
    )
    network = SegThyDataset(args.root, source="network", downsample=args.downsample, cache_dir=args.cache_dir)
    expert_cases = expert.subject_ids
    expert_people = set(expert.volunteers)
    train_cases = [c for c in network.subject_ids if network.groups[c] not in expert_people]
    if args.max_train_scans:
        train_cases = train_cases[:: max(1, len(train_cases) // args.max_train_scans)][: args.max_train_scans]
    test_cases = expert_cases[: args.max_test_scans] if args.max_test_scans else expert_cases
    train_people = sorted({network.groups[c] for c in train_cases})
    print(f"train/val scans: {len(train_cases)} from volunteers {train_people}", flush=True)
    print(f"test scans: {len(test_cases)} (expert labels, {len(expert_people)} other volunteers)", flush=True)

    stats = ScanStats(out / "data_stats.csv")
    try:
        # 1. Load training frames (both sweep directions) ---------------------------------
        tr_x, tr_y, va_x, va_y = load_training_frames(network, train_cases, val_volunteers, stats)
        print(f"frames: train {len(tr_x)}, val {len(va_x)}", flush=True)

        # 2. Train -------------------------------------------------------------------------
        model = UNet().to(device)
        best_dice, history, train_minutes = train(model, tr_x, tr_y, va_x, va_y, args.epochs, device, out)
        model.load_state_dict(torch.load(out / "unet_best.pt", map_location=device, weights_only=True))

        # 3. Test on expert scans ----------------------------------------------------------
        gaps = [float(g) for g in args.gaps_mm.split(",")]
        rows = []
        for case in test_cases:
            row, images, truth, pred = test_scan(model, expert, case, gaps, device, stats)
            rows.append(row)
            print(f"{case}: U-Net 2D Dice {row['dice_2d_unet']:.3f}, Otsu {row['dice_2d_otsu']:.3f}", flush=True)
            if len(rows) <= 4:  # save a few examples for the report figures
                mid = int(np.argmax(truth.sum((1, 2))))
                np.savez_compressed(out / f"example_{case}.npz", image=images[mid], truth=truth[mid], pred=pred[mid])
    finally:
        stats.close()

    with (out / "results.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (out / "training.json").write_text(
        json.dumps(
            {
                "args": vars(args),
                "environment": environment(device),
                "train_scans": len(train_cases),
                "train_frames": len(tr_x),
                "val_frames": len(va_x),
                "val_volunteers": sorted(val_volunteers),
                "best_val_dice": best_dice,
                "train_minutes": train_minutes,
                "history": history,
            },
            indent=2,
        )
    )
    write_summary(
        rows, gaps, best_dice, len(train_cases), train_minutes, hardware_name(device), out / "SEGMENTATION.md"
    )
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
