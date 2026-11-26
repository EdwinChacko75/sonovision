"""E8: segment the thyroid from the ultrasound frames themselves, then rebuild it in 3D.

Until now every label came from somebody else (experts or the SegThy authors' network).
The proposal (F1, O3) needs the system to PREDICT labels from images. Plan:

  train   a small 2D U-Net on network-labelled frames from the 13 volunteers who are NOT in
          the expert set (2 of them held out for validation)
  test    on all 32 expert-labelled scans (16 different volunteers, so no person is in both)
  report  1. 2D Dice per scan (prediction vs expert mask, all sagittal frames)
          2. 3D: keep every k-th predicted frame, fill the gaps with the nearest frame, and
             compare with the expert 3D label (Dice and volume error). Same with the expert
             masks as input = best case, so the gap between the two is the cost of segmenting.
          3. a weak baseline: Otsu threshold per frame (the team repo's threshold idea)

Usage: python -m bench.segment2d --out results/e8_segmentation
Quick test: python -m bench.segment2d --out results/smoke_seg --max-train-scans 6 --max-test-scans 2 --epochs 1
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bench.segthy import list_cases, load_case

# The vLLM container we use on the DGX ships without cuDNN's training kernels for convolutions,
# so we turn cuDNN off and let PyTorch use its own (slower, but they work) convolution code.
torch.backends.cudnn.enabled = False

SIZE = 128  # every frame is zero-padded to 128 x 128 pixels (about 61 x 61 mm)
VAL_VOLUNTEERS = {"025", "027"}


# ----------------------------------------------------------------------------- data
def pad(frames: np.ndarray) -> np.ndarray:
    """Zero-pad (or crop) a stack of frames [n, h, w] to [n, SIZE, SIZE], top-left aligned."""
    out = np.zeros((len(frames), SIZE, SIZE), dtype=frames.dtype)
    h, w = min(frames.shape[1], SIZE), min(frames.shape[2], SIZE)
    out[:, :h, :w] = frames[:, :h, :w]
    return out


def frames_of(case: str, source: str, sweep_name: str | None = None):
    """Images and thyroid masks (label 1) of one scan, padded. Optionally only one sweep."""
    sweep, _ = load_case(case, source=source)
    keep = np.ones(len(sweep), bool) if sweep_name is None else (np.array(sweep.sweep_ids) == sweep_name)
    images = pad(sweep.images[keep])
    masks = pad((sweep.masks[keep] == 1).astype(np.uint8))
    return images, masks, sweep


def volunteer(case: str) -> str:
    return case[:3]


# ----------------------------------------------------------------------------- model
def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Standard U-Net (Ronneberger et al. 2015), 4 levels, 16 channels at the top."""

    def __init__(self, base: int = 16):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.down1, self.down2, self.down3 = conv_block(1, c[0]), conv_block(c[0], c[1]), conv_block(c[1], c[2])
        self.middle = conv_block(c[2], c[3])
        self.up3, self.dec3 = nn.ConvTranspose2d(c[3], c[2], 2, stride=2), conv_block(c[3], c[2])
        self.up2, self.dec2 = nn.ConvTranspose2d(c[2], c[1], 2, stride=2), conv_block(c[2], c[1])
        self.up1, self.dec1 = nn.ConvTranspose2d(c[1], c[0], 2, stride=2), conv_block(c[1], c[0])
        self.head = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(F.max_pool2d(d1, 2))
        d3 = self.down3(F.max_pool2d(d2, 2))
        m = self.middle(F.max_pool2d(d3, 2))
        u3 = self.dec3(torch.cat([self.up3(m), d3], 1))
        u2 = self.dec2(torch.cat([self.up2(u3), d2], 1))
        u1 = self.dec1(torch.cat([self.up1(u2), d1], 1))
        return self.head(u1)  # logits


def loss_fn(logits, target):
    """Binary cross-entropy + soft Dice (the usual pair for small structures)."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    soft_dice = (2 * inter + 1) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
    return bce + (1 - soft_dice.mean())


def predict(model, images: np.ndarray, device="cuda", batch=64) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(images), batch):
            x = torch.tensor(images[i:i + batch, None], device=device)
            out.append((torch.sigmoid(model(x)) > 0.5).cpu().numpy()[:, 0])
    return np.concatenate(out).astype(np.uint8)


def dice(a, b) -> float:
    a, b = a.astype(bool), b.astype(bool)
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else float("nan")


def otsu(images: np.ndarray) -> np.ndarray:
    """Otsu threshold on the scanned pixels of each frame (classic, no learning)."""
    out = np.zeros(images.shape, np.uint8)
    for i, img in enumerate(images):
        vals = img[img > 0]
        if len(vals) < 10:
            continue
        hist, edges = np.histogram(vals, bins=64)
        p = hist / hist.sum()
        w = np.cumsum(p)
        mu = np.cumsum(p * edges[:-1])
        between = (mu[-1] * w - mu) ** 2 / np.maximum(w * (1 - w), 1e-12)
        out[i] = img > edges[np.argmax(between)]
    return out


def rebuild_stack(masks: np.ndarray, step: int) -> np.ndarray:
    """Keep every step-th frame of a sweep, fill the others with the nearest kept frame."""
    kept = np.arange(0, len(masks), step)
    nearest = kept[np.abs(np.arange(len(masks))[:, None] - kept[None]).argmin(1)]
    return masks[nearest]


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--max-train-scans", type=int, default=0, help="0 = all")
    ap.add_argument("--max-test-scans", type=int, default=0, help="0 = all")
    ap.add_argument("--gaps-mm", default="1,2,4,8")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    expert_cases = list_cases("expert")
    expert_people = {volunteer(c) for c in expert_cases}
    train_cases = [c for c in list_cases("network") if volunteer(c) not in expert_people]
    if args.max_train_scans:
        train_cases = train_cases[:: max(1, len(train_cases) // args.max_train_scans)][: args.max_train_scans]
    test_cases = expert_cases[: args.max_test_scans] if args.max_test_scans else expert_cases
    print(f"train/val scans: {len(train_cases)} from volunteers {sorted({volunteer(c) for c in train_cases})}", flush=True)
    print(f"test scans: {len(test_cases)} (expert labels, {len(expert_people)} other volunteers)", flush=True)

    # Data sanity log: one row per scan, so silent data problems (empty labels, NaNs,
    # strange brightness) are easy to spot afterwards.
    stats_file = open(out / "data_stats.csv", "w", newline="")
    stats = csv.writer(stats_file)
    stats.writerow(["case", "split", "frames", "load_seconds", "mean_intensity", "max_intensity",
                    "thyroid_pixel_fraction", "frames_with_thyroid", "nan_pixels"])

    def log_scan(case, split, images, masks, seconds):
        stats.writerow([case, split, len(images), round(seconds, 2), round(float(images.mean()), 4),
                        round(float(images.max()), 4), round(float(masks.mean()), 5),
                        int((masks.sum((1, 2)) > 0).sum()), int(np.isnan(images).sum())])
        stats_file.flush()

    # 1. Load training frames (both sweep directions) -------------------------------------
    tr_x, tr_y, va_x, va_y = [], [], [], []
    for i, case in enumerate(train_cases):
        t0 = time.time()
        images, masks, _ = frames_of(case, "network")
        split = "val" if volunteer(case) in VAL_VOLUNTEERS else "train"
        log_scan(case, split, images, masks, time.time() - t0)
        if split == "val":
            va_x.append(images), va_y.append(masks)
        else:
            tr_x.append(images), tr_y.append(masks)
        if i % 20 == 0:
            print(f"  loaded {i + 1}/{len(train_cases)} training scans", flush=True)
    tr_x, tr_y = np.concatenate(tr_x), np.concatenate(tr_y)
    if not va_x:  # tiny smoke runs may not include a validation volunteer
        va_x, va_y = [tr_x[:64]], [tr_y[:64]]
    va_x, va_y = np.concatenate(va_x), np.concatenate(va_y)
    print(f"frames: train {len(tr_x)}, val {len(va_x)}", flush=True)

    # 2. Train ---------------------------------------------------------------------------
    device = "cuda"
    model = UNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_dice, history = -1.0, []

    # Training log: one row per epoch. Gradient size shows unstable training (spikes) or a
    # learning rate that is too small (tiny values); epoch time and GPU memory show cost.
    train_log = open(out / "training_log.csv", "w", newline="")
    tlog = csv.writer(train_log)
    tlog.writerow(["epoch", "train_loss", "val_dice", "learning_rate", "grad_norm_mean", "grad_norm_max",
                   "epoch_seconds", "gpu_memory_mb", "best_so_far"])
    # One fixed validation frame (the one with the most thyroid) is predicted every epoch,
    # so we can SEE the model improving, not just read a number.
    sample_dir = out / "samples"
    sample_dir.mkdir(exist_ok=True)
    sample = int(np.argmax(va_y.sum((1, 2))))

    start = time.time()
    for epoch in range(args.epochs):
        model.train()
        t_epoch = time.time()
        order = np.random.permutation(len(tr_x))
        total, grad_norms = 0.0, []
        for i in range(0, len(order), 32):
            idx = order[i:i + 32]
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
                raise RuntimeError(f"loss became {float(loss)} at epoch {epoch}, batch {i // 32}")
        val = dice(predict(model, va_x, device), va_y)
        is_best = val > best_dice
        if is_best:
            best_dice = val
            torch.save(model.state_dict(), out / "unet_best.pt")
        history.append({"epoch": epoch, "train_loss": total / len(tr_x), "val_dice": val})
        tlog.writerow([epoch, round(total / len(tr_x), 5), round(val, 5), opt.param_groups[0]["lr"],
                       round(float(np.mean(grad_norms)), 4), round(float(np.max(grad_norms)), 4),
                       round(time.time() - t_epoch, 1), round(torch.cuda.max_memory_allocated() / 1e6),
                       round(best_dice, 5)])
        train_log.flush()
        np.savez_compressed(sample_dir / f"epoch_{epoch:02d}.npz", image=va_x[sample], truth=va_y[sample],
                            pred=predict(model, va_x[sample:sample + 1], device)[0])
        print(f"epoch {epoch}: loss {total / len(tr_x):.4f}, val Dice {val:.4f}, "
              f"grad {np.mean(grad_norms):.3f}, {time.time() - t_epoch:.0f}s", flush=True)
    train_minutes = (time.time() - start) / 60
    model.load_state_dict(torch.load(out / "unet_best.pt"))

    # 3. Test on expert scans --------------------------------------------------------------
    gaps = [float(g) for g in args.gaps_mm.split(",")]
    rows = []
    for case in test_cases:
        t0 = time.time()
        images, truth, sweep = frames_of(case, "expert", "sagittal")
        log_scan(case, "test", images, truth, time.time() - t0)
        step_mm = float(np.linalg.norm(sweep.poses[1, :3, 3] - sweep.poses[0, :3, 3]))
        pixel_mm2 = sweep.spacing_rc[0] * sweep.spacing_rc[1]
        t0 = time.time()
        pred = predict(model, images, device)
        row = {
            "case": case, "frames": len(images), "seconds_to_segment": time.time() - t0,
            "dice_2d_unet": dice(pred, truth), "dice_2d_otsu": dice(otsu(images), truth),
            "volume_ml_expert": float(truth.sum() * pixel_mm2 * step_mm / 1000), "gaps": {},
        }
        for g in gaps:
            k = max(1, int(round(g / step_mm)))
            for name, masks in (("expert_masks", truth), ("unet_masks", pred)):
                rebuilt = rebuild_stack(masks, k)
                ml = float(rebuilt.sum() * pixel_mm2 * step_mm / 1000)
                row["gaps"][f"{g:g}_{name}"] = {
                    "dice_3d": dice(rebuilt, truth),
                    "volume_error_pct": 100 * (ml - row["volume_ml_expert"]) / row["volume_ml_expert"],
                }
        rows.append(row)
        print(f"{case}: U-Net 2D Dice {row['dice_2d_unet']:.3f}, Otsu {row['dice_2d_otsu']:.3f}", flush=True)
        if len(rows) <= 4:  # save a few examples for the report figures
            mid = int(np.argmax(truth.sum((1, 2))))
            np.savez_compressed(out / f"example_{case}.npz", image=images[mid], truth=truth[mid], pred=pred[mid])

    with open(out / "results.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    stats_file.close()
    train_log.close()
    from bench.run import environment  # python/numpy/torch/GPU versions + code commit

    (out / "training.json").write_text(json.dumps({
        "args": vars(args), "environment": environment(),
        "train_scans": len(train_cases), "train_frames": len(tr_x), "val_frames": len(va_x),
        "val_volunteers": sorted(VAL_VOLUNTEERS), "best_val_dice": best_dice, "train_minutes": train_minutes,
        "history": history}, indent=2))
    write_summary(rows, gaps, best_dice, len(train_cases), train_minutes, out / "SEGMENTATION.md")
    print("DONE", flush=True)


def write_summary(rows, gaps, best_val, n_train, minutes, path: Path) -> None:
    med = lambda key: np.nanmedian([r[key] for r in rows])
    lines = [
        "# E8: thyroid segmentation from the images, then 3D", "",
        f"Trained on {n_train} network-labelled scans from volunteers not in the test set "
        f"({minutes:.0f} min on the GB10); best validation Dice {best_val:.3f}.",
        f"Tested on {len(rows)} expert-labelled scans (sagittal sweep, 1 mm frames).", "",
        "| Method | Median 2D Dice vs expert |", "|---|---:|",
        f"| Otsu threshold (no learning) | {med('dice_2d_otsu'):.3f} |",
        f"| 2D U-Net | {med('dice_2d_unet'):.3f} |", "",
        "3D thyroid rebuilt from every k-th frame (nearest-frame fill), compared with the expert 3D label:", "",
        "| Frame gap (mm) | Input masks | Median 3D Dice | Median abs. volume error (%) |",
        "|---:|---|---:|---:|",
    ]
    for g in gaps:
        for name, label in (("expert_masks", "expert (best case)"), ("unet_masks", "U-Net predictions")):
            k = f"{g:g}_{name}"
            d = np.nanmedian([r["gaps"][k]["dice_3d"] for r in rows])
            e = np.nanmedian([abs(r["gaps"][k]["volume_error_pct"]) for r in rows])
            lines.append(f"| {g:g} | {label} | {d:.3f} | {e:.1f} |")
    lines += ["", "Median segmentation time per scan: "
              f"{np.median([r['seconds_to_segment'] for r in rows]):.2f} s (objective O4)."]
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
