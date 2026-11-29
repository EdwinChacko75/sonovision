"""Run reconstruction methods and append one JSON row per (method, split, seed) to results.jsonl.

Two modes:
  within  (E0/E1): withhold a block of frames from one sweep, fit on the rest, predict the block.
  cross   (E3):    fit on every frame of one sweep, predict every frame of another sweep.

Examples (inside the DGX container, see scripts/dgx.sh):
  python -m bench.run within --data-root /data --sweep l2 --methods idw,fourier_mlp \
      --test-starts 90 --buffers 0,10,30 --seeds 0,1,2 --out results/e0_reproduce
  python -m bench.run cross --data-root /data --train-sweep l2 --test-sweep r2 \
      --methods all --seeds 0,1,2 --out results/e3_l2_to_r2
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from bench.data import load_sweep, pose_audit
from bench.methods import idw
from bench.metrics import image_metrics
from bench.problem import Problem, make_problem
from bench.splits import make_split


# ----------------------------------------------------------------------------- methods
def _idw(problem: Problem, seed, k=4):
    t0 = time.perf_counter()
    pred, _ = idw.predict(problem.train_xyz, problem.train_val, problem.query_xyz, k=k)
    return pred.reshape(problem.n_test, *problem.shape_hw), {"fit_seconds": time.perf_counter() - t0}


def _fourier(problem: Problem, seed, steps=2500):
    from bench.methods import fourier_mlp

    pred, extra, _ = fourier_mlp.fit_predict(problem.train_xyz, problem.train_val, problem.query_xyz, seed, steps=steps)
    return pred.reshape(problem.n_test, *problem.shape_hw), extra


def _hashgrid(problem, seed):
    from bench.methods import hashgrid

    return hashgrid.fit_predict(problem, seed)


def _gaussian(problem, seed):
    from bench.methods import gaussian_field

    return gaussian_field.fit_predict(problem, seed)


def _compounding(kernel):
    def run(problem, seed):
        from bench.methods import team_compounding

        return team_compounding.fit_predict(problem, kernel=kernel)

    return run


# name -> (function, uses_seed). Deterministic methods run once per split.
METHODS = {
    "nearest": (lambda p, s: _idw(p, s, k=1), False),
    "idw": (_idw, False),
    "compounding_gaussian": (_compounding("gaussian"), False),
    "compounding_idw": (_compounding("distance_weighted"), False),
    "fourier_mlp": (_fourier, True),
    "hashgrid": (_hashgrid, True),
    "gaussian_field": (_gaussian, True),
}


# ----------------------------------------------------------------------------- helpers
def ints(s: str) -> list[int]:
    return [int(v) for v in s.split(",") if v]


def code_version() -> dict:
    """Which code produced this result (written by scripts/dgx.sh push)."""
    path = Path(__file__).resolve().parents[1] / "GIT_VERSION.txt"
    if not path.exists():
        return {"commit": "unknown"}
    return dict(line.split(": ", 1) for line in path.read_text().splitlines() if ": " in line)


def environment() -> dict:
    env = {"python": platform.python_version(), "numpy": np.__version__, "code": code_version()}
    try:
        import torch

        env["torch"] = torch.__version__
        env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        env["torch"] = None
    return env


def oracle_gain(pred: np.ndarray, truth: np.ndarray) -> dict:
    """Best global a*pred+b fitted ON THE TEST IMAGES (an oracle). If metrics jump after this,
    much of the error is a brightness/contrast offset rather than structure."""
    # float64: on float32 input polyfit's default rcond (N * float32 eps) exceeds the small singular
    # value of a low-contrast fit and silently returns a rank-1 solution instead of the least-squares one.
    a, b = np.polyfit(pred.ravel().astype(np.float64), truth.ravel().astype(np.float64), 1)
    m = image_metrics(np.clip(a * pred + b, 0, 1), truth)
    return {"oracle_gain_a": float(a), "oracle_gain_b": float(b),
            "oracle_gain_psnr_db": m["mean_psnr_db"], "oracle_gain_ssim": m["mean_ssim"]}


def evidence(problem: Problem) -> dict:
    _, nearest = idw.predict(problem.train_xyz, problem.train_val, problem.query_xyz, k=1)
    per_frame = nearest.reshape(problem.n_test, -1).mean(1)
    return {"nearest_mm_mean": float(nearest.mean()), "nearest_mm_p95": float(np.quantile(nearest, 0.95)),
            "per_frame_nearest_mm": per_frame.round(3).tolist()}


def label_evidence(problem: Problem, test_masks: np.ndarray) -> dict:
    """O2 at withheld planes: copy each test pixel's label from the nearest training pixel,
    then Dice per class against the expert test mask. Uses expert labels on the training
    frames, so this is the best case for the 3D step (no segmentation errors)."""
    from scipy.spatial import cKDTree

    _, ix = cKDTree(problem.train_xyz).query(problem.query_xyz, k=1, workers=4)
    pred = problem.train_masks.ravel()[ix].reshape(test_masks.shape)
    per = {}
    for c in np.unique(np.concatenate([np.unique(test_masks), np.unique(pred)])):
        if c == 0:
            continue
        a, b = pred == c, test_masks == c
        per[int(c)] = float(2 * (a & b).sum() / (a.sum() + b.sum()))
    return {"label_transfer_dice": per, "label_transfer_mean_dice": float(np.mean(list(per.values()))) if per else None}


def fov_psnr(pred: np.ndarray, truth: np.ndarray) -> float:
    """PSNR only inside the scanned field of view (truth > 0). Black background outside the
    scan is easy to predict and inflates plain PSNR on SegThy."""
    vals = []
    for p, t in zip(pred, truth):
        m = t > 1e-6
        if m.any():
            vals.append(-10 * np.log10(max(float(((p[m] - t[m]) ** 2).mean()), 1e-12)))
    return float(np.mean(vals)) if vals else float("nan")


def run_methods(problem, truth, base, methods, seeds, rows, out, tag, save_predictions, with_oracle,
                test_masks=None):
    ev = evidence(problem)
    if test_masks is not None and problem.train_masks is not None:
        ev.update(label_evidence(problem, test_masks))
        # Some test blocks contain no labelled tissue at all, so there is no Dice to report.
        print(f"{tag} label transfer Dice: {ev['label_transfer_mean_dice']}", flush=True)
    for name in methods:
        fn, uses_seed = METHODS[name]
        for seed in (seeds if uses_seed else [None]):
            try:
                pred, extra = fn(problem, 0 if seed is None else seed)
            except Exception as exc:  # keep the sweep going; record the failure
                rows.write(json.dumps({**base, "method": name, "seed": seed, "error": repr(exc)}) + "\n")
                rows.flush()
                print(f"{tag} {name} seed {seed}: FAILED {exc!r}", flush=True)
                continue
            pred = np.asarray(pred, dtype=np.float32)
            row = {**base, "method": name, "seed": seed, **ev, **image_metrics(pred, truth),
                   "fov_psnr_db": fov_psnr(pred, truth), **extra}
            if with_oracle:
                row.update(oracle_gain(pred, truth))
            rows.write(json.dumps(row) + "\n")
            rows.flush()
            print(f"{tag} {name} seed {seed}: {row['mean_psnr_db']:.3f} dB, SSIM {row['mean_ssim']:.4f}, "
                  f"{extra.get('fit_seconds', 0):.1f}s", flush=True)
            if save_predictions:
                np.savez_compressed(out / f"{tag}_{name}_seed_{seed}.npz", pred=pred, truth=truth)


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["within", "cross", "segthy"])
    ap.add_argument("--cases", default="spread:8", help="segthy: 'spread:N' or comma list of case names")
    ap.add_argument("--test-fracs", default="0.35,0.65", help="segthy: test block start as fraction of the sweep")
    ap.add_argument("--label-source", default="expert", choices=["expert", "network"], help="segthy labels")
    ap.add_argument("--data-root", required=True, help="UltraNeRF-Studio checkout")
    ap.add_argument("--sweep", default="l2", help="within mode")
    ap.add_argument("--train-sweep", default="l2", help="cross mode")
    ap.add_argument("--test-sweep", default="r2", help="cross mode")
    ap.add_argument("--downsample", type=int, default=4)
    ap.add_argument("--methods", default="idw,fourier_mlp", help="comma list or 'all'")
    ap.add_argument("--test-starts", type=ints, default=[90])
    ap.add_argument("--buffers", type=ints, default=[0, 10, 30])
    ap.add_argument("--seeds", type=ints, default=[0, 1, 2])
    ap.add_argument("--test-len", type=int, default=20)
    ap.add_argument("--n-train", type=int, default=120)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-predictions", action="store_true")
    args = ap.parse_args()

    methods = list(METHODS) if args.methods == "all" else args.methods.split(",")
    unknown = set(methods) - set(METHODS)
    if unknown:
        raise SystemExit(f"unknown methods: {sorted(unknown)}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = (out / "results.jsonl").open("a")

    if args.mode == "within":
        sweep = load_sweep(args.data_root, args.sweep, args.downsample)
        sweeps = {sweep.name: sweep}
        for start in args.test_starts:
            for buffer in args.buffers:
                split = make_split(sweep.n_frames, start, buffer, args.test_len, args.n_train)
                problem = make_problem(sweep, split.train, sweep, split.test, args.downsample)
                base = {"mode": "within", "sweep": sweep.name, "test_start": start, "buffer": buffer,
                        "train_indices": split.train.tolist(), "test_indices": split.test.tolist()}
                run_methods(problem, sweep.images[split.test], base, methods, args.seeds, rows, out,
                            split.tag, args.save_predictions, with_oracle=False)
    elif args.mode == "segthy":
        # Real thyroid ultrasound (SegThy). One sweep direction only (sagittal), so that the
        # withheld block is a genuine gap: the perpendicular sweep would cover it.
        from bench.problem import make_team_problem
        from bench.segthy import list_cases, load_case

        cases = list_cases(args.label_source)
        if args.cases == "all":
            pass
        elif args.cases.startswith("spread:"):
            k = int(args.cases.split(":")[1])
            cases = cases[:: max(1, len(cases) // k)][:k]
        else:
            cases = args.cases.split(",")
        sweeps = {}
        for case in cases:
            full, _ = load_case(case, source=args.label_source)
            sag = np.flatnonzero(np.array(full.sweep_ids) == "sagittal")
            sweep = full.subset(sag)
            sweeps[case] = sweep
            n = len(sweep)
            for frac in [float(f) for f in args.test_fracs.split(",")]:
                start = int(round(frac * (n - args.test_len)))
                for buffer in args.buffers:
                    try:
                        split = make_split(n, start, buffer, args.test_len, args.n_train)
                    except ValueError as exc:
                        print(f"{case} skip start {start} buffer {buffer}: {exc}", flush=True)
                        continue
                    problem = make_team_problem(sweep, split.train, split.test)
                    base = {"mode": "segthy", "case": case, "label_source": args.label_source,
                            "test_start": start, "test_frac": frac,
                            "buffer": buffer, "frame_step_mm": float(np.linalg.norm(sweep.poses[1, :3, 3] - sweep.poses[0, :3, 3])),
                            "train_indices": split.train.tolist(), "test_indices": split.test.tolist()}
                    run_methods(problem, sweep.images[split.test], base, methods, args.seeds, rows, out,
                                f"{case}_{split.tag}", args.save_predictions, with_oracle=False,
                                test_masks=sweep.masks[split.test])
    else:
        train = load_sweep(args.data_root, args.train_sweep, args.downsample)
        test = load_sweep(args.data_root, args.test_sweep, args.downsample)
        sweeps = {train.name: train, test.name: test}
        problem = make_problem(train, np.arange(train.n_frames), test, np.arange(test.n_frames), args.downsample)
        base = {"mode": "cross", "train_sweep": train.name, "test_sweep": test.name}
        run_methods(problem, test.images, base, methods, args.seeds, rows, out,
                    f"{train.name}_to_{test.name}", args.save_predictions, with_oracle=True)

    (out / "run_config.json").write_text(json.dumps({
        "args": vars(args), "methods": methods, "environment": environment(),
        "sweeps": {n: {"hashes": getattr(s, "hashes", None), "pose_audit": pose_audit(s.poses),
                       "working_shape": list(s.images.shape)} for n, s in sweeps.items()},
    }, indent=2))
    rows.close()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
