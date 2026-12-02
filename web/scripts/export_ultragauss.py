#!/usr/bin/env python3
"""Export an UltraGauss checkpoint to the JSON the browser viewer loads.

This script only reads a checkpoint. It does not import the training package and it does not
write into a run directory. Run it with the project virtualenv (numpy and torch):

    python web/scripts/export_ultragauss.py path/to/last.ckpt -o gaussians.json

The page then loads that file with "Load JSON" or a drag onto the canvas. Colour and opacity are
sigmoid(c_raw) and sigmoid(a_raw). Scales are the principal standard deviations of Sigma = Lambda^-1,
with Lambda = L L^T + epsilon I as in the UltraGauss parameterisation.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--name", default=None, help="Label shown in the viewer. Default: checkpoint stem.")
    parser.add_argument("--beta", type=float, default=None, help="Diagonal offset of L. Default: checkpoint hyperparameter, else 1e-4.")
    parser.add_argument("--epsilon", type=float, default=None, help="Sec 4.6 precision floor. Default: derived from sigma_max_fraction, else 0.")
    parser.add_argument("--max", dest="max_gaussians", type=int, default=20000, help="Keep the strongest Gaussians. 0 keeps all.")
    parser.add_argument("--min-opacity", type=float, default=0.02)
    args = parser.parse_args()
    if args.max_gaussians < 0:
        raise SystemExit("--max must be >= 0")
    if not 0 <= args.min_opacity < 1:
        raise SystemExit("--min-opacity must be in [0, 1)")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    if not isinstance(state, dict):
        raise SystemExit("Checkpoint has no state_dict")
    hparams = checkpoint.get("hyper_parameters", {}) if isinstance(checkpoint, dict) else {}
    if not isinstance(hparams, dict):
        hparams = {}

    mu = _tensor(state, "store.mu").numpy().astype(np.float64)
    l_raw = _tensor(state, "store.l_raw").numpy().astype(np.float64)
    c_raw = _tensor(state, "store.c_raw").numpy().astype(np.float64)
    a_raw = _tensor(state, "store.a_raw").numpy().astype(np.float64)
    n = mu.shape[0]
    if mu.shape != (n, 3) or l_raw.shape != (n, 6) or c_raw.shape != (n,) or a_raw.shape != (n,):
        raise SystemExit(f"Unexpected Gaussian shapes: mu {mu.shape}, l_raw {l_raw.shape}, c {c_raw.shape}, a {a_raw.shape}")

    beta = float(args.beta if args.beta is not None else hparams.get("beta", 1e-4))
    epsilon = float(args.epsilon) if args.epsilon is not None else _epsilon(hparams)
    if beta <= 0 or epsilon < 0:
        raise SystemExit("beta must be positive and epsilon non-negative")

    opacity = _sigmoid(a_raw)
    intensity = _sigmoid(c_raw)
    keep = opacity >= args.min_opacity
    mu, l_raw, intensity, opacity = mu[keep], l_raw[keep], intensity[keep], opacity[keep]
    scales, quaternions = _covariance_frame(l_raw, beta, epsilon)

    if args.max_gaussians and scales.shape[0] > args.max_gaussians:
        score = opacity * (0.2 + intensity)
        chosen = np.argpartition(score, -args.max_gaussians)[-args.max_gaussians:]
        mu, scales, quaternions, intensity, opacity = (
            mu[chosen],
            scales[chosen],
            quaternions[chosen],
            intensity[chosen],
            opacity[chosen],
        )

    payload = {
        "name": args.name or args.checkpoint.stem,
        "positions": _round(mu),
        "scales": _round(scales),
        "quaternions": _round(quaternions),
        "intensity": _round(intensity),
        "opacity": _round(opacity),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, separators=(",", ":")))
    print(
        f"wrote {scales.shape[0]} Gaussians to {args.output} "
        f"(from {n}, beta={beta:g}, epsilon={epsilon:g})"
    )


def _tensor(state: dict, suffix: str) -> torch.Tensor:
    matches = [key for key in state if key == suffix or key.endswith("." + suffix)]
    if len(matches) != 1:
        raise SystemExit(f"Expected one '{suffix}' tensor, found {matches}")
    value = state[matches[0]]
    if not isinstance(value, torch.Tensor):
        raise SystemExit(f"{matches[0]} is not a tensor")
    return value.detach().float().cpu()


def _epsilon(hparams: dict) -> float:
    fraction = hparams.get("sigma_max_fraction")
    lower, upper = hparams.get("box_lower"), hparams.get("box_upper")
    if fraction is None or lower is None or upper is None:
        print("warning: sigma_max_fraction or acquisition box missing; using epsilon 0")
        return 0.0
    fraction = float(fraction)
    if fraction == 0:
        return 0.0
    extent = max(float(hi) - float(lo) for lo, hi in zip(lower, upper, strict=True))
    if extent <= 0:
        raise SystemExit("Acquisition box has no positive extent")
    return 1.0 / (fraction * extent) ** 2


def _covariance_frame(l_raw: np.ndarray, beta: float, epsilon: float) -> tuple[np.ndarray, np.ndarray]:
    n = l_raw.shape[0]
    lower = np.zeros((n, 3, 3), dtype=np.float64)
    diag = l_raw[:, :3] ** 2 + beta
    lower[:, 0, 0] = diag[:, 0]
    lower[:, 1, 1] = diag[:, 1]
    lower[:, 2, 2] = diag[:, 2]
    lower[:, 1, 0] = l_raw[:, 3]
    lower[:, 2, 0] = l_raw[:, 4]
    lower[:, 2, 1] = l_raw[:, 5]
    precision = np.einsum("nij,nkj->nik", lower, lower)
    if epsilon:
        precision = precision + epsilon * np.eye(3)
    eigenvalues, eigenvectors = np.linalg.eigh(precision)
    eigenvalues = np.clip(eigenvalues, 1e-12, None)
    scales = 1.0 / np.sqrt(eigenvalues)
    det = np.linalg.det(eigenvectors)
    eigenvectors[det < 0, :, 0] *= -1
    quaternions = np.stack([_mat_to_quat(eigenvectors[i]) for i in range(n)])
    if not np.isfinite(scales).all() or not np.isfinite(quaternions).all():
        raise SystemExit("Covariance decomposition produced non-finite values")
    return scales.astype(np.float32), quaternions.astype(np.float32)


def _mat_to_quat(m: np.ndarray) -> tuple[float, float, float, float]:
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(max(0.0, 1.0 + m[2, 2] - m[0, 0] - m[1, 1])) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm == 0:
        return (0.0, 0.0, 0.0, 1.0)
    return (x / norm, y / norm, z / norm, w / norm)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return np.where(values >= 0, 1.0 / (1.0 + np.exp(-values)), np.exp(values) / (1.0 + np.exp(values)))


def _round(values: np.ndarray) -> list[float]:
    return [round(float(value), 5) for value in np.asarray(values).reshape(-1)]


if __name__ == "__main__":
    main()
