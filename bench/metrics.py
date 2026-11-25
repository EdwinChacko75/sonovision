"""Image-agreement metrics. Definitions match the Nov 5 progress update exactly.

PSNR: data range 1, computed per frame, then averaged.
SSIM: 7x7 uniform window, sample covariance (49/48), K1=0.01, K2=0.03, data range 1,
averaged over the valid interior (3 px border dropped).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    ua, ub = uniform_filter(a, 7), uniform_filter(b, 7)
    va = (uniform_filter(a * a, 7) - ua * ua) * 49 / 48
    vb = (uniform_filter(b * b, 7) - ub * ub) * 49 / 48
    cov = (uniform_filter(a * b, 7) - ua * ub) * 49 / 48
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * ua * ub + c1) * (2 * cov + c2)) / ((ua * ua + ub * ub + c1) * (va + vb + c2))
    return float(s[3:-3, 3:-3].mean())


def image_metrics(pred: np.ndarray, truth: np.ndarray) -> dict:
    """pred, truth: (frames, H, W) in [0, 1]."""
    mse = ((pred - truth) ** 2).mean((1, 2))
    psnr = -10 * np.log10(mse)
    ss = np.array([ssim(a, b) for a, b in zip(pred, truth)])
    return {
        "mean_psnr_db": float(psnr.mean()),
        "std_psnr_db": float(psnr.std()),
        "mean_ssim": float(ss.mean()),
        "per_frame_psnr_db": psnr.tolist(),
        "per_frame_ssim": ss.tolist(),
    }
