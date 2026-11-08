"""Deterministic seeding for reproducible experiments."""

from __future__ import annotations

import contextlib
import os
import random

import numpy as np
import torch


def seed_everything(seed: int, *, deterministic: bool = True) -> int:
    """Seed Python, NumPy and PyTorch (CPU + CUDA) and optionally enable deterministic kernels.

    Args:
        seed: Non-negative integer seed.
        deterministic: If True, request deterministic cuDNN/cuBLAS behaviour. This can slow
            training; disable for throughput-only runs.

    Returns:
        The seed that was applied.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # Required by torch.use_deterministic_algorithms for some cuBLAS kernels.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        with contextlib.suppress(AttributeError, RuntimeError):  # pragma: no cover - very old torch
            torch.use_deterministic_algorithms(True, warn_only=True)
    return seed


def make_rng(seed: int) -> np.random.Generator:
    """Create an independent NumPy generator from a seed (for data synthesis/augmentation)."""
    return np.random.default_rng(seed)
