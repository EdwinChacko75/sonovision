"""Train/test splits for the coverage experiment.

A contiguous block of test frames is withheld. An extra `buffer` of neighbouring frames on
each side is also removed, so the nearest training frame moves further away. Training always
uses the same number of frames, spread evenly over what is left.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Split:
    test_start: int
    test_len: int
    buffer: int
    train: np.ndarray
    test: np.ndarray

    @property
    def tag(self) -> str:
        return f"start_{self.test_start}_buffer_{self.buffer}"


def make_split(n_frames: int, test_start: int, buffer: int, test_len: int = 20, n_train: int = 120) -> Split:
    test = np.arange(test_start, test_start + test_len)
    if test[0] < 0 or test[-1] >= n_frames:
        raise ValueError(f"test block {test_start}..{test[-1]} outside 0..{n_frames - 1}")
    excluded = np.arange(test_start - buffer, test_start + test_len + buffer)
    eligible = np.setdiff1d(np.arange(n_frames), excluded)
    if len(eligible) < n_train:
        raise ValueError(f"only {len(eligible)} eligible frames, need {n_train}")
    train = eligible[np.round(np.linspace(0, len(eligible) - 1, n_train)).astype(int)]
    return Split(test_start, test_len, buffer, train, test)
