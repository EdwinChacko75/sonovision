"""Choosing a frame model's checkpoint, and a model among candidates, on the validation subjects.

The parity recipe overfits within a few epochs, so a frame model is never taken at its last epoch by
default: its kept checkpoints are scored through the frames route on the validation subjects (3D Dice
at threshold 0.5, largest component kept) and one is chosen here. Two rules keep the choice from
chasing noise, both using a tie band ``B`` measured beforehand (twice the seed-to-seed standard
deviation of the parity run, at least 0.025):

- among a model's checkpoints, every checkpoint within ``B`` of the best is a tie, and the latest of
  them is chosen;
- among candidate models, every model within ``B`` of the best is a tie, and the simplest is chosen.

:func:`spearman` compares a cheap per-epoch proxy (pooled 2D Dice on validation frames) with the 3D
score across checkpoints: a weak rank correlation means the proxy can shortlist checkpoints but not
pick one. Test subjects play no part in any of this.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.stats import rankdata


def tie_band(seed_scores: Sequence[float], floor: float = 0.025) -> dict[str, Any]:
    """``B = max(2 * SD, floor)`` from one score per seed of the control run (sample SD)."""
    scores = [float(s) for s in seed_scores]
    if len(scores) < 2 or not all(np.isfinite(scores)):
        raise ValueError("the tie band needs at least two finite seed scores")
    spread = float(np.std(scores, ddof=1))
    return {"band": max(2.0 * spread, float(floor)), "seed_sd": spread, "floor": float(floor), "seed_scores": scores}


def choose_checkpoint(scores: Mapping[str, float], order: Mapping[str, float], band: float) -> dict[str, Any]:
    """The latest checkpoint whose score is within ``band`` of the best.

    ``scores`` maps a checkpoint name to its validation score, ``order`` to its position in training
    (the epoch). Returns the choice, the best checkpoint and the tied names.
    """
    if not scores or set(scores) != set(order):
        raise ValueError("every scored checkpoint needs a position in training, and at least one is needed")
    if band < 0 or not all(np.isfinite(list(scores.values()))):
        raise ValueError("scores must be finite and the band non-negative")
    best = max(scores, key=lambda name: (scores[name], order[name]))
    tied = [name for name in scores if scores[best] - scores[name] <= band]
    chosen = max(tied, key=lambda name: (order[name], scores[name]))
    return {"chosen": chosen, "best": best, "tied": sorted(tied, key=lambda name: order[name]), "band": float(band)}


def choose_candidate(scores: Mapping[str, float], simplest_first: Sequence[str], band: float) -> dict[str, Any]:
    """The simplest candidate whose score is within ``band`` of the best (``simplest_first`` gives the order)."""
    if not scores or set(scores) - set(simplest_first):
        raise ValueError("every scored candidate needs a place in the simplest-first order")
    if band < 0 or not all(np.isfinite(list(scores.values()))):
        raise ValueError("scores must be finite and the band non-negative")
    best = max(scores, key=lambda name: scores[name])
    tied = [name for name in simplest_first if name in scores and scores[best] - scores[name] <= band]
    return {"chosen": tied[0], "best": best, "tied": tied, "band": float(band)}


def spearman(first: Sequence[float], second: Sequence[float]) -> float | None:
    """Spearman rank correlation (average ranks for ties); ``None`` below three pairs or without spread."""
    a, b = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("expected two equally long sequences")
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])
