"""Paired comparison of two runs over the same subjects, with a bootstrap confidence interval.

With a handful of test subjects the mean of a metric says little on its own. Two runs scored on the
same subjects are compared by the per-subject difference; :func:`paired_bootstrap` resamples the
subjects with replacement and reports the percentile interval of the mean difference. A claim that
one run is better holds only when that interval excludes zero.

Subjects are not always independent: the two kidneys of one patient share anatomy and acquisition.
With ``groups`` the bootstrap resamples whole clusters (patients) and keeps their subjects together,
so the interval reflects the number of independent patients, not the number of kidneys.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def paired_bootstrap(
    a: Mapping[str, float | None],
    b: Mapping[str, float | None],
    *,
    resamples: int = 10_000,
    seed: int = 0,
    level: float = 0.95,
    groups: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Mean per-subject difference ``a - b`` and its percentile bootstrap interval over subjects.

    ``groups`` (default ``None``: every subject is resampled on its own) maps each subject to its
    cluster, e.g. a kidney to its patient. Clusters are then resampled with replacement, as many as
    there are, and every subject of a drawn cluster enters the resample; the statistic stays the mean
    difference over the subjects drawn. Every subject needs a group, and at least two clusters are
    needed: one cluster has no between-cluster variation to resample.

    ``a`` and ``b`` map each subject to its score. They must hold exactly the same subjects, each with a
    defined, finite score: a missing or undefined score is an error, never dropped silently, because
    dropping it would compare different subject sets.
    """
    if set(a) != set(b):
        only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
        raise ValueError(f"the runs score different subjects: only in the first {only_a}, only in the second {only_b}")
    if len(a) < 2:
        raise ValueError("a paired bootstrap needs at least two subjects")
    if not isinstance(resamples, int) or isinstance(resamples, bool) or resamples < 1:
        raise ValueError("resamples must be a positive integer")
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")
    subjects = sorted(a)
    undefined = [s for s in subjects if a[s] is None or b[s] is None]
    if undefined:
        raise ValueError(f"undefined scores for subjects {undefined}")
    first = np.array([float(a[s]) for s in subjects])  # type: ignore[arg-type]
    second = np.array([float(b[s]) for s in subjects])  # type: ignore[arg-type]
    if not (np.all(np.isfinite(first)) and np.all(np.isfinite(second))):
        raise ValueError("scores must be finite")
    differences = first - second
    rng = np.random.default_rng(seed)
    clustered: dict[str, Any] = {}
    if groups is None:
        picks = rng.integers(0, len(subjects), size=(resamples, len(subjects)))
        means = differences[picks].mean(axis=1)
    else:
        ungrouped = [s for s in subjects if groups.get(s) is None]
        if ungrouped:
            raise ValueError(f"no group for subjects {ungrouped}")
        names = sorted({str(groups[s]) for s in subjects})
        if len(names) < 2:
            raise ValueError(f"a clustered bootstrap needs at least two clusters; every subject is in {names[0]!r}")
        index = np.array([names.index(str(groups[s])) for s in subjects])
        sums = np.bincount(index, weights=differences, minlength=len(names))
        counts = np.bincount(index, minlength=len(names))
        picks = rng.integers(0, len(names), size=(resamples, len(names)))
        means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
        clustered = {
            "clusters": len(names),
            "groups": {s: str(groups[s]) for s in subjects},
            "cluster_mean_differences": {name: float(sums[i] / counts[i]) for i, name in enumerate(names)},
        }
    low, high = np.quantile(means, [(1.0 - level) / 2.0, 1.0 - (1.0 - level) / 2.0])
    return {
        "n": len(subjects),
        "subjects": subjects,
        "mean_first": float(first.mean()),
        "mean_second": float(second.mean()),
        "mean_difference": float(differences.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "level": level,
        "excludes_zero": bool(low > 0.0 or high < 0.0),
        "first_better_subjects": int(np.count_nonzero(differences > 0)),
        "differences": {s: float(d) for s, d in zip(subjects, differences, strict=True)},
        "resamples": resamples,
        "seed": seed,
        "resampling": "subjects" if groups is None else "clusters",
        **clustered,
    }


def sign_flip_test(
    a: Mapping[str, float | None],
    b: Mapping[str, float | None],
    *,
    groups: Mapping[str, str] | None = None,
    max_units: int = 20,
) -> dict[str, Any]:
    """Exact two-sided sign-flip (paired permutation) test of the mean difference ``a - b``.

    The units are the subjects, or with ``groups`` the clusters, each reduced to the mean difference of
    its subjects (a patient's kidneys count once). Under the null hypothesis each unit's difference is
    as likely to have either sign, so every one of the ``2**units`` sign patterns is enumerated; the
    p-value is the share whose absolute mean is at least the observed one. With ``n`` units whose
    difference is not exactly zero the smallest attainable p-value is ``2 / 2**n`` (0.031 for 6
    patients), which is reported with it.

    The tested statistic is the mean of the unit differences (``mean_unit_difference``). With ``groups``
    that weights every cluster once, while :func:`paired_bootstrap` weights every subject once, so the
    two means differ when clusters have different sizes, and can even differ in sign. Report the
    p-value with ``mean_unit_difference``, not with the bootstrap's ``mean_difference``.
    """
    if set(a) != set(b):
        raise ValueError("the runs score different subjects")
    subjects = sorted(a)
    undefined = [s for s in subjects if a[s] is None or b[s] is None]
    if undefined:
        raise ValueError(f"undefined scores for subjects {undefined}")
    differences = {s: float(a[s]) - float(b[s]) for s in subjects}  # type: ignore[arg-type]
    if not all(np.isfinite(d) for d in differences.values()):
        raise ValueError("scores must be finite")
    if groups is None:
        units = {s: [d] for s, d in differences.items()}
    else:
        ungrouped = [s for s in subjects if groups.get(s) is None]
        if ungrouped:
            raise ValueError(f"no group for subjects {ungrouped}")
        units = {}
        for subject, difference in differences.items():
            units.setdefault(str(groups[subject]), []).append(difference)
    if len(units) < 2:
        raise ValueError("a sign-flip test needs at least two units")
    if len(units) > max_units:
        raise ValueError(f"{len(units)} units are too many to enumerate exactly (limit {max_units})")
    names = sorted(units)
    values = np.array([float(np.mean(units[name])) for name in names])
    patterns = 1 - 2 * ((np.arange(2 ** len(names))[:, None] >> np.arange(len(names))) & 1)
    means = np.abs((patterns * values).mean(axis=1))
    observed = float(abs(values.mean()))
    # Patterns that tie the observed mean differ from it only by rounding, which grows with the values:
    # the tolerance is 1e-12 for scores up to 1 (Dice) and scales with larger ones (mm, ml, voxels).
    tolerance = 1e-12 * max(1.0, float(np.abs(values).max()))
    extreme = int(np.count_nonzero(means >= observed - tolerance))
    # Flipping a unit whose difference is exactly zero changes nothing, so only the others set the floor.
    nonzero = int(np.count_nonzero(values))
    return {
        "units": len(names),
        "unit": "subjects" if groups is None else "clusters",
        "unit_mean_differences": {name: float(v) for name, v in zip(names, values, strict=True)},
        "mean_unit_difference": float(values.mean()),
        "patterns": len(patterns),
        "p_value": extreme / len(patterns),
        "smallest_attainable_p": min(1.0, 2 / 2**nonzero),
        "zero_difference_units": len(names) - nonzero,
        "sided": "two",
    }


def format_difference(result: Mapping[str, Any], digits: int = 3) -> str:
    """``+0.012 [-0.020, +0.041]``: the mean difference and its interval, for a table cell."""
    return f"{result['mean_difference']:+.{digits}f} [{result['ci_low']:+.{digits}f}, {result['ci_high']:+.{digits}f}]"
