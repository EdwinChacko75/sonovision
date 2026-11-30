"""Paired bootstrap: the interval covers a known difference, is seeded, and refuses unequal subject sets."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from sonovision.eval.paired import format_difference, paired_bootstrap
from sonovision.eval.types import MetricReport, MetricValue

REPO = Path(__file__).resolve().parents[2]


def _scores(shift, noise=0.01, n=8, seed=0):
    """Two runs whose per-subject difference is ``shift`` plus zero-mean scatter of size ``noise``."""
    rng = np.random.default_rng(seed)
    base = {f"k{i}": 0.7 + 0.1 * rng.random() for i in range(n)}
    scatter = noise * np.resize([1.0, -1.0, 0.5, -0.5], n)
    return base, {k: v + shift + scatter[i] for i, (k, v) in enumerate(base.items())}


def test_interval_covers_a_known_difference_and_separates_a_real_one_from_noise():
    base, better = _scores(0.05)
    result = paired_bootstrap(better, base)
    assert result["n"] == 8 and result["resamples"] == 10_000
    assert result["ci_low"] <= 0.05 <= result["ci_high"] and result["excludes_zero"]
    assert result["mean_difference"] == pytest.approx(np.mean([better[k] - base[k] for k in base]))
    assert result["ci_low"] < result["mean_difference"] < result["ci_high"]
    base, same = _scores(0.0, noise=0.03)
    unchanged = paired_bootstrap(same, base)
    assert not unchanged["excludes_zero"] and unchanged["ci_low"] < 0 < unchanged["ci_high"]
    # The sign follows the order: first minus second.
    assert paired_bootstrap(base, better)["mean_difference"] == pytest.approx(-result["mean_difference"])
    assert format_difference(result).startswith("+0.0")


def test_seeded_and_strict_about_subjects_and_scores():
    base, better = _scores(0.02)
    assert paired_bootstrap(better, base, seed=3) == paired_bootstrap(better, base, seed=3)
    rng = np.random.default_rng(1)
    noisy = {k: v + 0.02 * rng.standard_normal() for k, v in base.items()}
    assert paired_bootstrap(noisy, base, seed=3)["ci_low"] != paired_bootstrap(noisy, base, seed=4)["ci_low"]
    with pytest.raises(ValueError, match="different subjects"):
        paired_bootstrap({**better, "extra": 0.5}, base)
    with pytest.raises(ValueError, match="undefined scores"):
        paired_bootstrap({**better, "k0": None}, base)
    with pytest.raises(ValueError, match="finite"):
        paired_bootstrap({**better, "k0": float("nan")}, base)
    with pytest.raises(ValueError, match="at least two"):
        paired_bootstrap({"k0": 0.5}, {"k0": 0.4})


def test_script_compares_runs_and_collects_results(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("scripts_paired_bootstrap", REPO / "scripts" / "paired_bootstrap.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    base, better = _scores(0.05)
    for name, values in (("a", better), ("b", base)):
        for subject, value in values.items():
            MetricReport(subject, "m", [MetricValue("whole_organ_dice", value)]).save(
                tmp_path / name / subject / "metrics.json"
            )
    out = tmp_path / "paired.json"
    script.main([str(tmp_path / "a"), str(tmp_path / "b"), "--out", str(out), "--labels", "2D", "3D"])
    record = json.loads(out.read_text())["2D vs 3D: whole_organ_dice"]
    assert record["excludes_zero"] and record["n"] == 8 and "2D vs 3D" in capsys.readouterr().out
    script.main([str(tmp_path / "b"), str(tmp_path / "a"), "--out", str(out)])  # a second comparison is added
    assert len(json.loads(out.read_text())) == 2
    (tmp_path / "b" / "k0" / "metrics.json").unlink()
    with pytest.raises(SystemExit, match="different subjects"):
        script.main([str(tmp_path / "a"), str(tmp_path / "b")])
    with pytest.raises(SystemExit, match="no whole_organ_dice"):
        script.main([str(tmp_path / "a"), str(tmp_path / "b"), "--subjects", "k0,k1"])
