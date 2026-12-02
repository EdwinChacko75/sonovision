"""Paired bootstrap: the interval covers a known difference, is seeded, and refuses unequal subject sets."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from sonovision.eval.paired import format_difference, paired_bootstrap, sign_flip_test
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
    # Patients instead of kidneys: kept beside the ungrouped comparison, never in its place.
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"groups": {f"k{i}": f"p{i // 2}" for i in range(8)}}))
    script.main(
        [str(tmp_path / "a"), str(tmp_path / "b"), "--out", str(out), "--labels", "2D", "3D", "--groups", str(splits)]
    )
    collected = json.loads(out.read_text())
    grouped = collected["2D vs 3D: whole_organ_dice (clustered)"]
    assert len(collected) == 3 and collected["2D vs 3D: whole_organ_dice"] == record
    assert grouped["clusters"] == 4 and grouped["resampling"] == "clusters" and grouped["groups_file"] == str(splits)
    assert grouped["mean_difference"] == pytest.approx(record["mean_difference"])
    assert "sign_flip" not in grouped
    script.main(
        [str(tmp_path / "a"), str(tmp_path / "b"), "--labels", "2D", "3D", "--groups", str(splits), "--sign-flip"]
    )
    printed = capsys.readouterr().out
    assert "exact sign-flip p = 0.125 for a mean difference of +0.050 over 4 clusters, each weighted once" in printed
    splits.write_text(json.dumps({"groups": {"k0": "p0"}}))
    with pytest.raises(SystemExit, match="no group for subjects"):
        script.main([str(tmp_path / "a"), str(tmp_path / "b"), "--groups", str(splits)])
    splits.write_text(json.dumps({"splits": {}}))
    with pytest.raises(SystemExit, match="no 'groups' map"):
        script.main([str(tmp_path / "a"), str(tmp_path / "b"), "--groups", str(splits)])
    for content in ("[]", "not json"):
        splits.write_text(content)
        with pytest.raises(SystemExit, match=r"no 'groups' map|cannot read the groups file"):
            script.main([str(tmp_path / "a"), str(tmp_path / "b"), "--groups", str(splits)])
    with pytest.raises(SystemExit, match="cannot read the groups file"):
        script.main([str(tmp_path / "a"), str(tmp_path / "b"), "--groups", str(tmp_path / "missing.json")])
    (tmp_path / "b" / "k0" / "metrics.json").unlink()
    with pytest.raises(SystemExit, match="different subjects"):
        script.main([str(tmp_path / "a"), str(tmp_path / "b")])
    with pytest.raises(SystemExit, match="no whole_organ_dice"):
        script.main([str(tmp_path / "a"), str(tmp_path / "b"), "--subjects", "k0,k1"])


def test_clustered_resampling_keeps_a_patients_kidneys_together():
    base, better = _scores(0.05)
    plain = paired_bootstrap(better, base)
    assert plain["resampling"] == "subjects" and "clusters" not in plain  # the default is unchanged
    # One kidney per patient is the ungrouped bootstrap: the same draws, the same interval.
    alone = paired_bootstrap(better, base, groups={k: f"p{k}" for k in base})
    assert alone["clusters"] == 8 and alone["resampling"] == "clusters"
    assert (alone["ci_low"], alone["ci_high"]) == pytest.approx((plain["ci_low"], plain["ci_high"]), abs=1e-12)
    # Differences that agree within a patient and disagree between patients: 8 kidneys overstate the
    # evidence, 4 patients give the wider interval. The point estimate does not change.
    a = {f"k{i}": 0.8 + (0.06 if i < 4 else -0.02) for i in range(8)}
    b = dict.fromkeys(a, 0.8)
    pairs = {f"k{i}": f"p{i // 2}" for i in range(8)}
    kidneys, patients = paired_bootstrap(a, b), paired_bootstrap(a, b, groups=pairs)
    assert patients["mean_difference"] == pytest.approx(kidneys["mean_difference"]) and patients["n"] == 8
    assert patients["ci_high"] - patients["ci_low"] > kidneys["ci_high"] - kidneys["ci_low"]
    assert patients["cluster_mean_differences"] == pytest.approx({"p0": 0.06, "p1": 0.06, "p2": -0.02, "p3": -0.02})
    assert paired_bootstrap(a, b, groups=pairs, seed=5) == paired_bootstrap(a, b, groups=pairs, seed=5)
    # Unequal clusters: the mean is over the kidneys drawn, so every resample lies within the data's range.
    uneven = {"k0": "p0", "k1": "p0", "k2": "p0", **{f"k{i}": f"p{i}" for i in range(3, 8)}}
    result = paired_bootstrap(a, b, groups=uneven)
    assert result["clusters"] == 6 and -0.02 - 1e-9 <= result["ci_low"] <= result["ci_high"] <= 0.06 + 1e-9
    # A single cluster cannot be resampled, and every subject needs a group.
    with pytest.raises(ValueError, match="at least two clusters"):
        paired_bootstrap(a, b, groups=dict.fromkeys(a, "p0"))
    with pytest.raises(ValueError, match="no group for subjects"):
        paired_bootstrap(a, b, groups={k: v for k, v in pairs.items() if k != "k3"})


def test_sign_flip_test_is_exact_over_subjects_or_clusters():
    b = {f"k{i}": 0.8 for i in range(6)}
    # Every difference positive: only the observed pattern and its mirror are as extreme, p = 2 / 64.
    a = {k: v + 0.01 * (i + 1) for i, (k, v) in enumerate(b.items())}
    result = sign_flip_test(a, b)
    assert result["patterns"] == 64 and result["p_value"] == pytest.approx(2 / 64) == result["smallest_attainable_p"]
    assert result["unit"] == "subjects" and result["mean_unit_difference"] == pytest.approx(0.035)
    assert sign_flip_test(b, a)["p_value"] == result["p_value"]  # two-sided
    # Differences that cancel: every pattern is at least as extreme as a mean of zero.
    assert sign_flip_test({"k0": 0.9, "k1": 0.7}, {"k0": 0.8, "k1": 0.8})["p_value"] == 1.0
    # Differences 1, 2, 3 (x 0.01): the sum 6 is reached only by +++ and ---.
    small = sign_flip_test({"x": 0.81, "y": 0.82, "z": 0.83}, {"x": 0.8, "y": 0.8, "z": 0.8})
    assert small["patterns"] == 8 and small["p_value"] == pytest.approx(2 / 8)
    # Clusters: a patient's two kidneys become one unit, its mean difference.
    groups = {"k0": "p0", "k1": "p0", "k2": "p1", "k3": "p1", "k4": "p2", "k5": "p3"}
    clustered = sign_flip_test(a, b, groups=groups)
    assert clustered["units"] == 4 and clustered["unit"] == "clusters" and clustered["patterns"] == 16
    assert clustered["unit_mean_differences"] == pytest.approx({"p0": 0.015, "p1": 0.035, "p2": 0.05, "p3": 0.06})
    assert clustered["p_value"] == pytest.approx(2 / 16)
    with pytest.raises(ValueError, match="at least two units"):
        sign_flip_test(a, b, groups=dict.fromkeys(a, "p0"))
    with pytest.raises(ValueError, match="no group"):
        sign_flip_test(a, b, groups={"k0": "p0"})
    with pytest.raises(ValueError, match="too many"):
        sign_flip_test(a, b, max_units=5)


def test_sign_flip_statistic_ties_and_floor():
    # Unequal clusters: the patient-weighted mean the test uses can have the other sign than the
    # kidney-weighted mean of the bootstrap, so the test reports its own statistic.
    diffs = {"1L": 0.10, "1R": 0.10, "2L": 0.10, "2R": 0.10, "3L": -0.10, "4L": -0.10, "5L": -0.10, "6L": -0.02}
    a, b = {k: 0.8 + v for k, v in diffs.items()}, dict.fromkeys(diffs, 0.8)
    groups = {k: k[0] for k in diffs}
    assert paired_bootstrap(a, b, groups=groups)["mean_difference"] == pytest.approx(0.01)
    flip = sign_flip_test(a, b, groups=groups)
    assert flip["mean_unit_difference"] == pytest.approx(-0.02) and flip["p_value"] == pytest.approx(0.6875)
    # Large values: sign patterns that tie the observed mean are still counted (relative tolerance).
    big = {f"k{i}": 1e5 * v for i, v in enumerate([3.1, 0.7, 2.3, 1.9, 0.3, 1.1])}
    zero = dict.fromkeys(big, 0.0)
    scaled = sign_flip_test(big, zero)
    small = sign_flip_test({k: v / 1e5 for k, v in big.items()}, zero)
    assert scaled["p_value"] == small["p_value"] == pytest.approx(2 / 64)
    tied = sign_flip_test({"a": 3e5, "b": 1e5 + 2e5, "c": 1e5}, {"a": 0.0, "b": 0.0, "c": 0.0})
    assert tied["p_value"] == pytest.approx(2 / 8)
    # A unit with no difference cannot change the mean: the floor counts the other units only.
    flat = sign_flip_test({"w": 0.3, "x": 0.1, "y": 0.2, "z": 0.0}, dict.fromkeys("wxyz", 0.0))
    assert (
        flat["p_value"] == pytest.approx(0.25) == flat["smallest_attainable_p"] and flat["zero_difference_units"] == 1
    )
    assert sign_flip_test({"x": 0.5, "y": 0.5}, {"x": 0.5, "y": 0.5})["smallest_attainable_p"] == 1.0


def test_script_keeps_the_bootstrap_when_the_exact_test_has_too_many_units(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("scripts_paired_bootstrap", REPO / "scripts" / "paired_bootstrap.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    base, better = _scores(0.05, n=21)
    for name, values in (("a", better), ("b", base)):
        for subject, value in values.items():
            MetricReport(subject, "m", [MetricValue("whole_organ_dice", value)]).save(
                tmp_path / name / subject / "metrics.json"
            )
    out = tmp_path / "paired.json"
    script.main([str(tmp_path / "a"), str(tmp_path / "b"), "--sign-flip", "--out", str(out)])
    record = next(iter(json.loads(out.read_text()).values()))
    assert record["n"] == 21 and "too many" in record["sign_flip"]["skipped"]
    assert "exact sign-flip test skipped" in capsys.readouterr().out
