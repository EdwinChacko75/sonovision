"""Scientific parity checks must compare defined scores before reporting success."""

import json

import pytest
from scripts.compare_bench_results import main


def _inputs(tmp_path, metrics):
    run = tmp_path / "run"
    (run / "case").mkdir(parents=True)
    (run / "config.yaml").write_text("recon:\n  _target_: sonovision.recon.idw.IDWReconstructor\n  k: 4\nseed: 0\n")
    (run / "case/metrics.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "withheld_policy": {"mode": "block", "sweep_id": "sagittal", "test_start": 1, "buffer": 0}
                },
                "metrics": metrics,
            }
        )
    )
    reference = tmp_path / "results.jsonl"
    reference.write_text(
        json.dumps(
            {
                "mode": "segthy",
                "case": "case",
                "test_start": 1,
                "buffer": 0,
                "method": "idw",
                "seed": None,
                "mean_psnr_db": 30.0,
                "mean_ssim": 0.9,
            }
        )
        + "\n"
    )
    return [str(run), str(reference)]


@pytest.mark.parametrize(
    "metrics",
    [
        [],
        [{"name": "processing_seconds", "value": 1.0, "defined": True}],
        [{"name": "withheld_psnr", "value": 30.0, "defined": True}],
        [
            {"name": "withheld_psnr", "value": 30.0, "defined": True},
            {"name": "withheld_ssim", "value": None, "defined": False},
        ],
        [
            {"name": "withheld_psnr", "value": float("nan"), "defined": True},
            {"name": "withheld_ssim", "value": 0.9, "defined": True},
        ],
    ],
)
def test_missing_undefined_or_nonfinite_scores_fail(tmp_path, capsys, metrics):
    assert main(_inputs(tmp_path, metrics)) == 1
    output = capsys.readouterr().out
    assert "comparisons failed" in output
    assert "not compared" in output


@pytest.mark.parametrize("psnr,expected_status", [(30.0, 0), (31.0, 1)])
def test_defined_scores_are_compared_and_optional_diagnostics_may_be_absent(tmp_path, psnr, expected_status):
    metrics = [
        {"name": "withheld_psnr", "value": psnr, "defined": True},
        {"name": "withheld_ssim", "value": 0.9, "defined": True},
    ]
    assert main(_inputs(tmp_path, metrics)) == expected_status


def _learned_inputs(tmp_path, metrics, reference_rows):
    run = tmp_path / "run"
    (run / "case").mkdir(parents=True)
    (run / "config.yaml").write_text("recon:\n  _target_: sonovision.recon.hashgrid.HashGridReconstructor\nseed: 0\n")
    policy = {"mode": "block", "sweep_id": "sagittal", "test_start": 1, "buffer": 0}
    (run / "case/metrics.json").write_text(
        json.dumps(
            {
                "metadata": {"withheld_policy": policy},
                "metrics": [{"name": name, "value": value, "defined": True} for name, value in metrics.items()],
            }
        )
    )
    base = {"mode": "segthy", "case": "case", "test_start": 1, "buffer": 0, "method": "hashgrid"}
    reference = tmp_path / "results.jsonl"
    reference.write_text("".join(json.dumps({**base, **row}) + "\n" for row in reference_rows))
    return [str(run), str(reference)]


@pytest.mark.parametrize("peer_psnr,expected_status", [(30.1, 1), (float("inf"), 1), (27.0, 0)])
def test_nonfinite_peer_seed_does_not_widen_the_learned_tolerance(tmp_path, peer_psnr, expected_status):
    ours = {"withheld_psnr": 32.0, "withheld_ssim": 0.9}  # 2 dB from the seed-0 row: outside the 0.3 dB tolerance
    rows = [
        {"seed": 0, "mean_psnr_db": 30.0, "mean_ssim": 0.9},
        {"seed": 1, "mean_psnr_db": peer_psnr, "mean_ssim": 0.9},
    ]
    # Only a finite seed-to-seed spread that covers the difference (30 to 27 dB) may accept it.
    assert main(_learned_inputs(tmp_path, ours, rows)) == expected_status


def test_learned_rows_compare_field_of_view_psnr_at_the_learned_tolerance(tmp_path):
    ours = {"withheld_psnr": 30.1, "withheld_ssim": 0.9, "withheld_fov_psnr": 31.1}
    row = {"seed": 0, "mean_psnr_db": 30.0, "mean_ssim": 0.9, "fov_psnr_db": 31.0}
    assert main(_learned_inputs(tmp_path, ours, [row])) == 0
    assert main(_learned_inputs(tmp_path / "far", {**ours, "withheld_fov_psnr": 31.5}, [row])) == 1
