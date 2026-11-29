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
