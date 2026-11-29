"""Comparison tables over run directories."""

import json

import pytest

from sonovision.cli.results import main as results_main
from sonovision.eval.results_table import build_table, file_sha256, load_run, to_markdown, write_outputs
from sonovision.eval.types import MetricReport, MetricValue


def _run(tmp_path, name, subjects, dice, seg="thr", prompts=None):
    root = tmp_path / name
    for subject, value in zip(subjects, dice, strict=True):
        meta = {"reconstruction": {"method": {"name": "Compounding"}}, "segmentation": {"method": {"name": seg}}}
        if prompts:
            meta["segmentation_prompts"] = {"source": prompts}
        metrics = [
            MetricValue("whole_organ_dice", value)
            if value is not None
            else MetricValue.undefined("whole_organ_dice", "none"),
            MetricValue("withheld_psnr", 30.0, "dB"),
        ]
        MetricReport(subject, "Compounding", metrics, meta).save(root / subject / "metrics.json")
    (root / "config.yaml").write_text("x: 1\n")
    return root


def test_table_pairs_runs_on_common_subjects_and_counts_undefined(tmp_path):
    a = _run(tmp_path, "a", ["s1", "s2", "s3"], [0.2, 0.4, None])
    b = _run(tmp_path, "b", ["s2", "s3", "s4"], [0.8, 0.6, 0.9], seg="MedSAM2", prompts="reference_oracle")
    runs = [load_run(a), load_run(b, "medsam")]
    assert runs[1].methods == "Compounding + MedSAM2 (reference_oracle prompts)"
    table = build_table(runs, ("whole_organ_dice", "withheld_psnr"))
    assert table["subjects"] == ["s2", "s3"]
    cells = {row["run"]: row["cells"] for row in table["rows"]}
    assert cells["a"]["whole_organ_dice"].n == 1 and cells["a"]["whole_organ_dice"].undefined == 1
    assert cells["a"]["whole_organ_dice"].mean == pytest.approx(0.4)
    assert cells["medsam"]["whole_organ_dice"].mean == pytest.approx(0.7) and cells["medsam"]["whole_organ_dice"].n == 2
    md = to_markdown(table)
    # 0.141 is the sample std (ddof=1) of 0.8 and 0.6.
    assert "| a | Compounding + thr |" in md and "0.700 ± 0.141 (n=2)" in md and "1 undefined" in md
    union = build_table(runs, ("whole_organ_dice",), common_only=False)
    assert union["subjects"] == ["s1", "s2", "s3", "s4"]
    with pytest.raises(ValueError, match="no subjects in common"):
        build_table(runs, ("whole_organ_dice",), subjects={"s9"})
    paths = write_outputs(table, tmp_path / "tables")
    assert paths["csv"].read_text().count("\n") == 1 + 2 * 2
    assert json.loads(paths["json"].read_text())["rows"][1]["cells"]["whole_organ_dice"]["n"] == 2


def test_cli_filters_by_split(tmp_path, capsys):
    a = _run(tmp_path, "a", ["s1", "s2", "s3"], [0.2, 0.4, 0.6])
    (a / "splits.json").write_text(json.dumps({"splits": {"train": ["s1"], "val": ["s2"], "test": ["s3"]}}))
    results_main(
        [
            f"base={a}",
            "--split",
            f"{a / 'splits.json'}:test",
            "--metrics",
            "whole_organ_dice",
            "--out",
            str(tmp_path / "t"),
        ]
    )
    out = capsys.readouterr().out
    # One subject has no sample std.
    assert "Subjects: 1" in out and "0.600 ± n/a (n=1)" in out and "| base |" in out
    assert (tmp_path / "t" / "results.md").is_file()
    with pytest.raises(SystemExit):
        results_main([str(a), "--split", f"{a / 'splits.json'}:nope"])


def test_cli_accepts_run_directories_named_like_hydra_sweep_jobs(tmp_path, capsys):
    (tmp_path / "sweep").mkdir()
    job = _run(tmp_path / "sweep", "recon=idw", ["s1"], [0.2])
    results_main([str(job), "--metrics", "whole_organ_dice"])  # the "=" belongs to the directory name
    assert "0.200" in capsys.readouterr().out
    results_main([f"IDW={job}", "--metrics", "whole_organ_dice"])  # a label ends at the first "="
    out = capsys.readouterr().out
    assert "| IDW |" in out and "0.200" in out


def test_rescored_metrics_join_the_run_but_never_replace_a_recorded_one(tmp_path, caplog):
    run = _run(tmp_path, "a", ["s1", "s2"], [0.5, 0.7])
    rescored = [MetricValue("reference_common/ssim", 0.9), MetricValue("withheld_psnr", 99.0, "dB")]
    stamp = {"metrics_sha256": file_sha256(run / "s1" / "metrics.json")}
    MetricReport("s1", "Compounding", rescored, stamp).save(run / "s1" / "rescored.json")
    record = load_run(run)
    s1 = {m.name: m.value for m in record.reports["s1"].metrics}
    assert s1["reference_common/ssim"] == 0.9 and s1["withheld_psnr"] == 30.0
    assert "reference_common/ssim" not in {m.name for m in record.reports["s2"].metrics}
    # A subject re-run into the same directory leaves a stale file behind: skipped, never merged.
    MetricReport("s1", "Compounding", [MetricValue("withheld_psnr", 31.0, "dB")]).save(run / "s1" / "metrics.json")
    with caplog.at_level("WARNING"):
        stale = {m.name for m in load_run(run).reports["s1"].metrics}
    assert "reference_common/ssim" not in stale and "different metrics.json" in caplog.text
    MetricReport("s2", "Compounding", rescored).save(run / "s2" / "rescored.json")  # no stamp at all
    assert "reference_common/ssim" not in {m.name for m in load_run(run).reports["s2"].metrics}
    MetricReport("other", "Compounding", rescored).save(run / "s2" / "rescored.json")
    with pytest.raises(ValueError, match=r"disagrees with metrics\.json"):
        load_run(run)
