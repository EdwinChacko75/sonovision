"""sonovision-sync: exact aws arguments per tier, refusals, and a post-run hook that never raises."""

import json
import logging
import os
from pathlib import Path

import pytest

from sonovision.cli import sync
from sonovision.cli.sync import (
    ALWAYS_EXCLUDED,
    DEFAULT_BUCKET,
    SyncError,
    bucket_from_env,
    cache_root,
    filter_args,
    output_root,
    push_run,
    run_name,
    sync_after_run,
    sync_command,
)


@pytest.fixture
def fake_aws(tmp_path, monkeypatch, fake_aws_installer):
    """An `aws` on PATH that records its arguments instead of talking to S3."""
    bin_dir = tmp_path / "bin"
    fake_aws_installer(bin_dir)
    log = tmp_path / "aws.log"
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("FAKE_AWS_LOG", str(log))
    monkeypatch.delenv("FAKE_AWS_EXIT", raising=False)
    monkeypatch.delenv("FAKE_AWS_SLEEP", raising=False)
    monkeypatch.delenv(sync.BUCKET_ENV, raising=False)

    def calls():
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    return calls


def _run_dir(tmp_path, name="trusted-test"):
    root = tmp_path / "outputs"
    run = root / name
    run.mkdir(parents=True)
    (run / "metrics.json").write_text("{}")
    return root, run


def test_push_records_tier_builds_exact_argv(tmp_path, fake_aws):
    root, run = _run_dir(tmp_path)
    sync.main(["--output-root", str(root), "push", str(run)])
    (call,) = fake_aws()
    assert call[:5] == ["s3", "sync", str(run), f"s3://{DEFAULT_BUCKET}/outputs/trusted-test", "--exclude"]
    assert call[5] == "*"
    includes = [call[i + 1] for i, token in enumerate(call) if token == "--include"]
    assert includes == list(sync.RECORD_PATTERNS)
    assert call[-2 * len(ALWAYS_EXCLUDED) :] == [t for p in ALWAYS_EXCLUDED for t in ("--exclude", p)]
    assert "--delete" not in call and "--dryrun" not in call


@pytest.mark.parametrize("tier", ["records", "artefacts", "checkpoints", "all"])
def test_tier_filters_are_ordered_and_always_exclude_tmp_and_weights(tier):
    args = filter_args(tier)
    patterns = sync.TIERS[tier]
    if patterns is None:
        assert "--include" not in args and args[:2] != ["--exclude", "*"]
    else:
        assert args[:2] == ["--exclude", "*"]
        assert [args[i + 1] for i, t in enumerate(args) if t == "--include"] == list(patterns)
        assert ("*.ckpt" in patterns) == (tier in {"checkpoints"})
        assert ("*.nii.gz" in patterns) == (tier in {"artefacts", "checkpoints"})
    tail = args[-2 * len(ALWAYS_EXCLUDED) :]
    assert tail == [t for p in ALWAYS_EXCLUDED for t in ("--exclude", p)]
    assert {"*.pt", "*.pth", "*.safetensors", "*.tmp"} <= set(ALWAYS_EXCLUDED)
    with pytest.raises(SyncError, match="unknown tier"):
        filter_args("everything")


def test_dry_run_adds_dryrun_flag(tmp_path, fake_aws):
    root, run = _run_dir(tmp_path)
    sync.main(["--output-root", str(root), "--dry-run", "push", str(run), "--tier", "all"])
    (call,) = fake_aws()
    assert call[-1] == "--dryrun"
    assert sync_command("a", "b", "records", dry_run=True)[-1] == "--dryrun"


def test_push_refuses_weights_dir_and_paths_outside_output_root(tmp_path, fake_aws):
    root, run = _run_dir(tmp_path)
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "MedSAM2_latest.pt").write_bytes(b"x")
    with pytest.raises(SystemExit, match="outside the output root"):
        sync.main(["--output-root", str(root), "push", str(weights)])
    with pytest.raises(SystemExit, match="output root itself"):
        sync.main(["--output-root", str(root), "push", str(root)])
    with pytest.raises(SystemExit, match="outside the output root"):
        sync.main(["--output-root", str(root), "push", str(root / ".." / "elsewhere")])
    assert fake_aws() == []
    assert run_name(run, root) == "trusted-test"
    assert run_name(root / "nested" / "run", root) == "nested/run"


def test_pull_targets_run_dir_under_output_root(tmp_path, fake_aws):
    root = tmp_path / "outputs"
    sync.main(["--output-root", str(root), "pull", "ultragauss-100k", "--tier", "artefacts"])
    (call,) = fake_aws()
    assert call[:4] == ["s3", "sync", f"s3://{DEFAULT_BUCKET}/outputs/ultragauss-100k", str(root / "ultragauss-100k")]
    assert "*.nii.gz" in call and "*.ckpt" not in call
    with pytest.raises(SystemExit, match="outside the output root"):
        sync.main(["--output-root", str(root), "pull", "../escape"])


def test_push_cache_syncs_reconstructions_subdirectory_only(tmp_path, fake_aws):
    data_root = tmp_path / "data"
    cache = data_root / "cache" / "reconstructions"
    cache.mkdir(parents=True)
    (data_root / "cache" / "trusted").mkdir()
    sync.main(["--data-root", str(data_root), "push-cache"])
    sync.main(["--data-root", str(data_root), "pull-cache"])
    pushed, pulled = fake_aws()
    assert pushed[:4] == ["s3", "sync", str(cache), f"s3://{DEFAULT_BUCKET}/data/cache/reconstructions"]
    assert pulled[:4] == ["s3", "sync", f"s3://{DEFAULT_BUCKET}/data/cache/reconstructions", str(cache)]
    assert "--include" not in pushed  # the whole cache tree, minus the always-excluded tmp files
    assert pushed[4:6] == ["--exclude", "*.tmp"]
    with pytest.raises(SystemExit, match="does not exist yet"):
        sync.main(["--data-root", str(tmp_path / "nowhere"), "push-cache"])
    assert cache_root(data_root) == cache.resolve()


def test_bucket_and_roots_from_environment(tmp_path, monkeypatch, fake_aws):
    monkeypatch.setenv(sync.BUCKET_ENV, "other-bucket")
    assert bucket_from_env() == "other-bucket"
    assert bucket_from_env("explicit") == "explicit"
    monkeypatch.setenv("SONOVISION_OUTPUT_ROOT", str(tmp_path / "o"))
    assert output_root() == (tmp_path / "o").resolve()
    monkeypatch.setenv("SONOVISION_DATA_ROOT", str(tmp_path / "d"))
    assert cache_root() == (tmp_path / "d" / "cache" / "reconstructions").resolve()
    sync.main(["list"])
    (call,) = fake_aws()
    assert call == ["s3", "ls", "s3://other-bucket/outputs/"]


def test_missing_aws_cli_is_a_clear_error(tmp_path, monkeypatch):
    root, run = _run_dir(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    with pytest.raises(SystemExit, match="AWS CLI"):
        sync.main(["--output-root", str(root), "push", str(run)])


def test_nonzero_aws_exit_is_reported(tmp_path, monkeypatch, fake_aws):
    root, run = _run_dir(tmp_path)
    monkeypatch.setenv("FAKE_AWS_EXIT", "2")
    with pytest.raises(SystemExit, match="aws exited with 2"):
        sync.main(["--output-root", str(root), "push", str(run)])
    assert push_run(run, "records", bucket="b", root=root) == 2


def test_sync_after_run_logs_failures_and_never_raises(tmp_path, monkeypatch, fake_aws, caplog):
    root, run = _run_dir(tmp_path)
    with caplog.at_level(logging.WARNING, logger="sonovision.cli.sync"):
        sync_after_run(None, run, root)
        sync_after_run({"after_run": None}, run, root)
        sync_after_run({"after_run": "records", "bucket": "b"}, run, root)
    assert len(fake_aws()) == 1
    assert fake_aws()[0][3] == "s3://b/outputs/trusted-test"
    assert caplog.text == ""
    with caplog.at_level(logging.WARNING, logger="sonovision.cli.sync"):
        sync_after_run({"after_run": "records"}, tmp_path / "elsewhere", root)  # outside the root
        sync_after_run({"after_run": "nope"}, run, root)  # bad tier
        monkeypatch.setenv("FAKE_AWS_EXIT", "1")
        sync_after_run({"after_run": "records"}, run, root)  # aws failed
        monkeypatch.setenv("PATH", str(tmp_path / "empty"))
        sync_after_run({"after_run": "records"}, run, root)  # no aws at all
    messages = [r.getMessage() for r in caplog.records]
    assert len(messages) == 4
    assert "outside the output root" in messages[0]
    assert "unknown tier" in messages[1]
    assert "aws exit 1" in messages[2]
    assert "AWS CLI" in messages[3]
    assert len(fake_aws()) == 2  # only the two valid pushes reached aws


def test_push_and_pull_refuse_the_pull_outputs_mirror(tmp_path, fake_aws):
    root, run = _run_dir(tmp_path, "aws/trusted-test")
    with pytest.raises(SyncError, match="mirror"):
        run_name(run, root)
    with pytest.raises(SystemExit, match="mirror"):
        sync.main(["--output-root", str(root), "push", str(run)])
    with pytest.raises(SystemExit, match="mirror"):
        sync.main(["--output-root", str(root), "pull", "aws/trusted-test"])
    assert fake_aws() == []


def test_list_shows_one_level_under_an_optional_prefix(fake_aws):
    sync.main(["--bucket", "b", "list"])
    sync.main(["--bucket", "b", "list", "/trusted-dynunet-v1/"])
    assert fake_aws() == [["s3", "ls", "s3://b/outputs/"], ["s3", "ls", "s3://b/outputs/trusted-dynunet-v1/"]]


def test_after_run_push_gives_up_after_its_time_limit(tmp_path, monkeypatch, fake_aws, caplog):
    root, run = _run_dir(tmp_path)
    monkeypatch.setenv("FAKE_AWS_SLEEP", "60")
    with caplog.at_level(logging.WARNING, logger="sonovision.cli.sync"):
        sync_after_run({"after_run": "records", "timeout_s": 3}, run, root)  # well above interpreter start-up
    assert "gave up after 3.0 s" in caplog.text and len(fake_aws()) == 1
    monkeypatch.delenv("FAKE_AWS_SLEEP")
    with caplog.at_level(logging.WARNING, logger="sonovision.cli.sync"):
        sync_after_run({"after_run": "records", "timeout_s": "soon"}, run, root)  # bad limits are logged, not raised
        sync_after_run({"after_run": "records", "timeout_s": [600]}, run, root)
    assert caplog.text.count("post-run sync skipped") == 2 and len(fake_aws()) == 1
    sync_after_run({"after_run": "records", "timeout_s": 0}, run, root)  # 0 and null mean no limit
    sync_after_run({"after_run": "records", "timeout_s": None}, run, root)
    assert len(fake_aws()) == 3


def test_artefact_tier_carries_the_viewer_exports():
    assert {"*.vti", "*.stl"} <= set(sync.ARTEFACT_PATTERNS)
    args = filter_args("artefacts")
    included = [a for i, a in enumerate(args) if i and args[i - 1] == "--include"]
    assert "*.vti" in included and "*.stl" in included and "*.ckpt" not in included


def test_main_reports_an_aws_that_cannot_be_executed(tmp_path, monkeypatch):
    bin_dir = tmp_path / "broken"
    bin_dir.mkdir()
    broken = bin_dir / "aws"
    broken.write_bytes(b"\x00\x01 not a program")
    broken.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))
    root, run = _run_dir(tmp_path)
    with pytest.raises(SystemExit, match="could not be run"):
        sync.main(["--output-root", str(root), "push", str(run)])


def test_help_mentions_every_subcommand(capsys):
    with pytest.raises(SystemExit, match="0"):
        sync.main(["--help"])
    text = capsys.readouterr().out
    for word in ("push", "pull", "push-cache", "pull-cache", "list", str(Path("outputs"))):
        assert word in text
