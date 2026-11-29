"""Run provenance: a dirty checkout saves its uncommitted code next to environment.json (audit F-10)."""

import json
import shutil
import subprocess

import pytest

from sonovision.utils.env import DIFF_FILE, save_environment_info

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "src" / "a.py").write_text("x = 1\n")
    _git(root, "init", "-q")
    _git(root, "-c", "user.email=t@example.com", "-c", "user.name=t", "add", ".")
    _git(root, "-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-q", "-m", "init")
    return root


def test_clean_checkout_writes_no_diff(tmp_path, repo):
    path = save_environment_info(tmp_path / "run", repo)
    git = json.loads(path.read_text())["git"]
    assert git["dirty"] is False and git["tracked_changes"] is False and "diff_file" not in git
    assert not (tmp_path / "run" / DIFF_FILE).exists()


def test_dirty_checkout_saves_tracked_edits_and_untracked_source(tmp_path, repo):
    (repo / "src" / "a.py").write_text("x = 2\n")
    (repo / "src" / "new.py").write_text("y = 3\n")
    (repo / "notes.txt").write_text("not source\n")
    path = save_environment_info(tmp_path / "run", repo)
    git = json.loads(path.read_text())["git"]
    assert git["dirty"] is True and git["tracked_changes"] is True
    assert git["untracked"] == ["notes.txt", "src/new.py"]
    patch = (tmp_path / "run" / git["diff_file"]).read_text()
    assert "-x = 1" in patch and "+x = 2" in patch and "+y = 3" in patch and "not source" not in patch
    # The patch restores the run's code on a clean checkout of the recorded commit.
    _git(repo, "checkout", "-q", "--", "src/a.py")
    (repo / "src" / "new.py").unlink()
    _git(repo, "apply", str(tmp_path / "run" / DIFF_FILE))
    assert (repo / "src" / "a.py").read_text() == "x = 2\n" and (repo / "src" / "new.py").read_text() == "y = 3\n"


def test_untracked_only_checkout_is_dirty_without_tracked_changes(tmp_path, repo):
    (repo / "notes.txt").write_text("log\n")
    git = json.loads(save_environment_info(tmp_path / "run", repo).read_text())["git"]
    assert git["dirty"] is True and git["tracked_changes"] is False and "diff_file" not in git
