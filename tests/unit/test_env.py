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


def test_patch_restores_new_directories_spaced_paths_and_crlf_files(tmp_path, repo):
    (repo / "src" / "crlf.cfg").write_bytes(b"a = 1\r\nb = 2\r\n")
    _git(repo, "add", "src/crlf.cfg")
    _git(repo, "-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-q", "-m", "crlf")
    (repo / "src" / "crlf.cfg").write_bytes(b"a = 1\r\nb = 3\r\n")
    (repo / "src" / "newpkg").mkdir()
    (repo / "src" / "newpkg" / "__init__.py").write_text("")
    (repo / "src" / "newpkg" / "core.py").write_text("z = 4\n")
    (repo / "src" / "b c.py").write_text("w = 5\n")
    git = json.loads(save_environment_info(tmp_path / "run", repo).read_text())["git"]
    # Every file of an untracked directory is listed, and paths are not quoted.
    assert {"src/newpkg/__init__.py", "src/newpkg/core.py", "src/b c.py"} <= set(git["untracked"])
    assert "diff_skipped" not in git
    patch = tmp_path / "run" / DIFF_FILE
    assert git["diff_sha256"] == __import__("hashlib").sha256(patch.read_bytes()).hexdigest()
    _git(repo, "checkout", "-q", "--", "src/crlf.cfg")
    shutil.rmtree(repo / "src" / "newpkg")
    (repo / "src" / "b c.py").unlink()
    _git(repo, "apply", str(patch))
    assert (repo / "src" / "crlf.cfg").read_bytes() == b"a = 1\r\nb = 3\r\n"
    assert (repo / "src" / "newpkg" / "core.py").read_text() == "z = 4\n"
    assert (repo / "src" / "b c.py").read_text() == "w = 5\n"


def test_untracked_source_too_large_for_the_patch_is_recorded(tmp_path, repo, monkeypatch):
    import sonovision.utils.env as env

    monkeypatch.setattr(env, "_UNTRACKED_MAX_BYTES", 10)
    (repo / "src" / "big.py").write_text("x" * 100)
    (repo / "src" / "a.py").write_text("x = 2\n")
    git = json.loads(save_environment_info(tmp_path / "run", repo).read_text())["git"]
    assert git["diff_skipped"] == ["src/big.py"]
    assert "x" * 100 not in (tmp_path / "run" / DIFF_FILE).read_text()
