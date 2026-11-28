"""Exercise cloud/remote wrappers with local stubs and benign credential markers."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def _stub(directory, name, script):
    path = directory / name
    path.write_text(f"#!{sys.executable}\n{script}")
    path.chmod(0o755)


@pytest.mark.parametrize("failure", ["none", "aws", "ssh"])
def test_credentials_are_private_and_cleaned_up_on_success_and_failure(tmp_path, failure):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    temporary = tmp_path / "temporary"
    temporary.mkdir()
    result = tmp_path / "result.json"
    _stub(
        bin_dir,
        "aws",
        """import os, sys
args = sys.argv[1:]
if args[:2] == ['ec2', 'describe-instances']:
    print('127.0.0.1' if 'PublicIpAddress' in ' '.join(args) else 'i-fixture')
elif args[:2] == ['configure', 'export-credentials']:
    print('export AWS_ACCESS_KEY_ID=BENIGN_FIXTURE_MARKER')
    sys.exit(7 if os.environ['FIXTURE_FAILURE'] == 'aws' else 0)
else:
    sys.exit(99)
""",
    )
    _stub(
        bin_dir,
        "ssh",
        """import json, os, stat, sys
from pathlib import Path
assert 'BENIGN_FIXTURE_MARKER' in sys.stdin.read()
paths = list(Path(os.environ['TMPDIR']).glob('sonovision-aws-env.*'))
assert len(paths) == 1
Path(os.environ['FIXTURE_RESULT']).write_text(json.dumps({'mode': stat.S_IMODE(paths[0].stat().st_mode)}))
sys.exit(9 if os.environ['FIXTURE_FAILURE'] == 'ssh' else 0)
""",
    )
    env = {
        **os.environ,
        "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"],
        "TMPDIR": str(temporary),
        "FIXTURE_RESULT": str(result),
        "FIXTURE_FAILURE": failure,
    }
    completed = subprocess.run(
        ["bash", "-c", 'umask 022; exec bash "$1" push-creds', "fixture", str(REPO / "scripts/aws/instance.sh")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert (completed.returncode == 0) == (failure == "none"), completed.stderr
    assert not list(temporary.glob("sonovision-aws-env.*"))
    if failure == "aws":
        assert not result.exists(), "failed credential export must not overwrite remote credentials"
    else:
        assert json.loads(result.read_text())["mode"] == 0o600


@pytest.mark.parametrize("docker_exit", [0, 7])
def test_dgx_log_and_job_status_preserve_container_exit(tmp_path, docker_exit):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (tmp_path / "results").mkdir()
    result = tmp_path / "job-status.txt"
    _stub(
        bin_dir,
        "ssh",
        """import subprocess, sys
sys.exit(subprocess.run(['bash', '-c', sys.argv[-1]], check=False).returncode)
""",
    )
    _stub(
        bin_dir,
        "tmux",
        """import os, subprocess, sys
from pathlib import Path
if sys.argv[1] == 'new-window':
    status = subprocess.run(['bash', '-c', sys.argv[-1]], check=False).returncode
    Path(os.environ['FIXTURE_RESULT']).write_text(str(status))
# Creating a detached window succeeds independently of the job's eventual status.
""",
    )
    _stub(
        bin_dir,
        "docker",
        """import os, sys
print('fixture container output')
sys.exit(int(os.environ['FIXTURE_DOCKER_EXIT']))
""",
    )
    env = {
        **os.environ,
        "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"],
        "DGX_HOST": "fixture-host",
        "REMOTE_DIR": os.path.relpath(tmp_path, Path.home()),
        "FIXTURE_DOCKER_EXIT": str(docker_exit),
        "FIXTURE_RESULT": str(result),
    }
    completed = subprocess.run(
        ["bash", str(REPO / "scripts/dgx.sh"), "run", "exit-check", "false"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert result.read_text() == str(docker_exit)
    assert (tmp_path / "results/exit-check.log").read_text() == (f"fixture container output\nEXIT={docker_exit}\n")
