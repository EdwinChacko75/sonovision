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
