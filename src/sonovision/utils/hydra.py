"""Hydra entrypoint support for the source checkout and explicit config directories."""

import os
from pathlib import Path


def config_directory() -> str:
    directory = Path(os.environ.get("SONOVISION_CONFIG_DIR", Path(__file__).resolve().parents[3] / "configs"))
    if not (directory / "config.yaml").is_file():
        raise FileNotFoundError("SonoVision configs not found: run from a source checkout or set SONOVISION_CONFIG_DIR")
    return str(directory)
