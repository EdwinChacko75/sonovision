"""Pretrained encoder weights from local files only.

Weights are fetched by hand into ``paths.weights_dir`` (gitignored; never committed or pushed) and are
never downloaded at run time: a missing file is an error that names the file and where it comes from.
What was loaded is recorded with the model (``pretrained_weights`` in the checkpoint hyperparameters
and in every run's metadata): name, source URL, SHA-256, licence and whether the weights are limited to
research use.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from sonovision.seg.frame_models import Backbone

_FIELDS = ("name", "file", "source_url", "licence", "research_only", "sha256")


@dataclass(frozen=True)
class PretrainedWeights:
    """Provenance of one weight file. ``sha256`` pins the file when set (a mismatch is an error)."""

    name: str
    file: str
    source_url: str
    licence: str
    research_only: bool
    sha256: str | None = None

    def __post_init__(self) -> None:
        for field in ("name", "file", "source_url", "licence"):
            if not isinstance(getattr(self, field), str) or not getattr(self, field):
                raise ValueError(f"pretrained_weights.{field} must be a non-empty string")
        if Path(self.file).name != self.file:
            raise ValueError("pretrained_weights.file is a file name inside the weights directory, not a path")
        if not isinstance(self.research_only, bool):
            raise ValueError("pretrained_weights.research_only must be true or false")
        if self.sha256 is not None and (len(self.sha256) != 64 or set(self.sha256) - set("0123456789abcdef")):
            raise ValueError("pretrained_weights.sha256 must be a lower-case SHA-256 or null")

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> PretrainedWeights:
        unknown = set(config) - set(_FIELDS) - {"loaded"}
        missing = set(_FIELDS[:-1]) - set(config)
        if unknown or missing:
            raise ValueError(
                f"pretrained_weights needs {list(_FIELDS[:-1])} (and optionally sha256); "
                f"missing {sorted(missing)}, unknown {sorted(unknown)}"
            )
        return cls(
            name=config["name"],
            file=config["file"],
            source_url=config["source_url"],
            licence=config["licence"],
            research_only=config["research_only"],
            sha256=config.get("sha256"),
        )

    def resolve(self, weights_dir: str | Path | None) -> Path:
        """The local file; raises when it is absent (nothing is ever downloaded)."""
        if weights_dir is None:
            raise FileNotFoundError(
                f"pretrained weights {self.name!r} need a weights directory (paths.weights_dir) holding {self.file}"
            )
        path = Path(weights_dir) / self.file
        if not path.is_file():
            raise FileNotFoundError(
                f"pretrained weights {self.name!r} are not at {path}. Download {self.source_url} by hand into "
                f"{Path(weights_dir)} (licence: {self.licence}); weights are never downloaded at run time."
            )
        return path

    def record(self, sha256: str) -> dict[str, Any]:
        """What goes into checkpoints and run metadata once the file has been loaded."""
        return {**asdict(self), "sha256": sha256, "loaded": True}


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_pretrained_encoder(
    backbone: Backbone, weights: PretrainedWeights, weights_dir: str | Path | None
) -> dict[str, Any]:
    """Load ``weights`` from ``weights_dir`` into the backbone's encoder; returns the provenance record."""
    if backbone.encoder is None or backbone.encoder_state is None:
        raise ValueError("this backbone is trained from scratch and takes no pretrained weights")
    path = weights.resolve(weights_dir)
    digest = file_sha256(path)
    if weights.sha256 is not None and digest != weights.sha256:
        raise ValueError(f"{path} has SHA-256 {digest}, not the pinned {weights.sha256}: not the expected file")
    state = backbone.encoder_state(torch.load(path, map_location="cpu", weights_only=True))
    backbone.encoder.load_state_dict(dict(state))
    return weights.record(digest)
