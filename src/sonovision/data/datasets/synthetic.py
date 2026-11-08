"""Deterministic, on-demand synthetic subjects; references stay in SweepCase."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from omegaconf import OmegaConf

from sonovision.data.datasets.base import SweepCase, SweepDataset
from sonovision.data.synthetic import PHANTOM_LABELS, FrameSimConfig, PhantomConfig, SweepSpec, generate_synthetic_case


def _plain(value: Any) -> Any:
    """Convert Hydra nodes recursively before provenance enters JSON-facing dataclasses."""
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, str):
        return [_plain(item) for item in value]
    return value


class SyntheticSweepDataset(SweepDataset):
    """Generate software fixtures from a stable subject-id → seed mapping.

    This generic phantom is neither an anatomical liver model nor a validated acoustic
    simulator. Independent subjects use different random seeds; no references enter fit.
    """

    name = "synthetic"
    is_synthetic = True
    labels = dict(PHANTOM_LABELS)

    def __init__(
        self,
        n_subjects: int = 5,
        base_seed: int = 1000,
        phantom: Mapping[str, Any] | PhantomConfig | None = None,
        frames: Mapping[str, Any] | FrameSimConfig | None = None,
        sweeps: Sequence[Mapping[str, Any] | SweepSpec] | None = None,
    ) -> None:
        if isinstance(n_subjects, bool) or not isinstance(n_subjects, int) or n_subjects < 1:
            raise ValueError("n_subjects must be a positive integer")
        if isinstance(base_seed, bool) or not isinstance(base_seed, int) or base_seed < 0:
            raise ValueError("base_seed must be a non-negative integer")
        self.n_subjects = n_subjects
        self.base_seed = base_seed
        self.phantom = phantom if isinstance(phantom, PhantomConfig) else PhantomConfig(**_plain(phantom or {}))
        self.frames = frames if isinstance(frames, FrameSimConfig) else FrameSimConfig(**_plain(frames or {}))
        self.sweeps = (
            None if sweeps is None else [s if isinstance(s, SweepSpec) else SweepSpec(**_plain(s)) for s in sweeps]
        )
        if self.sweeps is not None and not self.sweeps:
            raise ValueError("At least one acquisition sweep is required")
        if self.sweeps is not None and any(s.n_frames < 1 for s in self.sweeps):
            raise ValueError("Each acquisition must contain frames")
        self._seeds = {f"synthetic_{base_seed + i:06d}": base_seed + i for i in range(n_subjects)}

    @property
    def subject_ids(self) -> list[str]:
        return sorted(self._seeds)

    def load(self, subject_id: str) -> SweepCase:
        if subject_id not in self._seeds:
            raise KeyError(subject_id)
        generated = generate_synthetic_case(
            self.phantom, self.sweeps, self.frames, seed=self._seeds[subject_id], subject_id=subject_id
        )
        return SweepCase(
            sweep=generated.sweep,
            reference_label_volume=generated.label_volume,
            reference_intensity_volume=generated.intensity_volume,
            metadata={"synthetic": True, "seed": self._seeds[subject_id], "generator_config": generated.config},
        )
