"""Supervised 2D frame data for the frames route: the train and validation subjects' frames and masks.

Expert frame masks are training targets here, and only here: they come from the subjects of the
``train`` and ``val`` splits, are never loaded for ``test`` subjects, and never reach inference (the
frame segmenter refuses masked sweeps). The split can be pinned to an earlier run's ``splits.json``
(``splits_file``) so the 2D model trains on exactly the 3D model's train subjects; a mismatch is an
error, never a silent re-split. Every frame of a training subject is used (they are never
evaluated); validation uses every frame of the validation subjects.

``cache_dir`` keeps each subject's frames, binary masks and sweep and frame ids as an NPZ keyed by
``cache_config``, the resolved ``data`` configuration that builds the adapter (frame lattice, sweeps,
annotator, downsampling, beam...), so further seeds, models and the nnU-Net frames export skip
reslicing (about a minute per TRUSTED kidney). The key does not hash the raw source files: clear the
directory if the raw data change. Entries are derived from the dataset and carry its licence; keep
them under ``data/`` (TRUSTED DUA).

Augmentation is a :class:`~sonovision.training.frame_augment.FrameAugment` (default: the parity
recipe, a lateral flip). ``in_channels=3`` gives every frame its previous and next frame of the same
acquisition sweep as channels (2.5D); training skips neighbours with probability ``neighbour_drop``
to mimic the frames withheld at inference.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightning.pytorch as pl
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from sonovision.data.datasets.base import SweepDataset
from sonovision.seg.frame_models.neighbours import gapped_neighbours, sweep_groups
from sonovision.training.frame_augment import FrameAugment

#: 2: entries also keep ``sweep_ids`` and ``frame_ids`` (2.5D neighbours, nnU-Net case names).
FRAMES_CACHE_SCHEMA = 2
#: The parity recipe: a lateral flip with probability 0.5 and nothing else.
PARITY_AUGMENT = FrameAugment()


@dataclass(frozen=True)
class SubjectFrames:
    """One subject's frames ``[N, H, W]`` float32, foreground ``[N, H, W]`` uint8 and per-frame ids."""

    images: np.ndarray
    foreground: np.ndarray
    spacing_rc: tuple[float, float]
    sweep_ids: list[str]
    frame_ids: list[str]
    cache_hit: bool


def frames_cache_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """The data configuration that identifies a subject's frames (the subject filter and the
    validation switch do not change them)."""
    return {k: v for k, v in (config or {}).items() if k not in ("subjects", "validate")}


def frames_cache_path(
    cache_dir: str | Path, dataset: SweepDataset, cache_config: Mapping[str, Any], subject_id: str
) -> Path:
    payload = {
        "schema": FRAMES_CACHE_SCHEMA,
        "adapter": f"{type(dataset).__module__}.{type(dataset).__qualname__}",
        "data_config": frames_cache_config(cache_config),
        "subject": subject_id,
    }
    key = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    return Path(cache_dir) / f"{subject_id}__{key[:16]}.npz"


def load_subject_frames(
    dataset: SweepDataset,
    subject_id: str,
    *,
    cache_dir: str | Path | None = None,
    cache_config: Mapping[str, Any] | None = None,
) -> SubjectFrames:
    """A subject's frames and whole-organ masks, from the frame cache when it has them.

    Only training code calls this (the data module and the nnU-Net frames export), and only for train
    and validation subjects: the masks are training targets.
    """
    if cache_dir is not None and cache_config is None:
        raise ValueError("cache_dir needs cache_config (the data configuration that builds the frames)")
    path = None if cache_dir is None else frames_cache_path(cache_dir, dataset, cache_config or {}, subject_id)
    if path is not None and path.is_file():
        with np.load(path, allow_pickle=False) as record:
            if int(record["schema"]) == FRAMES_CACHE_SCHEMA:
                spacing = record["spacing_rc"]
                return SubjectFrames(
                    record["images"],
                    record["foreground"],
                    (float(spacing[0]), float(spacing[1])),
                    [str(s) for s in record["sweep_ids"]],
                    [str(s) for s in record["frame_ids"]],
                    True,
                )
    sweep = dataset.load(subject_id).sweep
    if sweep.masks is None:
        raise ValueError(f"Subject {subject_id} has no frame masks to train on")
    if np.any(sweep.masks < 0):
        raise ValueError(f"Subject {subject_id} frame mask IDs must be non-negative")
    frames = SubjectFrames(
        np.ascontiguousarray(sweep.images, dtype=np.float32),
        (sweep.masks > 0).astype(np.uint8),
        sweep.spacing_rc,
        [str(s) for s in sweep.sweep_ids or []],
        [str(s) for s in sweep.frame_ids or []],
        False,
    )
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        with temporary.open("wb") as stream:
            np.savez(
                stream,
                schema=np.int64(FRAMES_CACHE_SCHEMA),
                images=frames.images,
                foreground=frames.foreground,
                spacing_rc=np.asarray(frames.spacing_rc, dtype=np.float64),
                sweep_ids=np.asarray(frames.sweep_ids, dtype=np.str_),
                frame_ids=np.asarray(frames.frame_ids, dtype=np.str_),
            )
        os.replace(temporary, path)
    return frames


class _Frames(Dataset):
    """Frames ``[N, 1, H, W]`` with targets; ``groups`` (frame indices per sweep) turns on 2.5D input."""

    def __init__(
        self,
        images: torch.Tensor,
        targets: torch.Tensor,
        seed: int,
        augment: FrameAugment | None,
        *,
        groups: Sequence[np.ndarray] | None = None,
        neighbour_drop: float = 0.0,
    ) -> None:
        self.images, self.targets = images, targets
        self.seed, self.augment = seed, augment
        self.neighbour_drop = float(neighbour_drop)
        self.groups = None if groups is None else [np.asarray(g, dtype=np.int64) for g in groups]
        if self.groups is not None:
            # Which sweep a frame is in, and where: its neighbours are the sweep's adjacent positions.
            self._group = np.empty(len(images), dtype=np.int64)
            self._position = np.empty(len(images), dtype=np.int64)
            for number, group in enumerate(self.groups):
                self._group[group] = number
                self._position[group] = np.arange(len(group))
        # Shared-memory epoch propagates to DataLoader worker copies before every epoch.
        self._epoch = torch.zeros((), dtype=torch.int64).share_memory_()

    def set_epoch(self, epoch: int) -> None:
        self._epoch.fill_(epoch)

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def __getitem__(self, index: int) -> dict[str, Any]:
        image, target = self.images[index], self.targets[index]
        if self.groups is not None:
            group, position = self.groups[int(self._group[index])], int(self._position[index])
            # Its own generator stream, so the augmentation draws do not depend on the channel count.
            gaps = np.random.default_rng(np.random.SeedSequence([self.seed, int(self._epoch), index, 1]))
            before, after = gapped_neighbours(position, len(group), gaps, self.neighbour_drop)
            image = self.images[[int(group[before]), index, int(group[after])], 0]
        if self.augment is not None:
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(self._epoch), index]))
            image, target = self.augment(image, target, rng)
        return {"image": image, "target": target}


def splits_from_file(path: str | Path) -> dict[str, list[str]]:
    """The ``splits`` mapping of a run's ``splits.json``."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    splits = raw.get("splits", raw)
    return {name: [str(s) for s in splits[name]] for name in ("train", "val", "test")}


class FrameSegmentationDataModule(pl.LightningDataModule):
    """Frames ``[C,H,W]`` (C = 1, or 3 for 2.5D) and binary targets of the train/val subjects.

    ``augment`` is a :class:`FrameAugment`, a mapping of its fields, or ``None`` for no augmentation;
    it applies to training frames only.
    """

    def __init__(
        self,
        dataset: SweepDataset,
        splits: Mapping[str, Sequence[str]],
        *,
        splits_file: str | Path | None = None,
        batch_size: int = 32,
        seed: int = 0,
        num_workers: int = 0,
        augment: FrameAugment | Mapping[str, Any] | None = PARITY_AUGMENT,
        in_channels: int = 1,
        neighbour_drop: float = 0.1,
        cache_dir: str | Path | None = None,
        cache_config: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if not (dataset.is_synthetic or dataset.reference_labels_trainable):
            raise ValueError(
                "Frame segmentation training uses synthetic datasets or adapters that declare "
                "reference_labels_trainable=True; other real frame masks are evaluation-only."
            )
        for name, value, minimum in (("batch_size", batch_size, 1), ("seed", seed, 0), ("num_workers", num_workers, 0)):
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if in_channels not in (1, 3):
            raise ValueError("in_channels must be 1 (the frame) or 3 (the frame and its two sweep neighbours)")
        if not np.isfinite(neighbour_drop) or not 0.0 <= neighbour_drop < 1.0:
            raise ValueError("neighbour_drop must be in [0, 1)")
        self.augment = FrameAugment.from_config(augment)
        self.in_channels, self.neighbour_drop = in_channels, float(neighbour_drop)
        self.dataset = dataset
        self.splits = {name: [str(s) for s in ids] for name, ids in splits.items()}
        self._validate_splits()
        self.splits_file_sha256: str | None = None
        if splits_file is not None:
            pinned = splits_from_file(splits_file)
            for name in ("train", "val", "test"):
                if set(pinned[name]) != set(self.splits[name]):
                    raise ValueError(
                        f"the {name} split differs from {splits_file}: the frame model must train on the "
                        "pinned run's subjects (same dataset, split_fractions and split_seed)"
                    )
            self.splits_file_sha256 = hashlib.sha256(Path(splits_file).read_bytes()).hexdigest()
        self.batch_size, self.seed, self.num_workers = batch_size, seed, num_workers
        if cache_dir is not None and cache_config is None:
            raise ValueError("cache_dir needs cache_config (the data configuration that builds the frames)")
        self.cache_dir = None if cache_dir is None else Path(cache_dir)
        self.cache_config = frames_cache_config(cache_config)
        self.frame_shape_hw: tuple[int, int] | None = None
        self.frame_spacing_rc: tuple[float, float] | None = None
        self.loaded_subjects: list[str] = []
        self._datasets: dict[str, _Frames] = {}
        self.manifest: dict[str, Any] = {
            "splits": self.splits,
            "splits_file": None if splits_file is None else str(splits_file),
            "splits_file_sha256": self.splits_file_sha256,
            "seed": seed,
            "augment": None if self.augment is None else self.augment.describe(),
            "in_channels": in_channels,
            "neighbour_drop": self.neighbour_drop if in_channels == 3 else None,
            "image_source": "dataset frames (2D), every frame of each train/val subject",
            "target_source": "simulated_training_labels" if dataset.is_synthetic else "dataset_frame_masks",
            "target_semantics": "whole organ: every nonzero mask label is foreground",
            "synthetic": dataset.is_synthetic,
            "test_subjects_loaded": False,
            "frames_cache": None if cache_dir is None else str(cache_dir),
            "subjects": {},
        }

    def _validate_splits(self) -> None:
        if set(self.splits) != {"train", "val", "test"}:
            raise ValueError("splits must contain train, val and test")
        all_ids = [subject for ids in self.splits.values() for subject in ids]
        if len(set(all_ids)) != len(all_ids):
            raise ValueError("Subject splits must be disjoint with no duplicates")
        if set(all_ids) != set(self.dataset.subject_ids):
            raise ValueError("Subject splits must contain every known dataset subject exactly once")
        if self.dataset.groups is not None:
            # Both kidneys of a patient stay on one side (the 3D data module's rule).
            if set(all_ids) - set(self.dataset.groups):
                raise ValueError("Patient groups must cover every dataset subject")
            owners: dict[str, str] = {}
            for split, subjects in self.splits.items():
                for subject in subjects:
                    group = str(self.dataset.groups[subject])
                    if group in owners and owners[group] != split:
                        raise ValueError(f"Patient group {group!r} crosses {owners[group]} and {split} splits")
                    owners[group] = split

    def _prepare(self, split: str) -> None:
        if split == "test":
            raise ValueError("frame training never loads test subjects; evaluate the frames route instead")
        if split in self._datasets:
            return
        if not self.splits[split]:
            raise ValueError(f"Cannot prepare an empty {split} split")
        images, targets, offset = [], [], 0
        groups: list[np.ndarray] = []
        for subject_id in self.splits[split]:
            if subject_id in self.splits["test"]:  # defensive: splits are validated disjoint
                raise RuntimeError(f"test subject {subject_id} reached frame training")
            subject = load_subject_frames(
                self.dataset, subject_id, cache_dir=self.cache_dir, cache_config=self.cache_config
            )
            frames, foreground, spacing_rc = subject.images, subject.foreground, subject.spacing_rc
            shape_hw = (int(frames.shape[1]), int(frames.shape[2]))
            if self.frame_shape_hw is None:
                self.frame_shape_hw, self.frame_spacing_rc = shape_hw, spacing_rc
            elif shape_hw != self.frame_shape_hw or not np.allclose(
                spacing_rc, self.frame_spacing_rc or (0.0, 0.0), rtol=0, atol=1e-9
            ):
                raise ValueError(
                    f"Subject {subject_id} frames are {shape_hw} at {spacing_rc} mm, not "
                    f"{self.frame_shape_hw} at {self.frame_spacing_rc} mm: one frame lattice per model"
                )
            images.append(torch.from_numpy(frames).unsqueeze(1))
            # uint8 in memory (about 1/8 of int64); the module casts each batch to class indices.
            targets.append(torch.from_numpy(foreground).unsqueeze(1))
            # Neighbours never cross a sweep or a subject.
            groups.extend(group + offset for group in sweep_groups(subject.sweep_ids or None, len(frames)))
            offset += len(frames)
            self.loaded_subjects.append(subject_id)
            self.manifest["subjects"][subject_id] = {
                "split": split,
                "frames": len(frames),
                "foreground_frames": int(foreground.reshape(len(frames), -1).any(axis=1).sum()),
                "foreground_fraction": float(foreground.mean()),
                "frames_cache_hit": subject.cache_hit,
            }
        self.manifest["frame_shape_hw"] = list(self.frame_shape_hw or ())
        self.manifest["frame_spacing_rc"] = list(self.frame_spacing_rc or ())
        training = split == "train"
        self._datasets[split] = _Frames(
            torch.cat(images),
            torch.cat(targets),
            self.seed,
            self.augment if training else None,
            groups=groups if self.in_channels == 3 else None,
            # Validation frames keep their adjacent neighbours, so the monitor is deterministic.
            neighbour_drop=self.neighbour_drop if training else 0.0,
        )

    def setup(self, stage: str | None = None) -> None:
        if stage in {None, "fit"}:
            self._prepare("train")
            self._prepare("val")
        elif stage == "validate":
            self._prepare("val")
        elif stage == "test":
            self._prepare("test")  # raises: test subjects are never loaded for training
        else:
            raise ValueError(f"Unsupported frame data stage {stage!r}; test subjects are never loaded here")

    def set_epoch(self, epoch: int) -> None:
        if "train" in self._datasets:
            self._datasets["train"].set_epoch(epoch)

    def _loader(self, split: str, *, shuffle: bool) -> DataLoader:
        if split not in self._datasets:
            raise RuntimeError(f"Call setup before requesting {split} data")
        return DataLoader(
            self._datasets[split],
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            generator=torch.Generator().manual_seed(self.seed),
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader("train", shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader("val", shuffle=False)
