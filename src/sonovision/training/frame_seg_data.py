"""Supervised 2D frame data for the frames route: the train and validation subjects' frames and masks.

Expert frame masks are training targets here, and only here: they come from the subjects of the
``train`` and ``val`` splits, are never loaded for ``test`` subjects, and never reach inference (the
frame segmenter refuses masked sweeps). The split can be pinned to an earlier run's ``splits.json``
(``splits_file``) so the 2D model trains on exactly the 3D model's train subjects; a mismatch is an
error, never a silent re-split. Every frame of a training subject is used (they are never
evaluated); validation uses every frame of the validation subjects.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import lightning.pytorch as pl
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from sonovision.data.datasets.base import SweepDataset

AUGMENTATIONS = ("none", "lateral_flip")


class _Frames(Dataset):
    def __init__(self, images: torch.Tensor, targets: torch.Tensor, seed: int, augment: str) -> None:
        self.images, self.targets = images, targets
        self.seed, self.augment = seed, augment
        # Shared-memory epoch propagates to DataLoader worker copies before every epoch.
        self._epoch = torch.zeros((), dtype=torch.int64).share_memory_()

    def set_epoch(self, epoch: int) -> None:
        self._epoch.fill_(epoch)

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def __getitem__(self, index: int) -> dict[str, Any]:
        image, target = self.images[index], self.targets[index]
        if self.augment == "lateral_flip":
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(self._epoch), index]))
            # Lateral (column) flip only: depth order carries attenuation and shadowing, never flipped.
            if rng.random() < 0.5:
                image, target = torch.flip(image, (-1,)), torch.flip(target, (-1,))
        return {"image": image, "target": target}


def splits_from_file(path: str | Path) -> dict[str, list[str]]:
    """The ``splits`` mapping of a run's ``splits.json``."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    splits = raw.get("splits", raw)
    return {name: [str(s) for s in splits[name]] for name in ("train", "val", "test")}


class FrameSegmentationDataModule(pl.LightningDataModule):
    """Frames ``[1,H,W]`` and binary targets of the train/val subjects, with seeded lateral flips."""

    def __init__(
        self,
        dataset: SweepDataset,
        splits: Mapping[str, Sequence[str]],
        *,
        splits_file: str | Path | None = None,
        batch_size: int = 32,
        seed: int = 0,
        num_workers: int = 0,
        augment: str = "lateral_flip",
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
        if augment not in AUGMENTATIONS:
            raise ValueError(f"augment must be one of {AUGMENTATIONS}")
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
        self.batch_size, self.seed, self.num_workers, self.augment = batch_size, seed, num_workers, augment
        self.frame_shape_hw: tuple[int, int] | None = None
        self.frame_spacing_rc: tuple[float, float] | None = None
        self.loaded_subjects: list[str] = []
        self._datasets: dict[str, _Frames] = {}
        self.manifest: dict[str, Any] = {
            "splits": self.splits,
            "splits_file": None if splits_file is None else str(splits_file),
            "splits_file_sha256": self.splits_file_sha256,
            "seed": seed,
            "augment": augment,
            "image_source": "dataset frames (2D), every frame of each train/val subject",
            "target_source": "simulated_training_labels" if dataset.is_synthetic else "dataset_frame_masks",
            "target_semantics": "whole organ: every nonzero mask label is foreground",
            "synthetic": dataset.is_synthetic,
            "test_subjects_loaded": False,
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
        images, targets = [], []
        for subject_id in self.splits[split]:
            if subject_id in self.splits["test"]:  # defensive: splits are validated disjoint
                raise RuntimeError(f"test subject {subject_id} reached frame training")
            sweep = self.dataset.load(subject_id).sweep
            if sweep.masks is None:
                raise ValueError(f"Subject {subject_id} has no frame masks to train on")
            if np.any(sweep.masks < 0):
                raise ValueError(f"Subject {subject_id} frame mask IDs must be non-negative")
            if self.frame_shape_hw is None:
                self.frame_shape_hw, self.frame_spacing_rc = sweep.frame_shape_hw, sweep.spacing_rc
            elif sweep.frame_shape_hw != self.frame_shape_hw or not np.allclose(
                sweep.spacing_rc, self.frame_spacing_rc or (0.0, 0.0), rtol=0, atol=1e-9
            ):
                raise ValueError(
                    f"Subject {subject_id} frames are {sweep.frame_shape_hw} at {sweep.spacing_rc} mm, not "
                    f"{self.frame_shape_hw} at {self.frame_spacing_rc} mm: one frame lattice per model"
                )
            foreground = sweep.masks > 0
            images.append(torch.from_numpy(np.asarray(sweep.images, dtype=np.float32)).unsqueeze(1))
            # uint8 in memory (about 1/8 of int64); the module casts each batch to class indices.
            targets.append(torch.from_numpy(foreground.astype(np.uint8)).unsqueeze(1))
            self.loaded_subjects.append(subject_id)
            self.manifest["subjects"][subject_id] = {
                "split": split,
                "frames": len(sweep),
                "foreground_frames": int(foreground.reshape(len(sweep), -1).any(axis=1).sum()),
                "foreground_fraction": float(foreground.mean()),
            }
        self.manifest["frame_shape_hw"] = list(self.frame_shape_hw or ())
        self.manifest["frame_spacing_rc"] = list(self.frame_spacing_rc or ())
        self._datasets[split] = _Frames(
            torch.cat(images), torch.cat(targets), self.seed, self.augment if split == "train" else "none"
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
