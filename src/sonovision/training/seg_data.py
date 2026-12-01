"""Supervised subject-level data preparation from independently reconstructed ultrasound.

Reference intensities are never used. This adapter is restricted to synthetic software
fixtures, whose simulated labels provide explicit supervision only after sweep-only
reconstruction. Real evaluation references cannot be repurposed here. Test subjects are
absent from fit setup. Missing label support and padding use ignore label ``-1``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import lightning.pytorch as pl
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from sonovision.data.datasets.base import SweepDataset, subject_level_split
from sonovision.data.types import Volume
from sonovision.geometry.resample import resample_reference
from sonovision.recon.base import Reconstructor
from sonovision.recon.cache import ReconstructionCache, reconstruct


def reconstructed_training_subject(
    dataset: SweepDataset,
    reconstructor: Reconstructor,
    subject_id: str,
    *,
    cache: ReconstructionCache | None = None,
    whole_organ: bool = True,
    num_classes: int = 2,
) -> tuple[Volume, np.ndarray, dict[str, Any]]:
    """One subject's sweep-only reconstruction (all frames, masks stripped) and its int64 training target.

    The target is the reference label resampled onto the reconstruction grid, ``-1`` where the reference
    has no support. Shared by the DynUNet data module and the nnU-Net export, so both train on the same
    images and targets.
    """
    case = dataset.load(subject_id)
    if case.reference_label_volume is None:
        raise ValueError(f"Subject {subject_id} lacks supervised reference labels")
    if np.any(case.reference_label_volume.array < 0):
        raise ValueError(f"Subject {subject_id} reference label IDs must be non-negative")
    if case.reference_label_volume.kind != "label":
        raise ValueError(f"Subject {subject_id} reference target must be a label volume")
    # Strip evaluation masks and generator parameters before reconstructing.
    sweep = replace(
        case.sweep,
        masks=None,
        labels=None,
        metadata={
            "synthetic": dataset.is_synthetic,
            "dataset": dataset.name,
        },
    )
    reconstruction, record = reconstruct(reconstructor, sweep, cache=cache, volume_only=True)
    target, valid = resample_reference(case.reference_label_volume, reconstruction.volume.grid)
    if not valid.any():
        raise ValueError(f"Subject {subject_id} has no reference label overlap with reconstructed grid")
    labels = (target.array > 0).astype(np.int64) if whole_organ else target.array.astype(np.int64)
    if (labels[valid] < 0).any() or (labels[valid] >= num_classes).any():
        raise ValueError(f"Subject {subject_id} target IDs do not match num_classes={num_classes}")
    labels[~valid] = -1
    info = {
        "grid": reconstruction.volume.grid.to_dict(),
        "valid_target_voxels": int(valid.sum()),
        "fit_seconds": reconstruction.fit_seconds,
        "coverage_fraction": reconstruction.extras.get("coverage_fraction"),
        "reconstruction_cache": None if record is None else record.to_dict(),
    }
    return reconstruction.volume, labels, info


class _SegmentationPatches(Dataset):
    def __init__(
        self,
        subjects: list[dict[str, Any]],
        patch_size_zyx: tuple[int, int, int],
        patches_per_subject: int,
        seed: int,
        training: bool,
    ) -> None:
        self.subjects = subjects
        self.patch_size_zyx = patch_size_zyx
        self.patches_per_subject = patches_per_subject if training else 1
        self.seed = seed
        self.training = training
        # Shared-memory epoch propagates to DataLoader worker copies before every epoch.
        self._epoch = torch.zeros((), dtype=torch.int64).share_memory_()

    def set_epoch(self, epoch: int) -> None:
        self._epoch.fill_(epoch)

    def __len__(self) -> int:
        return len(self.subjects) * self.patches_per_subject

    def __getitem__(self, index: int) -> dict[str, Any]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        subject = self.subjects[index // self.patches_per_subject]
        image, target = subject["image"], subject["target"]
        if not self.training:
            # Validation uses the entire physical grid through sliding-window inference.
            return {"image": image, "target": target, "subject_id": subject["subject_id"]}
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(self._epoch), index]))
        padding = [max(0, roi - size) for roi, size in zip(self.patch_size_zyx, image.shape[1:], strict=True)]
        # Right padding preserves index positions; spatial metadata is retained on prepared subjects.
        pad = (0, padding[2], 0, padding[1], 0, padding[0])
        image = F.pad(image, pad, value=0)
        target = F.pad(target, pad, value=-1)
        starts = [
            int(rng.integers(size - roi + 1)) for roi, size in zip(self.patch_size_zyx, image.shape[1:], strict=True)
        ]
        slices = (slice(None), *(slice(start, start + n) for start, n in zip(starts, self.patch_size_zyx, strict=True)))
        image, target = image[slices], target[slices]
        # Joint flips do not change the categorical target or leak reference intensities.
        axes = tuple(i + 1 for i in range(3) if rng.random() < 0.5)
        if axes:
            image, target = torch.flip(image, axes), torch.flip(target, axes)
        return {"image": image, "target": target, "subject_id": subject["subject_id"]}


class SegmentationDataModule(pl.LightningDataModule):
    """Prepare disjoint subjects and reproducible augmented training patches.

    Supported datasets are synthetic ones and adapters declaring
    ``reference_labels_trainable=True``. Other real SweepCase references remain
    evaluation-only. Splits are expected to respect ``dataset.groups``.

    ``whole_organ=True`` merges all positive phantom tissue labels into class 1, explicitly
    including vessels/cysts inside the generic organ. ``False`` preserves tissue IDs and
    requires ``num_classes`` and class names to match the dataset. No oracle-intensity mode
    is provided: every image is the result of sweep-only reconstruction.
    """

    def __init__(
        self,
        dataset: SweepDataset,
        reconstructor: Reconstructor,
        split_fractions: tuple[float, float, float] = (0.7, 0.15, 0.15),
        split_seed: int = 0,
        splits: Mapping[str, Sequence[str]] | None = None,
        patch_size_zyx: Sequence[int] = (16, 16, 16),
        batch_size: int = 1,
        patches_per_subject: int = 2,
        seed: int = 0,
        whole_organ: bool = True,
        num_classes: int = 2,
        num_workers: int = 0,
        cache: ReconstructionCache | None = None,
    ) -> None:
        super().__init__()
        if not (dataset.is_synthetic or dataset.reference_labels_trainable):
            raise ValueError(
                "Segmentation training uses synthetic datasets or adapters that explicitly declare "
                "reference_labels_trainable=True (datasets released for supervised segmentation research). "
                "Other real SweepCase reference labels are evaluation-only."
            )
        for name, value, minimum in (
            ("batch_size", batch_size, 1),
            ("patches_per_subject", patches_per_subject, 1),
            ("num_workers", num_workers, 0),
            ("seed", seed, 0),
            ("split_seed", split_seed, 0),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if len(patch_size_zyx) != 3 or any(not isinstance(n, int) or n < 8 or n % 4 for n in patch_size_zyx):
            raise ValueError("patch_size_zyx must contain three integers >=8 divisible by 4")
        if not isinstance(num_classes, int) or num_classes < 2 or (whole_organ and num_classes != 2):
            raise ValueError("whole_organ requires num_classes=2; multiclass requires num_classes>=2")
        self.dataset = dataset
        self.reconstructor = reconstructor
        self.cache = cache
        self.splits = (
            subject_level_split(dataset.subject_ids, split_fractions, split_seed, dataset.groups)
            if splits is None
            else {name: list(ids) for name, ids in splits.items()}
        )
        self._validate_splits()
        self.patch_size_zyx = (int(patch_size_zyx[0]), int(patch_size_zyx[1]), int(patch_size_zyx[2]))
        self.batch_size = batch_size
        self.patches_per_subject = patches_per_subject
        self.seed = seed
        self.whole_organ = whole_organ
        self.num_classes = num_classes
        self.num_workers = num_workers
        self._prepared: dict[str, list[dict[str, Any]]] = {}
        self._datasets: dict[str, _SegmentationPatches] = {}
        self.manifest: dict[str, Any] = {
            "splits": self.splits,
            "split_seed": split_seed,
            "seed": seed,
            "image_source": "sweep_only_reconstruction",
            "target_source": "simulated_training_labels" if dataset.is_synthetic else "dataset_reference_labels",
            "synthetic_supervision": bool(dataset.is_synthetic),
            "whole_organ": whole_organ,
            "num_classes": num_classes,
            "subjects": {},
            "synthetic": dataset.is_synthetic,
            "reconstruction": reconstructor.info.to_dict(),
            "reconstruction_cache": None if cache is None else cache.describe(),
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
        if split in self._datasets:
            return
        if not self.splits[split]:
            raise ValueError(f"Cannot prepare empty {split} split; supervised training needs >=3 independent subjects")
        prepared = []
        for subject_id in self.splits[split]:
            volume, labels, info = reconstructed_training_subject(
                self.dataset,
                self.reconstructor,
                subject_id,
                cache=self.cache,
                whole_organ=self.whole_organ,
                num_classes=self.num_classes,
            )
            prepared.append(
                {
                    "subject_id": subject_id,
                    "image": torch.from_numpy(volume.array.copy()).unsqueeze(0).float(),
                    "target": torch.from_numpy(labels).unsqueeze(0),
                }
            )
            self.manifest["subjects"][subject_id] = {"split": split, **info}
        self._prepared[split] = prepared
        self._datasets[split] = _SegmentationPatches(
            prepared,
            self.patch_size_zyx,
            self.patches_per_subject,
            self.seed,
            training=split == "train",
        )

    def setup(self, stage: str | None = None) -> None:
        if stage in {None, "fit"}:
            self._prepare("train")
            self._prepare("val")
        elif stage == "validate":
            self._prepare("val")
        elif stage == "test":
            self._prepare("test")
        else:
            raise ValueError(f"Unsupported segmentation data stage {stage!r}")

    def set_epoch(self, epoch: int) -> None:
        if "train" in self._datasets:
            self._datasets["train"].set_epoch(epoch)

    def _loader(self, split: str, *, shuffle: bool = False) -> DataLoader:
        if split not in self._datasets:
            raise RuntimeError(f"Call setup before requesting {split} data")
        generator = torch.Generator().manual_seed(self.seed)
        return DataLoader(
            self._datasets[split],
            batch_size=self.batch_size if split == "train" else 1,
            shuffle=shuffle,
            num_workers=self.num_workers,
            generator=generator,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader("train", shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader("val")

    def test_dataloader(self) -> DataLoader:
        return self._loader("test")
