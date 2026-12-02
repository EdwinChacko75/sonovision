"""Write SonoVision data as nnU-Net v2 raw datasets (shared by the 3D volume route and the 2D frames route).

Pure NumPy and SimpleITK: nothing here imports ``nnunetv2``, so CI can test the export without the
optional ``nnunet`` extra. The layout follows nnU-Net's dataset format
(``documentation/dataset_format.md``): ``Dataset{ID:03d}_{name}/imagesTr/{case}_0000.nii.gz``,
``labelsTr/{case}.nii.gz`` and ``dataset.json``.

Conventions:

- Arrays are in the project's ``[z, y, x]`` order and written with SimpleITK, whose
  ``GetArrayFromImage`` returns the same order. nnU-Net's default reader (``SimpleITKIO``) therefore
  sees exactly the array we pass at inference (:class:`sonovision.seg.nnunet.NnUNetModel`), with the
  spacing reversed to ``(sz, sy, sx)``.
- A 2D frame ``[rows, cols]`` is stored as a one-slice volume ``[1, rows, cols]`` with spacing
  ``(col_mm, row_mm, 999)``: nnU-Net's 2D-in-NIfTI convention; train it with the ``2d`` configuration.
  Write frames with :func:`write_frame_case`, which takes ``spacing_rc = (row_mm, col_mm)`` like the
  sweep and the predictor.
- Labels: ``-1`` (no reference support, ignored by the loss) becomes nnU-Net's ignore label, which must be
  the highest label value; ``0`` stays background and ``1`` the organ.
- Splits are always written explicitly and grouped by subject (:func:`grouped_splits`), so cases of one
  kidney (its frames, or its reconstruction and its reference volume) never fall on both sides. Without a
  ``splits_final.json`` nnU-Net would draw a random case-level 5-fold split.

TRUSTED-derived files are DUA-bound data: they belong under ``data/`` (gitignored) and the private bucket,
never in Git. :class:`NnUNetPaths` defaults keep them there.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sonovision.data.types import Volume

#: nnU-Net label values used for every SonoVision export.
BACKGROUND, ORGAN, IGNORE = 0, 1, 2
#: Spacing placed on the unused slice axis of 2D frames (nnU-Net's convention for 2D data in NIfTI).
FRAME_SLICE_SPACING = 999.0
FILE_ENDING = ".nii.gz"
_CASE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]*$")


@dataclass(frozen=True)
class NnUNetPaths:
    """The three nnU-Net folders (``nnUNet_raw``, ``nnUNet_preprocessed``, ``nnUNet_results``)."""

    raw: Path
    preprocessed: Path
    results: Path

    @classmethod
    def under(cls, root: str | Path, results: str | Path | None = None) -> NnUNetPaths:
        """``root/raw`` and ``root/preprocessed``; results default to ``root/results``."""
        root = Path(root)
        return cls(root / "raw", root / "preprocessed", Path(results) if results is not None else root / "results")

    def environ(self) -> dict[str, str]:
        """The environment variables nnU-Net reads (lazily, at call time) for these folders."""
        return {
            "nnUNet_raw": str(self.raw),
            "nnUNet_preprocessed": str(self.preprocessed),
            "nnUNet_results": str(self.results),
        }

    def apply(self) -> None:
        """Set :meth:`environ` in this process (nnU-Net 2.8 reads the variables when it needs them)."""
        os.environ.update(self.environ())

    def raw_dataset(self, dataset_id: int, name: str) -> Path:
        return self.raw / dataset_dir_name(dataset_id, name)

    def preprocessed_dataset(self, dataset_id: int, name: str) -> Path:
        return self.preprocessed / dataset_dir_name(dataset_id, name)


def require_axis_aligned(volume: Volume, what: str) -> None:
    """nnU-Net ignores the direction, so its inputs must all be world-axis-aligned (identity direction)."""
    if not np.allclose(volume.grid.direction, np.eye(3), atol=1e-6):
        raise ValueError(
            f"{what} has a rotated grid (direction {volume.grid.direction.tolist()}); nnU-Net ignores the "
            "direction, so resample it onto a world-axis-aligned grid first"
        )


def dataset_dir_name(dataset_id: int, name: str) -> str:
    """``Dataset{ID:03d}_{name}``, nnU-Net's folder name. IDs 501-510: 3D volume route; 511+: 2D frames."""
    if not isinstance(dataset_id, int) or isinstance(dataset_id, bool) or not 1 <= dataset_id <= 999:
        raise ValueError("dataset_id must be an integer in 1..999")
    if not re.fullmatch(r"[A-Za-z0-9]+", name):
        raise ValueError("dataset name must be alphanumeric (nnU-Net splits folder names on '_')")
    return f"Dataset{dataset_id:03d}_{name}"


def to_nnunet_labels(labels: np.ndarray) -> np.ndarray:
    """Project labels (``-1`` ignore, ``0`` background, ``>0`` organ) as nnU-Net uint8 (0, 1, 2 = ignore)."""
    labels = np.asarray(labels)
    if not np.issubdtype(labels.dtype, np.integer) and labels.dtype != bool:
        raise TypeError("labels must be an integer or boolean array")
    if labels.size and labels.min() < -1:
        raise ValueError("labels below -1 are not defined")
    out = np.full(labels.shape, BACKGROUND, dtype=np.uint8)
    out[labels > 0] = ORGAN
    out[labels == -1] = IGNORE
    return out


def _as_volume_layout(image: np.ndarray, spacing_xyz: Sequence[float]) -> tuple[np.ndarray, tuple[float, float, float]]:
    image = np.asarray(image)
    spacing = tuple(float(s) for s in spacing_xyz)
    if image.ndim == 2:
        if len(spacing) != 2:
            raise ValueError("a 2D frame takes spacing (col_mm, row_mm)")
        return image[None], (spacing[0], spacing[1], FRAME_SLICE_SPACING)
    if image.ndim == 3:
        if len(spacing) != 3:
            raise ValueError("a 3D volume takes spacing (sx, sy, sz)")
        return image, (spacing[0], spacing[1], spacing[2])
    raise ValueError("images must be 2D [rows, cols] or 3D [z, y, x]")


def _write_image(
    array: np.ndarray,
    path: Path,
    spacing_xyz: tuple[float, float, float],
    origin_xyz: Sequence[float],
    direction: np.ndarray,
) -> None:
    import SimpleITK as sitk  # noqa: N813 - the package's own convention

    if any(not np.isfinite(s) or s <= 0 for s in spacing_xyz):
        raise ValueError("spacing must be positive and finite")
    image = sitk.GetImageFromArray(np.ascontiguousarray(array))
    image.SetSpacing(spacing_xyz)
    image.SetOrigin(tuple(float(v) for v in origin_xyz))
    image.SetDirection(tuple(float(v) for v in np.asarray(direction, dtype=np.float64).reshape(-1)))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp{FILE_ENDING}")
    sitk.WriteImage(image, str(tmp), useCompression=True)
    os.replace(tmp, path)


def write_case(
    dataset_dir: str | Path,
    case_id: str,
    image: np.ndarray,
    spacing_xyz: Sequence[float],
    labels: np.ndarray | None = None,
    *,
    origin_xyz: Sequence[float] = (0.0, 0.0, 0.0),
    direction: np.ndarray | None = None,
    split: str = "Tr",
) -> dict[str, Any]:
    """Write one single-channel case; returns a manifest entry.

    ``image`` is a 3D ``[z, y, x]`` volume with ``spacing_xyz = (sx, sy, sz)`` or a 2D ``[rows, cols]``
    frame with ``spacing_xyz = (col_mm, row_mm)``. ``labels`` (same shape) uses the project convention and
    is converted by :func:`to_nnunet_labels`; it is required for ``split="Tr"`` and refused for ``"Ts"``.
    """
    if split not in {"Tr", "Ts"}:
        raise ValueError("split must be 'Tr' or 'Ts'")
    if not _CASE_ID.fullmatch(case_id):
        raise ValueError(f"case id {case_id!r} must be alphanumeric with '_' or '-'")
    if (labels is None) == (split == "Tr"):
        raise ValueError("training cases need labels; test cases must not carry them")
    array, spacing = _as_volume_layout(image, spacing_xyz)
    if not np.issubdtype(array.dtype, np.floating):
        raise TypeError("images must be floating point")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"case {case_id}: image has non-finite values")
    rotation = np.eye(3) if direction is None else np.asarray(direction, dtype=np.float64)
    dataset_dir = Path(dataset_dir)
    image_path = dataset_dir / f"images{split}" / f"{case_id}_0000{FILE_ENDING}"
    _write_image(array.astype(np.float32), image_path, spacing, origin_xyz, rotation)
    entry: dict[str, Any] = {"case": case_id, "shape_zyx": list(array.shape), "spacing_xyz": list(spacing)}
    if labels is not None:
        label_array, _ = _as_volume_layout(labels, spacing_xyz)
        if label_array.shape != array.shape:
            raise ValueError(f"case {case_id}: labels {label_array.shape} and image {array.shape} differ")
        converted = to_nnunet_labels(label_array)
        _write_image(converted, dataset_dir / "labelsTr" / f"{case_id}{FILE_ENDING}", spacing, origin_xyz, rotation)
        entry["voxels"] = {
            "background": int(np.count_nonzero(converted == BACKGROUND)),
            "organ": int(np.count_nonzero(converted == ORGAN)),
            "ignore": int(np.count_nonzero(converted == IGNORE)),
        }
    return entry


def frame_spacing_xyz(spacing_rc: Sequence[float]) -> tuple[float, float, float]:
    """File spacing ``(col_mm, row_mm, 999)`` of a frame with pixel size ``(row_mm, col_mm)``.

    nnU-Net reads it back reversed, ``(999, row_mm, col_mm)``: exactly the spacing
    :meth:`sonovision.seg.nnunet.NnUNetModel.predict_frame_stack` passes for ``spacing_rc``.
    """
    if len(spacing_rc) != 2:
        raise ValueError("spacing_rc is (row_mm, col_mm)")
    return (float(spacing_rc[1]), float(spacing_rc[0]), FRAME_SLICE_SPACING)


def write_frame_case(
    dataset_dir: str | Path,
    case_id: str,
    frame: np.ndarray,
    spacing_rc: Sequence[float],
    labels: np.ndarray | None = None,
    *,
    split: str = "Tr",
) -> dict[str, Any]:
    """Write one 2D frame ``[rows, cols]`` with pixel size ``spacing_rc = (row_mm, col_mm)``.

    Use this (not :func:`write_case` with a 2D array) for frames: it takes the pixel size in the same
    ``(row, col)`` order as ``Sweep.spacing_rc`` and ``NnUNetModel.predict_frame_stack``.
    """
    frame = np.asarray(frame)
    if frame.ndim != 2:
        raise ValueError("a frame is [rows, cols]")
    col_mm, row_mm, _ = frame_spacing_xyz(spacing_rc)
    return write_case(dataset_dir, case_id, frame, (col_mm, row_mm), labels, split=split)


#: Label names nnU-Net's ``dataset.json`` reserves here: label 0 and the ignore label.
RESERVED_LABEL_NAMES = ("background", "ignore")


def foreground_label_name(name: Any) -> str:
    """``name`` as the name of label 1 in ``dataset.json`` (surrounding whitespace removed), or ``ValueError``.

    It must be a non-empty string other than the reserved names. Named ``background``, label 1 would take
    over that key and leave label 0 undeclared; named ``ignore``, its key would go to the ignore label and
    leave label 1 undeclared. nnU-Net would only notice during ``prepare``.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"nnunet.organ_name must be a non-empty string (the name of label 1), got {name!r}")
    name = name.strip()
    if name in RESERVED_LABEL_NAMES:
        raise ValueError(f"nnunet.organ_name cannot be {name!r}: dataset.json reserves {RESERVED_LABEL_NAMES}")
    return name


def write_dataset_json(
    dataset_dir: str | Path,
    *,
    num_training: int,
    channel: str = "US",
    organ_name: str = "kidney",
    has_ignore: bool = True,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """nnU-Net's ``dataset.json``. A non-CT channel name gives per-image z-score normalisation."""
    if num_training < 1:
        raise ValueError("num_training must be positive")
    labels: dict[str, int] = {"background": BACKGROUND, foreground_label_name(organ_name): ORGAN}
    if has_ignore:
        labels["ignore"] = IGNORE
    content: dict[str, Any] = {
        "channel_names": {"0": channel},
        "labels": labels,
        "numTraining": int(num_training),
        "file_ending": FILE_ENDING,
        **dict(extra or {}),
    }
    path = Path(dataset_dir) / "dataset.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    return content


def grouped_splits(
    case_to_subject: Mapping[str, str],
    folds: Iterable[tuple[Iterable[str], Iterable[str]]],
) -> list[dict[str, list[str]]]:
    """nnU-Net ``splits_final`` entries, one per ``(train_subjects, val_subjects)`` fold.

    Every case of a subject goes where its subject goes. A subject on both sides of one fold, a listed
    subject with no cases, or an exported subject on neither side of a fold raises, so a frame or a
    reference volume can never leak across a fold boundary or silently drop out of one.
    """
    by_subject: dict[str, list[str]] = {}
    for case, subject in case_to_subject.items():
        by_subject.setdefault(str(subject), []).append(str(case))
    splits = []
    for index, (train, val) in enumerate(folds):
        train_set, val_set = {str(s) for s in train}, {str(s) for s in val}
        if overlap := train_set & val_set:
            raise ValueError(f"fold {index}: subjects on both sides: {sorted(overlap)}")
        missing = (train_set | val_set) - set(by_subject)
        if missing:
            raise ValueError(f"fold {index}: subjects without exported cases: {sorted(missing)}")
        unassigned = set(by_subject) - (train_set | val_set)
        if unassigned:
            raise ValueError(f"fold {index}: exported subjects on neither side: {sorted(unassigned)}")
        splits.append(
            {
                "train": sorted(c for s in sorted(train_set) for c in by_subject[s]),
                "val": sorted(c for s in sorted(val_set) for c in by_subject[s]),
            }
        )
    if not splits:
        raise ValueError("at least one fold is required")
    return splits


def write_splits(preprocessed_dataset_dir: str | Path, splits: Sequence[Mapping[str, Sequence[str]]]) -> Path:
    """Write ``splits_final.json`` where nnU-Net's trainer reads it (after planning and preprocessing)."""
    path = Path(preprocessed_dataset_dir) / "splits_final.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    content = [{"train": list(fold["train"]), "val": list(fold["val"])} for fold in splits]
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    return path


def read_splits(preprocessed_dataset_dir: str | Path) -> list[dict[str, list[str]]]:
    path = Path(preprocessed_dataset_dir) / "splits_final.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing: write grouped splits before training (nnU-Net would otherwise draw a random "
            "case-level split that mixes cases of one subject across folds)"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    return [{"train": list(fold["train"]), "val": list(fold["val"])} for fold in data]
