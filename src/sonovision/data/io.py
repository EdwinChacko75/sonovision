"""Versioned, pickle-free sweep and physical-volume persistence.

NIfTI affines map stored (i,j,k) voxel centres into the project's world millimetres.
The world frame is preserved verbatim; no implicit LPS/RAS reinterpretation is applied.
JSON sidecars retain semantic labels and provenance not representable in a NIfTI header.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from sonovision.data.datasets.base import SweepCase
from sonovision.data.types import Sweep, SweepValidationError, Volume, VolumeGrid

SCHEMA_VERSION = 1


def _json_path(path: Path) -> Path:
    return path.with_name(path.name + ".json")


def write_json(path: str | Path, data: Any) -> None:
    """Write strict JSON; unsupported objects and non-finite numbers are errors."""
    target = Path(path)
    payload = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(payload, encoding="utf-8")


def _read_record(path: Path, kind: str) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION or data.get("format") != kind:
        raise SweepValidationError(f"Unsupported {kind} record: {path}")
    return data


def save_sweep(sweep: Sweep, path: str | Path) -> None:
    """Save arrays to NPZ and mandatory geometry/provenance to ``<path>.json``."""
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("Sweep path must end in .npz")
    record = {
        "schema_version": SCHEMA_VERSION,
        "format": "sonovision.sweep",
        "spacing_rc": list(sweep.spacing_rc),
        "subject_id": sweep.subject_id,
        "pose_source": sweep.pose_source,
        "frame_ids": sweep.frame_ids,
        "sweep_ids": sweep.sweep_ids,
        "labels": sweep.labels,
        "metadata": sweep.metadata,
    }
    # Validate JSON before creating either artifact.
    json.dumps(record, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    if sweep.masks is not None:
        np.savez_compressed(path, images=sweep.images, poses=sweep.poses, masks=sweep.masks)
    else:
        np.savez_compressed(path, images=sweep.images, poses=sweep.poses)
    write_json(_json_path(path), record)


def _labels(data: Any) -> dict[int, str] | None:
    return None if data is None else {int(k): str(v) for k, v in data.items()}


def load_sweep(path: str | Path) -> Sweep:
    """Load a complete sweep; missing geometry and corrupt arrays fail explicitly."""
    path = Path(path)
    record = _read_record(_json_path(path), "sonovision.sweep")
    required = {"spacing_rc", "subject_id", "pose_source", "frame_ids", "sweep_ids", "labels", "metadata"}
    if not required.issubset(record):
        raise SweepValidationError(f"Sweep metadata missing {sorted(required - record.keys())}")
    if record["pose_source"] not in {"tracked", "simulated", "estimated", "unknown"}:
        raise SweepValidationError("Invalid pose_source")
    if not isinstance(record["frame_ids"], list) or not isinstance(record["sweep_ids"], list):
        raise SweepValidationError("frame_ids and sweep_ids must be explicit lists")
    if len(record["spacing_rc"]) != 2:
        raise SweepValidationError("spacing_rc must have exactly two entries")
    with np.load(path, allow_pickle=False) as arrays:
        if not {"images", "poses"}.issubset(arrays.files):
            raise SweepValidationError("Sweep NPZ requires images and poses; missing poses cannot be inferred")
        return Sweep(
            images=arrays["images"],
            poses=arrays["poses"],
            spacing_rc=tuple(record["spacing_rc"]),
            subject_id=record["subject_id"],
            masks=arrays["masks"] if "masks" in arrays.files else None,
            labels=_labels(record["labels"]),
            frame_ids=record["frame_ids"],
            sweep_ids=record["sweep_ids"],
            pose_source=record["pose_source"],
            metadata=record["metadata"],
        )


def save_volume(volume: Volume, path: str | Path) -> None:
    """Write NIfTI in xyz storage order plus a required semantic/physical sidecar."""
    path = Path(path)
    if not (path.name.endswith(".nii") or path.name.endswith(".nii.gz")):
        raise ValueError("Volume path must end in .nii or .nii.gz")
    record = {
        "schema_version": SCHEMA_VERSION,
        "format": "sonovision.volume",
        "grid": volume.grid.to_dict(),
        "kind": volume.kind,
        "labels": volume.labels,
        "metadata": volume.metadata,
        "world_convention": "project world millimetres; no implicit coordinate conversion",
    }
    json.dumps(record, allow_nan=False)
    affine = np.eye(4)
    affine[:3, :3] = volume.grid.direction @ np.diag(volume.grid.spacing_xyz)
    affine[:3, 3] = volume.grid.origin_xyz
    image = nib.Nifti1Image(volume.array.transpose(2, 1, 0), affine, dtype=volume.array.dtype)
    image.header.set_xyzt_units("mm")
    # sform represents the complete physical affine. qform may not encode shear, which
    # VolumeGrid already disallows; retain both for interoperable readers.
    image.set_sform(affine, code=1)
    image.set_qform(affine, code=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(image, path)
    write_json(_json_path(path), record)


def load_volume(path: str | Path) -> Volume:
    """Read project NIfTI and reject disagreement between affine and JSON metadata."""
    path = Path(path)
    record = _read_record(_json_path(path), "sonovision.volume")
    if not {"shape_zyx", "spacing_xyz", "origin_xyz", "direction"}.issubset(record["grid"]):
        raise SweepValidationError("Volume sidecar requires complete physical grid metadata")
    grid = VolumeGrid.from_dict(record["grid"])
    image = nib.load(path)
    if not isinstance(image, nib.Nifti1Image):
        raise SweepValidationError("Expected NIfTI-1 volume")
    expected = np.eye(4)
    expected[:3, :3] = grid.direction @ np.diag(grid.spacing_xyz)
    expected[:3, 3] = grid.origin_xyz
    if len(image.shape) != 3 or tuple(image.shape) != grid.shape_xyz:
        raise SweepValidationError("NIfTI shape disagrees with sidecar grid")
    # NIfTI-1 sform fields are float32. Compare their representable affine directly;
    # relative tolerance on a large world origin could otherwise hide millimetre errors.
    expected_header_affine = expected.astype(np.float32)
    if image.header.get_xyzt_units()[0] != "mm" or not np.allclose(
        image.affine, expected_header_affine, atol=1e-5, rtol=0.0
    ):
        raise SweepValidationError("NIfTI physical affine/units disagree with sidecar grid")
    array = np.asanyarray(image.dataobj).transpose(2, 1, 0).copy()
    return Volume(array, grid, kind=record["kind"], labels=_labels(record["labels"]), metadata=record["metadata"])


def save_case(case: SweepCase, directory: str | Path) -> None:
    """Persist model inputs and explicitly named evaluation-only references."""
    directory = Path(directory)
    if case.reference_label_volume is not None and case.reference_label_volume.kind != "label":
        raise SweepValidationError("Reference label volume must have kind=label")
    if case.reference_intensity_volume is not None and case.reference_intensity_volume.kind != "intensity":
        raise SweepValidationError("Reference intensity volume must have kind=intensity")
    save_sweep(case.sweep, directory / "sweep.npz")
    reference_paths: dict[str, str | None] = {"labels": None, "intensity": None}
    for key, volume in (("labels", case.reference_label_volume), ("intensity", case.reference_intensity_volume)):
        if volume is not None:
            name = f"reference_{key}.nii.gz"
            save_volume(volume, directory / name)
            reference_paths[key] = name
    write_json(
        directory / "case.json",
        {
            "schema_version": SCHEMA_VERSION,
            "format": "sonovision.case",
            "subject_id": case.subject_id,
            "sweep": "sweep.npz",
            "evaluation_references": reference_paths,
            "metadata": case.metadata,
        },
    )


def _inside(directory: Path, relative: str) -> Path:
    path = (directory / relative).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise SweepValidationError("Manifest paths must remain inside the dataset directory")
    return path


def load_case(directory: str | Path) -> SweepCase:
    directory = Path(directory)
    record = _read_record(directory / "case.json", "sonovision.case")
    sweep = load_sweep(_inside(directory, record["sweep"]))
    if sweep.subject_id != record["subject_id"]:
        raise SweepValidationError("Case subject_id disagrees with sweep")
    references = record["evaluation_references"]
    return SweepCase(
        sweep=sweep,
        reference_label_volume=load_volume(_inside(directory, references["labels"])) if references["labels"] else None,
        reference_intensity_volume=(
            load_volume(_inside(directory, references["intensity"])) if references["intensity"] else None
        ),
        metadata=record["metadata"],
    )
