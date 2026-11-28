"""Pinned Ultra-NeRF simulated liver examples with explicit physical sampling geometry.

Only bundled examples at SOURCE_REVISION are supported. They are conservatively grouped
as one anatomy, not independent subjects. The sheared l2 sweep is quarantined; r2 is the
default usable sweep. No CT or segmentation is supplied.
Geometry reproduces the pinned official renderer; independent simulator calibration is
not available in these files. This is a dataset adapter, not the Ultra-NeRF model.

Two upstream code bases ship these exact files with different probe depths: the pinned
original Ultra-NeRF config says 140 mm (``DEPTH_MM``), UltraNeRF-Studio's
``config_base_nerf.txt`` says 139 mm (``STUDIO_DEPTH_MM``). ``probe_depth_mm`` selects one;
``downsample`` block-averages frames as the coverage benchmark did; ``rigid_atol`` admits the
``l2`` sweep, whose rotations deviate from orthonormal by up to 0.010, instead of quarantining
it. ``configs/data/ultra_nerf_bench.yaml`` records the benchmark's choice of all three.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from sonovision.data.datasets.base import SweepCase, SweepDataset
from sonovision.data.io import _inside, write_json
from sonovision.data.types import Sweep, SweepValidationError

SOURCE_URL = "https://github.com/magdalena-wysocki/ultra-nerf"
SOURCE_REVISION = "4271e03539b4537be6db36b00e04654ceb781217"
PROFILE = "ultra_nerf_4271e03_linear_renderer_v1"
SUBJECT = "ultra_nerf_simulated_liver_example"
SWEEPS = ("l2", "r2")
DEFAULT_SWEEPS = ("r2",)
SOURCE_SHAPE = (200, 512, 256)
WIDTH_MM, DEPTH_MM = 80.0, 140.0
STUDIO_DEPTH_MM = 139.0  # UltraNeRF-Studio ec78eac configs/config_base_nerf.txt: probe_depth = 139
MANIFEST = "liver_examples.json"
ASSETS = {
    "l2/images.npy": "61f4bca1f95333ebbd264d0a738c3f2a551fe8c9de9294885c9aaa2fb34d7355",
    "l2/poses.npy": "ca6af88a83345e15b7d4dc47f587b1c3d115a48d4445438e52deaaffc2ba0983",
    "r2/images.npy": "e1b4eebb00215f57871d5595eae12bd92bc6e6d9e4957a4b1359650d67787a03",
    "r2/poses.npy": "c7079d6e672f2f94b5632c6a04e33bb3be5d4c3074f2ccc043a1e828da845d66",
}
EVIDENCE = {
    "load_us.py": "0cdfbf3a52c901c480a22a28ac2cb766c85c4a16c4fb7091ac2cd91a76f04bea",
    "run_nerf_helpers.py": "ea7abfcc46331f0c82a376eb291ceba16d7bbb3fdcb25393ee1cff23425c74ed",
    "run_ultra_nerf.py": "c80c92fa4eef3afcb3208b822402bce0ba30c47e91ec556121a92bcb66300b3b",
    "logs/synthetic_200k/config.txt": "7554d807121fcb98fd9401be3cadf8667a36cb836042217a61b667de1a0405af",
    "LICENSE": "cf21fca6de8032f528aec4016ddb7496001b5fe37ea252f301804f98141760ba",
}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical_geometry(
    poses: np.ndarray,
    shape_hw: tuple[int, int],
    width_mm: float,
    depth_mm: float,
    downsample: int = 1,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Convert official centred-probe poses (mm) to pixel-(0,0)-centre poses.

    Official x(c)=(c-W/2)*width/W and depth(r)=r*depth/(H-1), because
    get_rays_us_linear centres columns and render_rays_us uses inclusive tf.linspace.
    The official loader scales raw translations mm→metres; we retain raw millimetres.
    No world rotation, reference bounds, pose estimation or image flipping is applied.

    ``shape_hw`` is the *source* frame shape. With ``downsample`` d > 1 the retained pixel
    (r', c') is the mean of source block [r'd, r'd+d) x [c'd, c'd+d), so its centre sits at
    source coordinates (r'd + (d-1)/2, c'd + (d-1)/2): the spacing scales by d and pixel (0, 0)
    moves by (d-1)/2 source pixels along both axes.
    """
    h, w = shape_hw
    if h < 2 or w < 1 or not all(np.isfinite(v) and v > 0 for v in (width_mm, depth_mm)):
        raise SweepValidationError("linear renderer requires H>=2, W>=1 and positive finite physical extents")
    if not isinstance(downsample, int) or isinstance(downsample, bool) or downsample < 1:
        raise SweepValidationError("downsample must be a positive integer")
    if h % downsample or w % downsample:
        raise SweepValidationError(f"downsample {downsample} must divide the source frame shape {shape_hw}")
    raw = np.asarray(poses, dtype=np.float64)
    if raw.ndim != 3 or raw.shape[1:] != (4, 4):
        raise SweepValidationError("poses must be [N,4,4]")
    row_mm, col_mm = depth_mm / (h - 1), width_mm / w
    x0 = ((downsample - 1) / 2 - w / 2) * col_mm
    y0 = (downsample - 1) / 2 * row_mm
    converted = raw.copy()
    converted[:, :3, 3] += raw[:, :3, 0] * x0 + raw[:, :3, 1] * y0
    return converted, (row_mm * downsample, col_mm * downsample)


def block_mean(images: np.ndarray, factor: int) -> np.ndarray:
    """Average non-overlapping ``factor`` x ``factor`` blocks of ``[N, H, W]`` frames (float32)."""
    n, h, w = images.shape
    if factor == 1:
        return images.astype(np.float32)
    return images.astype(np.float32).reshape(n, h // factor, factor, w // factor, factor).mean((2, 4))


def _arrays(images_path: Path, poses_path: Path) -> tuple[np.ndarray, np.ndarray]:
    images = np.load(images_path, allow_pickle=False)
    poses = np.load(poses_path, allow_pickle=False)
    if images.shape != SOURCE_SHAPE or images.dtype != np.uint8:
        raise SweepValidationError(f"Expected bundled uint8 images {SOURCE_SHAPE}; got {images.shape}/{images.dtype}")
    if poses.shape != (SOURCE_SHAPE[0], 4, 4) or not np.isfinite(poses).all():
        raise SweepValidationError("Expected 200 finite 4x4 source poses")
    return images, poses


def _geometry_check(raw: np.ndarray, canonical: Sweep, depth_mm: float, downsample: int) -> float:
    """Compare canonical coordinates against the independent upstream ray equations."""
    h, w = canonical.frame_shape_hw
    rows = np.array([0, 0, h // 2, h - 1, h - 1], dtype=float)
    cols = np.array([0, w - 1, w // 2, 0, w - 1], dtype=float)
    # Retained pixels are block means; their centres in source pixel units.
    source_rows, source_cols = rows * downsample + (downsample - 1) / 2, cols * downsample + (downsample - 1) / 2
    source_h, source_w = h * downsample, w * downsample
    source_points = np.stack(
        [(source_cols - source_w / 2) * WIDTH_MM / source_w, source_rows * depth_mm / (source_h - 1), np.zeros(5)], -1
    )
    target_points = np.stack([cols * canonical.spacing_rc[1], rows * canonical.spacing_rc[0], np.zeros(5)], -1)
    expected = np.einsum("nij,pj->npi", raw[:, :3, :3], source_points) + raw[:, None, :3, 3]
    actual = np.einsum("nij,pj->npi", canonical.poses[:, :3, :3], target_points) + canonical.poses[:, None, :3, 3]
    error = float(np.max(np.abs(actual - expected)))
    if error > 1e-8:
        raise SweepValidationError(f"source/canonical physical sampling mismatch: {error} mm")
    return error


def _audit_sweep(
    images: np.ndarray, raw: np.ndarray, *, depth_mm: float = DEPTH_MM, downsample: int = 1, rigid_atol: float = 1e-4
) -> dict[str, Any]:
    poses, spacing = canonical_geometry(raw, images.shape[1:], WIDTH_MM, depth_mm, downsample)
    rotation = raw[:, :3, :3].astype(np.float64)
    error = float(np.abs(rotation.transpose(0, 2, 1) @ rotation - np.eye(3)).max())
    audit: dict[str, Any] = {"max_rotation_gram_error": error, "rigid_atol": rigid_atol, "rigid_compatible": False}
    try:
        sweep = Sweep(
            block_mean(images, downsample) / 255,
            poses,
            spacing,
            SUBJECT,
            pose_source="simulated",
            metadata={"rigid_atol": rigid_atol},
        )
    except SweepValidationError as exc:
        audit["quarantine_reason"] = str(exc)
    else:
        audit.update(rigid_compatible=True, geometry_max_abs_error_mm=_geometry_check(raw, sweep, depth_mm, downsample))
    return audit


class UltraNerfDataset(SweepDataset):
    """Read explicitly selected valid simulated liver sweeps as one subject.

    frame_stride is explicit decimation for small integration runs, never a repair.
    Every source frame is validated before decimation. Images are uint8 / 255, without
    data-dependent minmax normalization. The full 1,400-frame release is not implied.
    """

    name = "ultra_nerf_simulated_liver_examples"
    is_synthetic = True

    def __init__(
        self,
        root: str | Path,
        frame_stride: int = 1,
        sweeps: list[str] | None = None,
        downsample: int = 1,
        probe_depth_mm: float = DEPTH_MM,
        rigid_atol: float = 1e-4,
    ) -> None:
        self.root = Path(root)
        if not isinstance(frame_stride, int) or isinstance(frame_stride, bool) or frame_stride < 1:
            raise ValueError("frame_stride must be a positive integer")
        if not isinstance(downsample, int) or isinstance(downsample, bool) or downsample < 1:
            raise ValueError("downsample must be a positive integer")
        if any(n % downsample for n in SOURCE_SHAPE[1:]):
            raise ValueError(f"downsample {downsample} must divide the source frame shape {SOURCE_SHAPE[1:]}")
        if not np.isfinite(probe_depth_mm) or probe_depth_mm <= 0:
            raise ValueError("probe_depth_mm must be a positive finite millimetre value")
        if not np.isfinite(rigid_atol) or rigid_atol <= 0:
            raise ValueError("rigid_atol must be a positive finite tolerance")
        self.frame_stride, self.downsample = frame_stride, downsample
        self.probe_depth_mm, self.rigid_atol = float(probe_depth_mm), float(rigid_atol)
        self.sweeps = list(DEFAULT_SWEEPS if sweeps is None else sweeps)
        if not self.sweeps or len(set(self.sweeps)) != len(self.sweeps) or set(self.sweeps) - set(SWEEPS):
            raise ValueError("sweeps must select unique known example IDs (l2, r2)")
        self.record = json.loads((self.root / MANIFEST).read_text())
        if (
            self.record.get("schema_version") != 1
            or self.record.get("format") != "sonovision.ultra_nerf_liver_examples"
        ):
            raise SweepValidationError("Unsupported Ultra-NeRF example manifest")
        if self.record.get("geometry_profile") != PROFILE or self.record.get("source_revision") != SOURCE_REVISION:
            raise SweepValidationError("Unknown source revision or sampling geometry profile")
        if self.record.get("subject_id") != SUBJECT:
            raise SweepValidationError("Bundled sweeps must be grouped as one anatomy case")
        if self.record.get("source_repository") != SOURCE_URL or self.record.get("source_evidence_sha256") != EVIDENCE:
            raise SweepValidationError("Manifest source provenance disagrees with the pinned profile")
        for relative, digest in EVIDENCE.items():
            if sha256(_inside(self.root, f"source_evidence/{relative}")) != digest:
                raise SweepValidationError(f"Source evidence checksum mismatch: {relative}")
        entries = self.record.get("sweeps", [])
        if [entry.get("id") for entry in entries] != list(SWEEPS):
            raise SweepValidationError("Manifest must inventory both l2 and r2 exactly once, in order")
        self._load()

    @property
    def subject_ids(self) -> list[str]:
        return [SUBJECT]

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "source_manifest": self.record, "validation": self.validate()}

    def _load(self) -> tuple[Sweep, list[dict[str, Any]]]:
        images_all, poses_all = [], []
        frame_ids: list[str] = []
        sweep_ids: list[str] = []
        diagnostics = []
        for entry in self.record["sweeps"]:
            paths = {}
            for field in ("images", "poses"):
                path = _inside(self.root, entry[field]["path"])
                if sha256(path) != entry[field]["sha256"]:
                    raise SweepValidationError(f"{entry['id']} {field} checksum mismatch")
                if entry[field]["sha256"] != ASSETS[f"{entry['id']}/{field}.npy"]:
                    raise SweepValidationError(f"{entry['id']} {field} is not the pinned source asset")
                paths[field] = path
            images, raw = _arrays(paths["images"], paths["poses"])
            audit = _audit_sweep(
                images, raw, depth_mm=self.probe_depth_mm, downsample=self.downsample, rigid_atol=self.rigid_atol
            )
            selected_sweep = entry["id"] in self.sweeps
            diagnostics.append(
                {
                    "sweep_id": entry["id"],
                    "source_frames": len(images),
                    "selected_frames": len(range(0, len(images), self.frame_stride)) if selected_sweep else 0,
                    "selected": selected_sweep,
                    **audit,
                }
            )
            if not selected_sweep:
                continue
            if not audit["rigid_compatible"]:
                raise SweepValidationError(f"Sweep {entry['id']} is quarantined: {audit['quarantine_reason']}")
            poses, spacing = canonical_geometry(raw, SOURCE_SHAPE[1:], WIDTH_MM, self.probe_depth_mm, self.downsample)
            # Validate all raw frames and poses before selecting a smaller experiment.
            complete = Sweep(
                block_mean(images, self.downsample) / 255,
                poses,
                spacing,
                SUBJECT,
                pose_source="simulated",
                metadata={"rigid_atol": self.rigid_atol},
            )
            selected = np.arange(0, len(images), self.frame_stride)
            images_all.append(complete.images[selected])
            poses_all.append(complete.poses[selected])
            frame_ids.extend(f"{entry['id']}/{i:04d}" for i in selected)
            sweep_ids.extend([entry["id"]] * len(selected))
        sweep = Sweep(
            np.concatenate(images_all),
            np.concatenate(poses_all),
            spacing,
            SUBJECT,
            frame_ids=frame_ids,
            sweep_ids=sweep_ids,
            pose_source="simulated",
            metadata={
                "dataset": self.name,
                "synthetic": True,
                "source_revision": SOURCE_REVISION,
                "geometry_profile": PROFILE,
                "frame_stride": self.frame_stride,
                "downsample": self.downsample,
                "probe_depth_mm": self.probe_depth_mm,
                "rigid_atol": self.rigid_atol,
                "selected_sweeps": self.sweeps,
                "anatomy_grouping": "both sweeps conservatively grouped; independent subjects not established",
                "reference_labels_available": False,
                "source_manifest": self.record,
            },
        )
        return sweep, diagnostics

    def load(self, subject_id: str) -> SweepCase:
        if subject_id != SUBJECT:
            raise KeyError(subject_id)
        sweep, _ = self._load()
        return SweepCase(
            sweep, metadata={"synthetic": True, "source": SOURCE_URL, "reference_volumes_available": False}
        )

    def validate(self) -> dict[str, Any]:
        sweep, diagnostics = self._load()
        return {
            "dataset": self.name,
            "source_revision": SOURCE_REVISION,
            "synthetic": True,
            "validation_level": "integrity, rigid geometry, official renderer coordinate parity",
            "independent_anatomical_calibration": False,
            "subject_ids": self.subject_ids,
            "source_frames": len(SWEEPS) * SOURCE_SHAPE[0],
            "selected_frames": len(sweep),
            "spacing_rc_mm": list(sweep.spacing_rc),
            "downsample": self.downsample,
            "probe_depth_mm": self.probe_depth_mm,
            "rigid_atol": self.rigid_atol,
            "source_manifest_sha256": sha256(self.root / MANIFEST),
            "sweeps": diagnostics,
            "reconstruction_ready_sweeps": [s["sweep_id"] for s in diagnostics if s["rigid_compatible"]],
            "quarantined_sweeps": [s["sweep_id"] for s in diagnostics if not s["rigid_compatible"]],
            "limitations": [
                "one anatomy case, not an independent-subject cohort",
                "r2 selected by default; l2 (rotations off orthonormal by up to 0.010) admitted only under an "
                "explicit rigid_atol, never repaired",
                "example subset, not full release",
                "no verified segmentation labels or reference CT",
                "simulation, not patient ultrasound",
            ],
            "disclaimer": "Educational research only. Not for diagnosis or commercial use.",
        }


def prepare_examples(source_repo: str | Path, root: str | Path) -> dict[str, Any]:
    """Validate and copy the pinned repository examples into durable, ignored data storage.

    Existing destinations are refused. No network requests, pickle loads, image repair,
    segmentation fabrication or source-code execution are performed.
    """
    from skimage.io import imread

    source_repo, root = Path(source_repo), Path(root)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source_repo, text=True).strip()
    if revision != SOURCE_REVISION:
        raise SweepValidationError(f"Preparation requires pinned source revision {SOURCE_REVISION}, got {revision}")
    for relative, digest in EVIDENCE.items():
        if sha256(source_repo / relative) != digest:
            raise SweepValidationError(f"Modified/missing geometry or provenance evidence: {relative}")
    if (
        subprocess.run(
            ["git", "diff", "--quiet", "HEAD", "--", "data/synthetic_testing"],
            cwd=source_repo,
            check=False,
        ).returncode
        != 0
    ):
        raise SweepValidationError("Bundled examples differ from the pinned Git revision")
    if root.exists():
        raise FileExistsError(f"Destination exists: {root}; validate it or select a new directory")
    entries = []
    source_paths = []
    # Check all PNGs against arrays, with numeric frame ordering, before copying any data.
    for name in SWEEPS:
        folder = source_repo / "data" / "synthetic_testing" / name
        images, raw = _arrays(folder / "images.npy", folder / "poses.npy")
        pngs = list((folder / "images").glob("*.png"))
        if {p.name for p in pngs} != {f"{i}.png" for i in range(len(images))}:
            raise SweepValidationError(f"{name} has missing or unexpected PNG frame IDs")
        for index, image in enumerate(images):
            if not np.array_equal(imread(folder / "images" / f"{index}.png"), image):
                raise SweepValidationError(f"{name} PNG/NPY mismatch at frame {index}")
        audit = _audit_sweep(images, raw)
        if name in DEFAULT_SWEEPS and not audit["rigid_compatible"]:
            raise SweepValidationError(
                f"Required sweep {name} failed geometry validation: {audit['quarantine_reason']}"
            )
        files = {}
        for field in ("images", "poses"):
            original = folder / f"{field}.npy"
            relative = f"{name}/{field}.npy"
            files[field] = {"path": relative, "sha256": sha256(original)}
            if files[field]["sha256"] != ASSETS[relative]:
                raise SweepValidationError(f"Source asset differs from pinned release: {relative}")
            source_paths.append((original, relative))
        entries.append({"id": name, **files, "geometry_audit": audit})
    root.mkdir(parents=True)
    for original, relative in source_paths:
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, destination)
    for relative in EVIDENCE:
        destination = root / "source_evidence" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_repo / relative, destination)
    record = {
        "schema_version": 1,
        "format": "sonovision.ultra_nerf_liver_examples",
        "source_repository": SOURCE_URL,
        "source_revision": SOURCE_REVISION,
        "geometry_profile": PROFILE,
        "subject_id": SUBJECT,
        "sweeps": entries,
        "source_evidence_sha256": EVIDENCE,
        "png_npy_parity_frames": len(SWEEPS) * SOURCE_SHAPE[0],
        "licensing": (
            "Bundled in MIT-licensed upstream repository; LICENSE preserved. Full external dataset terms not inferred."
        ),
    }
    write_json(root / MANIFEST, record)
    report = UltraNerfDataset(root).validate()
    write_json(root / "validation.json", report)
    return report
