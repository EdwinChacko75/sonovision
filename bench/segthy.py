"""SegThy adapter: real tracked 3D thyroid ultrasound with expert labels -> 2D probe sweeps.

Source: TUM CAMP SegThy, US_volunteer_dataset/ground_truth_data (CC BY; cite Krönke et al.,
PLOS ONE 2022). Each file is a compounded 3D volume, 0.12 mm voxels, uint8 intensity 0..247.
Labels: 0 background, 1 thyroid, 2/4 carotid artery, 3/5 jugular vein (merged to 1/2/3 here).

The release has no raw 2D frames, so we RESLICE each volume into two perpendicular linear
sweeps (frames 1 mm apart). Important caveat for the report: these frames come from an
already-compounded volume, so they are cleaner than raw freehand frames and the poses are
exact. The 3D label volume is kept aside as the reference (evaluation only), which makes
O1 (anatomical Dice against an independent 3D reference) measurable.

NIfTI is read with a small numpy reader (no nibabel in the container). World coordinates are
voxel index x spacing; the file's axis flips are not needed because frames and reference share
the same frame of reference.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

BASE = Path("/datasets/segthy_us/US_volunteer_dataset")
ROOTS = {
    "expert": BASE / "ground_truth_data",  # 32 scans, hand-drawn thyroid + vessel labels
    "network": BASE / "network_results",  # ~505 scans, thyroid labels predicted by the authors' QuickNAT
}
ROOT = ROOTS["expert"]
# Three label files in network_results have typos in their names, so they do not match their
# ultrasound file. Key = correct case name (from the US file), value = label file name as released.
LABEL_TYPOS = {
    "005_P2_3_left": "005_P2_3_lett",
    "010_P2_1_right": "010_P2_1_rigtt",
    "026_P2_3_left": "026_P2_left",
}
DTYPES = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 64: np.float64, 512: np.uint16}


def read_nifti(path: Path):
    """Returns (array indexed [x, y, z], voxel spacing xyz in mm, 4x4 voxel-to-world affine).
    Reads .nii and .nii.gz. The affine is the header's 'sform' (both SegThy folders set it)."""
    if path.suffix == ".gz":
        import gzip

        raw = gzip.decompress(path.read_bytes())
        head = raw[:352]
    else:
        raw, head = None, path.open("rb").read(352)
    e = "<" if struct.unpack("<i", head[:4])[0] == 348 else ">"
    dim = struct.unpack(e + "8h", head[40:56])
    dtype = np.dtype(DTYPES[struct.unpack(e + "h", head[70:72])[0]]).newbyteorder(e)
    pix = struct.unpack(e + "8f", head[76:108])
    offset = int(struct.unpack(e + "f", head[108:112])[0])
    shape = tuple(dim[1:4])
    if raw is None:
        arr = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape, order="F")
    else:
        arr = np.frombuffer(raw, dtype=dtype, count=int(np.prod(shape)), offset=offset).reshape(shape, order="F")
    affine = np.eye(4)
    affine[:3, :] = np.array(struct.unpack(e + "12f", head[280:328])).reshape(3, 4)
    return arr, tuple(float(p) for p in pix[1:4]), affine


def _files(source: str, case: str) -> tuple[Path, Path]:
    root = ROOTS[source]
    label = next((root / "US_thyroid_label").glob(f"{LABEL_TYPOS.get(case, case)}.nii*"))
    us = next((root / "US").glob(f"{case}_US.nii*"), None) or next((root / "US").glob(f"{case}*.nii*"))
    return us, label


def _block_mean(a: np.ndarray, f: int) -> np.ndarray:
    x, y, z = (s // f * f for s in a.shape)
    a = np.asarray(a[:x, :y, :z], dtype=np.float32)
    return a.reshape(x // f, f, y // f, f, z // f, f).mean((1, 3, 5))


def labels_on_image_grid(lab, lab_affine, us_affine, small_shape, f: int) -> np.ndarray:
    """Sample the label file at the centre of every downsampled image voxel.

    The network-result labels are stored rotated and cropped compared with their images, so we
    cannot just index them the same way. Instead: image voxel -> world mm (image affine) ->
    label voxel (inverse label affine) -> nearest label value (0 if outside the label volume).
    For the expert files both affines are identical, so this is plain downsampling.
    """
    nx, ny, nz = small_shape
    i, j, k = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    centres = np.stack([i, j, k], -1).reshape(-1, 3) * f + (f - 1) / 2  # in full-resolution voxels
    world = centres @ us_affine[:3, :3].T + us_affine[:3, 3]
    lab_index = (world - lab_affine[:3, 3]) @ np.linalg.inv(lab_affine[:3, :3]).T
    lab_index = np.rint(lab_index).astype(int)
    inside = np.all((lab_index >= 0) & (lab_index < np.array(lab.shape)), axis=1)
    out = np.zeros(len(lab_index), dtype=np.uint8)
    li = lab_index[inside]
    out[inside] = np.asarray(lab)[li[:, 0], li[:, 1], li[:, 2]]
    return out.reshape(small_shape)


def list_cases(source: str = "expert") -> list[str]:
    """Case names that have a label file, e.g. '002_P1_3_right' (volunteer_physician_repeat_lobe)."""
    fixed = {v: k for k, v in LABEL_TYPOS.items()}
    names = (p.name.split(".nii")[0] for p in (ROOTS[source] / "US_thyroid_label").glob("*.nii*"))
    return sorted(fixed.get(n, n) for n in names if not n.startswith("."))


def load_volumes(case: str, source: str = "expert", downsample: int = 4):
    """(intensity [x,y,z] in 0..1, labels [x,y,z] merged to 1/2/3, voxel mm) after downsampling."""
    us_path, lab_path = _files(source, case)
    us, spacing, us_affine = read_nifti(us_path)
    lab, _, lab_affine = read_nifti(lab_path)
    us = _block_mean(us, downsample) / 247.0
    lab = labels_on_image_grid(lab, lab_affine, us_affine, us.shape, downsample)
    # Some scans use 4/5 for the vessels. Per the torch-em SegThy loader: carotid = 2 or 4,
    # jugular = 3 or 5. Merge so every scan uses 1 thyroid, 2 carotid, 3 jugular.
    lab = np.where(lab == 4, 2, np.where(lab == 5, 3, lab)).astype(np.uint8)
    return us, lab, spacing[0] * downsample


def load_case(case: str, downsample: int = 4, frame_step_mm: float = 1.0, source: str = "expert"):
    """Returns (team Sweep with frames/poses/masks, team reference label Volume)."""
    from bench.methods.team_compounding import relaxed_metadata
    from sonovision.data.types import Sweep, Volume, VolumeGrid
    from sonovision.geometry.transforms import resample_plane

    us, lab, s = load_volumes(case, source, downsample)  # s = voxel size in mm (isotropic)
    grid = VolumeGrid(shape_zyx=us.shape[::-1], spacing_xyz=(s, s, s))
    intensity = Volume(np.clip(us.transpose(2, 1, 0), 0, 1).astype(np.float32), grid)
    names = {1: "thyroid", 2: "carotid_artery", 3: "jugular_vein"}
    present = {int(v) for v in np.unique(lab)} - {0}
    labels = Volume(lab.transpose(2, 1, 0), grid, kind="label", labels={k: v for k, v in names.items() if k in present} or {1: "thyroid"})

    nx, ny, nz = us.shape
    ex, ey, ez = np.eye(3)
    sweeps = [  # (name, column axis, row axis = beam/depth, sweep axis, n_cols, n_steps along sweep)
        ("sagittal", ez, ey, ex, nz, nx),
        ("transverse", ex, ey, ez, nx, nz),
    ]
    images, masks, poses, ids = [], [], [], []
    step = max(1, int(round(frame_step_mm / s)))
    width = min(nx, nz)  # one frame size for both sweeps: centre-crop the wider direction
    for name, col, row, axis, n_cols, n_steps in sweeps:
        normal = np.cross(col, row)
        col_offset = (n_cols - width) // 2
        for k in range(step, n_steps - step, step):
            pose = np.eye(4)
            pose[:3, 0], pose[:3, 1], pose[:3, 2] = col, row, normal
            pose[:3, 3] = axis * k * s + col * col_offset * s
            img = resample_plane(intensity, pose, (ny, width), (s, s), mode="linear")
            msk = resample_plane(labels, pose, (ny, width), (s, s), mode="nearest")
            images.append(img)
            masks.append(msk.astype(np.uint8))
            poses.append(pose)
            ids.append(name)
    sweep = Sweep(
        images=np.clip(np.stack(images), 0, 1).astype(np.float32), poses=np.stack(poses),
        spacing_rc=(s, s), subject_id=case, masks=np.stack(masks), labels=dict(labels.labels),
        sweep_ids=ids, pose_source="simulated",
        metadata={"dataset": "segthy_us", "label_source": source, "resliced_from_compounded_volume": True, "voxel_mm": s,
                  **relaxed_metadata()},
    )
    return sweep, labels
