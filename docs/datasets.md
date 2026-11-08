# Datasets and persisted formats

Updated November 8, 2026. Only deterministic synthetic subjects and the explicit SonoVision manifest
format have operational adapters. `data=ultra_nerf` and `data=liverusrecon` are reserved configurations;
their named adapter modules are absent and they are not runnable dataset integrations.

## Synthetic subjects

`SyntheticSweepDataset` supports `data=synthetic` and `data=synthetic_tiny`. A stable subject identifier
maps to `base_seed + index`; loading the same identifier and configuration regenerates the same
frames and references. The tiny configuration has three subjects and 24 frames per subject, formed
from two intersecting linear sweeps of 12 frames. Its reference volume is `[40,48,48]`, frame shape
`[40,48]` and spacing `1.6 mm`. Random texture/degradations differ across subjects.

Every generated sweep carries `metadata.synthetic=true` and `pose_source=simulated`. The generator
produces a generic organ, vessels and cyst, plus evaluation-only label and echogenicity volumes.
It is neither a clinically validated anatomical model nor a physical ultrasound simulator. Synthetic
results must remain labelled synthetic in reports and presentations.

```bash
.venv/bin/sonovision-synth data=synthetic_tiny
```

The selected subject split is exported under the Hydra run's `dataset/` directory. To process that
inventory, select `data=manifest` and override `data.manifest_path` with its `manifest.json` path.
A manifest inventories explicitly persisted subjects; it does not infer source poses or registration.

## On-disk contract

All schemas have `schema_version: 1`. JSON uses finite values only; NPZ loading disables pickle.

| Artifact | Contents |
| --- | --- |
| `sweep.npz` | `images [N,H,W]`, `poses [N,4,4]`, optional integer `masks [N,H,W]` |
| `sweep.npz.json` | Required spacing, subject ID, pose provenance, frame/sweep IDs, labels and metadata |
| `*.nii` / `*.nii.gz` | Physical volume, stored `(i,j,k)` with project `[D,H,W]` array transposed on write |
| `*.nii[.gz].json` | Required complete grid, intensity/label kind, label names and provenance |
| `case.json` | Subject ID, model-facing sweep path and separately named evaluation-only reference paths |
| `manifest.json` | Dataset name and unique subject IDs mapped to case directories |
| `splits.json` | Seed, fractions, complete subject inventory and exhaustive disjoint train/val/test lists |

NIfTI affine columns are `direction @ diag(spacing_xyz)`; the translation is the centre of voxel zero.
The header specifies millimetres. Project world coordinates are preserved verbatim; no implicit
LPS/RAS conversion or anatomical registration is performed. External images require a documented
conversion into the same world frame before comparison. Loading validates NIfTI shape, units and
affine against the sidecar rather than repairing disagreement. The comparison uses the
NIfTI-1-representable float32 affine with absolute tolerance, so expected header rounding
is accepted without allowing larger discrepancies at large world coordinates. The JSON
retains the exact project grid.

Manifest paths must stay inside the dataset directory. Default validation loads inventoried cases
and rejects inconsistent identities, mixed synthetic/real cases and inconsistent label mappings.
Missing geometry, missing files, corrupt/nonfinite frames and unknown labels fail. No external data
is silently downloaded, normalized around corruption or repaired by an adapter.

Subject splits operate on unique subject IDs, not frames or sweep folders. With at least three
subjects the current splitter reserves a nonempty train/validation/test partition; with one or two
subjects all are assigned to test. Requested fractions are therefore approximate for small cohorts.
Persist and reuse the subject inventory and split file. All acquisitions of one anatomy belong to
one subject even if supplied in multiple directories.

## Viewer-compatible files

`volume_to_pyvista` uses VTK point samples with dimensions `(W,H,D)` and C-order flattening of the
project array. VTI retains direction, spacing and origin. Exported STL surfaces are unsmoothed label
isosurfaces at `0.5` in world millimetres; STL itself has no physical-unit metadata, and boundary
surfaces are not guaranteed watertight. PNG is the visible educational scene. Keep JSON/NIfTI/VTI
metadata with meshes when sharing artifacts. These display surfaces are separate from the boundary
voxel-centre surfaces used by quantitative metrics.

## Real-data evidence and blockers

The following is historical evidence from the November 8 handoff audit, not a new upstream or
licensing verification. See [HANDOFF.md](../HANDOFF.md), sections C, F and H, for paths and evidence.

- The inspected Ultra-NeRF download was spine-phantom data, not a complete liver benchmark. All nine
  image arrays had nonfinite values; finite outliers were also present. Only 273 PNGs were available
  for 1,341 array frames. Two small simulated liver sweeps existed in external code clones, without
  independently registered reference labels. None of these assets is an operational project dataset.
- Source pose units, pixel spacing, coordinate conversion, calibration and same-subject grouping
  remain to be verified. A rigid-looking matrix alone does not establish these facts.
- Historical LiverUSRecon research described three unposed partial views per subject and a CT-derived
  shape-prior method, without the dense tracked sweep/US-to-CT plane registration required here.
  Patient data access and permitted use were unresolved. Invented poses cannot make this compatible
  with `Sweep`; a future unposed protocol must be designed and scientifically approved separately.

Confirm data-specific permissions, access/NDA obligations, healthy-subject scope and redistribution
terms before use. The project's MIT code licence does not license external data, weights or code.
Do not commit raw data, checkpoints, restricted references or generated experiment artifacts.
