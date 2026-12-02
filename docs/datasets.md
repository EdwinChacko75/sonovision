# Datasets and persisted formats

Updated December 2, 2026. Operational adapters cover generated synthetic subjects, the pinned
Ultra-NeRF simulated liver examples described below, persisted SonoVision manifests, and three real
research datasets: TRUSTED, SegThy and UltraBones100k (each has its section below).
`data=liverusrecon` remains a reserved configuration with no implemented adapter; author access
has been requested by the project team, but the patient dataset is not integrated.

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

## Ultra-NeRF simulated liver examples

`data=ultra_nerf` loads a prepared subset of the official repository examples at revision
`4271e03539b4537be6db36b00e04654ceb781217`. This is an external simulated dataset adapter,
**not an implementation of the Ultra-NeRF reconstruction method**. The two bundled sweeps
are `l2` and `r2`, each with 200 uint8 images of shape `[512,256]` plus source transforms.
They are grouped conservatively as **one anatomy case**, `ultra_nerf_simulated_liver_example`.
Neither independent-subject identity nor the complete seven-sweep release is established here.

The official [loader](https://github.com/magdalena-wysocki/ultra-nerf/blob/4271e03539b4537be6db36b00e04654ceb781217/load_us.py),
[ray helper](https://github.com/magdalena-wysocki/ultra-nerf/blob/4271e03539b4537be6db36b00e04654ceb781217/run_nerf_helpers.py),
[renderer](https://github.com/magdalena-wysocki/ultra-nerf/blob/4271e03539b4537be6db36b00e04654ceb781217/run_ultra_nerf.py)
and bundled `logs/synthetic_200k/config.txt` define the supported sampling profile:

- Raw translations are millimetres; upstream converts these and probe dimensions to metres.
  SonoVision keeps millimetres throughout.
- Lateral pixel centres use `x=(c-W/2)*80/W` mm. Source poses locate the probe centre,
  so the adapter shifts translation by `R @ [-40,0,0]` to locate pixel `(0,0)`.
- Depth samples use the renderer's inclusive `linspace(0,140,512)`: row spacing is
  `140/511` mm, not `140/512`; column spacing is `80/256` mm.
- Rows follow source local `+y`, columns local `+x`; images are neither flipped nor transposed.
- Images are scaled by the fixed dtype range, `uint8 / 255`, without per-frame minmax fitting.

These are **pinned official-renderer conventions**, validated by mathematical coordinate parity.
Independent ImFusion export calibration/anatomical landmark verification is unavailable. The
README's rounded spacing alone would not establish this mapping; no CT-derived grid is used.

### Geometry finding and explicit quarantine

All 400 original PNG frames match their NPY arrays pixel for pixel. However, the `l2` rotation
blocks are sheared: `max(abs(R.T @ R-I)) = 0.0100343057`. They violate the existing rigid-pose
contract. Raw `l2` files are preserved and checksummed, but **excluded by default and explicitly
quarantined**, with the reason in the manifest and validation report. Selecting `data.sweeps=[l2,r2]`
fails; the adapter does not project rotations, resample images or relax validation.

`r2` passes rigidity (`max` Gram error about `5.96e-8`) and source/canonical coordinate checks.
`data.sweeps=[r2]` is the runnable default. A future affine-aware import or corrected upstream
poses requires a separately documented and validated conversion before `l2` can be admitted.

### Benchmark view of the same files (`data=ultra_nerf_bench`)

Tanish's coverage benchmark (`bench/`, see `docs/results_bench.md`) used these files three ways
the strict adapter does not, so the adapter now exposes each as an option with the provenance
beside it, and `configs/data/ultra_nerf_bench.yaml` records his choice:

| option | strict default | benchmark | why they differ |
|---|---|---|---|
| `downsample` | 1 (512 x 256) | 4 (128 x 64 block means) | compute; pixel (0, 0) moves to the first block's centre |
| `probe_depth_mm` | 140 (pinned original Ultra-NeRF `logs/synthetic_200k/config.txt`) | 139 (UltraNeRF-Studio `configs/config_base_nerf.txt`) | the two upstream code bases ship the same `.npy` files with different depth constants; neither is wrong, the choice must be stated |
| `rigid_atol` | 1e-4 (quarantines `l2`) | 0.02 (admits `l2`, max Gram error 0.0100) | re-orthonormalising would move pixels by up to ~1 mm, so the benchmark loosened the check instead; the tolerance travels in `Sweep.metadata["rigid_atol"]` and every report |

With the benchmark config the adapter reproduces `bench/data.py` exactly on the real files (images
bit-identical, pixel world positions within 1e-13 mm). The strict default is unchanged.

### Prepare and validate

Preparation copies the already downloaded, pinned examples into durable local storage. It makes
no network requests and refuses existing destinations. Keep the source repository at the exact
revision above; the command checks Git state, known asset/source hashes, every PNG/NPY pair,
array structure, geometry and source evidence before admitting data. It preserves the upstream
MIT LICENSE and supporting code/config files locally; it does not infer terms for the separate
full dataset or redistribute any binary data in this repository.

```bash
.venv/bin/sonovision-prepare-ultra-nerf \
  --source-repo /absolute/path/to/pinned-ultra-nerf \
  --root /absolute/path/to/data/raw/ultra_nerf/synthetic_liver_examples
.venv/bin/sonovision-prepare-ultra-nerf --validate-only \
  --root /absolute/path/to/data/raw/ultra_nerf/synthetic_liver_examples
```

The prepared directory contains unchanged `l2/{images,poses}.npy`, `r2/{images,poses}.npy`,
`source_evidence/`, `liver_examples.json` and `validation.json`. The JSON records source revision,
SHA-256 digests, quarantine, grouping and limitations. Checksums and geometry are checked again
when loading. No pose, pixel spacing, segmentation label or reference volume is invented.

### Run the existing pipeline

```bash
# Fast integration preset: every tenth r2 frame (20 frames, 16 fit / 4 withheld).
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/sonovision-evaluate +experiment=ultra_nerf_liver_smoke \
  data.root=/absolute/path/to/data/raw/ultra_nerf/synthetic_liver_examples
# Full r2 sweep: 200 frames, 160 fit / 40 withheld, with the same preset and seed.
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/sonovision-evaluate +experiment=ultra_nerf_liver_smoke data.frame_stride=1 \
  data.root=/absolute/path/to/data/raw/ultra_nerf/synthetic_liver_examples
```

The preset uses nearest compounding at 2 mm spacing with one local hole-fill pass. All source
frames are integrity/geometry-checked before explicit decimation. Withholding still happens
before reconstruction bounds and fitting. `dataset.json` saves the source inventory and current
validation report alongside run configuration/environment records. The source inputs also remain
available in the saved withheld sweep metadata; model-facing masks/reference metadata are stripped.

There are **no verified segmentation masks or reference CT volumes** in these examples. The
existing threshold output is a display baseline, not expert anatomy. Withheld image metrics and
coverage are computable; anatomical Dice, tissue scores and reference-volume similarity cannot
be claimed. This single anatomy is suitable for reconstruction development, not a supervised
segmentation training cohort or evidence of generalization across patients.

Optional actual-file tests (excluded from ordinary CPU CI):

```bash
SONOVISION_ULTRA_NERF_ROOT=/absolute/path/to/prepared-dataset \
  .venv/bin/python -m pytest -q tests/integration/test_ultra_nerf_external.py
```

## TRUSTED kidney ultrasound (real anatomy, resliced acquisition)

`data=trusted` loads the TRUSTED dataset (IRCAD France; figshare doi:10.6084/m9.figshare.27981050,
Ndzimbong et al., *Scientific Data* 12:615, 2025): 59 transabdominal **3D** ultrasound volumes of
single kidneys from 39 patients (both kidneys for 20), 0.3 mm isotropic (up to 1024x768x720 voxels), with whole-kidney
masks from two annotators plus a STAPLE-estimated ground truth, and paired CT (unused here).
Expected layout after extraction: `data/raw/trusted/extracted/TRUSTED_dataset_for_nsd/US_DATA/`
with `US_images/<id>_imgUS.nii.gz` and `US_masks/<annotator>/<id>[1|2]_maskUS.nii.gz`,
where `<id>` is `<patient><L|R>` (for example `206L`).

**Licensing.** figshare labels the record CC BY 4.0, but the archive contains
`data_use_agreement.txt`, which must be printed, signed and e-mailed to the dataset
administrators, forbids redistribution, and requires citing the paper. The project treats the
DUA as binding: every user signs it, the archive lives only in `data/raw/` and the team's private
bucket, and reports cite the paper. The adapter's `describe()` repeats this.

**What the adapter does.** Each kidney volume becomes one `SweepCase`:

- The NIfTI affine defines the world frame in millimetres verbatim (flipped axes are kept as a
  direction matrix; sheared headers are rejected). Intensities are `uint8 / 255`. Masks are
  stored as float 0/1 volumes with numerical noise around 1e-13; values are rounded (anything
  further than 1e-3 from an integer is rejected) and `1` maps to class `1 = kidney`.
- `downsample: k` block-averages intensities and takes the block-majority label, multiplying the
  voxel spacing by `k` and moving the origin to the first block centre so world positions stay
  exact. The default `2` gives 0.6 mm voxels (about 150 MB per case instead of 1.2 GB).
- Frames are **resliced** from the volume along the configured `sweeps` (linear, fan or
  rotational trajectories in world mm at any azimuth and tilt; see
  [`reslice.py`](../src/sonovision/data/reslice.py)). Per-frame masks are the label volume
  sampled nearest-neighbour at the same poses; the sweep metadata records the valid-pixel
  fraction of every frame (pixels outside the volume read as 0).
- `reference_label_volume` and `reference_intensity_volume` are the (downsampled) source
  volumes, used only by evaluation and, because `reference_labels_trainable=True`, by
  supervised segmentation training.
- `groups` maps every subject to its patient, and `subject_level_split(..., groups=...)` keeps
  both kidneys of a patient in the same split. `sonovision-train` and the Hydra CLIs pass
  `dataset.groups` automatically.

**What it does not do.** No acquisition physics is simulated. The resliced frames carry the real
texture, speckle and shadows of the source volume, but those artefacts are frozen to the
original 3D probe direction instead of changing with each slicing angle, and frames never
disagree with each other. Reconstruction on this data therefore tests pose geometry,
interpolation and gap handling on real tissue, not the harder fusion of inconsistent real
sweeps. Every sweep's metadata carries `acquisition: resliced_reference_volume` and this note.

**Probe side and the hand-held variant.** The legacy reslice convention puts the virtual probe on
the deep side of every TRUSTED kidney, looking back toward the original 3D probe, so baked shadows
run up the frame. `+data.beam_world=[0,-1,0]` puts it on the true side; the default stays legacy so
locked numbers reproduce. `data=trusted_freehand` (`+experiment=trusted_freehand`) keeps the volumes,
masks, frame lattice and splits, but sweeps them as a hand would, calibrated to UltraBones100k:
four passes with rocking, frame drops, and observed poses with tracking error. Its frames still
come from one fixed volume, so separate passes agree far more than real ones do. See
[realism](realism.md) for the measurements. Both reslicers centre the sweeps on the bounding box
of the expert mask, a stand-in for a sonographer aiming at the kidney: the reference places the
inputs, which are never cut off or too deep as real scans can be (onboarding section 5.4).

Quick run on one kidney (CPU, 1.2 mm voxels):

```bash
sonovision-reconstruct +experiment=trusted_smoke data.subjects=[206L] \
  paths.data_root=/path/to/data hydra.run.dir=outputs/trusted-smoke
```

## SegThy thyroid ultrasound (real anatomy, resliced compounded volumes)

`data=segthy` loads the TUM CAMP SegThy release (Krönke et al., PLOS ONE 2022,
https://www.cs.cit.tum.de/camp/publications/segthy-dataset/; **CC BY**, cite the authors):
tracked 3D ultrasound of healthy volunteers' thyroids, compounded by the authors into 0.12 mm
isotropic uint8 volumes (0..247) with expert labels for 32 scans (`ground_truth_data`: thyroid,
carotid artery, jugular vein) and the authors' network thyroid labels for 504 scans
(`network_results`, `data=segthy_network`). Scan names are `volunteer_physician_repeat_lobe`
(`004_P1_1_left`); splits group by volunteer. Download `US_data.zip` (19.7 GB) to
`data/raw/segthy/` and extract `US_volunteer_dataset/` next to it, or `make aws-pull-data`.

Like TRUSTED, the release holds volumes, not frames: the adapter reslices each volume, so frames
have real texture but no acquisition physics of their own and the labels are evaluation
references. Defaults reproduce Tanish's benchmark loader (`bench/segthy.py`) frame for frame:
intensities divided by 247, 4x block mean (0.48 mm), labels at the centre of every downsampled
voxel with his rounding (network labels are stored rotated and cropped relative to their images
and go through both affines), stored vessel values 4/5 merged into 2/3, three misnamed label
files mapped back to their scans, and two perpendicular axis-aligned linear sweeps (sagittal
along x, transverse along z) of frames 1 mm apart with one centre-cropped frame size.
`layout: trajectories` instead places TRUSTED-style sweep specifications around the label
bounding box. Downsampled volumes are cached as NPZ under `data/cache/segthy` (DUA-free, CC BY).
## UltraBones100k (real tracked freehand sweeps, CT bone reference)

`data=ultrabones` loads UltraBones100k (Wu et al., Comput Biol Med 194:110435, 2025; arXiv:2502.03783;
https://huggingface.co/datasets/luohwu/UltraBones100k, **CC BY 4.0**, cite the paper): the only public
set found whose inputs are **genuine tracked 2D freehand sweeps** of a real anatomy with a 3D label.
Fourteen ex-vivo cadaver lower limbs; per specimen, `ultrasound_records/<fibula|foot|tibia>/recordNN/`
holds 950 x 811 px frames (`UltrasoundImages/<timestamp>.png`, 0.05392 mm per pixel), per-frame bone
labels (`Labels/`: the thin surface line the authors reconstruct from; `Labels_full/`: the full band),
`tracking.csv` (optical-tracker position in mm and extrinsic x-y-z Euler angles in degrees, plus the
authors' intensity-refined `*_optimized` poses; two column layouts: specimen 1 carries `width`/`height`,
specimens 2 to 14 carry `file_path`/`sweep_index`/`error` instead, and the adapter reads both; specimens 10
and 11 were recorded at 884 x 829 px and 0.0579 mm/px, which the fixed pixel size still rejects) and the authors' point clouds; `CT_bone_segmentations/`
holds one watertight STL per anatomy plus a merged model, already in the tracker frame. 41.6 GB as
`specimen01.zip` to `specimen14.zip`; raw zips are mirrored in the bucket under
`data/raw/ultrabones100k` and extract to `data/raw/ultrabones100k/extracted/specimenNN/`.

The adapter reproduces the authors' frame-to-world chain from their `3D_reconstruction_from_US.py`
(`T_tracking @ T_calibration @ T_scale`, pixel centres at `(col + 0.5, row + 0.5)`, calibration
translation and Euler angles hard-coded there) in the package's pixel-(0,0)-centre pose convention,
and was checked on specimen 1: label pixels projected with it land within 0.05 mm (one pixel) of the
authors' released point cloud, and 0.6 mm (median, optimised poses) from the CT fibula surface. One
subject is one sweep record (`specimen01_fibula_record01`); splits group by specimen. Options:
`poses` tracked or optimized, `frame_labels`, `downsample` (block mean, default 4: 0.216 mm pixels,
237 x 202 frames; masks keep any labelled pixel of the block), `frame_stride`, `reference` (below),
`reference_voxel_mm` (solid voxelisation: a voxel is bone when its centre lies inside the mesh, so the
labelled volume matches the mesh volume; under a second per bone at 0.5 mm) and `reference_margin_mm`
(the reference lattice is the sweep's bounding box plus this margin, background wherever the box holds
no bone, so bone Dice and surface distances describe the whole scanned region and not the whole bone:
bone predicted anywhere in the box is scored, including away from the mesh). `reference: merged`, the
default and the main number, voxelises the specimen's complete bone model, so every bone the sweep can
see is in the reference. `reference: anatomy` is the per-bone view against the record's own bone only;
a neighbouring bone inside the scanned box is background there, so predicting it correctly counts as a
false positive. Specimens 11 and 13 do not load with the default reference: see "Known mesh defects"
below. Frames and voxelised meshes are
cached as NPZ under `data/cache/ultrabones100k`, keyed by the content of their source files (the
selected image and label PNGs and `tracking.csv`, or the STL), so corrected sources are never served
stale. There is no intensity reference: these are the only
measurements of the specimen, so `reference/ssim` is undefined by design and the frames can disagree
between passes, which is exactly what the neural reconstructors are meant to model.

**Resliced twin.** `data=ultrabones_twin` takes the same options plus `source_poses`,
`volume_voxel_mm` and `volume_kernel_mm`. It compounds each record into a volume at the refined poses
and cuts every frame back out of that volume. The result is the record as a resliced dataset like
TRUSTED would show it: the same anatomy, geometry, labels and tracker error, but no view-dependent
image formation, scored against its own volume (`reference/*` is defined). It exists to compare
real and resliced frames on the same tissue; see [realism](realism.md#same-anatomy-ultrabones-against-its-own-resliced-twin).

### Known mesh defects (specimens 11 and 13)

Four released meshes are not watertight: `tibia.stl` and `CT_bone_model_merged.stl` of specimens 11 and
13. The tibia surface has a hole (about 45 x 38 x 21 mm near the proximal end in specimen 11, about
6 x 1 x 3 mm in specimen 13; 162 and 14 boundary edges), and the merged model contains the same tibia. A
mesh with a hole has no defined inside, so `voxelize_mesh` refuses it with
`SweepValidationError: ... is not watertight`. Measured 2026-11-28 on the local extraction.

What this means in practice:

- With `reference: merged` (the default) all 19 records of specimens 11 and 13 fail to load, out of 135.
  A run over every specimen stops at the first of them.
- With `reference: anatomy` their 13 fibula and foot records load; the 6 tibia records fail in either mode.
- The failure is always this error at load time. It never produces a score against a wrong reference.

To run across specimens, leave these two out (`data.specimens=[specimen01,...]`) or use
`data.reference=anatomy` for their fibula and foot records. The meshes are deliberately not repaired:
capping specimen 13's hole would change almost nothing, but closing specimen 11's opening means deciding
where the bone ends, which would bias scores there. If that check is ever relaxed or a repair is added,
these 19 records are the ones whose references change; `tests/unit/test_ultrabones_data.py` asserts that
an open mesh is refused.

`+experiment=ultrabones_smoke` runs compounding on one fibula sweep (every 4th frame, 10 % withheld,
0.5 mm grid) with bone Dice and surface distances against the mesh. First run (2026-11-27, specimen 1
fibula record 1, 223 frames): withheld-plane PSNR 21.6 dB and SSIM 0.56 (22 withheld frames), against
34 dB / 0.87 for the same compounder on resliced TRUSTED kidneys, because real passes disagree where
resliced frames cannot; 16 min on CPU at 0.5 mm (the sweep box is about 93 x 139 x 429 mm). The threshold
segmenter is not a bone segmenter (Otsu on a bone sweep gives Dice 0.09, MSSD 31 mm), so the bone
reference is only meaningful with a bone-surface predictor: the per-frame labels compounded into 3D,
the authors' released network, or a model trained on `Labels`. That was the next step at the time,
not a fault of the reference. The two models below take another route: 3D models trained on the
voxelised CT bone model.

First bone-surface predictor (2026-11-29, `+experiment=ultrabones_train`, `seg=dynunet_bone`): the
adapted DynUNet trained on 55 compounded fibula and tibia records (1 mm grid, every 4th frame) of
eight specimens (01, 03 to 08, 14) with the voxelised CT bone model as the label, 11 records of two
more specimens for validation (09 and 12; training-monitor Dice 0.61 at epoch 60, 0.594 ± 0.099 through the evaluation pipeline), scored on the 9 records of the
held-out specimen 02: bone Dice 0.53 ± 0.11 (fibula 0.41 over 4 records, tibia 0.62 over 5), MSSD
6.9 ± 0.7 mm, HD95 35 ± 3 mm (`outputs/ultrabones-dynunet-v1{,-test}`). Segmentation inference takes
6 s per record; the whole record takes 128 ± 16 s, almost all of it the 1 mm compounding (93 ± 16 s).
One test specimen, one seed: the first real-sweep bone number, not a benchmark. Compounding scores
18.0 ± 1.1 dB / 0.41 SSIM on the withheld planes of those sweeps, against 34 dB on resliced kidneys.

A 3D nnU-Net trained on the same records and split followed on 2026-12-01; its result, the
comparison with this DynUNet and the same one-specimen limit are in
[nnunet.md](nnunet.md#result-one-run-2026-12-01).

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

Viewers read finished runs through `viz/scene.py`, never by refitting. The reconstructed plane shown
for a withheld pose is `withheld_rendered.npz` when the run saved it (the planes that were scored),
a reslice of the volume for volume-rendered methods (identical to what was scored), and otherwise a
volume reslice labelled as *not* the scored render: for model-rendered methods the two differ, and
for Ultra-NeRF the volume is only a display surrogate. Runs are shown side by side only when they
withheld the same frames. References come from the run's own adapter (`<run>/config.yaml`) through
`SweepDataset.reference_volumes`, which TRUSTED answers from its cache without reslicing a sweep, and
must lie on the lattice recorded as `segmentation_evaluation_grid`. `viz/compare.py` puts them on
the reconstruction grid for display; its overlays use the same foreground union as the scored Dice,
but the scores shown beside them are always the stored ones.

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
