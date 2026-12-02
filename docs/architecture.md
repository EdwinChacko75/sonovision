# Architecture

Updated 2026-12-02. SonoVision is an educational research prototype, never for diagnosis or
commercial use. [conventions.md](conventions.md) defines the authoritative coordinate contracts.

## Data and model boundaries

```text
SyntheticSweepDataset / UltraNerfDataset / ManifestSweepDataset /
TrustedKidneyDataset / SegThyDataset / UltraBonesDataset
    └── SweepCase
         ├── Sweep: images + calibrated poses + pixel spacing
         └── reference intensity/labels: evaluation; labels also supervise training
             where the adapter declares them trainable, and the nnU-Net export
             can add the source volume as a training image (docs/nnunet.md)

run_case: withhold frames → remove masks/reference metadata → Reconstructor.fit(Sweep)
         → intensity Volume → label Volume, by one of two routes:
              volume route:  Segmenter.segment(Volume)
              frames route:  SweepSegmenter.segment_sweep(the same Sweep, the run grid)
                             = 2D FrameSegmenter per frame → compound probabilities with the poses
         → evaluate withheld frames and independent references → persist report/artifacts

EducationalViewer: persisted intensity + optional labels/frames → interactive scene / exports
sonovision-web: finished run directories (+ references via the run's adapter) → browser review / learn
```

`Sweep.images` is `[N,H,W]`; `Volume.array` is `[D,H,W]`. Poses are proper rigid
`T_world_from_frame` transforms. All physical coordinates are millimetres. `VolumeGrid` stores
`shape_zyx`, `spacing_xyz`, `origin_xyz` and orthonormal direction columns. Result wrappers reject
physical grid changes, including equal-shaped arrays with different origins, spacings or directions.

`SweepCase` keeps references outside the model-facing object. The pipeline additionally removes
per-frame masks, label names and phantom configuration before fitting. The interface alone cannot
prevent a caller from supplying a reference-derived grid; applications must preserve this boundary.
The operational pipeline derives its grid exclusively from fitting frames, after withholding.

The Lightning segmentation data module designates training/validation labels as supervised targets
after splitting subjects. It accepts synthetic datasets, whose simulated labels are software-fixture
targets, and real datasets whose adapter declares `reference_labels_trainable = True` (TRUSTED, SegThy
and UltraBones100k). The reference labels of any other real dataset are refused as training targets.
Test labels remain reserved for evaluation. See [training](training.md#data-and-label-protocol).

## Independent modules

| Module | Responsibility |
| --- | --- |
| `data/types.py`, `data/preprocess.py` | Validated arrays, physical grids, geometry-preserving crop/resize |
| `data/synthetic.py`, `data/datasets/` | Deterministic fixtures; subject loading, inventories and splits |
| `data/datasets/trusted.py`, `segthy.py`, `ultrabones.py`, `ultrabones_twin.py` | Real-data adapters: TRUSTED kidney and SegThy thyroid volumes resliced into posed sweeps, UltraBones100k tracked freehand sweeps with CT bone meshes, and the resliced twin of those records |
| `data/reslice.py`, `data/freehand.py` | Posed 2D frames resliced from a 3D reference volume; hand-held trajectory and tracking-error model for such sweeps (`data=trusted_freehand`) |
| `data/io.py` | Pickle-free sweep arrays, JSON metadata, NIfTI and case persistence |
| `geometry/` | NumPy/PyTorch transforms, plane sampling, evaluation-only reference resampling |
| `recon/base.py`, `recon/compounding.py` | Shared reconstruction contract and known-pose compounding |
| `recon/cache.py`, `recon/digest.py` | Reconstruction cache keyed by exact inputs and parameters (see "Persistence and reproducibility"); content digests that bind cached volumes and checkpoints to their inputs |
| `recon/idw.py`, `fourier_mlp.py`, `hashgrid.py`, `gaussian_field.py`, `compounding_idwfill.py` | Reconstructors ported from Tanish's benchmark (nearest/IDW, Fourier MLP, hash grid, scalar Gaussian field) and the compounding-plus-IDW hybrid; see [results_bench.md](results_bench.md) |
| `recon/studio.py`, `studio_core.py`, `training/recon_module.py` | Adapted per-case neural ultrasound optimization and native model rendering; labelled display-volume surrogate |
| `recon/implicitvol.py`, `implicitvol_core.py`, `training/implicitvol_module.py`, `training/percase.py` | Adapted ImplicitVol implicit volume on known poses (optional delta pose refinement); shared per-case Lightning fit helper |
| `recon/ultragauss.py`, `ultragauss_core.py`, `training/ultragauss_module.py` | UltraGauss from the paper: Gaussian set, chi-square plane bounds, pair rasteriser, shadow, density control with Adam-state surgery, wall-clock snapshots |
| `seg/base.py`, `seg/threshold.py`, `seg/postprocess.py` | Shared label contract, binary threshold baseline, and the largest-component step every whole-organ segmenter is scored after |
| `seg/frames.py`, `seg/fusion.py` | Frames route: per-frame 2D segmentation of an images-only sweep, probability compounding onto the run grid (cache channel `frame_foreground_probability`), threshold and largest component |
| `seg/medsam2.py`, `seg/prompts.py` | MedSAM2 promptable segmentation through the official fork and weights; box prompts |
| `seg/nnunet.py`, `seg/frame_nnunet.py` | Official nnU-Net v2 model folders in the pipeline: 3D volumes (`seg=nnunet`) and 2D frames (`seg=frames_nnunet2d`); see [nnunet.md](nnunet.md) |
| `training/nnunet_export.py`, `nnunet_volumes.py`, `nnunet_frames.py`, `nnunet_trainers.py` | nnU-Net raw-dataset export with subject-grouped splits (volume cases and frame cases) and SonoVision's nnU-Net trainer variants |
| `cli/nnunet.py`, `cli/nnunet_export.py`, `cli/nnunet_frames.py` | `sonovision-nnunet` (plan, preprocess, train), `sonovision-nnunet-export` and `sonovision-nnunet-export-frames` |
| `cli/sync.py` | `sonovision-sync`: push run outputs and the reconstruction cache to the team bucket, or pull them back ([compute.md](compute.md)) |
| `training/`, `seg/dynunet.py` | Verified adapted Lightning/MONAI training, checkpoints and sliding-window inference |
| `eval/segmentation.py` | The one label scorer every route, script and rescoring uses (reference lattice), label-error volumes, per-frame 2D Dice |
| `eval/` | Metric definitions, withheld-frame protocol and strict JSON reports; `eval/support.py` is the common support (the compounding baseline's observed footprint) every method is scored on |
| `eval/paired.py`, `eval/thresholds.py`, `eval/selection.py` | Paired bootstrap comparison of two runs on the same subjects; validation-chosen thresholds and rescoring of saved probabilities; checkpoint and model selection on validation subjects |
| `eval/realism.py` | Acquisition statistics that compare real freehand sweeps with resliced ones ([realism.md](realism.md)) |
| `pipeline.py` | Scientific orchestration and subject artifacts |
| `cli/` | Hydra commands, selected subject splits and environment/config capture |
| `viz/viewer.py` | Optional PyVista/VTK educational display and exports |
| `viz/scene.py` | Finished run directories as viewer input: volumes, frames, the planes that were scored, stored scores, references through the run's own adapter |
| `viz/compare.py` | Display-only comparisons on the reconstruction grid: reference intensity and support, foreground FP/FN, slices, frame placement, PNG panes |
| `viz/layers.py`, `viz/web.py`, `cli/web.py` | Browser viewer (`sonovision-web`, trame): named 3D layers on one server-side PyVista scene; review and learn modes over finished runs; loopback-only server with a per-launch key |
| `viz/diagnostics.py`, `training/diagnostics.py` | Optional static error reports, fixed validation-case overlays and learning curves |

Concrete methods declare `MethodInfo` and `IntegrationStatus`. `ReconstructionResult` contains the
volume, final poses, timing, provenance, optional model renderer and coverage diagnostics.
`SegmentationResult` contains physical integer labels, class names, timing and provenance. A volume
method renders comparison planes with trilinear sampling; labels use nearest-neighbour sampling.

The Studio adaptation reserves internal validation frames after outer test withholding; even its
grid uses training frames only. Lightning owns optimization/checkpointing. Its acoustic field
renders planes natively for scoring; a separate compounded model-plane surrogate supplies the
viewer/volume interface. See [reconstruction training](reconstruction_training.md) for semantics.

## Persistence and reproducibility

A Hydra run stores its resolved configuration, environment/package/Git snapshot, `dataset.json`
inventory/provenance and persisted subject split. Subject output includes `fitting.npz`, optional
`withheld.npz`, NIfTI reconstruction, segmentation and coverage arrays, `metrics.json` and
`metadata.json`. Each NPZ/NIfTI has a required
JSON sidecar. See [datasets.md](datasets.md) for format and physical-coordinate details.

Deterministic reconstructions are also kept in a **reconstruction cache**
(`${paths.cache_dir}/reconstructions/<method>/<subject>__<key>.npz` plus a JSON sidecar,
`configs/cache/default.yaml`). The key is the method name and its `CACHE_REVISION`, every
reconstructor parameter, the content digest of the modelling sweep (images, poses, spacing,
subject, frame and sweep IDs, so an evaluation's fitting subset and a training run's full sweep
never share an entry) and the requested grid. A hit restores the complete result (volume, poses,
coverage arrays, scalar extras and the original `fit_seconds`) bit for bit; anything that differs
is a miss and a recompute. Compounding entries reproduce the whole result. Neural methods are
cached only when rendered from a checkpoint (`recon.checkpoint_path`; key: checkpoint SHA-256,
model and export options), as volume-only entries served to volume consumers (segmentation
training, figures) and never to evaluation, which keeps rendering its withheld planes from the
model; the device that rendered the volume is recorded in the `render_device` extra and is not part
of the key, because renders of one checkpoint on different devices agree to floating-point
precision. Entries are files named after the method and subject (sanitised to portable names, the
key suffix keeps them unique). Every report records the entry
it read or wrote under `metadata.reconstruction_cache` (key, path, creation time, and the
experiment, run directory, Git commit and package versions that produced it). Cached volumes are
derived data under the source dataset's licence and never enter Git.

`reconstruction_fit_seconds` excludes automatic grid creation and is the wall time of the fit that
produced the volume: on a cache hit (`reconstruction_cache_hit = 1`) it is the earlier run's fit
time, not the load time. Segmentation timing covers the model
wrapper call. `processing_seconds` covers splitting, reconstruction, segmentation and evaluation
(a skipped fit shortens it); it is recorded before artifact serialization, diagnostic plotting and
viewer rendering. These timings are distinct from training time and complete command wall time.

Seeds initialize Python, NumPy and PyTorch; independent generators determine synthetic subjects,
subject splits and withheld frames. Deterministic PyTorch algorithms are requested with warnings.
Numerical identity across devices, dependency versions or unsupported stochastic kernels is not
promised. Reuse the recorded configuration and environment when reproducing an experiment.
