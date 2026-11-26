# Method provenance and research integrations

Updated November 17, 2026. This document distinguishes executable baselines from proposed research
integrations. No published-method benchmark or clinical validation is claimed.

## Executable methods

| Method | Classification | Implemented behavior and limits |
| --- | --- | --- |
| `CompoundingReconstructor` | `simplified_baseline` | Known-pose pixel-centre forward splatting; nearest, bounded inverse-distance or truncated Gaussian kernels; explicit original/filled support |
| `ThresholdSegmenter` | `simplified_baseline` | Gaussian smoothing, Otsu/fixed threshold, optional hole filling and component filtering; one foreground label |
| `DynUNetSegmenter` | `adapted_reimplementation` | MONAI three-level DynUNet, Lightning training on reconstructed synthetic subjects, checkpoints and sliding windows; not official nnU-Net |
| `StudioReconstructor` | `adapted_reimplementation` | Pinned UltraNeRF-Studio encoder/MLP/render_method_3; per-case Lightning MSE optimization, fixed-seed native rendering and explicitly labelled compounded display volume. Original Ultra-NeRF parity is not claimed. |

Compounding transforms each pixel centre into world millimetres and then voxel indices. Nearest
rounding resolves half ties toward increasing indices. Weighted kernels accumulate within a physical
sphere of radius `kernel_radius_mm`; inverse distance is bounded by `distance_epsilon_mm`. Gaussian
sigma defaults to radius/3. The output is weighted intensity sum divided by accumulated weights.
Unobserved voxels remain zero unless controlled local hole filling is enabled. Distances respect
rotated/anisotropic grids. Optional filling is an index-space neighbour mean, not acoustic inference.
This algorithm is neither UltraGauss nor Ultra-NeRF, and is not a validated PLUS/IGSIO integration.

Thresholding provides an automatic binary software baseline. Constant Otsu input yields empty
foreground; fixed thresholds use strict `>`. Smoothing sigma and component-size controls are in voxel
units. The method does not distinguish vessel, cyst or organ identity. See [assumptions.md](assumptions.md)
for whole-organ versus individual tissue evaluation and metric definitions.

## Required research methods: unimplemented

UltraGauss, ImplicitVol, faithful original Ultra-NeRF and official 3D nnU-Net remain
unimplemented. An adapted Studio variant is operational; it is not substituted for original
Ultra-NeRF fidelity. MedSAM2 is now a **faithful integration** (see below). See [reconstruction training](reconstruction_training.md) for exact retained
behavior, deviations, source revision/licensing and component parity evidence.
The following leads were preserved by the handoff; upstream availability, licences and compatibility
must be checked again before integration.

| Method | Historical finding from HANDOFF.md | Required validation before a fidelity claim |
| --- | --- | --- |
| UltraGauss | Cached page/code availability conflicted; scratch Gaussian-plane experiments had unresolved numerical mismatches | Pin permitted implementation; verify probe-plane intersections, Gaussian aggregation, optimization and analytic kernel parity |
| ImplicitVol | Cached official clone `996f6ea` lacked a licence file; PlaneInVol initialization was fetal-brain-specific | Resolve code permissions; document architecture/encoding/pose optimization; establish a valid initializer and registered physical geometry |
| Ultra-NeRF | Cached official clone `4271e03` used TensorFlow 1.15/Python 3.7; newer Studio renderer differed | Preserve tissue-parameter field and acoustic forward model; test attenuation/reflection/scatter and stochastic behavior; numerically compare a PyTorch adaptation |
| MedSAM2 | Integrated 2026-11-26, see "MedSAM2" below | Done: pinned fork `332f30d`, official weights, key-slice box + bidirectional propagation, grid/box transforms tested; ultrasound kidney performance is being measured on TRUSTED |
| Official 3D nnU-Net | Separate scratch environment had training experiments, without project integration | Use the official planning/preprocessing/training/inference workflow; validate dataset conversion, subject separation, checkpoints and physical outputs |

A MONAI DynUNet-style Lightning baseline in `training/` and `seg/dynunet.py` has executed actual
CPU training, checkpoint reload and sliding-window inference. Synthetic supervision is explicit;
real evaluation references cannot become training targets in this adapter. It is an adapted
implementation, not official nnU-Net. Network similarity does not establish fidelity: automatic planning,
preprocessing, training schedules, cross-validation and ensembles are separate defining behavior.

## External assets and licensing evidence

The handoff recorded licence files in cached Ultra-NeRF, UltraNeRF-Studio, MedSAM2 and nnU-Net clones;
it recorded no licence files in cached ImplicitVol or PlaneInVol clones. Its historical reports described
MIT terms for the two Ultra-NeRF codebases and separate MedSAM2 code/model terms. Cached LiverUSRecon
assets had AGPL and CC-BY-NC-ND files. These observations do not establish permission for a new copy,
a particular dataset, derived weights, redistribution or combination with SonoVision. Consult the
exact pinned asset's terms before use. No third-party research implementation has been vendored by
the initial baseline work. The November 17 Studio integration now includes a small adapted subset
with all upstream MIT notices packaged under `src/sonovision/recon/licenses/`.

Every future method must record its source revision, code/data/weight terms, units, pose assumptions,
preprocessing, rendering rule, training or per-subject optimization, hardware and deviations. Use
`adapted_reimplementation` when changes are material; use `faithful_integration` only after defining
algorithmic behavior has been checked against a pinned authoritative implementation. Mark unavailable
features `unimplemented`. A successful import, tensor shape or fast microbenchmark is insufficient.

## MedSAM2: faithful integration

`seg=medsam2` runs the official MedSAM2 fork of SAM 2 (`bowang-lab/MedSAM2` at commit
`332f30d`, Apache-2.0, installed with the `[medsam2]` extra and `SAM2_BUILD_CUDA=0`) with the
authors' `MedSAM2_latest.pt` weights (Hugging Face `wanglab/MedSAM2`; the model card restricts
them to research and education use, so they live under `weights/` and are never committed).
The inference recipe is the authors' 3D script: slices along the first axis of the
reconstruction grid are the "video", a box prompt on one key slice is propagated forwards, the
state is reset and the same box is propagated backwards, the passes are unioned, and the
largest connected component is kept. The bundled copy of the official `sam2.1_hiera_t512.yaml`
(sha256 `dbab39b9…c5f54b`) is instantiated with `OmegaConf` and the same post-processing
overrides as `build_sam2_video_predictor_npz`, because SonoVision already owns global Hydra.

Explicit deviations and limits:

- No CT windowing: `[0, 1]` ultrasound intensities are scaled to `uint8`, nothing data-dependent.
- Prompts: a user box (`eval.segmentation.prompts.source=manual`) or, for batch evaluation, the
  **reference oracle** (`source=reference_oracle`): the bounding box of the reference label on
  its largest slice, padded by `margin_vox`. This is the one place a reference touches a model
  input; it is opt-in, recorded in every report with its boxes, and is a stand-in for the single
  user interaction MedSAM2 is designed around, not an automatic result.
- MedSAM2 was trained on CT, MRI, PET and cardiac ultrasound video. Renal ultrasound is
  zero-shot transfer; reported Dice is a measurement of that, not a claim of tuned performance.
- CPU inference works (tests use a stand-in predictor; the real model runs under `-m "gpu and
  external"` with `SONOVISION_MEDSAM2_CHECKPOINT` set) but is slow; use a GPU.
