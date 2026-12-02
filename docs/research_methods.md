# Method provenance and research integrations

Updated December 1, 2026. This document distinguishes executable baselines from proposed research
integrations. No published-method benchmark or clinical validation is claimed.

## Executable methods

| Method | Classification | Implemented behavior and limits |
| --- | --- | --- |
| `CompoundingReconstructor` | `simplified_baseline` | Known-pose pixel-centre forward splatting; nearest, bounded inverse-distance or truncated Gaussian kernels; explicit original/filled support |
| `ThresholdSegmenter` | `simplified_baseline` | Gaussian smoothing, Otsu/fixed threshold, optional hole filling and component filtering; one foreground label |
| `DynUNetSegmenter` | `adapted_reimplementation` | MONAI three-level DynUNet, Lightning training on reconstructed synthetic subjects and on real datasets whose adapter opts in (`reference_labels_trainable`: TRUSTED, SegThy, UltraBones100k), checkpoints and sliding windows; not official nnU-Net |
| `NnUNetSegmenter` | `faithful_integration` | Official nnU-Net v2 (`nnunetv2` 2.8.1) planning, preprocessing, training and inference; SonoVision writes the raw dataset and subject-grouped splits and loads the trained folder. Deviations from a full nnU-Net protocol: one fold on SonoVision's fixed patient-grouped split (no cross-validation, no ensemble), and SonoVision's threshold and largest-component step instead of nnU-Net's own post-processing. Measured once on TRUSTED and once on UltraBones100k (specimen-grouped split), see [nnunet.md](nnunet.md) |
| `MedSAM2Segmenter` | `faithful_integration` | Official MedSAM2 fork and weights, key-slice box prompt and bidirectional propagation; the box comes from the reference label (`reference_oracle`), so its rows stand in for a user interaction. See "MedSAM2: faithful integration" below |
| `StudioReconstructor` | `adapted_reimplementation` | Pinned UltraNeRF-Studio encoder/MLP/render_method_3; per-case Lightning MSE optimization, fixed-seed native rendering and explicitly labelled compounded display volume. Original Ultra-NeRF parity is not claimed. |
| `UltraGaussReconstructor` | `adapted_reimplementation` | UltraGauss (ICLR 2026) written from the paper, no official code: probe-plane-intersection Gaussian rendering (Eq 6-9), triangular precision (Eq 10-11), chi-square box rasterisation (Eq 13-14), Beer-Lambert shadow (Eq 15), paper init and learning rates, 3DGS-style density control; pure PyTorch pair rasteriser, fp32 only. |
| `ImplicitVolReconstructor` | `adapted_reimplementation` | Pinned ImplicitVol SIREN field, positional encoding, SSIM-5 loss and learning-rate schedule; per-case Lightning optimisation on **known** poses with optional per-frame delta refinement; native plane rendering; volume = field sampled on the grid. Not the sensorless pipeline (no PlaneInVol). |
| `IDWReconstructor` | `simplified_baseline` | Tanish's benchmark `idw` / `nearest` (`bench/methods/idw.py`): cKDTree over every training pixel centre, inverse-squared-distance weights (1e-6 mm floor) over the k nearest (k=1 is `nearest`); planes rendered by querying pixel centres directly; no support limit, no physics |
| `FourierMLPReconstructor` | `simplified_baseline` | Tanish's benchmark `fourier_mlp`: Fourier-feature coordinate MLP (6 frequencies, three 128-unit ReLU layers, sigmoid), Adam 1e-3, 2,500 steps, batch 4,096 on mean/half-extent normalised training points; planes rendered at pixel centres; not Ultra-NeRF (no view direction, no physics) |
| `HashGridReconstructor` | `simplified_baseline` | Tanish's benchmark `hashgrid`: pure-PyTorch Instant-NGP style 12-level hashed trilinear encoding and small MLP, Adam 1e-2 (MLP 1e-3), 3,000 steps, batch 8,192 on the 2 mm-padded training box (queries clamped); position-only, no beam direction, no physics |
| `GaussianFieldReconstructor` | `simplified_baseline` | Tanish's benchmark `gaussian_field`: 2,048 axis-aligned scalar Gaussians plus bias initialised at random training points, Adam 5e-4, 10,000 steps, batch 2,048; unclipped plane renders, clipped volume; NOT UltraGauss (no probe-plane rendering model) |
| `BackfilledCompoundingReconstructor` | `simplified_baseline` | `recon=compounding_idwfill`: `CompoundingReconstructor` wherever the kernel or the local hole fill touched a voxel (bit-identical), Tanish's IDW (k nearest training pixel centres, inverse-squared distance) in every other voxel; planes resampled from the volume; cacheable. A hybrid motivated by the TRUSTED gap rows, not a published method |

The frames route (`FrameRouteSegmenter`: a 2D model segments each frame and the per-frame probabilities are
compounded into the grid) is not in this table; it is described in [training.md](training.md), and its
locked test result and limits are in [results_trusted.md](results_trusted.md).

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

## Required research methods: integration status

Faithful original Ultra-NeRF remains unimplemented. Official 3D nnU-Net is integrated since
2026-11-30 (see [nnunet.md](nnunet.md)). An adapted Studio
variant is operational; it is not substituted for original Ultra-NeRF fidelity. ImplicitVol is
now an **adapted reimplementation** on known poses (see below). UltraGauss is an **adapted
reimplementation from the paper** (see below); because no official code exists, no claim of
parity with the authors' implementation is possible. MedSAM2 is now a
**faithful integration** (see below). See [reconstruction training](reconstruction_training.md) for exact retained
behavior, deviations, source revision/licensing and component parity evidence.
The following leads were preserved by the handoff; upstream availability, licences and compatibility
must be checked again before integration.

| Method | Historical finding from HANDOFF.md | Required validation before a fidelity claim |
| --- | --- | --- |
| UltraGauss | Implemented from the paper 2026-11-26, see "UltraGauss" below; the project page still lists the code as "Coming Soon" | When the authors release code: diff the rendering equations, bounds, densification adaptations and loss against it, and re-run the TRUSTED rows |
| ImplicitVol | Integrated 2026-11-26, see "ImplicitVol" below | Done for the known-pose setting: upstream field/encoding/loss/schedule pinned at `996f6ea`, physical geometry normalised from the fitting frames. The sensorless initialiser (PlaneInVol) is fetal-brain-specific and remains out of scope. |
| Ultra-NeRF | Cached official clone `4271e03` used TensorFlow 1.15/Python 3.7; newer Studio renderer differed | Preserve tissue-parameter field and acoustic forward model; test attenuation/reflection/scatter and stochastic behavior; numerically compare a PyTorch adaptation |
| MedSAM2 | Integrated 2026-11-26, see "MedSAM2" below | Done: pinned fork `332f30d`, official weights, key-slice box + bidirectional propagation, grid/box transforms tested; ultrasound kidney performance was measured on TRUSTED with oracle box prompts, see [results_trusted.md](results_trusted.md) |
| Official 3D nnU-Net | Integrated 2026-11-30, see [nnunet.md](nnunet.md) | Done: the official planning, preprocessing, training and inference workflow, with tested dataset conversion, subject-grouped splits, checkpoint records and physical outputs. Measured once on TRUSTED with a fixed split and once on UltraBones100k with a specimen-grouped split ([nnunet.md](nnunet.md)); the paper's 5-fold protocol has not been run |

A MONAI DynUNet-style Lightning baseline in `training/` and `seg/dynunet.py` has executed actual
CPU training, checkpoint reload and sliding-window inference. Synthetic supervision is explicit,
and a real dataset's expert labels become training targets only when its adapter opts in
(`reference_labels_trainable`): TRUSTED does, with the patient-grouped split keeping the test
kidneys out of training (`docs/results_trusted.md`). Inference keeps the largest 26-connected
foreground component, the step MedSAM2 applies (the threshold baseline keeps its largest 6-connected
component), except for the UltraBones
bone model, whose reference holds several bones (`seg=dynunet_bone`). It is an adapted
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

## UltraGauss: adapted reimplementation from the paper (no official code)

`recon=ultragauss` implements Eid, Namburete and Henriques, *UltraGauss: Ultrafast Gaussian
Reconstruction of 3D Ultrasound Volumes* (ICLR 2026) from the paper alone; provenance and the list
of open choices are in `src/sonovision/recon/licenses/ultragauss.txt`. What the paper states is
implemented as stated: a set of anisotropic 3D Gaussians whose precision is parametrised as
`L L^T + epsilon I` with a lower-triangular `L` (diagonal `raw^2 + beta`, Eq 11 and Sec 4.6); rendering by evaluating each
Gaussian where it intersects the probe plane and taking the opacity-weighted mean of colours
plus a uniform background term (Eq 6-9, no depth sorting, no transmittance compositing);
rasterisation only inside each Gaussian's 95 % chi-square ellipsoid box, with Gaussians whose
plane-normal extent misses the plane rejected first (Eq 13-14, Sec 4.4); Beer-Lambert shadowing
accumulated down image rows with `delta = 1/H` (Eq 15); initialisation `mu` uniform in the
acquisition box, `c = 0.5`, `alpha = 0.731`, `L_ij ~ U[4, 5]` in normalised coordinates; Adam with
learning rate 0.05 for all parameters except `mu`, which decays exponentially from 1.6e-4; new
Gaussians sampled as `mu + L^-T z` (Eq 12). Coordinates are physical millimetres normalised by
the fitting frames' bounding box, which is the frame the paper's initialisation refers to.

Choices the paper leaves open, all configurable and recorded as `paper_unspecified` in every
run's `membership.json`: the loss (3DGS L1 + 0.2 D-SSIM), densification thresholds and schedule
(3DGS defaults: start 500, stop 15 000, every 100, split large / clone small, prune opacity <
0.005, cap 4N, with two departures measured on 206L: the gradient threshold is calibrated to 2.5e-3
because 3DGS's 2e-4 lies below the median of the in-plane statistic on 160x128 TRUSTED frames and
would densify every Gaussian at every event, see `density_events.json` percentiles; and the periodic
opacity reset is off, because resetting every opacity to 0.01 every 3 000 steps collapsed withheld
PSNR from 27-28 dB to 11-19 dB at each reset under the normalised mixture of Eq 7, and the 100k run
recovered less each time, 25, 22 and 19 dB, as it grew; 3DGS needs the reset to clear floaters that
alpha compositing accumulates near the camera, which a normalised mixture does not have), the densification
gradient statistic under plane intersection (in-plane projection of `dLoss/dmu`), the end point and
length of the `mu` decay (1.6e-6 over 30 000 steps), the background term's initialisation and
constraints, the colour constraint (sigmoid) and the iteration semantics (one frame per step,
drawn with replacement, wall-clock recorded as the paper reports).

The value of `epsilon` in `Lambda = L L^T + epsilon I` (Sec 4.6) is also unspecified. It bounds every
marginal standard deviation by `1 / sqrt(epsilon)`, and the config sets it so that bound is 10 % of
the acquisition extent (`sigma_max_fraction: 0.1`, the 3DGS size-prune threshold). This matters:
with a negligible `epsilon` about a thousand Gaussians per 206L run grew to whole-frame size within
one hundred steps (the normalised mixture lets a few giant Gaussians carry the mean intensity),
which raised the pair count from 2 M to 13 M per frame (0.07 to 0.33 s per step) and, while
densification ran, the 3DGS size prune deleted that background every event, costing 10 dB of
withheld PSNR per event (measured by rendering before and after each prune rule on the saved
checkpoints). Under the cap the prune never fires. With `epsilon > 0` the rasteriser, bounds and
split sampling use the Cholesky factor `C` of `Lambda` in place of `L`, which keeps every formula
in the paper's triangular form; `epsilon = 0` reproduces Eq 11 exactly.

The 3D volume is a SonoVision product; the paper only ever renders planes. Exporting the mixture
colour at voxel centres without the shadow gave a volume that looks nothing like the source (263L:
8.5 dB / 0.44 SSIM against the volume the frames were resliced from, where compounding scores
20.8 dB / 0.86), while the same model's withheld planes score 34.4 dB. The colour/attenuation
split is identifiable only through the shadowed render: the fitted frames score 37.8 dB with the
Beer-Lambert term and 11.5 dB without it, the background opacity drifts from 0.01 to 0.30 during
the fit, and the learned colours are brighter than the tissue by what the shadow takes away (mean
unshadowed render 0.43 against a frame mean of 0.29). `volume_shadow: auto` therefore exports the
volume as planes rendered with the shadow integrated along the fitting frames' mean beam direction
whenever that lies within `beam_axis_tolerance_deg` (5) of a grid axis; on the TRUSTED reslices
every sweep's mean beam is exactly the grid `+y` axis. This lifts 263L to 23.0 dB / 0.85 against
the source over the whole grid and 32.7 dB / 0.933 on the common support; `off` restores the plain colour
volume. The choice and axis are recorded in `membership.json` and the volume metadata. Checkpoints
and snapshots are unaffected (export only), so earlier fits are re-scored, not re-fitted. A model
fitted without the shadow term (`recon.model.shadow=false`) exports its plain render, whatever
`volume_shadow` says. That ablation on 206L scores 35.7 dB / 0.900 on withheld planes at one hour
against 36.1 dB / 0.902 for the paper's model, and its volume scores 22.3 dB / 0.82 against the
source where the shadowed export of the default model scores 19.3 dB / 0.82: resliced frames carry
no attenuation to model. The default remains the paper's model.

Deviations from the paper's system: the paper renders with custom CUDA forward and backward
kernels; SonoVision expands each accepted Gaussian's box into (pixel, Gaussian) pairs and lets
autograd differentiate (same model, slower, `recon.model.pair_budget` bounds memory). Every frame
is a linear-probe plane, so no curvilinear warp is needed for the shadow integral. Poses are known
from the sweep. Training is float32 only (the module refuses mixed precision). One fit per
subject yields the paper's three reporting points: `snapshot_minutes: [5, 20]` saves checkpoints
at those wall-clock budgets and `trainer.max_time` ends the run; any snapshot is scored with
`recon.checkpoint_path`.

## ImplicitVol: adapted reimplementation (known poses)

`recon=implicitvol` runs a per-case implicit volume adapted from the official ImplicitVol code
(`pakheiyeung/ImplicitVol` at `996f6ea`; provenance in
`src/sonovision/recon/licenses/implicitvol.txt`). Kept as upstream defines them: the
positional encoding (10 bands plus the raw coordinate, 63 channels), the SIREN network (two
4-layer blocks of width 128 with an encoding skip, `w0=30` first layer, linear output with bias
0.02), the negative Gaussian-window SSIM loss (window 5), one full frame per optimiser step,
Adam 1e-3 decayed x0.9954 every 10 upstream epochs of 128 frames (expressed here as every 1,280
steps), and the trainable-pose parametrisation (Euler xyz plus translation, Adam 1e-3 decayed
x0.9 every 12,800 steps). Native rendering evaluates the field at a plane's pixel centres, so
withheld planes are scored from the model, not from a resampled volume; the exported volume is
the field sampled at the grid's voxel centres, clipped to `[0, 1]`.

Explicit deviations and limits:

- **Not sensorless.** The paper's defining use is reconstruction from poses predicted by
  PlaneInVol, whose initialiser is fetal-brain-specific and unavailable. SonoVision feeds
  known poses (constraint C3 inputs) and, with `recon.model.refine_poses=true`, learns a
  per-frame rigid *delta* in the frame's own coordinates (in-plane x/y, plane-normal z),
  initialised at zero. Refined poses are reported with `pose_source="estimated"`; validation
  and withheld frames keep their known poses, as upstream evaluates on ground-truth planes.
- Coordinates are physical millimetres, centred on the fitting frames' bounding box and scaled
  by half its largest extent, mirroring upstream's division by half the voxel volume size.
- The upstream warm-up that re-initialises the network every 500 epochs while poses settle is
  not reproduced; decays are tied to optimiser steps rather than 128-frame epochs.
- Lightning orchestration with explicit fit/validation/test separation (`percase.py`, shared
  with the Studio reconstructor); checkpoints are bound to the input fingerprint.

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
