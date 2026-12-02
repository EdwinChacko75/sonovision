# 2D-to-3D ultrasound reconstruction: onboarding briefing

Written 2026-11-26 for an ML engineer joining the SonoVision team; updated 2026-11-28 for the
code merged since (UltraGauss from the paper, Tanish's benchmark inside the package, the
coverage-gap protocol, the SegThy and UltraBones100k adapters, the reconstruction cache and
`sonovision-sync`) and for the finished test-split runs, and revised 2026-11-29 for the results
written up that day and the audit revision of the scores (common support, largest component).
Results after 2026-11-29 appear only as pointers to other documents (sections 5.6 and 8). It
assumes a strong background in supervised deep learning and none in reconstruction, ultrasound
physics or the methods this repository runs. The 2026-11-28 text is grounded in the code, configs
and runs in this repository at `main` e4b5e10, and the 2026-11-29 revisions in the results
documents as they stood that day; experiments that have run but are not yet written up in
`docs/results_trusted.md` are marked as such in the final table, without numbers. Where a method
is our adaptation rather than the published method, the text says so, and
`docs/research_methods.md` is the authoritative provenance record.

Educational research prototype only. Not clinically validated. Never for diagnosis.

---

## 1. The task

### 1.1 What goes in and what comes out

The input to every reconstructor is a `Sweep` (`src/sonovision/data/types.py`): a stack of 2D
frames `images[N, H, W]` with intensities in `[0, 1]`, one rigid pose per frame
`poses[N, 4, 4]` mapping frame millimetres to world millimetres, and the pixel spacing
`spacing_rc`. Pixel `(row, col)` sits at plane point `(col * sc, row * sr, 0)` in frame
coordinates, with `+y` pointing into the tissue (depth) and `z` the plane normal
(`docs/conventions.md`). Frames carry a `sweep_id` naming the acquisition pass they came from.

The output is a `ReconstructionResult` (`src/sonovision/recon/base.py`): an intensity `Volume`
on a `VolumeGrid` (origin, spacing, direction) plus, for neural methods, a `plane_renderer`
that renders any pose directly from the model. Evaluation never looks at the volume alone; it
asks the result for **planes it has not seen** and compares them with the real frames at those
poses (`evaluate_withheld` in `src/sonovision/eval/protocols.py`). A reconstructor is therefore
a function from posed 2D frames to a continuous (field) or discrete (voxel) 3D intensity
function, scored by how well it predicts unseen cross-sections.

### 1.2 Why this is not a predictive model

In supervised learning you fit parameters on a training set and measure generalisation to new
subjects. Here there is no training set and no generalisation across subjects. Every kidney is
a fresh optimisation problem: the neural methods create a new network, fit it to that kidney's
frames, and throw it away afterwards. Three consequences follow and they shape everything
downstream.

- **Fit time is inference time.** The proposal's objective O4 is "minutes per US subject".
  Compounding takes about 50 s per kidney on CPU; at their chosen budgets the adapted Ultra-NeRF
  takes about 19 minutes and ImplicitVol about 39 minutes per kidney (test-split means on one
  RTX 2070), and UltraGauss runs to a fixed one-hour wall-clock budget with snapshots at 5 and
  20 minutes. These are recorded as `reconstruction_fit_seconds` in every `metrics.json`; when a
  run reuses a cached reconstruction (section 6.6) the field keeps the original fit's time and
  `reconstruction_cache_hit` is 1.
- **"Epoch" and "validation" mean something different.** An epoch is `steps_per_epoch`
  random draws of whole frames with replacement, not a pass over a dataset (section 6.2).
  Validation frames are frames of the same kidney held out from the fit, used only to watch
  convergence; they say nothing about other kidneys.
- **The only thing that transfers between subjects is the hyperparameters**: architecture,
  loss, schedule and budget. Those are what the convergence sweeps (section 6.5) tune.

### 1.3 Known-pose versus sensorless, and constraint C3

Every TRUSTED and SegThy frame has an exact pose because we create the frames by reslicing a
real 3D volume (section 5.1). That is the known-pose setting. UltraBones100k (section 5.6) is
the one dataset we hold with real tracked freehand frames: its poses come from an optical
tracker and carry real tracking error, with the authors' intensity-refined poses available as
`data.poses=optimized`. The sensorless setting, which is what
ImplicitVol's paper is about, has no tracking: poses are predicted from the images by a
separate network (PlaneInVol) and then refined jointly with the volume. We do not run that
pipeline; its pose predictor is trained on fetal brains and is not available for kidneys. Our
ImplicitVol adaptation keeps the paper's trainable-pose mechanism as an option
(`recon.model.refine_poses`, off by default), applied as a per-frame rigid correction on top of
the known pose.

Proposal constraint C3 says 2D images are the only input and 3D data is used only for
evaluation. The code makes that structural rather than a matter of discipline. `Reconstructor.fit`
takes a `Sweep` and a grid and nothing else, so a reference volume cannot reach a method by
accident. The pipeline (`src/sonovision/pipeline.py`) strips frame masks and labels from the
sweep before fitting (`model_sweep = replace(fitting, masks=None, labels=None, ...)`) and builds
the reconstruction grid from the fitting frames only. The one deliberate exception is on the
segmentation side: MedSAM2's box prompt can be derived from the reference label as an
evaluation-only stand-in for a clinician's box, and every report records that it was
(`segmentation_prompts` in the metadata, policy in `docs/assumptions.md`).

---

## 2. Why ultrasound is not photography

If you come from NeRF or multi-view vision you are used to a scene that looks the same from
every direction up to lighting, so more views only add information. Ultrasound breaks that in
four ways, and the methods we run are different responses to those four facts.

**The image is formed along the beam.** A B-mode frame is built column by column: a pulse is
sent down each beam line, and the brightness at depth `d` is the echo that returned after the
round trip. The row axis of a frame is time, not a second spatial dimension in the camera
sense. This is why the Ultra-NeRF renderer treats each column as a ray with rows as samples
along it (`studio_render_maps` in `src/sonovision/recon/studio_core.py`).

**Attenuation and shadowing are directional.** Energy is lost as the pulse travels, roughly
`exp(-mu * depth)`, and a strong reflector (bone, gas, a calcified lesion) casts a shadow
*behind it along the beam*. Rotate the probe and the shadow moves. The same voxel is bright
from one side and black from another.

**Reflection depends on the angle of incidence.** A tissue boundary returns most energy when
the beam hits it perpendicularly and little when it grazes it. Organ outlines come and go with
probe angle.

**Speckle is a stochastic texture.** Sub-resolution scatterers interfere and produce the grainy
texture that fills every organ. For a fixed probe position it is deterministic, but it is not a
property of the anatomy; move the probe a few degrees and the grain pattern changes entirely
while the anatomy does not. A model that tries to reproduce speckle pixel for pixel is fitting
noise with respect to anatomy, and a model that synthesises speckle statistically (Ultra-NeRF)
can never match a specific realisation pixel for pixel.

### 2.1 Frames from different angles genuinely disagree, and ours do not

Tanish's cross-sweep experiment is the cleanest evidence we have for the first three points.
On the UltraNeRF-Studio simulated liver, sweep `r2` covers the same region as `l2` with the
beam tilted 13 degrees differently. Fitting on all of `l2` and predicting `r2` costs the four
methods below 4.8 to 7.7 dB even though the nearest observed point is on average 1 mm away
(`results/SUMMARY.md`, merged into this repository with the rest of his benchmark; the package
runs the same split with `+experiment=bench_e3_cross`):

| method | within-sweep, 1.7 mm gaps | cross-sweep `l2` to `r2` | after an oracle brightness correction |
|---|---|---|---|
| nearest | 30.4 dB | 25.6 dB | 26.7 dB |
| inverse-distance weighting | 31.5 dB | 25.9 dB | 27.0 dB |
| our compounding (distance-weighted) | 31.7 dB | 24.0 dB | 25.1 dB |
| Fourier MLP | 30.7 dB | 25.6 dB | 26.7 dB |

A global gain recovers one decibel; the rest is view dependence. This is the regime
Ultra-NeRF was designed for, and the paper's own numbers (section 4.3) show how hard it is.

Our TRUSTED frames are the opposite case. Each kidney is one real 3D volume that the scanner
already compounded; we cut planes out of it (`src/sonovision/data/reslice.py`). Every artefact
is frozen in the direction of the original acquisition, and two frames through the same voxel
always agree on its value. Interpolation is then close to optimal, which is why plain
compounding reaches 34 dB and 0.87 SSIM on withheld planes, and why a physics renderer that
models direction dependence has nothing to gain and its approximations only cost. The locked
protocol states this caveat on every result (`docs/evaluation.md`).

### 2.2 What that means for method choice

| data | frames disagree? | what wins | evidence |
|---|---|---|---|
| resliced 3D volumes (TRUSTED, SegThy, UltraGauss "Dataset A") | no | explicit interpolation or a high-frequency intensity field | on the TRUSTED test split compounding 34.1 dB, our ImplicitVol 33.8 dB, our UltraGauss 35.2 to 35.4 dB at one hour; UltraGauss 0.99 SSIM on fetal volumes in its paper |
| dense single sweep, simulated B-mode (the simulated liver) | mildly, within a sweep | interpolation while gaps are smaller than the kernel, fields beyond | Tanish's gap benchmark: compounding 31.8 dB at 1.7 mm, 14 dB at 10.5 mm; IDW 31.5 to 24.6 dB |
| real tracked freehand sweeps of a real specimen (UltraBones100k) | yes, between passes and with tracking error | not known: only compounding is measured there, the neural methods have not been run | first compounding smoke on one fibula sweep: 21.6 dB, 0.56 SSIM on withheld planes, against 34 dB, 0.87 for the same compounder on resliced kidneys (`docs/datasets.md`); compounding on more records, real against resliced, in `docs/realism.md` |
| multiple sweeps from different angles | yes | a model with beam direction in it, in principle | Ultra-NeRF paper, 0.45 to 0.54 SSIM on novel views (its Table 1, as cited in `docs/results_trusted.md`); nothing we run beats 26 dB cross-sweep on the simulated liver |

---

## 3. The method families

Each entry states the representation, the renderer, the loss, the parameter count, the
schedule and the published budget, and flags what is ours rather than the paper's.

### 3.1 Conventional compounding and inverse-distance weighting (explicit, no learning)

**Our compounding** (`src/sonovision/recon/compounding.py`, `configs/recon/compounding.yaml`,
status `simplified_baseline`) maps every pixel centre to world millimetres and adds its
intensity to the voxels within a 1.5 mm sphere with bounded inverse-distance weights
(`method: distance_weighted`, `kernel_radius_mm: 1.5`, `distance_epsilon_mm: 0.001`), then
divides by the accumulated weight. Voxels no pixel touched stay zero unless the optional hole
filling reaches them (`hole_fill_radius_vox: 2`, one pass, an unweighted neighbour mean in
index space). There are no parameters and nothing is optimised. Planes are rendered by
trilinear resampling of the volume. It is neither UltraGauss nor a validated clinical
compounding package. Two variants carry Tanish's benchmark kernels (`recon=compounding_gaussian`,
`recon=compounding_idw`), and `grid_spacing_cap_mm` replaces the fixed grid with his per-sweep
rule `min(cap, pixel spacing)`, which his SegThy rows need. Compounding is deterministic, so it
is the method the reconstruction cache serves in full (section 6.6).

**Inverse-distance weighting** (Tanish's `bench/methods/idw.py`, now `recon=idw` and
`recon=nearest` through `src/sonovision/recon/idw.py`, bitwise equal to his code) skips the
grid: for each query pixel it finds the 4 nearest training pixels in a KD-tree and averages them
with inverse-squared-distance weights (`k: 4`, distance floor 1e-6 mm). `nearest` is the same
with one neighbour. Both run in one to five seconds per kidney.

What the benchmark says about them matters for our default config. Our compounding is the
best method at 1.7 mm gaps on the simulated liver (31.7 to 31.8 dB) and drops to 14 dB at 10.5 mm
because unobserved voxels stay empty beyond the 1.5 mm kernel; IDW degrades gracefully
(31.5 to 24.6 dB) because it always has a neighbour. On SegThy, 32 real thyroid scans resliced
at 1 mm, the same ordering holds: IDW 24.8 to 18.9 dB from 2.4 to 11.6 mm gaps, compounding
21.1 dB then about 16 dB once the gap exceeds the kernel. Our TRUSTED reslices are 1.37 mm
apart along the linear sweeps, inside the kernel, which is why the default never hurt us
there. On real freehand data it would. `+experiment=gap_trusted` now runs the same gap test on
resliced kidneys for every reconstructor (section 5.5).

### 3.2 Ultra-NeRF, via our UltraNeRF-Studio adaptation

Files: `src/sonovision/recon/studio_core.py` (field, encoding, renderer),
`src/sonovision/recon/studio.py` (reconstructor), `src/sonovision/training/recon_module.py`
(Lightning module), `configs/recon/ultranerf_studio.yaml`,
`configs/experiment/trusted_ultranerf.yaml`. Status `adapted_reimplementation`, pinned to
UltraNeRF-Studio revision `ec78eac`, the PyTorch port of the TensorFlow original.

**Representation.** Not an intensity field. The MLP maps a 3D point to five tissue parameters
(attenuation coefficient, reflection coefficient, scatter amplitude, two unused outputs). The
input is a positional encoding of the point *in metres*: the raw coordinate plus `sin` and
`cos` at frequencies `2^0 ... 2^(L-1)` rad/m, giving `3 + 6L` channels. The network is a ReLU
MLP of `depth` layers and `width` units with the encoding concatenated back in after the fifth
layer (the NeRF skip; it is only active at depth 6 or more). Published size: depth 8, width
128, `L = 10`, 132,485 parameters. Our CI smoke size: depth 4, width 32, `L = 4`, 4,229
parameters. Until 2026-11-26 the smoke size was the only configured size; `trusted_ultranerf`
now uses the published one.

**Renderer** (`studio_render_maps`). Each frame column is a ray and each row a sample. Along
the ray: cumulative attenuation `exp(-|a| * dz)` with `dz` normalised to `1/(W-1)` rather than
physical millimetres (a retained upstream quirk, flagged as a deviation); cumulative
transmission through sigmoid reflection coefficients; a scatter term equal to a **random**
`RelaxedBernoulli` draw with fixed probability 0.75 times a sigmoid amplitude, convolved with a
7 by 7 anisotropic Gaussian point-spread function; and a log-compressed reflection term. The
intensity is backscatter plus amplified reflection, unclipped. The randomness is redrawn every
render during training; validation and inference fix the generator with `render_seed: 123` so
a given model always renders the same speckle.

**Loss and schedule.** Ours: MSE between the rendered and real frame, Adam at a constant 1e-3,
one full frame per step. The paper (Appendix A.3) uses `0.9 * SSIM + 0.1 * L2` and says pure
L2 was used in the original repository config; the Studio config uses SSIM. Upstream Studio
defaults to a learning rate of 1e-4 with exponential decay. Our MSE and constant 1e-3 are
documented deviations; a loss ablation is on the open list.

**Budget.** Upstream configs run 100,000 to 200,000 iterations of 256 rays by 512 samples on
512 by 256 frames. Our frames are 160 by 128 at 0.6 mm, so one of our frame-steps is 20,480
ray samples; the 206L convergence sweep (`outputs/trusted-ultranerf-sweep-206L`) plateaued at
about 26 dB from 100,000 steps (25.9 dB at 100k, best 26.25 dB at 175k of 200k), so the TRUSTED
config uses 100,000 steps: 1,000 draws per epoch for 100 epochs, about 9 s per epoch on an
idle RTX 2070. The test split averaged 19 minutes per kidney including evaluation, on a shared
machine. Peak GPU memory is 203 MB.

**Exported volume.** An acoustic field is not a unique B-mode volume, so the reconstructor
renders the fitting planes from the model, compounds them with nearest splatting, and labels
the result a display surrogate (`volume_semantics` in `membership.json`). Withheld planes are
scored from the model renderer, never from that surrogate. The fitting planes are 1.37 mm apart
and the grid is 1 mm, so the surrogate shows stripes; its 3D SSIM (0.32 on the test split) is
partly that export, not only the renderer (`scripts/recon_figures.py volume` shows it).
Rendering a denser plane set at export is the open fix.

### 3.3 ImplicitVol, our known-pose adaptation

Files: `src/sonovision/recon/implicitvol_core.py` (encoding, SIREN field, pose
parametrisation, SSIM loss, kept as upstream wrote them), `src/sonovision/recon/implicitvol.py`,
`src/sonovision/training/implicitvol_module.py`, `configs/recon/implicitvol.yaml`,
`configs/experiment/trusted_implicitvol.yaml`. Status `adapted_reimplementation`, pinned to
`pakheiyeung/ImplicitVol` revision `996f6ea`; provenance in `src/sonovision/recon/licenses/implicitvol.txt`.

**Representation.** A direct intensity field. The input point is normalised to roughly
`[-1, 1]` by subtracting the centre of the fitting frames' bounding box and dividing by half
its largest extent (`coordinate_frame` in `implicitvol.py`; upstream divides voxel coordinates
by half the volume size). It is positionally encoded with `L = 10` bands at `2^i` rad per
unit, without the factor of pi, plus the raw coordinate: 63 channels. The network is SIREN
(sine activations): two blocks of four layers of width 128, the first with `w0 = 30`, the
encoding concatenated between the blocks, a linear feature layer, a 64-unit sine layer and a
linear output with bias 0.02. No activation clamps the output; the exported volume is clipped
to `[0, 1]`. 156,673 parameters.

**Renderer.** None. A plane is rendered by evaluating the field at its pixel centres
(`render_plane`), and the volume by evaluating it at the grid's voxel centres. The field is the
reconstruction.

**Loss and schedule.** Negative SSIM with a 5 by 5 Gaussian window of sigma 1.5, one full
frame per step; Adam 1e-3 multiplied by 0.9954 every 1,280 steps (upstream: every 10 epochs
over 128 frames). With `refine_poses: true` each fitting frame also learns an Euler-angle and
translation delta in its own frame coordinates (in-plane x and y, plane-normal z), initialised
at zero, with its own Adam 1e-3 decayed by 0.9 every 12,800 steps. Validation and withheld
frames keep their known poses, matching upstream's evaluation on ground-truth planes.

**Budget.** Upstream trains 10,001 epochs over 128 images, 1.28 million steps, and
re-initialises the network every 500 epochs during the first 5,000 while the poses settle, so
the final network sees about 640,000 steps. We do not reproduce the re-initialisation (it only
matters with trainable poses). The 206L sweep reached about 30 dB and 0.77 SSIM by 60,000 steps,
then drifted between 22 and 32 dB for the next 60,000 while SSIM stayed near 0.75, and jumped
above 32 dB and 0.87 SSIM between 120,000 and 140,000 steps as the learning rate decayed,
reaching 33.6 dB and 0.879 by 182,000. The TRUSTED and paper-protocol configs therefore use 200,000
steps, about 11 s per 1,000 steps: 37 minutes on 206L and 39 minutes per kidney averaged over
the test split, on an RTX 2070. Section 5.3 shows why its high scores under the paper-style
protocol are memorisation of the fitted lattice, not interpolation.

### 3.4 Positional encoding, and why bands in metres cap the texture

A coordinate MLP with a Fourier encoding can only represent variation up to roughly the
highest encoded frequency; below that, spectral bias makes it smooth. The unit of the
coordinate therefore decides what the same `L = 10` means:

| method | coordinate unit | highest band | shortest representable wavelength |
|---|---|---|---|
| Ultra-NeRF (ours and upstream) | metres | 512 rad/m | 12 mm |
| ImplicitVol (ours) | half the fitting extent, about 65 to 70 mm on TRUSTED | 512 rad/unit | about 0.85 mm |
| Tanish's Fourier MLP | half the training extent, 6 bands times pi | 32 pi rad/unit | about 4 mm |

Our pixels are 0.6 mm and kidney speckle lives at millimetre scale. Ultra-NeRF's field can
draw organ boundaries but not texture; it relies on the renderer to synthesise speckle
statistically, which is exactly what makes it lose pixel-level comparisons. ImplicitVol's
field can represent the speckle itself, which is why it closes most of the gap to compounding
on resliced data once it has trained long enough. Raising Ultra-NeRF's bands is a config
change (`recon.model.multires`), but the stochastic renderer still sets a floor (section 4.3).

### 3.5 UltraGauss, written from the paper

UltraGauss (Eid, Namburete, Henriques, ICLR 2026) represents the volume as 100,000 to 2
million anisotropic 3D Gaussians with intensity and opacity, and renders a frame by
intersecting the probe plane with each Gaussian analytically, with a numerically stable
precision parametrisation and custom CUDA rasterisation. On 160-cubed fetal-brain volumes at
0.6 mm resliced into 160 axial slices it reports 0.98 SSIM in five minutes and 0.995 at
convergence, and 0.91 SSIM on held-out frames of real freehand sweeps. As of 2026-11-26 the
project page still reads "Code (Coming Soon)" and no repository exists, so `recon=ultragauss`
is our implementation from the paper (status `adapted_reimplementation`): equations 6 to 15
and the section 4.6 recipe (initialisation, learning rates, 95 % chi-square boxes,
Beer-Lambert shadowing, 3DGS-style densification) in pure PyTorch, with a sparse
(pixel, Gaussian)-pair rasteriser and autograd instead of the custom CUDA kernels. Every
choice the paper leaves open (loss, densification thresholds, background term) is listed in
`docs/research_methods.md` and in each run's `membership.json` as `paper_unspecified`.
`+experiment=trusted_ultragauss` (N = 100k) and `trusted_ultragauss_300k` run the locked
protocol with a one-hour budget (`trainer.max_time`) and snapshots at t = 5 and t = 20 minutes
(`snapshot_minutes: [5, 20]`, scored afterwards with `recon.checkpoint_path`), so one fit yields
the paper's three reporting points; `paper_protocol_ultragauss` runs the Dataset A geometry of
section 5.3. Like the other neural methods it is fp32 only.

The 206L convergence sweeps changed three 3DGS defaults, each with its evidence in
`docs/research_methods.md` and `configs/recon/ultragauss.yaml`:

- the densification gradient threshold is 0.0025 instead of 2e-4, recalibrated for 20k-pixel
  frames so each event selects 2 to 3 % of Gaussians;
- the periodic opacity reset is off (`opacity_reset_interval: 0`): under the normalised mixture
  of Eq 7 every reset collapsed withheld PSNR from 27 dB to 11 to 19 dB, and each recovery was
  worse;
- Gaussian size is capped through the paper's own `Lambda = L L^T + epsilon I` (Sec 4.6), with
  epsilon chosen so no marginal sigma exceeds 10 % of the acquisition extent
  (`sigma_max_fraction: 0.1`). Without the cap about 1,000 Gaussians per run grew to whole-frame
  size and the 3DGS size prune then deleted the background at every event. Lambda is factorised
  in float64 so the epsilon term survives thin Gaussians.

The exported 3D volume applies the Beer-Lambert shadow along the sweep's mean beam direction
(`volume_shadow: auto`, falling back to the plain colour when that direction is more than
`beam_axis_tolerance_deg: 5` from every grid axis). The learned colours are meaningful only
through the shadowed render: the plain colour volume scored 8.5 dB against the source on 263L
where the shadowed one scores 23.0 dB (`docs/research_methods.md`). A model fitted with
`recon.model.shadow=false` (the ablation) exports its plain render, which is then its full model.
Withheld-plane scores do not depend on this choice.

It is the first method to beat compounding on withheld planes of the locked protocol: on the
test split, 35.15 dB and 0.901 SSIM at one hour for N = 100k and 35.44 dB and 0.913 for
N = 300k, against 34.06 dB and 0.873 for compounding (inside the kidney the lead grows to 1.9 and
2.5 dB). Its 3D agreement with the source does not follow: on the voxels the frames observe it
scores 0.933 and 0.929 SSIM against compounding's 0.945, and the 22 % of grid voxels that no frame
touches keep the initial Gaussians (`docs/results_trusted.md`).

### 3.6 Tanish's reference methods (`recon=fourier_mlp|hashgrid|gaussian_field`)

Merged from his `bench/methods/` into `src/sonovision/recon/{fourier_mlp,hashgrid,gaussian_field}.py`
(PR #6, status `simplified_baseline`). The Fourier MLP is bitwise equal to his code on CPU; the
hash grid and the Gaussian field agree within one float32 ulp on the same device. Each runs its
own short Adam loop as in his harness, not the Lightning per-case fit of section 6.1. The
numbers below are his.

| method | representation | loss and schedule | parameters | fit time | simulated 1.7 mm gaps | SegThy 2.4 mm gaps |
|---|---|---|---|---|---|---|
| Fourier MLP | 3 ReLU layers of 128 on a 6-band, pi-scaled encoding, sigmoid output | MSE, Adam 1e-3, 2,500 steps of 4,096 pixels | about 38 k | 4 s | 30.7 dB | 20.8 dB |
| hash grid | 12-level hashed trilinear feature grids (2 features, 2^17 table, 16 to 512 resolution) plus a 64-unit MLP, pure PyTorch | MSE, Adam 1e-2 on the grid and 1e-3 on the MLP, 3,000 steps of 8,192 | about 3.1 M, almost all in the tables | 16 s | 27.3 dB | 21.4 dB |
| Gaussian field | 2,048 axis-aligned anisotropic Gaussians plus a bias, centres initialised at training pixels | MSE, Adam 5e-4, 10,000 steps of 2,048 | 14 k | 25 s | 31.1 dB | 20.9 dB |

None of them beats IDW on either dataset, and none has beam direction or physics in it. They
are useful as calibrated reference points for how much an intensity-only field buys, and the
Gaussian field was the stand-in for a Gaussian row before UltraGauss was implemented. It is not
UltraGauss: it has no probe-plane rendering model.

---

## 4. Metrics, precisely

All definitions are in `src/sonovision/eval/metrics.py` and `src/sonovision/eval/protocols.py`.

### 4.1 Image similarity

**PSNR** is `10 log10(1 / MSE)` over every pixel of the frame, with the intensity range fixed at 1
(the brightest withheld TRUSTED pixel is 0.86, so absolute dB values do not compare with papers that
use the image maximum as the peak). A withheld frame is scored whole: where the reconstruction has
no support, the rendered value is zero and the error counts, so holes are penalised rather than
excluded. Masked variants say so in their name: `fov_psnr` (non-zero measured pixels),
`organ_psnr` (inside the frame's organ mask), and the 3D `reference_common/*` and
`reference_unobserved/*` (section 4.2).

**One footprint for every method.** Whole-grid 3D scores and whole-sweep withheld scores mix
interpolation with extrapolation, and the mix depends only on the geometry (audit findings F-03
and F-11). Since 2026-11-29 every run also scores against the *common support*: the voxels the
locked compounding baseline observes from the fitting frames (1.5 mm kernel, before hole filling,
on the baseline's 1 mm grid; `src/sonovision/eval/support.py`). It never reads a reference and is
the same for every method on a case: a method on another grid is scored on it resampled. `reference_common/*` scores the volume on it, `reference_unobserved/*` on the rest of the
source volume. Each withheld frame records the share of its field of view inside it
(`support_fraction`); frames at 95 % or more are *inside* the fitted sweeps
(`withheld_inside_psnr`, `withheld_inside_ssim`), the rest *beyond* them (`withheld_beyond_*`).
On TRUSTED the baseline observes 78.1 % of the grid on every kidney. Runs made before that date
get the same metrics from their saved files with `scripts/rescore_common_support.py`
(`<subject>/rescored.json`, which `sonovision-results` reads and never lets replace a recorded
metric; the file records the hash of the `metrics.json` it was computed beside and is ignored
if that file changes).

**Surface distances.** `mssd_mm` averages the two directed mean distances; MONAI's symmetric
ASSD pools them and runs 16 to 45 % higher on these masks (DynUNet, raw argmax masks: 4.84 against 6.16 mm). Never
set one beside the other. **SSIM window.** Uniform 7 by 7 windows (below); with a Gaussian window
3D SSIM gaps of 0.01 or less can change sign, so treat them as ties.

**SSIM** has three implementations in play, and they are not interchangeable:

| where | window | weighting | covariance | border and support | used for |
|---|---|---|---|---|---|
| ours, `metrics.ssim` | 7 by 7 (`eval.reconstruction.ssim_window`) | uniform | sample, `N-1` | only windows fully inside the supported region count; no padding | every reported SSIM in this repo |
| Tanish's `bench/metrics.py` (kept in `bench/` until it is deleted) | 7 by 7 | uniform | sample, `49/48` | 3-pixel border cropped; whole frame otherwise | his benchmark tables |
| ImplicitVol loss, `implicitvol_core.ssim` | 5 by 5 | Gaussian, sigma 1.5 | population | zero-padded `same` convolution, mean over all pixels | training loss and `val/ssim` only |

The first two give the same number on a fully supported frame: keeping only full 7 by 7
windows is the same as cropping a 3-pixel border. The package reproduces his deterministic
benchmark rows with zero SSIM difference (`docs/results_bench.md`), so his tables and ours share
one SSIM definition. The third is a different window and must not be compared with reported
SSIM. Neither UltraGauss nor ImplicitVol states which
implementation their published SSIM uses.

### 4.2 Metric families and the proposal objectives

| family | metric names | what is compared | objective |
|---|---|---|---|
| withheld planes | `withheld_psnr`, `withheld_ssim`, per-plane `withheld/<i>_<frame>/...` | model render at a withheld pose versus the real frame there | O2 consistency with inputs |
| withheld outline | `withheld_dice` | segmentation resampled at the withheld pose versus the frame mask | O2 |
| fitting planes | `fitting_psnr`, `fitting_ssim` (`eval.reconstruction.fitting_planes: true`) | model render at a fitted pose versus that frame; the papers' "train" column. Averages every frame given to the method, including the 12.5 % a neural method holds out for its own validation | diagnostic |
| fitting planes, split | `fitting_optimised_psnr`, `fitting_optimised_ssim`, `fitting_validation_psnr`, `fitting_validation_ssim` (same switch) | the same per-frame scores averaged separately over the planes the optimiser saw and over the method's internal-validation planes; the validation family is undefined for methods without an internal split | diagnostic |
| 3D reference | `reference/psnr`, `reference/ssim`, `reference_observed/...`, `reference_common/...`, `reference_unobserved/...` | exported volume versus the source volume over its whole support, over the method's own observed voxels, over the common support (the baseline's observed voxels, the same for every method; section 4.1), or over the rest of the source (extrapolation); defined only when the frames were resliced from that volume (undefined by design on UltraBones100k) | `reference_common` is the one to compare methods on |
| withheld, split | `withheld_inside_psnr`, `withheld_inside_ssim`, `withheld_beyond_*`, `withheld_inside_count`, per-plane `support_fraction` | the withheld scores of frames inside the fitted sweeps (95 % of the field of view in the common support) and beyond them | interpolation and extrapolation apart (F-11) |
| withheld, organ | `withheld_organ_psnr`, per-plane `organ_psnr` | PSNR inside each withheld frame's organ mask | the organ diagnostic |
| gap evidence | `withheld_nearest_training_mm` (and `_p95`), `withheld_fov_psnr`, `withheld_label_transfer_dice`, `withheld_oracle_gain_{a,b,psnr,ssim}` (`eval.reconstruction.gap_diagnostics: true`) | distance from withheld pixels to the nearest fitted pixel; PSNR only where the measured frame is non-zero; nearest-neighbour label transfer; the best global brightness correction, fitted on the withheld frames themselves | explains why a withheld score is low; never a reported score (section 5.5) |
| coverage | `observed_coverage`, `filled_coverage`, `common_support_fraction` | fraction of grid voxels any pixel touched, filled by hole filling, and in the common support | explains holes |
| anatomy | `whole_organ_dice`, `mssd_mm`, `hd95_mm` | the segmentation of the reconstruction versus the expert 3D mask on the reference grid | O1, and O3 per class |
| runtime | `reconstruction_fit_seconds`, `segmentation_inference_seconds`, `reconstruction_cache_hit` | wall clock; on a cache hit the fit time is the original fit's | O4 |

O1 and O3 are measured after segmentation because the deliverable is a labelled organ, not an
intensity volume. For a reconstruction comparison you hold the segmenter fixed and read the
difference in Dice and MSSD between rows; `sonovision-results` builds that paired table.

### 4.3 What each loss favours, and two artefacts to recognise

MSE training maximises PSNR directly. SSIM training is indifferent to a global brightness
offset and rewards local structure. The 206L ImplicitVol sweep shows the consequence: over
eight consecutive validation epochs PSNR ranged from 19.7 to 31.2 dB while SSIM stayed between
0.70 and 0.79. Neither number is wrong; the PSNR swing is the brightness drifting under an
SSIM loss, and it settles as the learning rate decays. Do not pick an ImplicitVol budget or
checkpoint from PSNR alone.

The stochastic speckle floor is the second artefact. Ultra-NeRF's renderer draws a new random
scatter field on every render, so even a perfect tissue-parameter fit leaves an irreducible
mean-squared error against any specific real frame. On 206L the fitted frames score 26.5 dB
and the validation frames 26.0 dB: train and validation are flat and half a decibel apart,
which is a model floor, not under-training. The test split shows the same thing: fitted and
withheld planes agree within 0.5 dB on every kidney. SSIM is hit too (0.49 on 206L and
0.58 ± 0.06 on the test split, against 0.87 for compounding) because speckle is structure at
the 7-pixel scale. The paper reports similar novel-view SSIM on its own data, so this is the
method behaving as published.

### 4.4 What we rank by

Reconstructors are ranked by Dice and MSSD after segmentation with the segmenter held fixed,
ties broken on withheld SSIM, with PSNR as a diagnostic. Each method is trained with its own
published loss, and any change of loss is reported as an ablation row, not substituted. For
an educational visualisation SSIM is the closer proxy to what a learner sees, because it
forgives speckle realisations and rewards edges, but it is still a proxy for the labelled organ.

---

## 5. The evaluation protocol end to end

### 5.1 Reslicing

TRUSTED (Ndzimbong et al., Scientific Data 2025) provides 59 kidney volumes from 39 patients
at 0.3 mm isotropic with STAPLE expert masks (`data=trusted`, annotator `GT_estimated_masksUS`,
two individual annotators also available). We downsample by 2 to 0.6 mm (block mean for
intensity, majority for labels) and cache each volume as NPZ, mirrored in the project S3
bucket (`make aws-pull-data`). `reslice_sweep` (`src/sonovision/data/reslice.py`) places
synthetic probe trajectories around the organ's label bounding box using the same
`make_sweep_poses` as the synthetic phantom (linear, fan and rotational sweeps at any azimuth
and tilt), samples the intensity trilinearly and the labels with nearest neighbour at every
pixel centre, and records `pose_source="simulated"`, `acquisition="resliced_reference_volume"`
and the fraction of each frame that fell inside the volume. The frames are real texture with
exact poses and no view dependence.

### 5.2 The locked TRUSTED protocol (`docs/evaluation.md`, locked 2026-11-26)

| item | value |
|---|---|
| inputs | two orthogonal linear sweeps of 96 frames over 130 mm and one fan sweep of 48 frames over 60 degrees at 45 degrees azimuth; 160 by 128 px frames at 0.6 mm; 240 frames per kidney |
| withheld planes | `withheld_fraction=0.1`, deterministic and stratified per sweep with `seed=0`; 25 frames per kidney (10 + 10 + 5) never seen by the model |
| grid | 1.0 mm, built from the fitting frames only |
| split | `split_seed=0`, 70/15/15, grouped by patient so both kidneys of one person stay together; test = 263L, 263R, 443R, 711L, 738R, 466L, 466R, 721L |
| reconstruction metrics | withheld PSNR and SSIM; 3D SSIM and PSNR to the source volume on the common support (`reference_common/*`), the rest reported apart |
| segmentation metrics | whole-kidney Dice, MSSD, HD95 in millimetres on the reference grid, after keeping the largest foreground component (26-connected for the learned segmenters) |
| reporting | `sonovision-results` on the test split, common subjects, mean and sample standard deviation (`ddof=1`), undefined values counted |

Changing any row creates a new protocol version, and numbers across versions are not compared.

### 5.3 The paper-style protocol (`configs/experiment/paper_protocol_*.yaml`, added 2026-11-26)

The UltraGauss paper benchmarked ImplicitVol and RapidVol by fitting on 160 linearly spaced
axial slices of a 160-cubed, 0.6 mm fetal-brain volume and scoring 160 axial, coronal and
sagittal slices resampled from the same volume, at convergence. We reproduce that geometry on
TRUSTED: `data=trusted_paper_protocol` cuts 160 by 160 px frames at 0.6 mm (a 96 mm cube
around the kidney), one linear sweep of 160 frames at 0.6 mm spacing for fitting and an
orthogonal one for testing. Two pipeline features support it, both in commit `fce0527`:
`withheld_sweep_ids=[linear1]` withholds the whole orthogonal sweep (recorded as
`withheld_policy` in each report), and `eval.reconstruction.fitting_planes=true` scores the
fitted planes as the papers' "train" column. `data=trusted_paper_protocol_offlattice` (commit
`3ee4663`) shifts the orthogonal test sweep by half a slice, 0.3 mm, so its pixels fall between
the fitted slices; the neural off-lattice rows are scored from the on-lattice checkpoints.

Mean over 263L, 443R and 711L (`docs/results_trusted.md`, which also gives the 3D SSIM on the
common support):

| | fitted "axial" planes | orthogonal planes, on the lattice | orthogonal planes, 0.3 mm off | 3D SSIM, whole grid |
|---|---|---|---|---|
| UltraGauss paper, ImplicitVol at convergence | 0.960 SSIM, 39.4 dB | 0.685 SSIM, 26.8 dB (sagittal) | not reported | not reported |
| UltraGauss paper, UltraGauss 2M at convergence | 1.000 SSIM | 0.990 SSIM (sagittal) | not reported | not reported |
| ours, compounding | 35.9 dB, 0.905 | 35.9 dB, 0.907 | 35.6 dB, 0.904 | 0.938 |
| ours, Ultra-NeRF (100k steps) | 28.6 dB, 0.659 | 28.4 dB, 0.651 | 28.3 dB, 0.648 | 0.573 |
| ours, ImplicitVol (200k steps) | 36.9 dB, 0.944 | 36.9 dB, 0.934 | 23.7 dB, 0.528 | 0.383 |
| ours, UltraGauss-100k, 1 h (run 2026-11-27) | 40.8 dB, 0.983 | 40.5 dB, 0.981 | 39.9 dB, 0.979 | 0.959 |

**Memorisation, not interpolation.** With 0.6 mm slices in every family, the on-lattice test
planes sample exactly the positions the model was fitted on. ImplicitVol's on-lattice 0.934 is
above the published orthogonal 0.685 and below the published seen-plane 0.960, but half a slice away it drops to 0.528 on all three
kidneys, and its 1 mm volume reaches only 0.38 SSIM against the source. Compounding and
Ultra-NeRF move by less than 0.01. The published protocol cannot tell storage from
reconstruction, so the off-lattice column and the 3D SSIM are the numbers to quote.

What else remains non-comparable: the organ (kidney versus fetal brain), a kidney that may
extend past the 96 mm cube, the papers' unstated SSIM implementation, and the coronal family,
which our probe-above-organ geometry cannot express. The UltraGauss appendix reports PSNR
divided by ten; the values above are converted.

### 5.4 Leakage guards in the code

- `Reconstructor.fit(sweep, grid)` has no reference argument.
- The pipeline strips masks and labels before fitting and builds the grid from fitting frames.
- **The expert mask places the input sweeps.** `reslice_sweep` (`src/sonovision/data/reslice.py`)
  centres every trajectory on the bounding box of the expert mask, with the probe 5 mm above it
  (`probe_offset_mm`), and `data=trusted_freehand` does the same. It stands in for a sonographer
  aiming at the kidney, but it is a second place, after MedSAM2's oracle box, where the reference
  shapes the inputs: inputs are never cut off or too deep, as real scans can be. The observed
  footprint is identical on all 59 kidneys (78.1 % of the grid), and at most 0.23 % of any test
  kidney goes unobserved (audit, 2026-11-29).
- Neural reconstructors partition the fitting set again into fit and internal validation
  (`validation_fraction: 0.125`, `validation_seed: 1`) and build their grid from the fit part
  only (`default_grid` override), so even the lattice does not see validation poses.
- Checkpoints store `input_sha256`, a digest of the exact images, poses, spacing and frame
  IDs (`sweep_digest`, now in `src/sonovision/recon/digest.py`); inference from a checkpoint on
  different input, or with different model hyperparameters or fit/validation membership, is
  refused.
- Sweep metadata is not forwarded to the model (`test_implicitvol.py` and
  `test_studio_reconstruction.py` assert a planted key never reaches `membership.json`). The
  one key the pipeline passes on is `rigid_atol`, a pose-validation tolerance that an adapter
  sets when it knowingly admits slightly non-orthonormal source poses (the simulated liver's
  `l2` sweep under `data=ultra_nerf_bench`); it carries no reference information.
- The reconstruction cache keys every entry on the same sweep digest, so an evaluation's
  fitting subset and a training run's full sweep never share an entry, and any mismatch or
  unreadable entry is a miss, never a wrong hit. Neural entries are volume-only and are never
  served to evaluation (section 6.6).
- Real reference labels cannot become segmentation training targets unless the dataset opts
  in (`reference_labels_trainable`); TRUSTED does, and the training config records it.

### 5.5 The coverage-gap protocol (Tanish's benchmark, now in the pipeline)

The third withholding mode asks how fast a reconstructor degrades as the nearest fitted frame
moves away. `withheld_block: {sweep_id, test_start | test_frac, test_len, buffer, n_train}`
withholds a contiguous block of `test_len` frames of one sweep, drops `buffer` further frames on
each side, and fits on `n_train` evenly spaced frames of what is left of that sweep (all of them
when null). Frames of other sweeps are dropped so the block is a genuine gap. The split
(`split_block` in `src/sonovision/eval/protocols.py`) is frame-for-frame equal to his
`bench/splits.py` and is recorded as `withheld_policy` with `mode: block`. Turn on
`eval.reconstruction.gap_diagnostics` to get the gap-evidence metrics of section 4.2.

| experiment | data | what it reproduces |
|---|---|---|
| `bench_e1_simulated` | `data=ultra_nerf_bench` (simulated liver, his loader options) | his `results/e1_benchmark`; deterministic rows equal to 3e-6 dB |
| `bench_e1_segthy` | `data=segthy` | his `results/e1_segthy` on 8 scans; deterministic rows equal |
| `bench_e3_cross` | `data=ultra_nerf_bench`, `withheld_sweep_ids` | his cross-sweep mode |
| `gap_trusted` | `data=trusted`, test split, block of 10 frames of `linear0`, buffers 0, 2, 5, 10 | new: the gap test on resliced kidneys for compounding, IDW and the neural methods, which his harness could not run |

`docs/results_bench.md` has the reproduction tables and `scripts/compare_bench_results.py`
checks a pipeline multirun against his `results/*/results.jsonl`. Buffer `b` on `gap_trusted`
puts the nearest fitted frame `(b + 1) * 1.37 mm` from the block edge.

### 5.6 Data beyond TRUSTED

| adapter | what it is | frames | reference | status |
|---|---|---|---|---|
| `data=ultra_nerf` / `ultra_nerf_bench` | UltraNeRF-Studio simulated liver | simulated B-mode sweeps `l2`, `r2` | none | strict default quarantines the sheared `l2` sweep; the bench view admits it (`rigid_atol: 0.02`) with his 4x downsample and 139 mm depth (`docs/datasets.md`) |
| `data=segthy`, `segthy_network` | SegThy thyroid (Krönke et al. 2022, CC BY): 32 expert-labelled and about 505 network-labelled 3D scans | resliced, like TRUSTED; defaults reproduce his `bench/segthy.py` frame for frame | expert or network 3D labels | 8-scan E1 reproduction done; release and caches in S3 |
| `data=ultrabones` | UltraBones100k (Wu et al. 2025, CC BY 4.0): 14 cadaver lower limbs | **real tracked freehand sweeps**, 0.054 mm pixels, 4x block mean by default | CT bone meshes in the tracker frame, voxelised and cropped to the sweep box; per-frame bone labels | adapter merged (PR #7); pose chain reproduces the authors' point cloud within 0.05 mm; compounding smoke (`+experiment=ultrabones_smoke`) and two bone-surface models scored on one test specimen (below) |

UltraBones100k is where the view dependence of section 2 is real: frames disagree between
passes and poses carry tracking error, so it is the dataset on which the neural methods'
premise can be tested. It has no intensity reference, so `reference/*` is undefined by design;
the 3D reference is bone, and the threshold segmenter is not a bone segmenter (Dice 0.09 on the
smoke run), so scoring it needs a bone-surface predictor. Two now exist: an adapted DynUNet
(2026-11-29, `docs/datasets.md`) and an official nnU-Net (2026-12-01, `docs/nnunet.md`, "Result (one
run, 2026-12-01)"). Both were scored on the records of one test specimen, so neither is a benchmark.
The neural reconstruction methods have still not been run on UltraBones100k.

---

## 6. Training setup specifics that differ from ordinary deep learning

### 6.1 Per-case Lightning fit

All three neural reconstructors (Ultra-NeRF, ImplicitVol, UltraGauss) go through `fit_per_case`
in `src/sonovision/training/percase.py`. UltraGauss adds a wall-clock callback that saves
`snapshot_tXXmin.ckpt` at the minutes listed in `snapshot_minutes`, and stops at
`trainer.max_time` rather than a step count. `fit_per_case`
instantiates a `lightning.pytorch.Trainer` from `configs/trainer/{cpu,gpu}.yaml`, attaches a
TensorBoard logger under `<run>/reconstruction_training/<subject>/tb`, saves an epoch-boundary
checkpoint (`last.ckpt`) and writes `training.json` with the step count, final metrics, device
and peak CUDA memory. The TensorBoard scalars `train/loss`, `val/loss`, `val/psnr` and, for
ImplicitVol, `val/ssim` are what the convergence sweeps read.

### 6.2 Steps, epochs and the internal validation split

`FrameDataset` (`src/sonovision/training/recon_module.py`) draws `steps_per_epoch` whole
frames **with replacement**, seeded by `(seed, epoch, index)` so a run is reproducible and a
resumed run continues the same sequence. Batch size is one frame. "Epoch" therefore means
"the next `steps_per_epoch` draws", after which Lightning runs validation over every internal
validation frame once. The sweeps use 1,000 draws per epoch; the CI smoke uses 8. The
fit/validation partition inside the fitting set uses the same stratified, seeded
`split_withheld` as the outer protocol, with a different seed, so three disjoint sets exist per
kidney: fit (optimised on), internal validation (convergence monitoring), and the protocol's
withheld planes (scored once at the end, by `evaluate_withheld`).

### 6.3 Checkpoints, resume and inference

`checkpoint_path` loads a finished fit and skips training; `resume_from` continues one. Resume
is only supported for epoch-bounded runs (`trainer.max_steps=-1` and no `trainer.max_time`, so
not for UltraGauss's wall-clock runs) because the saved checkpoint sits at an epoch boundary; the comment in `percase.py` explains why saving again after fit
would make Lightning skip an epoch. Both paths run the fingerprint and membership checks of
section 5.4.

### 6.4 Precision and determinism

The Ultra-NeRF 206L sweep was first launched with `precision: 16-mixed` and died at 41,000
steps with a non-finite loss; validation PSNR had been frozen at exactly 25.37 dB for the eight
epochs before, the signature of fp16 overflow in the renderer's exponentials and cumulative
log-products killing the gradients. The RTX 2070 has no bf16. All neural reconstruction configs
now set `precision: 32-true`. Lightning runs with `deterministic: warn`
(`configs/trainer/cpu.yaml`): deterministic kernels where PyTorch has them and a warning where
it does not, because CUDA cross-entropy, used by the DynUNet segmenter, has no deterministic
implementation and strict mode aborts. Seeds are fixed by `seed_everything`; Ultra-NeRF's
validation and inference renders fix the scatter generator with `render_seed`, training
renders do not. CUDA numbers devices fastest-first by default, so set
`CUDA_DEVICE_ORDER=PCI_BUS_ID` to match `nvidia-smi` (`docs/compute.md`).

### 6.5 Budgets come from convergence sweeps, and how to read one

A sweep is one kidney (206L), 1,000 draws per epoch, 200 epochs, validation every epoch. The
budget is the smallest step count after which the validation metric stops improving. Read the
curve against the training loss:

| pattern | meaning here | example |
|---|---|---|
| training and validation both flat, close together | the model cannot represent the data; capacity, encoding or renderer floor; more steps do nothing | Ultra-NeRF 206L: 26.5 dB train, 26.0 dB validation from 100k steps |
| validation falling while training keeps improving | overfitting to the fitted frames; not observed yet with these models | |
| validation PSNR noisy, validation SSIM stable | brightness drift under an SSIM loss; a schedule matter, not capacity | ImplicitVol 206L epochs 60 to 140 |
| validation metric frozen at an exact value for several epochs | numerical death, usually precision | Ultra-NeRF fp16 run before the NaN |
| late jump after a long plateau | learning-rate decay reached the regime where the loss can settle; the budget must include it | ImplicitVol 206L, 22 dB to 32 dB between 120k and 140k steps |

Chosen budgets: Ultra-NeRF 100,000 steps (`trusted_ultranerf`, `paper_protocol_ultranerf`),
ImplicitVol 200,000 (`trusted_implicitvol`, `paper_protocol_implicitvol`), UltraGauss one hour of
wall clock with snapshots at 5 and 20 minutes (`trusted_ultragauss`, `trusted_ultragauss_300k`,
`paper_protocol_ultragauss`). Internal validation moves less than 0.3 dB over UltraGauss's last
20 minutes on 206L. Its step count per minute depends on N and on what else shares the GPU
(2.3k to 5.0k steps in the first 5 minutes across the test split), so its t = 5 row is a lower
bound.

### 6.6 The reconstruction cache and where outputs live

`src/sonovision/recon/cache.py` (`configs/cache/default.yaml`, `cache.reconstructions:
read_write | read_only | write_only | off`) keeps reconstructions under
`data/cache/reconstructions/<method>/<subject>__<key>.npz` with a JSON sidecar. The key is the
method name and its `CACHE_REVISION`, every parameter from `cache_params()`, the sweep digest of
the modelling sweep and the requested grid. A hit restores the whole result bit for bit,
including the original `fit_seconds`, and every report records the entry it read or wrote under
`metadata.reconstruction_cache`. A method opts in by returning parameters from `cache_params()`:

| method | cached? | what is served |
|---|---|---|
| compounding | always | the complete result, to evaluation and training alike |
| Ultra-NeRF, ImplicitVol, UltraGauss | only when rendered from `recon.checkpoint_path` (key: checkpoint SHA-256, model and export options) | the exported volume only, to segmentation training and figures; evaluation still renders its withheld planes from the model |
| a fresh neural fit | never | its fit time is the O4 measurement and its result is stochastic |
| IDW, nearest, Tanish's learned baselines | not yet (`cache_params()` returns `None`) | |

This matters for segmentation: a DynUNet training run no longer recompounds kidneys that an
earlier run already compounded, and training and figures read checkpoint-rendered neural volumes
without rendering them again. Bump a
method's `CACHE_REVISION` whenever its output changes for the same inputs. Cached volumes are
derived from their dataset and carry its licence, so TRUSTED-derived entries never enter Git.

`sonovision-sync` (`src/sonovision/cli/sync.py`, `configs/sync/default.yaml`) mirrors run
directories to `s3://<bucket>/outputs/<run>/` in cumulative tiers: `records`, `artefacts`,
`checkpoints`, `all`. Every evaluate, reconstruct, segment, benchmark, viewer and train run
pushes its own `records` tier when it ends (`sync.after_run: records`; smoke experiments turn it
off). A failed push is logged and never fails the run. Checkpoints of a neural run are worth
pushing by hand (`sonovision-sync push outputs/<run> --tier checkpoints`), and the cache travels
with `sonovision-sync push-cache` and `pull-cache`. `docs/compute.md` has the details.

---

## 7. Decision guide

| lever | what it changes | what it cannot change | evidence we already have |
|---|---|---|---|
| more steps or more GPUs | nothing once train and validation are flat together; ImplicitVol needed its full decay schedule | the speckle floor of the Ultra-NeRF renderer; the encoding's wavelength cap | Ultra-NeRF flat from 100k; ImplicitVol's late climb only after 120k |
| bigger field (`depth`, `width`) | capacity for sharper boundaries | the wavelength cap of the encoding, the renderer floor | smoke 4 by 32 versus published 8 by 128 was never a measured comparison; the published size is the only one with results |
| more encoding bands (`multires`, `levels`) | the finest texture the field can represent (section 3.4); each extra band halves the wavelength | Ultra-NeRF's stochastic floor; ImplicitVol is already near pixel scale | ImplicitVol at 0.85 mm wavelength reaches 33 dB; Ultra-NeRF at 12 mm reaches 26 dB; untested in isolation |
| change of loss (MSE, SSIM, mixed) | which metric the fit favours and how stable brightness is; a paper-fidelity question | the model floor | PSNR swings under SSIM loss; the Ultra-NeRF paper's 0.9 SSIM plus 0.1 L2 is an open ablation |
| pose refinement on | lets ImplicitVol absorb pose error; reports `pose_source="estimated"` | nothing on resliced data, where poses are exact; it can only drift | not measured; relevant on UltraBones100k's tracked poses (compare against `data.poses=optimized`) or deliberately jittered poses |
| UltraGauss Gaussian count (`recon.model.n_gaussians`) | speed per step against capacity: 100k is ahead at 5 minutes, 300k at one hour | the untouched 22 % of the grid, where Gaussians keep their initial values | test split at 1 h: 35.15 dB (100k) against 35.44 dB (300k); 3D SSIM 0.933 against 0.929 on the observed voxels (0.832 against 0.817 over the whole grid) |
| compounding kernel radius and hole filling, or IDW instead | how far a pixel's intensity reaches and whether gaps are filled | view dependence; frames that disagree average into blur | 31.8 dB at 1.7 mm gaps collapsing to 14 dB at 10.5 mm with the 1.5 mm kernel; IDW's graceful curve is the target behaviour and is now one `recon=idw` away |
| grid spacing (`grid_spacing_xyz`, or `grid_spacing_cap_mm` for compounding) | the resolution of the exported volume and of everything segmented from it; memory | the model's own resolution; a field sampled finer does not gain information | locked protocol 1 mm; 2 mm in the Studio default and the smoke; 0.5 mm on the UltraBones smoke |
| SSIM window (`eval.reconstruction.ssim_window`) | which spatial scale "structure" means; smaller windows forgive less speckle mismatch | comparability: every change is a new protocol version | reported numbers use 7; the ImplicitVol loss uses 5 and is not comparable |
| withholding policy (`withheld_fraction`, `withheld_sweep_ids` or `withheld_block`) | whether the test is interpolation inside a sweep, extrapolation to an unseen direction, or a gap of known width | the data's own view dependence | compounding scores the same on fitted and orthogonal planes of resliced data (35.9 dB both), which is the resliced caveat made visible; the off-lattice shift is what exposed ImplicitVol's memorisation |

---

## 8. Current numbers and open questions (as of 2026-11-29, after the audit revision)

This section is frozen at 2026-11-29: the table and the summary below carry no number measured later.
Later results are in [`docs/results_trusted.md`](results_trusted.md), in its 3D nnU-Net section and under
["Frames route (2D segment, then compound): locked test"](results_trusted.md#frames-route-2d-segment-then-compound-locked-test-8-kidneys-2026-12-01),
and in [`docs/nnunet.md`](nnunet.md). Check those documents before quoting a number from this section.

Test-split cells are mean ± sample standard deviation (`ddof=1`) over the 8 locked-protocol test kidneys,
withheld PSNR / withheld SSIM / 3D SSIM against the source on the common support unless stated
(section 4.1); DynUNet keeps its largest component (`docs/evaluation.md`, revision 2026-11-29). "Written up" means
the numbers are in `docs/results_trusted.md` or `docs/results_bench.md`. Rows marked "run, not
yet written up" have finished runs and are deliberately quoted without numbers here until that
document carries them.

| experiment | setting | result | status |
|---|---|---|---|
| threshold floor, test split | locked protocol, 8 kidneys | Dice 0.25, MSSD 23.1 mm | written up |
| MedSAM2 oracle box, test split | zero-shot | Dice 0.66, MSSD 6.4 mm, 9.1 s | written up |
| DynUNet trained, test split | 42 train kidneys, 60 epochs, seeds 0, 1, 2 | Dice 0.77 ± 0.03 over seeds (seed 0: 0.80, MSSD 4.6 mm, 1.6 s) | written up |
| compounding, test split | locked protocol | 34.06 ± 0.78 dB / 0.873 / 0.945, 53 s | written up |
| Ultra-NeRF 206L sweep | published size, 200k steps, fp32 | 26.08 dB / 0.494 / 0.246, 30 min; plateau from 100k | written up |
| Ultra-NeRF, test split | 100k steps per kidney | 27.09 ± 1.35 dB / 0.584 / 0.318, 19 min | written up |
| ImplicitVol 206L sweep | published size, 200k steps | 33.94 dB / 0.868 / 0.830, 37 min | written up |
| ImplicitVol, test split | 200k steps per kidney | 33.76 ± 0.49 dB / 0.871 / 0.913, 39 min | written up |
| UltraGauss 206L convergence sweeps | N = 100k and 300k, 1 h, snapshots at 5 and 20 min | 100k: 34.0 / 35.4 / 36.1 dB at 5 / 20 / 60 min; 300k: 33.1 / 35.3 / 36.2 dB, 0.917 SSIM at 1 h; 3D vs source 19.3 dB / 0.816 (shadowed export) against compounding 17.7 / 0.826 | written up |
| UltraGauss 206L, shadow term removed | N = 100k, 1 h | 32.2 / 34.2 / 35.7 dB at 5 / 20 / 60 min; volume 22.3 dB / 0.823 vs source | written up; ablation only, default keeps the paper's model |
| UltraGauss, test split | N = 100k, 1 h per kidney, scored at t = 5, t = 20 and 1 h | 32.45 / 34.60 / 35.15 dB, SSIM 0.874 / 0.897 / 0.901; above compounding on 7 of 8 kidneys at 1 h; 3D SSIM 0.933 | written up |
| UltraGauss, test split | N = 300k, same budget | 31.82 / 34.35 / 35.44 dB, SSIM 0.875 / 0.909 / 0.913; above compounding on all 8 kidneys at 1 h; 3D SSIM 0.929 | written up |
| paper-style protocol, compounding, Ultra-NeRF, ImplicitVol | 3 kidneys, on and 0.3 mm off the lattice | table in section 5.3; ImplicitVol 0.934 on-lattice, 0.528 off | written up |
| paper-style protocol, UltraGauss | 3 kidneys, 1 h, on and 0.3 mm off the lattice | 40.5 / 0.981 on, 39.9 / 0.979 off, 3D SSIM 0.97: interpolates where ImplicitVol memorised | written up |
| cross-sweep at the locked geometry | fit `linear0` and the fan, withhold all of `linear1`, 8 kidneys, all four methods | inside the fitted sweeps (58 of 96 frames) compounding 35.6, ImplicitVol 35.2, UltraGauss 35.1, Ultra-NeRF 26.9 dB; beyond them (38 frames) ImplicitVol 20.8 against 12.7, which is its whole 3 dB whole-sweep lead (29.5 against 26.5) | written up |
| reconstructors after segmentation | DynUNet and MedSAM2 on the neural test-split volumes | no neural volume beats compounding: DynUNet Dice 0.80 (seed 0, the best of three; mean 0.774) vs 0.74 (ImplicitVol), 0.77 and 0.78 (UltraGauss 100k, 300k: a tie with 300k) and 0.47 (Ultra-NeRF); the DynUNet was trained on compounded volumes | written up |
| gap protocol on TRUSTED (`gap_trusted`) | 8 kidneys, buffers 0, 2, 5, 10; compounding, IDW, nearest, compounding + IDW hybrid, UltraGauss t = 20 min and 1 h, ImplicitVol, Tanish's hash grid, Fourier MLP and Gaussian field (3 seeds) | hybrid 27.9 to 20.4 dB leads every buffer, IDW 27.8 to 20.1 just behind; ImplicitVol is the best neural method from buffer 2 on (24.7 to 16.9; the hash grid leads it at buffer 0); compounding and UltraGauss leave a hole, UltraGauss also at one hour | written up |
| Tanish's benchmark through the package | simulated liver E1, SegThy E1 on 8 scans, E3 cross | deterministic rows equal to his to 3e-6 dB and 0 SSIM; learned rows within his seed spread, except the Gaussian field at the two largest gaps of the simulated-liver E1, where his runs and ours are both unstable | written up, `docs/results_bench.md` |
| SegThy at full scale | all 32 expert scans (`subjects=null`), 504 network scans; E7 volumetry and E8 2D U-Net ports | | not rerun through the package; the ports have parity tests on fixtures only |
| UltraBones100k compounding smoke | specimen 1 fibula, every 4th frame, 0.5 mm grid | 21.6 dB / 0.56 on withheld planes; bone Dice 0.09 with the threshold segmenter (not a bone segmenter) | done, `docs/datasets.md`. Since then two bone-surface models, each scored on one test specimen: DynUNet (2026-11-29, `docs/datasets.md`) and nnU-Net (2026-12-01, `docs/nnunet.md`). Neural reconstruction methods not run |
| Ultra-NeRF denser export | render more planes than the fitting set before compounding the surrogate | | not started |
| Ultra-NeRF loss ablation | 0.9 SSIM plus 0.1 L2 as in the paper | | not started |
| Ultra-NeRF encoding ablation | 14 to 16 bands | | not started |
| compounding default | IDW fallback for unobserved voxels (`recon=compounding_idwfill`) | gap protocol 27.9 / 25.4 / 23.4 / 20.4 dB at buffers 0 / 2 / 5 / 10, 0.2 to 0.4 dB above IDW; 3D SSIM 0.95 on the common support, 0.59 to 0.38 in the unobserved voxels | implemented 2026-11-29 (PR #15), gap rows written up; whether it becomes the default is open |
| one SSIM definition across both repos | | the package's metric reproduces his rows with zero SSIM difference | settled (section 4.1) |
| deleting `bench/`, `analysis/`, `experiments/` | follow-up to the merge | | pending |

Settled: on withheld planes of resliced data, our from-paper UltraGauss is the first method to
beat compounding (by about 1 dB at one hour, 2 to 2.5 dB inside the kidney). It does not lead on
3D agreement with the source (0.933 against compounding's 0.945 SSIM on the observed voxels), and
compounding stays the cheapest strong baseline. ImplicitVol lands within 0.3 dB of compounding
under the locked protocol but behind it in 3D on the observed voxels (0.913), and its high
paper-protocol score is memorisation of the fitted lattice. Ultra-NeRF at the published size brackets the paper's
SSIM range and is capped by its renderer, not by budget.
Measured since: no neural volume improves post-segmentation Dice (with the best of three DynUNet
seeds, a model trained on compounded volumes: compounding 0.80, ImplicitVol and UltraGauss 0.74 to 0.78,
Ultra-NeRF 0.47, UltraGauss-300k tying compounding); under a growing gap the
compounding + IDW hybrid and the point methods (IDW, nearest) lead at every buffer, and
ImplicitVol is the best neural method from buffer 2 on; under the cross-sweep test no method beats
compounding inside the fitted sweeps, and ImplicitVol's 3 dB lead comes from the frames beyond them. Open: what any of this looks like on real freehand sweeps.
UltraBones100k now gives us those sweeps with a CT bone reference. Two bone-surface models have
since been scored on it, on one test specimen (`docs/datasets.md`, `docs/nnunet.md`); the neural
reconstruction methods have not been run there.

---

## 9. Reading list

1. Wysocki et al., *Ultra-NeRF: Neural Radiance Fields for Ultrasound Imaging*, MIDL 2024.
   The tissue-parameter field and acoustic renderer we adapted, and the only published
   novel-view SSIM for this method, 0.45 to 0.54 (its Table 1, as cited in
   `docs/results_trusted.md`), which calibrates our 0.49.
2. Yeung et al., *ImplicitVol: Sensorless 3D Ultrasound Reconstruction with Deep Implicit
   Representation*, Medical Image Analysis 2024 (arXiv 2021). The SIREN intensity field, the
   SSIM-5 loss and the joint pose refinement we run on known poses.
3. Eid, Namburete, Henriques, *UltraGauss: Ultrafast Gaussian Reconstruction of 3D Ultrasound
   Volumes*, ICLR 2026. The method we implemented from the paper (section 3.5; no official code
   has been released), and the "Dataset A" protocol with per-view numbers for ImplicitVol and
   RapidVol that our paper-protocol runs are built to match.
4. Tancik et al., *Fourier Features Let Networks Learn High Frequency Functions in Low
   Dimensional Domains*, NeurIPS 2020. Why the number and scale of encoding bands decide the
   finest texture a coordinate field can represent (section 3.4).
5. Ndzimbong et al., *TRUSTED: paired 3D US and CT kidney data*, Scientific Data 2025. The data
   every locked-protocol number comes from, its STAPLE masks, its two annotators, its
   lesion-bearing cases, and the data-use agreement every team member must sign.
6. Wu et al., *UltraBones100k: A reliable automated labeling method and large-scale dataset for
   ultrasound-based bone surface extraction*, Computers in Biology and Medicine 194:110435, 2025
   (arXiv:2502.03783). The real tracked freehand sweeps with CT bone meshes behind
   `data=ultrabones` (section 5.6); read its tracking and calibration chain before trusting a
   pose.
7. Krönke et al., *Tracked 3D ultrasound and deep neural network-based thyroid segmentation
   reduce interobserver variability in thyroid volumetry*, PLOS ONE 2022. The SegThy volumes
   behind `data=segthy` and Tanish's real-anatomy gap benchmark.
