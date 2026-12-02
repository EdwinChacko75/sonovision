> **Historical document.** This file was last updated 2026-11-17 and is kept as dated implementation
> evidence. Its "Current resume point" paragraphs and its statements about unimplemented methods
> describe the repository at that date, not now. The current state is in [README.md](README.md),
> [docs/results_trusted.md](docs/results_trusted.md), [docs/nnunet.md](docs/nnunet.md) and
> [docs/research_methods.md](docs/research_methods.md).

# SonoVision Development Handoff

**Audit date:** November 8, 2026 (America/Toronto).  
**Repository:** `/home/edwin/capstone/sonovision`  
**Audited revision:** `f5a0fdd283c24641a12803a494afaa3e9ca1eed8` (`main`, tracking `origin/main`).  
**Purpose:** Recover the interrupted Claude session and describe the actual implementation. This audit implements no project features.

## Navigation and evidence

### Adapted neural reconstruction milestone — November 17, 2026 (America/Toronto)

**Current resume point:** An actual trainable reconstruction method is operational:
`StudioReconstructor` (`recon=ultranerf_studio`), adapted from MIT-licensed UltraNeRF-Studio
revision `ec78eac60a2c84e6d86ed05b5aa05b732ab09c3a`. It is **not faithful original Ultra-NeRF**,
UltraGauss or ImplicitVol. Original required research-method fidelity remains outstanding.

- Added `recon/studio_core.py` (adapted encoder/MLP/active render_method_3), `recon/studio.py`
  (existing interface), `training/recon_module.py` (Lightning/data/monitoring), recon/experiment
  configs, tests and `docs/reconstruction_training.md`. Upstream source SHA-256 values are
  recorded; full MIT notices/acknowledgments are packaged under `recon/licenses/`.
- First ran the unmodified pinned upstream CLI in an isolated durable checkout at
  `/home/edwin/capstone/third_party/ultranerf-studio`. Eight original-resolution r2 GPU steps
  completed, with checkpoints/previews in `outputs/studio-native-smoke/native/`. Native config,
  140/20/40 split, environment/source records are alongside it. Native default RNG was not fixed;
  it is a compatibility smoke, not a reproducible benchmark. Integration/parity tests use fixed seeds.
  Only configargparse 1.10.1, ptwt 1.0.1 and PyWavelets 1.10.0 were installed into the separate
  `/home/edwin/capstone/third_party/ultranerf-python-deps` directory; main environment unchanged.
- Integrated path uses existing dependencies only. Lightning owns full-frame MSE/Adam training,
  validation, TensorBoard images/curves, checkpoints and epoch resume. No segmentation masks,
  CT or reference volumes are model inputs. Outer withholding reserves 40 test frames; internal
  withholding reserves 20 validation frames; 140 remain available for training. Grid selection
  uses **training poses only**, and known input poses remain unchanged in result metadata.
- Epochs are configured draws **with replacement**, not full dataset passes. The tiny preset's
  eight draws do not consume all 140 frames. Actual sampled IDs are saved in stats/checkpoints.
  Checkpoint inference/resume rejects changed arrays, poses, spacing, IDs, fit/val membership
  and model hyperparameters. CPU Hydra fit/inference gives identical non-runtime metric values.
- Tested against exact pinned source on small CPU/GPU fixtures: positional encoding/network
  outputs, all 12 acoustic maps, raw gradients and centred-probe/canonical coordinate mapping.
  Canonical world mm convert once to metres at the field boundary. No original TensorFlow
  renderer parity or full training-trajectory reproduction is claimed.
- Preserved renderer limitations are explicit: normalized **width-dependent** attenuation
  interval (not physical depth), fixed stochastic scatter density 0.75, unused outputs 3/4,
  unnormalized amplification that may exceed 1. Training/native-plane scores remain unclipped;
  fixed-seed validation/inference repeats one speckle realization without changing training RNG.
- Exported NIfTI is an explicitly labelled **display surrogate**, nearest compounding of
  model-rendered training planes, clipped only for volume display. Clip counts/provenance are
  saved. Viewer shows a surrogate notice; it reslices this volume. Native held-out evaluation
  renders from the field directly; coverage is plane support, not model confidence/anatomy.
- A focused resume test exposed work being skipped with the inspected Lightning runtime's
  finite-step resume. Use epoch-bounded runs (`trainer.max_steps=-1`); step-bounded resume is
  explicitly rejected. Save actual epoch-boundary checkpoints, not a new checkpoint after fit
  advances its epoch counter. Additional optimizer steps/changed weights are verified; bit-exact
  mid-epoch replay, cross-run diagnostic history merging and multi-GPU training are not claimed.

**Executed integrated GPU commands** (RTX 3080; repository root):

```bash
CUDA_VISIBLE_DEVICES=GPU-d9ffa590-6fb3-5d0d-5c82-10b0537c0650 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/sonovision-reconstruct +experiment=ultranerf_studio_smoke trainer=gpu \
  trainer.max_epochs=1 paths.data_root=/home/edwin/capstone/data device=cuda \
  hydra.run.dir=outputs/studio-liver-final
CUDA_VISIBLE_DEVICES=GPU-d9ffa590-6fb3-5d0d-5c82-10b0537c0650 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/sonovision-reconstruct +experiment=ultranerf_studio_smoke trainer=gpu \
  trainer.max_epochs=2 paths.data_root=/home/edwin/capstone/data device=cuda \
  recon.resume_from=outputs/studio-liver-final/reconstruction_training/ultra_nerf_simulated_liver_example/last.ckpt \
  hydra.run.dir=outputs/studio-liver-resumed
```

First run executed eight steps on the 4.2k-parameter field, recorded 165,629,440 bytes peak CUDA
tensor allocation on this hardware (not total GPU memory or a general model requirement).
Resume advanced **8→16** steps, retained draw history and changed weights. Actual residual panels,
gallery links, 140/20/40 membership, checkpoint epoch/step and physical output metadata were checked.
Headless viewer export ran on `outputs/studio-liver-final/ultra_nerf_simulated_liver_example`.
The early render is nearly blank at depth; eight/sixteen steps are **not useful trained liver
reconstruction**. First eight-step held-out SSIM ~0.01475, PSNR ~13.0 dB, much weaker than the
compounding example. These are diagnostic smoke observations, not benchmarks or anatomical proof.

**Verification:** 166 CPU tests passed (eight optional GPU/external deselected). Separately all
four GPU tests and all four non-GPU external tests passed, including actual liver inputs and
upstream parity. Ruff lint/format pass (73 Python files), mypy passes (53 source modules),
`pip check` passes. A wheel build succeeded and its complete third-party MIT notices were checked.
Warnings concern upstream Lightning deprecation/zero-worker loaders, intentionally populated
checkpoint directories/new resume paths and short logging intervals; setuptools also reports the
existing project.license-table deprecation. No tests/validations were weakened. Raw data, native
checkout/dependencies, outputs and checkpoints remain outside Git.

**Next:** Verify useful single-case convergence before larger studies; inspect initialization,
resolution-dependent renderer behavior and model capacity without silently changing the named
method. Fix a validation/final-evaluation protocol before tuning; current example has already been
explored and is not an untouched anatomical benchmark. More valid trajectories/anatomies, independent
geometry evidence, l2 resolution and real-data compatibility remain as below. `sonovision-train`
still trains segmentation; the neural reconstructor optimizes per case through `reconstruct`.

### Visual error monitoring milestone — November 17, 2026 (America/Toronto)

**Current resume point:** Fixed validation-case diagnostics, learning curves and separate final
evaluation error reports now work. This extends monitoring; model architecture, loss, fitting,
metric definitions and scientific scope are unchanged. The validation step returns its already
computed detached prediction and Dice-defined flag to a callback; there is no extra network pass.

- Added `training/diagnostics.py` (Lightning callback), `viz/diagnostics.py` (Matplotlib/Agg),
  `configs/diagnostics/default.yaml`, CLI/pipeline wiring, analytic tests and documentation.
- Reports are optional (`diagnostics.enabled=true`, requires existing `[viz]` extra), enabled
  automatically by `synthetic_smoke`, `synthetic_train_smoke` and `ultra_nerf_liver_smoke`.
  Other configurations remain opt-in; `diagnostics.enabled=false` disables all plotting.
- Training writes `<run>/diagnostics/{selection.json,history.json,curves.png,index.html}` and
  `epoch_XXXX/case_YY.{png,json}`. Fixed validation IDs come from persisted split order, default
  maximum two. Three target-derived orthogonal slices remain fixed across epochs. Input and
  target/prediction overlays accompany FP/FN/wrong-class/ignored maps and full-volume error
  counts. JSON records grid, classes, IDs and slice indices. TensorBoard Images receives the
  same real panels; scalar losses/Dice remain logged by the model.
- Sanity validation is excluded; training diagnostics never load test subjects. Skipped
  validation epochs and all-both-empty Dice monitors are null rather than stale repeated scores.
  Exports occur on rank zero, so distributed sharding or validation limits can omit some
  selected IDs. Callback checkpoint-history merging/resume is not implemented; use fresh runs.
- Final evaluation writes `<subject>/diagnostics/{index.html,report.json,frame_scores.png}`,
  bounded `frame_XXXX.png` residual panels and `segmentation_errors.png` only with reference
  labels. Default selection: four worst full-frame MAEs plus three evenly spaced frames,
  deduplicated. Full-frame errors penalize missing reconstruction as zero. Residual display
  shares fixed `[0,0.25]` normalized-intensity scale; numerical JSON MAE is unclipped.
  Reference label comparison uses the full physical reference lattice and explicit binary
  foreground-union versus exact tissue semantics. No liver labels/error masks are fabricated.
- Static galleries need no VTK/display server. Existing interactive 3D viewer remains separate.
  Diagnostic plotting is excluded from `processing_seconds`; existing non-runtime liver
  metrics were compared exactly before/after and are unchanged.

**Actually executed and visually inspected:**

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/sonovision-train +experiment=synthetic_train_smoke trainer=cpu \
  trainer.max_epochs=2 hydra.run.dir=outputs/diagnostics-training
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/sonovision-segment +experiment=synthetic_smoke seg=dynunet_tiny \
  seg.checkpoint_path=outputs/diagnostics-training/last.ckpt \
  hydra.run.dir=outputs/diagnostics-trained-test
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/sonovision-evaluate +experiment=ultra_nerf_liver_smoke \
  paths.data_root=/home/edwin/capstone/data data.frame_stride=1 \
  hydra.run.dir=outputs/diagnostics-liver
```

The two training epochs execute four optimizer steps: still a software smoke, not useful
anatomical training. Validation `synthetic_001000` has identical slice indices across epochs,
changing error counts/predictions, and two actual TensorBoard images matching saved panels.
Training is `synthetic_001002`; the separate checkpoint test report is `synthetic_001001`.
The liver gallery reports all 40 withheld frames with seven selected PNG panels, no label map.
The labelled Otsu phantom report also ran at `outputs/diagnostics-phantom-smoke`. Gallery image
links, physical metadata and TensorBoard scalar/image events were checked from actual artifacts.

**Verification:** 157 CPU tests passed, three GPU/external tests deselected; two actual external
liver tests separately passed. New tests cover analytic FP/FN/tissue/ignore semantics, deterministic
slice selection, unclipped MAE/ranking, missing labels, full-reference physical resampling, actual
multi-epoch TensorBoard output, skipped validation and stale/undefined Dice handling. Ruff lint
and format pass (68 Python files), mypy passes (50 source modules), `pip check` passes. Only the
existing upstream Lightning deprecation/zero-worker warnings remain. No new dependencies installed;
generated reports/checkpoints stay outside Git. See README and docs/training.md / docs/evaluation.md.

**Next:** Run longer controlled reconstruction experiments on the admitted liver subset; labelled
independent anatomies are still needed for meaningful liver segmentation training. Advanced methods,
the l2 pose issue and real-data access/compatibility remain as documented below.

### Simulated liver dataset milestone — November 17, 2026 (America/Toronto)

**Current resume point:** External simulated liver data now runs through the existing baseline.
This is a dataset integration, not an Ultra-NeRF model implementation or anatomical validation.
The November 8 audit/progress below remains historical evidence and has not been rewritten.

- Added `data/datasets/ultra_nerf.py`, the `sonovision-prepare-ultra-nerf` CLI and
  `experiment=ultra_nerf_liver_smoke`. The former placeholder `data=ultra_nerf` is operational
  for the pinned official repository examples at `4271e03539b4537be6db36b00e04654ceb781217`.
- Preparation verified all **400** original PNG/NPY pairs, pinned array/source SHA-256 hashes,
  array structure and geometry. Durable local data is at
  `/home/edwin/capstone/data/raw/ultra_nerf/synthetic_liver_examples`, outside Git. It includes
  unchanged arrays, supporting source evidence/LICENSE, manifest and validation report.
- **Important source defect:** `l2` contains shear (`max(abs(R.T @ R-I))=0.0100343057`),
  violating the existing rigid-pose contract. Both source sweeps are preserved, but `l2` is
  explicitly quarantined. Selecting it fails; no pose projection, resampling or tolerance
  weakening was performed. Default `r2` admits **200** frames; Gram error is `5.96e-8`.
- Geometry follows the pinned official linear renderer: raw translations remain mm,
  row spacing `140/511` mm, column spacing `80/256` mm, pixel-zero translation shifted
  `R @ [-40,0,0]` mm. Images remain `[N,512,256]`, scaled uint8/255 without flipping.
  All r2 frames match source ray equations at tested corners/midline (`1.42e-14` mm
  arithmetic discrepancy). This verifies coordinate conversion, **not independent ImFusion
  calibration or anatomical accuracy**. Do not infer complete dataset geometry from README
  spacing rounded to two decimal places.
- Both sweeps conservatively share **one anatomy ID**, not separate subjects. No verified
  masks, labels or CT references exist in these examples. The complete external release is
  not integrated. These inputs support reconstruction development, not supervised liver
  segmentation training or independent-subject generalization claims.
- Runs now save `dataset.json` alongside config/environment/splits, preserving the source
  manifest and fresh validation findings. Existing model-facing metadata stripping remains
  intact. No model, metric, training or viewer algorithms were changed.

**Executed commands** (repository root; all exit 0; source preparation also executed once):

```bash
.venv/bin/sonovision-prepare-ultra-nerf --validate-only \
  --root /home/edwin/capstone/data/raw/ultra_nerf/synthetic_liver_examples
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/sonovision-evaluate +experiment=ultra_nerf_liver_smoke \
  paths.data_root=/home/edwin/capstone/data data.frame_stride=1 \
  hydra.run.dir=outputs/ultra_nerf_liver_dataset_verified
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/sonovision-viewer \
  +input_dir=outputs/ultra_nerf_liver_dataset_verified/ultra_nerf_simulated_liver_example \
  viz.off_screen=true hydra.run.dir=outputs/ultra_nerf_liver_dataset_viewer
```

The full run fitted **160** frames and withheld **40** before grid selection; saved grid
`[38,78,45]`, 2 mm spacing. Reloaded reconstruction, segmentation, weights and all coverage
NIfTIs agree physically and contain finite values. Source and held-out IDs are disjoint.
Headless viewer export succeeded; the PNG was visually inspected and the VTI dimensions,
origin, spacing and direction match the reloaded NIfTI. The viewer uses its existing
"organ" threshold label, which is not a verified anatomical segmentation.
Existing nearest compounding + Otsu produced withheld PSNR `27.56197` dB and SSIM `0.52097`;
these are single simulated-case consistency observations, **not anatomical benchmarks**.
Anatomical Dice/reference-volume scores remain explicitly undefined, as expected without
references. Threshold foreground is a display baseline, not expert liver segmentation.

**Verification:** 147 CPU tests passed, three GPU/external tests deselected. Separately,
19 new format/geometry/corruption tests plus two tests on the actual prepared source files
passed (21 combined). Ruff lint and formatting passed (65 Python files), mypy passed
(48 source files), and `pip check` passed. The existing three upstream Lightning warnings
remain unchanged. Editable reinstall used `--no-deps --no-build-isolation` to register the
new CLI; no packages, models or large datasets were downloaded. Data/output files are not
committed. See `docs/datasets.md` for portable preparation commands and pinned source links.

**Next priorities:** Resolve l2 using corrected source poses or a separately justified
affine-aware conversion; obtain complete permitted simulation data and independent geometry/
reference evidence. Improve metrics/visualization and run longer controlled reconstruction
experiments after this dataset milestone. LiverUSRecon author access has been requested by
the project team; inspect actual release permissions, acquisition geometry and labels before
designing its adapter. Meaningful segmentation training needs labelled independent anatomies;
do not treat this single unlabelled simulation or two-step phantom smoke as that cohort.

### Implementation progress — November 8, 2026 (America/Toronto)

The historical audit below is preserved. New implementation work starts from revision
`f5a0fdd` with only this handoff untracked. Preflight reproduced 22 passing CPU tests,
22 expanded Ruff findings, seven unformatted files and four mypy errors.

**Foundation milestone:** Ruff now includes `src/sonovision/data`; existing lint,
formatting and typing failures are resolved. `VolumeGrid.same_geometry` compares shape,
origin, spacing and direction with absolute tolerance (no coordinate-dependent relative
tolerance). Both model wrappers reject mismatched physical grids. Six new contract tests
cover each mismatch, matching rotated anisotropic grids and large-coordinate tolerance.
Verified: 28 CPU tests pass; expanded Ruff lint/format and mypy pass. No numerical
phantom behavior or scientific validation was relaxed.

**Compounding milestone:** `CompoundingReconstructor` implements nearest, bounded
inverse-distance and truncated Gaussian forward splatting in physical millimetres,
including rotated anisotropic lattices. Original weights/coverage and imputed support
are separate; local filling is limited by configured index-space radius/passes. It is
classified `simplified_baseline`, with no UltraGauss/Ultra-NeRF reproduction claim.
Thirty focused tests pass. The degraded tiny fixture measured observed-support MAE
0.0724971 and correlation 0.780092; the old suggested >0.8 correlation was not achieved.
The no-degradation geometry fixture passes MAE <0.06 and correlation >0.9. The combined
CPU suite at this milestone has 91 passing tests; Ruff lint/format and mypy pass.

**Data/evaluation milestone:** Deterministic Hydra synthetic datasets, strict NPZ/JSON
sweeps, NIfTI/JSON physical volumes, explicit manifests and subject split persistence
are implemented. Evaluation includes Dice, per-class Dice, physical MSSD/HD95,
SSIM/PSNR, support/coverage, withholding and aggregate defined/undefined/missing counts.
See `docs/evaluation.md` for conventions. Hydra nested configs are converted at the
dataset boundary so generated provenance actually serializes. Binary threshold/Otsu
segmentation is a simplified whole-organ baseline; tissue-class scores are undefined
when the method cannot predict tissue classes. Thirty-three focused data/evaluation/
threshold tests pass; their Ruff lint/format and mypy checks pass.

**First executable baseline:** `.venv/bin/sonovision-evaluate
+experiment=synthetic_smoke hydra.run.dir=outputs/verified-smoke` ran successfully on
CPU. Actual per-subject output includes reconstruction/segmentation NIfTIs and sidecars,
weights and separate observed/filled coverage, fitting/withheld NPZs, metrics/metadata.
Run-level config, environment, splits and summary are saved. Whole-organ Dice was
0.24953 on the selected synthetic subject; this is a weak intensity baseline, not
anatomical validation or a paper benchmark. Model-facing inputs remove masks and
phantom metadata; grids use fitting frames only; reference grids enter evaluation only.

**Rotated-grid sampling repair:** New boundary tests demonstrated that roundoff in
world/index conversion could turn exact boundary centres into outside fill values (seven
of eight new cases initially failed). NumPy sampling now snaps only within 1e-7 voxel of
the centre-domain boundary; genuinely outside points retain fill behavior. All eight
regressions and existing geometry/synthetic tests pass. This is a concrete numerical defect
fix, independent of reconstruction methods.

**Educational viewer milestone:** `viz/viewer.py` supports physical PyVista ImageData,
3D rotation/zoom, three slice sliders, per-label visibility and acquired/reconstructed
frame comparison. VTI, unsmoothed STL, PNG and a coordinate/provenance manifest export
are implemented. Three smoke tests run with EGL in this environment and verify physical
point values, rotated anisotropic geometry, label IDs, mesh bounds, controls and screenshots.
An actual `sonovision-viewer` headless CLI run saved a visually inspected three-panel PNG.
Xvfb/OSMesa renderers are also accepted in CI; missing rendering is not silently skipped.

**Lightning segmentation milestone:** `training/seg_module.py`, `seg_data.py` and
`seg/dynunet.py` implement an adapted MONAI DynUNet baseline, configurable masked
Dice/CE and optimizers, deterministic patches/flips, subject separation, checkpoints
and Gaussian-blended sliding windows. It is not official nnU-Net. Inputs are reconstructed
from sweeps; no reference intensities enter training. Synthetic simulated labels are
explicit supervised targets; real datasets are rejected until an authorized separate
training-target protocol is implemented. Checkpoint SHA-256 is recorded at inference.
Eleven CPU tests execute actual training, changed weights, finite validation metrics,
safe checkpoint reload and identical arbitrary-grid predictions. A separate CUDA sliding-
window test passes. Actual CLI training took two optimizer steps and saved
`outputs/verified-training/last.ckpt`; CLI checkpoint inference also completed. These
are execution smokes, not claims of useful segmentation accuracy.

**Integrated runnable milestone / resume point:** All seven declared CLIs now operate.
`pipeline.py` performs withholding before grid selection, strips model-facing masks/config,
reconstructs, segments, evaluates and saves physical artifacts. Reference labels are scored
on their complete reference lattice after inference; missing reconstruction is background.
Synthetic intensity metrics report reference support separately. Evaluation switches work;
unsupported surface percentiles fail explicitly. Reports use strict finite JSON. A Hydra
experiment composition defect (threshold-only options leaking into DynUNet) was fixed and
has a regression test. Source-only config discovery is explicit, with
`SONOVISION_CONFIG_DIR` supported; wheel-bundled configs remain future work.

Final local verification: **128 CPU tests passed**, one GPU test deselected; the separate
CUDA smoke **passed** (11 CPU training tests deselected). Ruff includes all source/data,
lint and formatting pass (61 Python files); mypy passes (46 source modules); `pip check`
passes. Three upstream Lightning warnings concern a deprecated PyTorch tree helper and
intentionally small zero-worker loaders. No assertions, markers or scientific validations
were weakened to obtain these results. EGL was actually used for local rendering.

Executed artifact workflows (all exit 0): synthetic generation, Gaussian reconstruction,
threshold evaluation, two-seed Hydra benchmark multirun, headless viewer export, actual
two-step Lightning training, checkpoint segmentation inference, and evaluation from a
persisted manifest. Examples live under ignored `outputs/verified-*`; these artifacts and
weights are not committed. Fourteen integration tests cover CLI composition/help, actual
CPU outputs, withholding/reference isolation, JSON and geometry. README has working commands.

Next work, in order:
1. Establish permitted complete real ultrasound data with verified spacing, calibrated poses,
   healthy-subject identity and independently registered evaluation labels. Implement a
   format-specific adapter only after those facts are verified; never invent missing geometry.
2. Fix a reproducible real/synthetic comparison protocol and train meaningfully on independent
   synthetic subjects. The two-step smoke proves execution only. An authorized, separately
   designated real training-target source is required before enabling real supervision.
3. Integrate one advanced method from pinned authoritative code/weights with verified terms
   and algorithmic parity. UltraGauss, ImplicitVol, Ultra-NeRF, MedSAM2 and official nnU-Net
   remain unimplemented. Historical licence/source leads below are not current permissions.
4. Pin the tested environment and bundle/configure installed-package Hydra assets. Expand
   multi-subject benchmarking and usability only after valid protocols exist.

Current documentation: `README.md`, `docs/{architecture,assumptions,datasets,evaluation,
implementation_plan,research_methods,training}.md`. The original audit below remains
historical evidence and intentionally still describes the pre-implementation repository.

**Final NIfTI validation hardening:** Relative affine tolerance could permit a 0.5 mm
header/sidecar disagreement at a world origin near 1,000,000 mm. Loading now compares
against the NIfTI-1-representable float32 affine with absolute tolerance, preserving
legitimate header quantization while rejecting coordinate-dependent errors. Regression
files preserve mm units and explicitly change sform/qform (the nibabel constructor itself
also uses relative affine comparison). Eleven data tests and all 128 CPU tests pass;
Ruff/mypy remain green. GitHub CI at `221f2fd` independently passed lint/type checks
and the Python 3.11/3.12 suites before this final small hardening change.

[A. Executive summary](#a-executive-summary) · [B. Requirements](#b-original-requirements) · [C. Recovered history](#c-recovered-conversation-context) · [D. Architecture](#d-repository-architecture) · [E. Status](#e-implementation-status) · [F. Environment](#f-environment-and-dependencies) · [G. Verification](#g-test-and-execution-results) · [H. Scientific risks](#h-scientific-and-technical-risks) · [I. Defects and debt](#i-bugs-technical-debt-and-blockers) · [J. Roadmap](#j-prioritized-implementation-roadmap) · [K. Next steps](#k-immediate-next-steps) · [L. Commands](#l-commands-and-quick-start) · [M. Agent instructions](#m-instructions-for-the-next-ai-coding-agent)

Evidence labels used below:

- **Observed:** source files, Git metadata, filesystem inspection, or commands independently executed during this audit.
- **Historical verified:** a historical tool result supports the statement; it was not necessarily rerun here.
- **Historical research:** an archived agent's research conclusion; preserve as a lead, not a validated integration or a guarantee of current upstream availability.
- **Planned / attempted:** task specifications or actions without a successful implementation result.

**Important transcript correction:** The session paths in the recovery request are reversed in substance. The named primary transcript, `ce0f7fbc-1d7b-4d22-a423-107119f846b5.jsonl`, contains Git/GitHub authentication checks. The session said to be setup-only, `02edb7bd-4a2c-4ef3-9003-7d2579aaa39b.jsonl`, contains the actual SonoVision implementation request and development history. This was resolved by inspecting both files, not by assuming either description was correct.

Transcript references use these abbreviations, with **1-based physical JSONL line numbers**:

| Label | Local source |
| --- | --- |
| `AUTH` | `/home/edwin/.claude/projects/-home-edwin-capstone/ce0f7fbc-1d7b-4d22-a423-107119f846b5.jsonl` |
| `IMPL` | `/home/edwin/.claude/projects/-home-edwin-capstone/02edb7bd-4a2c-4ef3-9003-7d2579aaa39b.jsonl` |
| `SESSION` | `/home/edwin/.claude/projects/-home-edwin-capstone/02edb7bd-4a2c-4ef3-9003-7d2579aaa39b/` |
| `RESEARCH` | `SESSION/workflows/wf_ba0f5122-f43.json` (structured research results and failures) |
| `BASELINE` | `SESSION/workflows/wf_19d31322-1c2.json` (module and integration task results) |
| `SCRATCH` | `/tmp/claude-1000/-home-edwin-capstone/02edb7bd-4a2c-4ef3-9003-7d2579aaa39b/scratchpad` |

All JSONL files were parsed programmatically, including nested content blocks and linked tool results; repeated API request blobs, system reminders, account metadata, and base64 images were not treated as new conversation. Recovery covered all 50 records of `AUTH`, all 518 records of `IMPL`, and focused review of their supporting workflow/agent evidence. The broader parsed inventory contains **33 JSONL files, 4,143 records, 31,230,104 bytes**, including 29 agent transcripts and two journals. This is not a claim that every repeated prompt snapshot or every research log line was manually read. No malformed JSON records were encountered in the parsed inventory. Archived commands were read as evidence, not executed as instructions.

## A. Executive Summary

SonoVision is a University of Toronto Engineering Science capstone research prototype for converting multiple 2D ultrasound views into a labelled 3D anatomical visualization for education and communication. The intended pipeline is preprocessing → reconstruction → segmentation → evaluation → interactive visualization. It is **educational only, never diagnostic or commercial**, and its outputs are not clinically validated.

**The repository is a tested foundation, not a working end-to-end application.** It contains validated NumPy data containers, spatial transforms, differentiable PyTorch sampling and pose helpers, deterministic synthetic phantom generation, abstract interfaces, Hydra YAML groups, metric result containers, tooling, and CI. It has no concrete reconstructor, concrete segmenter, project Lightning model/data module, dataset adapter, metric implementation, pipeline, CLI module, or viewer implementation.

Independently verified: all **22 existing CPU tests pass**; all 20 discoverable package modules import; core dependencies import; `pip check` succeeds; Hydra configuration composition/resolution works with an appropriate runtime context; a Lightning CPU Trainer can be constructed; the installed PyVista/VTK dependency can render a small offscreen image. Independently found: seven broken console entry points, missing Hydra targets, absent experiment configurations, eight Ruff issues/four unformatted files in the normal CI scope, plus **14 hidden source lint issues and three more unformatted source files** when the accidentally excluded data package is checked explicitly; mypy reports four errors. The real GitHub CI run has successful Python 3.11/3.12 test jobs but fails at lint.

The interrupted baseline workflow generated **no completed modules**. Its orchestrator reports `status: completed`, but its actual result is `modules: []`, all five packages missing, and `integration: null`. Do not interpret workflow completion as software completion.

No uncommitted work or existing `HANDOFF.md` was present before the audit. Only this handoff is added to the repository; source, configuration, tests, data, Git history, and installed packages were preserved. Nothing was committed or pushed during the audit.

## B. Original Requirements

### Approved specification and scope

Primary specification: `/home/edwin/capstone/docs/Deaf_AI_&_SonoVision_Proposal.pdf`, dated October 8, 2026, five pages. Client context: `/home/edwin/capstone/docs/Project K - DeafAI - Sonovision.pdf`, five pages. Both documents were extracted and read in full. Proposal technical requirements are on pages 2–3; responsibilities and references follow.

- **F1:** Build a labelled 3D reconstruction of an abdominal organ from several 2D ultrasound images.
- **F2:** Display segmented anatomical overlays on the reconstruction.
- **O1:** Anatomical accuracy using Dice and mean symmetric distance in millimetres against an independent 3D reference. The proposal mentions a 0–1 score without defining how distances would be normalized; do not invent that mapping.
- **O2:** Consistency between organ outlines on input/withheld images and corresponding reconstructed planes.
- **O3:** Label accuracy using per-class Dice against expert segmentation references.
- **O4:** Minimize inference time, measured in minutes per ultrasound subject. Separate per-subject optimization from trained-model inference when reporting time.

Constraints:

1. **C1:** An organ without intrinsic motion; actual acquisition must still address respiratory motion and probe pressure.
2. **C2:** Healthy subjects only.
3. **C3:** 2D images are model inputs; 3D data is for evaluation only. Known acquisition geometry was accepted in the implementation request, but deriving subject poses, priors, or reconstruction bounds from evaluation CT would violate the intended separation unless explicitly treated as an oracle experiment.
4. **C4:** Data licensed for non-commercial academic use.
5. **C5:** Educational use only, never diagnostic or commercial.

Deliverables: interpretable 2D-to-3D reconstruction; categorical 3D segmentation with organ identification; educational visualization software. Required research comparisons target UltraGauss, ImplicitVol, and Ultra-NeRF for reconstruction, plus MedSAM2 and 3D nnU-Net for segmentation. Reconstruction and segmentation should be independently evaluable. Joint approaches are a possible investigation, not an implemented requirement substitution.

The proposal describes Ultra-NeRF liver data as 1,400 spatially registered simulated images and LiverUSRecon as 402 images from 134 healthy subjects with paired CT/liver references, requiring author access. Those statements are **requirements-era dataset assumptions**, not proof that the complete datasets or suitable registration are present here. See F and H.

The client statement proposes much broader multimodal exploration, including clinical notes and MONAI M3, and anticipates an NDA and controlled research data. **The explicit implementation request narrows the approved work to ultrasound reconstruction, segmentation, and educational visualization.** Clinical text, M3, unrelated accessibility applications, and diagnostic use are outside this implementation scope.

### Additional engineering instructions recovered from the user

`IMPL:4`, UUID `46200cc0-9f45-426c-84fe-246671cba223`, is the full implementation request:

- Prioritize scientific correctness, reproducibility, maintainability, and tests over breadth or speed.
- Use PyTorch, PyTorch Lightning, Hydra/OmegaConf, pytest, NumPy/SciPy, justified imaging libraries, and experiment tracking.
- Use subject-level splits; never fabricate labels or experimental results; distinguish synthetic validation from real experiments.
- Inspect real formats or authoritative documentation before implementing dataset adapters.
- Build a conventional reconstruction baseline and shared infrastructure before research methods.
- Label every method as faithful integration, adapted reimplementation, simplified baseline, or unimplemented.
- Use a private GitHub repository; exclude restricted data, secrets, weights, and generated artifacts from Git.
- Deliver CPU-compatible unit/integration/smoke tests, including at least one synthetic end-to-end workflow; mark GPU/external tests.
- Create architecture, implementation-plan, research-method, and assumptions documents, then finish setup and usage documentation.
- Do not stop at scaffolding, claim unexecuted tests passed, or represent a DynUNet-style substitute as full nnU-Net.

There is no later substantive user clarification changing these scientific requirements in `IMPL`; the other user-shaped records are workflow references, automatic task notifications, or a failed `/compact` attempt at the end. For future commit/push actions, follow current user authorization; this recovery task explicitly permits neither.

## C. Recovered Conversation Context

### Chronological development

Times below are November 8, 2026, Toronto time (UTC−05:00). Source line references are more reliable than relative terminal timestamps.

| Stage | Evidence | Planned, attempted, or verified outcome |
| --- | --- | --- |
| Authentication, before implementation | `AUTH:4,29–42,45–50` | Git/SSH/`gh` checks only. No project implementation. Account details and credentials are irrelevant to this handoff. |
| Investigation, about 16:22 | `IMPL:32–105` | Empty `sonovision/` directory, PDFs, Python/tooling, GPU/data discovery. System Python lacked `ensurepip`; a later `python3.12 -m venv` succeeded. Initial three-GPU comment was incomplete. |
| Research workflow, 16:29 | `IMPL:119–120`, `RESEARCH` | Nine research targets launched, with source/technical verification and synthesis intended. Extensive artifacts were downloaded into `SCRATCH`, not integrated into the package. |
| Git/environment setup, 16:30–16:34 | `IMPL:134–195` | Git initialized on `main`, Python 3.12 virtualenv, CUDA 12.6 PyTorch install. Explicit query at `184–185` finds seven GPUs, correcting the earlier count. Data containers and NumPy geometry written. |
| Foundation, 16:35–16:39 | `IMPL:207–244` | Differentiable sampling, preprocessing, phantom generator, packaging, editable install. Tool result shows deterministic generation; early default shapes were later changed. |
| Phantom inspection and linting | `IMPL:258–321` | Synthetic frames rendered for visual inspection. Default phantom changed from `(64,80,80)` to `(80,80,80)` and frame shape from `(72,80)` to `(64,80)`; source is authoritative. Ruff fixes/formatting and rule exceptions applied. |
| Interfaces/configs/tests, about 16:42–16:46 | `IMPL:303–382` | Abstract reconstruction/segmentation/dataset interfaces, metric containers, configs, conventions, tests. First config creation missed `configs/paths` and `configs/logging`; directories/files added at `332–333`. |
| Two failing tests resolved | `IMPL:349,362–382` | Initial run: 20 pass, 2 fail. Resize test compared floats exactly; changed to `np.allclose`. Fan-pivot test used outer half-pixel corners, changed to mean of row-zero pixel centres. Then 22 pass in 1.43 s. These were test expectation fixes, not evidence of a new reconstruction algorithm. |
| Dependency rendering smoke | `IMPL:382` | PyVista offscreen sphere screenshot succeeds through EGL. This is a dependency smoke, not a SonoVision viewer. |
| Baseline workflow, about 16:51 | `IMPL:425–426,442,455–463` | First launch fails immediately: `ReferenceError: paths is not defined`, because Hydra `${paths.weights_dir}`/`${device}` expressions were interpolated inside a JS template literal. Script escaped and resumed. No agents ran in the first failed launch. |
| Infrastructure/private repo, 16:52 | `IMPL:439–483` | CI, pre-commit, Makefile, MIT license, README skeleton. First `git add` fails because unanchored `data/` ignores `src/sonovision/data`. Root-anchored ignore rules fix it. Foundation commit `f5a0fdd` contains 48 files/2,773 inserted lines; pushed to a newly created private remote. |
| Last parent checks, about 16:53 | `IMPL:491–502` | Parent runs mypy and test-file lint/format checks. Actual result: 4 mypy errors, 8 Ruff errors, 4 test files needing formatting. Next response is usage-limit failure, not a fix or handoff. |
| Workflow shutdown, through about 16:59 | `IMPL:506,513`, `RESEARCH`, `BASELINE` | Research synthesis/verifiers and all baseline/integration agents fail at usage limit. Top-level workflow wrappers complete, but outputs explicitly record failures/missing modules. `/compact` later fails at 17:02:53 (`IMPL:518`); no successful summary. |

The 48 tracked files in the architecture tree were introduced by the foundation commit; there is no earlier project history to merge. Recovered subsequent foundation edits include phantom defaults, test expectations, lint configuration, missing path/logging configs, and root-anchored `.gitignore` patterns. No project source-file deletion was evidenced. The intended baseline package files were assigned but never created.

### Architecture choices and context not obvious from code

- **Known-pose reconstruction first.** `Sweep` requires a pose for every frame; there is no pose-free input type or estimator. Pose refinement was intended as a later, explicitly adapted mode. Do not manufacture identity poses for unregistered real images.
- **Canonical geometry before algorithms.** `docs/conventions.md` centralizes shapes, axis order, millimetres, pixel-centre origins, and preprocessing transforms. This is worth preserving.
- **References separated by container.** Models receive `Sweep`; optional 3D references live in `SweepCase`. This reduces accidental leakage but does not make it impossible: `Sweep` still contains masks/metadata, and callers can supply a reference-derived grid. Enforcement remains necessary.
- **Synthetic data is a software fixture.** The generic organ/vessel/cyst phantom is not an anatomical liver model or a physical ultrasound simulator. It includes image degradations, so the reference echogenicity volume is not numerically identical to every input view.
- **PyVista chosen for a local educational prototype.** Intended reasons: physical-volume/mesh support, slicing, widgets, artifact export, and working headless EGL rendering; no web server needed. No viewer was written.
- **A MONAI DynUNet baseline was planned as `ADAPTED`, not full nnU-Net.** The intended Lightning training loop omits nnU-Net planning, automatic preprocessing, cross-validation/ensembles, and official training semantics. It must not be renamed into a faithful nnU-Net integration.
- **Six implementation work packages were specified, not completed:** compounding; evaluation/resampling; threshold/DynUNet/Lightning training; visualization/export; on-disk I/O; then synthetic dataset/pipeline/CLI/integration. Module agents read foundation files and inspected library APIs; no source implementation from those packages is present.
- **The integration prompt incorrectly says the five modules are now implemented.** Its own input also lists all five as missing. That assertion is workflow boilerplate, contradicted by results and the filesystem.
- The desired Phase 0 documentation was delegated to research synthesis. Synthesis failed, so `docs/architecture.md`, `docs/implementation_plan.md`, `docs/research_methods.md`, `docs/assumptions.md`, and `docs/datasets.md` do not exist. Existing comments/README/license links to them are dangling.

### Research conclusions to preserve, with limits

These are archived findings, not implemented features. Structured reports in `RESEARCH.result.reports` cover six targets: `ultra-nerf-method`, `implicitvol`, `medsam2`, `liverusrecon`, `library-compat`, and `baseline-eval`. All their `verifications` arrays are empty; synthesis is null. The missing target reports are `ultra-nerf-dataset`, `ultragauss`, and `nnunet`, whose agent logs still contain partial work. A failed completeness critic produced no useful assurance; an empty gaps list does not establish completeness.

| Topic | Recovered decision/discovery | What remains uncertain |
| --- | --- | --- |
| Ultra-NeRF | Official clone is old TensorFlow 1.15/Python 3.7 code. Research proposed a documented PyTorch/Lightning adaptation of its tissue-parameter field and acoustic renderer, with weight conversion/numerical comparison. The newer UltraNeRF-Studio renderer materially differs from the paper. The study describes an isotropic tissue-parameter field with view effects from rendering, more specific than the proposal’s generic spatial/directional-network description. | No port, renderer test, converted weight, or paper-equivalence validation exists. Research noted stochastic boundary/scatter sampling with gradient issues. A generic coordinate MLP is not Ultra-NeRF. |
| Ultra-NeRF data | Full claimed liver release was not retrieved. Nine spine-phantom sweeps were downloaded, incompletely for PNGs. Official code clones include two small simulated liver sweeps. No corresponding independent liver labels/CT found in those examples. | Pixel spacing, source conventions, complete frame availability, and data-specific licensing require explicit manifests. File presence is not benchmark suitability. |
| ImplicitVol | Official repo has no license file; direct vendoring was not justified. Historical proposal: clean, documented adaptation with a coordinate MLP and joint pose refinement, known/noisy poses first. PlaneInVol initialization is fetal-brain-specific with unavailable training assets. | No liver sensorless initializer. Research found code/paper discrepancies in architecture/encoding and misleading demo held-out orientations. No implementation or validation exists here. |
| UltraGauss | Cached project page has “Code (Coming Soon)” links despite prose saying code is available. Research explored Gaussian/probe-plane intersection and a scratch PyTorch microbenchmark. | No verified official kernel integration/license or completed report. Microbenchmark has dense/sparse mismatches and NaNs in comparison fields, uses another environment, and is not a valid SonoVision implementation or performance claim. Recheck upstream before choosing a path. |
| MedSAM2 | Proposed thin adapter around official modified SAM2 code/weights: slice axis as video, box on key slice, bidirectional propagation, preserve physical grid. Historical code study identifies global Hydra conflicts, optional CUDA component, device/dtype issues, and different weight/code terms. | No adapter/import/inference smoke in project. Do not combine separately installed stock SAM2 with the vendored package blindly. No evidence of abdominal ultrasound label accuracy. |
| 3D nnU-Net | Official package explored in a separate temporary environment. Synthetic one-epoch experiments and checkpoints exist outside project. Full official integration is distinct from planned MONAI DynUNet baseline. | `nnunetv2` is absent from project `.venv`; no project adapter/CLI/config. Historical scratch training cannot be counted as SonoVision training. |
| LiverUSRecon | Research found three unposed partial sagittal images per subject, a shape-prior/PCA mesh method, no tracked dense sweep or US-to-CT plane registration. Patient data requires author contact. Released code/weights reportedly disagree on 192 vs 384 input size and include incomplete inference code. | Dataset access, registration, permitted use and redistribution, and feasibility under C3 unresolved. Code/weight/PCA priors built from CT are not ordinary evaluation-only references. Do not force these data into `Sweep` with invented poses. |
| Metrics | Need separate image similarity, geometry, segmentation accuracy, consistency, and runtime. Historical study found different ASSD/HD95 definitions across libraries. | The archived assignment says pooled HD95 and also “match MONAI”; these conflict. Choose and document one convention and test it before benchmarking. |
| Dependency choice | Python 3.12 + explicitly selected CUDA 12.6 torch wheels worked on this host. Archived compatibility study warns against an unconstrained PyPI upgrade changing the CUDA runtime. | Pins/lock files were saved only in scratch; project requirements remain broad. Do not treat research resolver output as a tested lock for all methods. |

Authoritative implementation task specifications are preserved in `SESSION/workflows/scripts/sonovision-phase1-2-implementation-wf_19d31322-1c2.js`. Read as historical design material; do not run the script to recover nonexistent code. Prior research script: `sonovision-phase0-research-wf_ba0f5122-f43.js`. Supporting agent names are indexed in F.

## D. Repository Architecture

### Actual directory structure

```text
sonovision/
  pyproject.toml                  # setuptools src layout, dependencies, 7 CLI declarations
  README.md                       # 10-line educational disclaimer + unfinished placeholder
  LICENSE                         # MIT code license; external terms remain separate
  Makefile                        # install/test/lint/typecheck/synth targets
  .github/workflows/ci.yml         # lint/typecheck and CPU test jobs, Python 3.11/3.12
  .pre-commit-config.yaml          # standard checks + Ruff hooks
  configs/
    config.yaml                   # top-level defaults + experiment/split/device settings
    paths/default.yaml
    data/{synthetic,synthetic_tiny,ultra_nerf,liverusrecon}.yaml
    recon/compounding.yaml        # target MISSING
    seg/threshold.yaml            # target MISSING
    trainer/{cpu,gpu,smoke}.yaml
    eval/default.yaml
    viz/default.yaml
    logging/tensorboard.yaml
    experiment/                   # empty directory, no experiment YAMLs
  src/sonovision/
    __init__.py                   # version and EDUCATIONAL_DISCLAIMER
    py.typed
    data/
      types.py                    # Sweep, Volume, VolumeGrid, validation
      preprocess.py               # intensity conversion, crop, resize
      synthetic.py                # phantom + posed ultrasound-like frames
      datasets/base.py            # SweepCase, abstract SweepDataset, subject split
    geometry/
      transforms.py               # rigid transforms, frame/world mapping, SciPy sampling
      torch_sampling.py           # differentiable sampling, SO(3)/SE(3)
    recon/base.py                 # abstract Reconstructor, ReconstructionResult, provenance
    seg/base.py                   # abstract Segmenter, SegmentationResult, BoxPrompt
    eval/types.py                 # MetricValue and MetricReport only
    utils/{env,logging,seed}.py
    training/                     # empty
    cli/                          # empty
    viz/                          # empty
  tests/
    conftest.py                   # deterministic tiny/small phantom fixtures
    unit/{test_types,test_geometry,test_synthetic}.py
    integration/                  # empty
  docs/conventions.md             # only existing design document
  data/README.md                  # desired layout, no dataset files
  scripts/                        # empty
  .venv/                          # existing editable install, ignored
```

There are 48 tracked files at the audited commit. Empty directories are filesystem scaffolding, not tracked Python implementations. `src/sonovision.egg-info` and tool caches are local ignored metadata; they do not prove a CLI implementation exists.

### Data and model interfaces

| Interface | Contents / behavior |
| --- | --- |
| `Sweep` (`data/types.py`) | One subject's `images`, `poses`, pixel spacing; optional per-frame masks and class names; stable frame/sweep IDs; pose provenance; metadata. Validates nonempty frames, floating intensities/range/finiteness, rigid proper poses, compatible integer masks/IDs. It has `subset` and `with_poses`. |
| `VolumeGrid` | `shape_zyx`, `spacing_xyz`, `origin_xyz`, orthonormal direction; index/world transforms, bounds, voxel centres, dictionary/SimpleITK metadata interop. |
| `Volume` | 3D array on a grid, kind `intensity` or `label`, optional label dictionary and metadata. Validates shape, numeric kind/finiteness and declared label values. |
| `SweepCase` (`datasets/base.py`) | `sweep` plus optional evaluation-only reference label/intensity volumes. No concrete loader exists. |
| `SweepDataset` | Abstract `subject_ids` and `load(subject_id) -> SweepCase`; iteration and description helpers. `subject_level_split` deduplicates/rejects duplicates, seeded shuffling and partitions; fewer than three subjects all go to test. For ≥3 it forces all three splits nonempty, even with a zero requested fraction. |
| `Reconstructor` (`recon/base.py`) | `fit(sweep, grid=None) -> ReconstructionResult`; default grid from sweep bounds; time bookkeeping; calls abstract `_fit`. `supports_pose_estimation` defaults false. Only output shape is checked, not full physical-grid equality. |
| `ReconstructionResult` | Intensity volume, `MethodInfo`, fit seconds, final poses and provenance, optional direct `plane_renderer(pose,shape_hw,spacing_rc)`, method extras. `render_plane` selects model renderer or trilinear volume sampling; `render_mode` records which. |
| `Segmenter` (`seg/base.py`) | `segment(intensity_volume, prompts=None) -> SegmentationResult`; checks input kind, prompts if required, output label kind/shape, times `_segment`. No concrete implementation; full grid equality is not checked. |
| `BoxPrompt` | Class ID, slice `k`, inclusive-exclusive voxel column/row box `(x0,y0,x1,y1)`. No box-bound validation yet. |
| `MethodInfo` / `IntegrationStatus` | Provenance with exact values `faithful_integration`, `adapted_reimplementation`, `simplified_baseline`, `unimplemented`. |
| `MetricValue` / `MetricReport` | Named value/unit/category, explicit undefined flag/reason; JSON save/load, collection helpers. No Dice, SSIM, PSNR, distance metric, or evaluator is implemented. |

**Conventions are essential:**

- Right-handed world coordinates, **millimetres**. Code angles in radians; configuration fields suffixed `_deg` in degrees.
- Frames: `float32 [N,H,W]` in `[0,1]`; masks conventionally `uint8 [N,H,W]`, background 0. Validation accepts floating types generally and integer labels generally; it does not enforce those exact dtypes or nonnegative labels everywhere.
- Pixel `(r,c)` maps to local `(x,y,z)=(c*spacing_rc[1], r*spacing_rc[0], 0)`. Columns are lateral, rows are depth, normal is elevational. Pixel `(0,0)` means its **centre**.
- Poses: `float64 [N,4,4]`, `T_world_from_frame`; transform columns are lateral, depth, and normal axes, translation is the world location of pixel `(0,0)`. Dataset adapters must convert source calibration/chains and record `tracked | simulated | estimated | unknown`.
- Arrays: volume `[D,H,W] = [z,y,x]`, continuous index `(i,j,k)=(x,y,z)`. `world = origin_xyz + direction @ (ijk * spacing_xyz)`; origin is voxel-centre zero. Direction columns are physical lattice axes. Spacing metadata is **xyz**, not array order.
- Model volumes `[B,C,D,H,W]`, frames `[B,C,H,W]` with C=1; point tensors `[...,3]` in xyz world mm. There are no project models yet, but these are the documented future contracts.
- Torch sampling uses `grid_sample(..., align_corners=True)` with xyz indexing W/H/D. Crop shifts poses to preserve pixel centres; resize adjusts spacing and half-pixel pose offsets to preserve outer edges (`align_corners=False` image resizing).
- Pose-refinement twist `[v,w]` has six components; update is `exp(xi) @ T`, a left-multiplied world-frame perturbation.
- Labels use nearest-neighbour resampling. Linear sampling of integer arrays is already forced to nearest in NumPy helpers.
- NumPy/SciPy and torch sampling **differ near grid boundaries**: SciPy constant fill returns zero immediately outside centre bounds; torch zero padding blends interior values with zeros. Interior agreement is tested; boundary agreement is not established.

### Existing data functionality

`to_float01` supports dtype/minmax/percentile/none conversion, optional per-frame normalization, rejects non-finite input, and outputs float32. `crop_sweep` updates translations; `resize_sweep` uses SciPy zoom and updates spacing/pose; labels use nearest. No augmentations, caching, image/volume file readers, or dataset manifests exist.

`generate_synthetic_case` creates generic labels `{1: organ, 2: vessel, 3: cyst}` and a view-independent echogenicity volume; slices at known linear/fan/rotational poses; applies directional interfaces, depth attenuation, anisotropic blur, speckle-like multiplicative noise, additive noise, optional sector mask. Synthetic metadata is set on the sweep. References must remain outside reconstruction fitting. The labels are mutually exclusive; “organ tissue == 1” differs from “whole organ including vessels/cyst >= 1”. The binary baseline/evaluator must choose explicitly.

Default Python generator: volume `(80,80,80)`, 1 mm spacing, frames `(64,80)`, two 32-frame linear sweeps. Default Hydra `data=synthetic` specifies **five subjects with 80 frames each** (32 + 32 + 16 fan); that adapter is missing. Tiny fixture: 24 frames `(40,48)`, reference `(40,48,48)`, 1.6 mm spacing. Do not confuse generator defaults, test fixtures, and YAML dataset defaults.

### Configuration and intended workflows

`configs/config.yaml` defaults to paths/default, data/synthetic, recon/compounding, seg/threshold, eval/default, viz/default, trainer/cpu, logging/tensorboard. Important global fields: seed 0; deterministic true; split test; fractions `[0.7,0.15,0.15]`; split seed 0; withheld fraction 0.1; device auto. Hydra does not change cwd; run directories are under `${paths.output_root}/${experiment_name}/...`.

- `trainer=cpu`: external `lightning.pytorch.Trainer`, CPU, one device, one epoch, deterministic.
- `trainer=smoke`: max two steps, two train batches, one validation batch.
- `trainer=gpu`: one GPU, fp32, 50 epochs. No model training has been connected.
- `logging=tensorboard`: external Lightning logger, save directory from Hydra runtime output directory.
- `recon=compounding`: intended `nearest | distance_weighted | gaussian`, radius 1.5 mm, spacing 1 mm, margin 2 mm, hole-fill radius 2 voxels. Class absent.
- `seg=threshold`: intended Otsu, smoothing sigma 1 voxel, minimum component 200, largest component. Class absent.
- Evaluation and visualization YAMLs only describe desired options; no consuming pipeline exists.
- `experiment/` is empty. Use `+experiment=...` when adding this absent defaults group; comments showing `experiment=...` currently fail.

**Intended, not operational:** choose dataset/subjects → withhold frames **before fit** → fit reconstructor using only remaining sweep → segment reconstructed volume → render input/withheld planes → evaluate against independent references where available → export volumes, meshes, reports, manifest and screenshots. Training was planned on reconstructed training-subject volumes paired with aligned labels; oracle synthetic intensity-volume training must be separately labelled. Test-only reuse of a tiny case for a two-step training smoke would not be an admissible benchmark split.

## E. Implementation Status

“Complete” below applies only to the explicitly bounded foundation component, not to the capstone deliverable. Evidence IDs refer to G.

| Component | Status | Files / current functionality | Verification evidence | Remaining work |
| --- | --- | --- | --- | --- |
| Data containers / coordinates | complete | `data/types.py`, `docs/conventions.md`; sweep/volume/grid and validation | G2/G8; 8 type tests | Stronger edge validation and full-grid result checks remain debt. |
| NumPy spatial transforms | complete | `geometry/transforms.py`; rigid ops, points, plane resampling, bounds | G2; geometry tests | Source-specific calibration and registration still missing. |
| Torch spatial/pose helpers | complete | `geometry/torch_sampling.py`; differentiable sampling, SO(3)/SE(3) | G2/G8; finite zero-pose gradients | Decide/test boundary policy, single-voxel dimensions and dtype/device cases. |
| Preprocessing | partial | `data/preprocess.py`; normalization/crop/resize | G2 | Denoising/augmentation/real-data calibration and provenance pipeline. |
| Synthetic phantom generator | complete | `data/synthetic.py`; deterministic software fixtures | G2/G8 | Not physical/anatomical validation; no persisted dataset adapter. |
| Dataset abstraction / subject split | partial | `data/datasets/base.py` only | G8 sample split; source review | Concrete adapters, manifests, cache/split persistence, comprehensive split tests. |
| Hydra synthetic dataset | missing | YAML points to absent `datasets/synthetic.py` | G5 | Implement adapter accepting nested phantom/frames/sweeps dictionaries. |
| Ultra-NeRF data adapter | missing | `configs/data/ultra_nerf.yaml` only | G5/G7 | Actual liver/spine distinction, format/spacing manifest, bad-array policy, licensing. |
| LiverUSRecon access/adapter | blocked | YAML only; patient data absent; no pose model | G5/G7; historical research | Obtain access separately; resolve sparse unposed interface and C3 compliance. |
| Sweep/volume file I/O | missing | No `data/io.py` | Tree/source inspection | NPZ/JSON, NIfTI/sidecar, image stack export/load, geometry round trips. |
| Reconstruction interface | partial | `recon/base.py`; rendering and timing wrapper | G8 imports; G9 contract defect | Implement concrete methods; strengthen physical-grid checks. |
| Conventional reconstruction baseline | missing | `recon/compounding.py` absent | G5, BASELINE result | First core implementation task; splatting/coverage/hole filling/tests. |
| UltraGauss / ImplicitVol / Ultra-NeRF | missing | No method files/configs | Source tree; research only | License/geometry/fidelity decisions and incremental implementations. |
| Segmentation interface | partial | `seg/base.py`; prompt/result/timing contracts | G8 imports; G9 defect | Grid/prompt validation and concrete segmenters. |
| Threshold baseline | missing | `seg/threshold.py` absent | G5 | Otsu/morphology baseline and defined binary label semantics. |
| DynUNet / project Lightning training | missing | `training/` empty, `seg/dynunet.py` absent | G1/G11 verify dependencies only | Module/data module, losses, patching, checkpoint roundtrip, train CLI. |
| MedSAM2 / official nnU-Net | missing | Optional dependency or scratch assets only | G1/F inventory | Separate validated integrations, devices/licensing/prompts, real labels. |
| Evaluation containers | complete | `eval/types.py`; undefined metric representation, JSON | G8 | Consumers must validate values/provenance; containers do not compute metrics. |
| Metrics / evaluation protocols | missing | No metrics/protocols/report/resample modules | Source tree, BASELINE | Dice, ASSD/HD95, SSIM/PSNR, withholding, aggregation, registration policy. |
| Pipeline / benchmarks / CLIs | missing | Declared scripts, no modules/pipeline | G6: seven failures | Orchestration, actionable errors, artifact manifests, experiment configs. |
| SonoVision visualization / export | missing | `viz/`, `scripts/` empty | G10 only tests dependencies | Scene conversion, overlays, slicing/toggles, compare/export, disclaimer. |
| Tests | partial | Three unit files, 22 tests; no integration tests | G2 | All model/data/config/CLI/metrics/checkpoint/e2e coverage missing. |
| CI / quality tooling | partial | Workflow, hooks, Makefile exist | G3/G4/G12/G13 fail quality checks | Fix data-package exclusion, 22 total lint findings, seven unformatted files and typing; align versions. |
| Documentation / reproducibility | partial | Conventions + disclaimer + data-layout stub | Source review | Architecture/method/data/assumption docs, full README, tested lock and experiment records. |

## F. Environment and Dependencies

### Host and Python

Observed system: Linux `6.8.0-48-generic`, x86_64, glibc 2.39. `/usr/bin/python3` and `.venv/bin/python` are Python **3.12.3**. Bare `python` and `uv` are not on PATH. Always invoke `.venv/bin/python` or activate `.venv`; Makefile defaults to `PY=python`, so use `make PY=.venv/bin/python ...` when not activated.

Existing `.venv` is an editable install of SonoVision 0.1.0. Project Python constraint is `>=3.11,<3.13`. No package installation or upgrade was performed during this audit. `pip check` reports no broken requirements.

| Package | Observed version / state |
| --- | --- |
| torch / torchvision | `2.14.1+cu126` / `0.29.1+cu126`, import successfully |
| lightning / pytorch-lightning | both `2.6.6`, imports succeed |
| torchmetrics | `1.9.0` |
| hydra-core / omegaconf | `1.3.8` / `2.3.1` |
| NumPy / SciPy | `2.5.4` / `1.18.1` |
| SimpleITK / nibabel / scikit-image | `2.5.7` / `5.4.2` / `0.26.0` |
| MONAI | `1.6.1`, import succeeds |
| PyVista / VTK | `0.49.2` / `9.7.2`, EGL offscreen dependency smoke succeeds |
| h5py / einops | `3.16.0` / `0.8.2`, installed; not declared core dependencies |
| tensorboard | `2.21.0` |
| pytest / Ruff / mypy / pre-commit | `9.2.0` / `0.17.4` / `2.4.1` / `4.7.0` |
| nnunetv2 | **not installed in project `.venv`**; separate scratch environment exists |
| SAM2 / MedSAM2 integration | `find_spec("sam2")` is None; not installed/connected by project; local clones/weights are not an integration |

**Ruff coverage bug:** `extend-exclude = ["third_party", "data", "outputs"]` matches `src/sonovision/data/`, so normal lint/format commands skip six source files. Explicit-path checks reveal 14 additional source lint findings and three additional unformatted source files (G13). Anchor the actual data-directory exclusion without excluding package code.

Core requirements are version ranges, not a reproducible environment lock. Optional extras: `viz`, `monai`, `nnunet`, `dev`, `all`. CI preinstalls CPU torch then installs `.[dev,viz,monai]`. Pre-commit pins Ruff hook revision `v0.9.0`, while this environment has Ruff 0.17.4 and `pyproject.toml` permits ≥0.6; align before relying on identical local/hook/CI output. Config YAMLs live outside the package; `package-data` lists only `py.typed`, so installed-wheel config discovery needs explicit design/testing.

### GPU/CUDA

`torch.cuda.is_available()` is true, device count seven, CUDA build **12.6**; NVIDIA driver **565.57.01**. Hardware: four RTX 2070 8 GiB, two RTX 2060 SUPER 8 GiB (compute capability 7.5), one RTX 3080 10 GiB (8.6). Torch reported the 3080 as index 0 while `nvidia-smi` listed it as index 3: do not hardcode a GPU index from an old log. Visibility/enumeration can differ.

No model training or CUDA tensor experiment was run in this audit. CPU checks used `CUDA_VISIBLE_DEVICES=''`. The tiny EGL visualization dependency smoke can use the display driver's renderer; it is not a CPU-rendering or model-GPU-performance benchmark. No `DISPLAY` was set. Turing cards require careful fp16/fp32 selection; do not assume bf16 behavior from Ampere/H100 examples. Historical research recommends retaining explicit cu126 wheels until compatibility is rechecked.

### Paths and environment variables

| Variable / path | Behavior and observed state |
| --- | --- |
| `SONOVISION_DATA_ROOT` | Unset; defaults to `${hydra:runtime.cwd}/data` = repository `data/`, which contains README only. |
| Actual downloaded data | `/home/edwin/capstone/data/raw/ultra_nerf` (outside repository). Set `SONOVISION_DATA_ROOT=/home/edwin/capstone/data` when eventually using that adapter. This alone does not make it functional. |
| `SONOVISION_WEIGHTS_DIR` | Unset; default repository `weights/`, absent. |
| `SONOVISION_OUTPUT_ROOT` | Unset; default repository `outputs/`. No audited end-to-end runs/checkpoints there. |
| `SONOVISION_OFFSCREEN`, `PYVISTA_OFF_SCREEN`, `MPLBACKEND` | Audit explicitly set `true`, `true`, `Agg` for headless checks; these settings do not prove caller environment had them set. |
| `SONOVISION_LOG_LEVEL` | Supported by logging helper; defaults INFO. |
| `CUDA_VISIBLE_DEVICES` | Originally unset; explicitly empty for CPU verification. |
| `nnUNet_raw`, `nnUNet_preprocessed`, `nnUNet_results` | Unset in project environment. Scratch experiments use separate paths/environments. |
| `PYTHONHASHSEED`, `CUBLAS_WORKSPACE_CONFIG` | Set by seeding helper when invoked. Setting PYTHONHASHSEED after interpreter startup does not retroactively control hash randomization. |

No `.env`, credentials, token values, account configuration, or patient contents are included here. Do not print broad environment dumps.

### Data actually present

Observed downloaded tree: **306 files, 1,675,638,039 bytes** at inspection. It contains nine `spine_phantom` sweep folders, 11 compounded `.imf` volumes, one large `.imf` file, and videos. It is not a full liver benchmark.

| Sweep | Frames in `images.npy` / `poses.npy` |
| --- | --- |
| left1 / left1_1 / left2 | 152 / 153 / 151 |
| left3 / left3_2 | 152 / 148 |
| right1 / right1_1 | 146 / 150 |
| right3 / right3_2 | 148 / 141 |

Each image array is float32 `[N,1300,164]`; poses float32 `[N,4,4]`. All pose arrays loaded without pickle, have exact homogeneous last rows, Gram-matrix maximum error about `2.4e-7`, and determinants near +1. **Rigidity does not establish physical pixel spacing, source origin, calibration, or correct cross-sweep registration.**

All nine image arrays have non-finite entries. Several also contain extreme finite outliers (up to roughly `5e33`), so replacing NaNs alone and then minmax-normalizing is not defensible. There are only **273 PNGs versus 1,341 array frames**; downloads are incomplete. Existing `to_float01` rejects these arrays. Prefer validated clean source images with a manifest and fail explicitly on incomplete or corrupt data; do not silently impute a medical benchmark. No liver labels, CT reference, or LiverUSRecon patient dataset was found in the project/downloaded tree.

Two additional **simulated liver examples** exist in `SCRATCH/repos/ultra-nerf-official/data/synthetic_testing/{l2,r2}`: each has `images.npy uint8 [200,512,256]` and `poses.npy float32 [200,4,4]`, headers independently checked. These examples are not under the configured data root and have no verified independent label volume here. They do not establish that all seven/1,400 claimed liver frames are available or that healthy-human constraints are met.

The `.imf` files are ImFusion containers, not NIfTI references ready for current loaders. No `.imf` reader exists in the project. Research decoded some container metadata, but conversion/physical geometry has not been integrated or independently validated here.

### External repositories and checkpoints

These exist under temporary `SCRATCH`; they can disappear. Do not treat them as versioned project dependencies. Local clone HEAD/remote existence was independently checked:

| `SCRATCH/repos/` folder | Remote / HEAD | Observed license-file situation |
| --- | --- | --- |
| `ultra-nerf-official` | `magdalena-wysocki/ultra-nerf`, `4271e03` | LICENSE present; historical report calls code MIT. Data terms separate. |
| `UltraNeRF-Studio` | `mfazampour/UltraNeRF-Studio`, `ec78eac` | LICENSE present; historical report calls code MIT. |
| `implicitvol` | `pakheiyeung/ImplicitVol`, `996f6ea` | No license file found. |
| `planeinvol` | `pakheiyeung/PlaneInVol`, `d78ac77` | No license file found. |
| `MedSAM2` | `bowang-lab/MedSAM2`, `332f30d` | LICENSE present; historical report distinguishes Apache code and model-card terms. |
| `nnUNet` | `MIC-DKFZ/nnUNet`, `ed74c23` | LICENSE present; use official pinned package for any future integration. |
| `LiverUSRecon` | `diagnostics4u/diagnostics4u.github.io`, `34d9cb9` | AGPL and CC-BY-NC-ND license files present. Obtain appropriate interpretation before combining/distributing assets. |

No project `weights/`, `checkpoints/`, or `.ckpt` files exist. Independently observed scratch files include:

- `SCRATCH/research/medsam2/ckpt/MedSAM2_latest.pt`: 156,040,129 bytes.
- `SCRATCH/research/LiverUSRecon/downloads/s3/seg_model_epoch_100.pkl`: 422,387,007 bytes; `parametric_model_epoch_100.pkl`: 641,953,203 bytes; `VT.txt`: 253,759,986 bytes, plus other shape-prior assets reported by the archived research.
- `SCRATCH/research/nnunet/exp/model_V0/fold_0/checkpoint_best.pth`: 249,692,095 bytes; a final checkpoint also exists. These are scratch synthetic experiments, not trained SonoVision models.
- `SCRATCH/repos/ultra-nerf-official/logs/synthetic_200k/model_200000.npy`: 530,986 bytes, bundled upstream model asset.

This audit inspected existence/size, not model correctness or loadability, and did not unpickle these checkpoints. Revalidate provenance and use safe loading before reuse.

Useful research directories: `SCRATCH/research/{ultra-nerf,ultra-nerf-dataset,implicitvol,ultragauss,medsam2,nnunet,LiverUSRecon,baselines-eval-datasets,deps}`. Dependency `.in` inputs and CPU/cu126 lock candidates are under `research/deps/pins/`; they are **not committed or independently installed by this audit**.

Supporting agent IDs under `SESSION/subagents/workflows/`:

| Workflow | Role → agent filename stem |
| --- | --- |
| `wf_19d31322-1c2` | compounding → `agent-a91bbbd16f48dd06e`; evaluation → `agent-a515319d07acd9750`; segmentation → `agent-a246c041efcc1a42d`; visualization → `agent-a18025de83d5fbbea`; I/O → `agent-abc93137faf96eec9`; integration → `agent-a5c537e7863466758` |
| `wf_ba0f5122-f43` | Ultra-NeRF method → `agent-a029e284653d7bb88`; dataset → `agent-a456bdb7cada03b7a`; ImplicitVol → `agent-a7ca0b1efb07a93c8`; UltraGauss → `agent-a2a78dfb0faaa5263`; MedSAM2 → `agent-a258eb4d1594c699a`; nnU-Net → `agent-a016e16d8e162359f`; LiverUSRecon → `agent-a89de7cb310b17a6a`; compatibility → `agent-a079c04d7e49a6b9e`; baseline/evaluation → `agent-ac20ec8a4863f92fe` |

## G. Test and Execution Results

### Independent audit checks

Working directory for repository commands: `/home/edwin/capstone/sonovision`. Temporary scripts, extraction files, and logs are in `/tmp/sonovision-audit/`; these are optional evidence, not dependencies of the project or this handoff. No expensive training/downloads were performed.

For checks run by `run_checks.py`, environment was explicitly `PYTHONDONTWRITEBYTECODE=1`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `MPLBACKEND=Agg`, `PYVISTA_OFF_SCREEN=true`, `SONOVISION_OFFSCREEN=true`; all except the initial environment probe also used `CUDA_VISIBLE_DEVICES=''`. Caches/output from new checks were directed outside the repository or disabled.

| ID | Exact command / probe invocation | Outcome |
| --- | --- | --- |
| G0 | `python` for the first JSONL parser attempt | Failed: `/bin/bash: python: command not found` (127). Replaced with `python3`; not a project import failure. |
| G1 | `.venv/bin/python /tmp/sonovision-audit/environment_probe.py`; `.venv/bin/python -m pip check` | Python/package imports and GPU availability as F; pip exits 0, “No broken requirements found.” Package absence is caught/reported by probe; probe exit 0 does not mean nnU-Net is installed. |
| G2 | `.venv/bin/python -m pytest -p no:cacheprovider -m 'not gpu and not slow and not external' -q` | **Exit 0, 22 passed in 1.30 s. No failed, skipped, or deselected tests reported.** This exhausts current tests, not desired future tests. |
| G3 | `.venv/bin/ruff check --no-cache src tests`; `.venv/bin/ruff format --check --no-cache src tests` | Both exit 1: eight lint findings; four test files need formatting, 14 already formatted. No diagnostics from the checked source subset; `src/sonovision/data/` was accidentally excluded (G13). |
| G4 | `.venv/bin/mypy --cache-dir /tmp/sonovision-audit/mypy-cache` | Exit 1, four errors in two files; 20 source files checked. |
| G5a | `.venv/bin/python /tmp/sonovision-audit/config_probe.py` | Initial probe conflated composition with runtime resolution: plain Compose API then resolve gave `HydraConfig was not set`. Caught exceptions, script exits 0. This does not show YAML composition failure. |
| G5b | `.venv/bin/python /tmp/sonovision-audit/config_verified.py` | Initial attempt changed runtime after setting HydraConfig and hit `ReadonlyConfigError`; corrected temp probe sets output directory first. Final run composes/resolves default, synthetic_tiny+smoke, ultra_nerf, liverusrecon, and gpu trainer. All data/recon/seg instantiations fail with missing target errors. `+experiment=synthetic_smoke` and `+experiment=synthetic_baseline` fail `MissingConfigException`. Exceptions caught by probe; exit 0 means diagnostics ran. |
| G6 | `.venv/bin/python /tmp/sonovision-audit/entrypoints_probe.py` | Invokes every installed `sonovision-* --help` below: each child exits 1, missing `sonovision.cli.<module>`. Probe exit 0 only means checks completed. |
| G7 | `.venv/bin/python /tmp/sonovision-audit/data_probe.py`; additional `.venv/bin/python - <<'PY'` NumPy header/finite scans | `np.load(..., mmap_mode='r', allow_pickle=False)` works for 18 downloaded arrays and four cloned liver arrays; data details in F. Finite scan checks all nine image arrays and finds non-finite entries/outliers. These are data inspections, not successful dataset loads into SonoVision. |
| G8 | `.venv/bin/python /tmp/sonovision-audit/foundation_probe.py` | Imports 20 existing modules; tiny phantom shapes/classes/finiteness correct; sample subject split pairwise disjoint; MetricReport save/load equality; SO(3)/SE(3) backward at zero yields finite gradients. Boundary comparison: NumPy `[0,1,0]`, torch `[0.75,1,0.75]` at x `[-0.25,0,2.25]` for an all-one 3³ grid. |
| G9 | `.venv/bin/python /tmp/sonovision-audit/contract_probe.py` | Deliberately malformed audit-only subclasses return same-shaped grid at origin `(100,100,100)`, spacing `(2,2,2)` instead of origin zero/spacing one. Both public wrappers accept it. Demonstrates a real validation gap. Stubs exist only in temp script. |
| G10 | `.venv/bin/python /tmp/sonovision-audit/viz_probe.py` | Small PyVista sphere screenshot: file exists, `(96,96,3)`, nonuniform pixels, `vtkEGLRenderWindow`. Warns about absent X connection before EGL succeeds. Tests installed dependency only; no SonoVision visualization code. |
| G11 | `.venv/bin/python /tmp/sonovision-audit/hydra_smoke.py` | Constructs external Lightning CPU Trainer from `data=synthetic_tiny, trainer=smoke` config, two max steps. No model fit, checkpoint, or segmentation inference. |
| G12 | `gh repo view EdwinChacko75/sonovision --json nameWithOwner,visibility,url,defaultBranchRef`; `gh run list --repo EdwinChacko75/sonovision --limit 3 --json status,conclusion,headSha,workflowName,url`; `gh run view 42527411743 --repo EdwinChacko75/sonovision --json jobs`; `gh run view 42527411743 --repo EdwinChacko75/sonovision --log-failed` | Remote PRIVATE, default main. CI at audited SHA failed Ruff with same eight errors. Python 3.11/3.12 test jobs success; format/mypy steps skipped after lint failure. Read-only queries; no workflow rerun or push. |
| G13 | `.venv/bin/ruff check --show-files src tests`; `.venv/bin/python /tmp/sonovision-audit/quality_coverage.py`; `.venv/bin/ruff check --no-cache --output-format concise src tests src/sonovision/data/*.py src/sonovision/data/datasets/*.py`; `.venv/bin/ruff format --check --no-cache src tests src/sonovision/data/*.py src/sonovision/data/datasets/*.py` | Normal scope has 18 files and skips six data-package source files. Explicit source-file arguments bypass that exclusion: **22 total lint findings (14 additional), seven unformatted files (three additional), 17 already formatted.** Both expanded checks fail. |

Exact G6 child commands (all failed; `ModuleNotFoundError`):

```bash
.venv/bin/sonovision-reconstruct --help
.venv/bin/sonovision-segment --help
.venv/bin/sonovision-evaluate --help
.venv/bin/sonovision-train --help
.venv/bin/sonovision-benchmark --help
.venv/bin/sonovision-viewer --help
.venv/bin/sonovision-synth --help
```

Primary read-only audit commands also included `git status --short --branch`, `git status --porcelain=v1 --untracked-files=all`, `git remote -v`, `git log -8 --oneline`, `git show --stat HEAD`, `git rev-parse HEAD origin/main`, `git diff --stat`, `rg --files --hidden` with `.git/.venv/cache exclusions`, `cat` of all tracked Python/YAML/tooling/docs files, and targeted `find`/Python inventories of datasets/checkpoints/scratch clones. No applicable `AGENTS.md` was found in the project or ancestor paths checked. No branch/reset/discard/stash/commit/push action was performed.

PDF extraction commands actually run:

```bash
pdftotext -layout '/home/edwin/capstone/docs/Deaf_AI_&_SonoVision_Proposal.pdf' /tmp/sonovision-audit/proposal.txt
pdftotext -layout '/home/edwin/capstone/docs/Project K - DeafAI - Sonovision.pdf' /tmp/sonovision-audit/client.txt
```

Both succeeded (174 and 170 extracted text lines). Hardware command: `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader`, successful. System/project interpreter checks: `python3 --version` and `.venv/bin/python --version`, both 3.12.3.

### Exact outstanding quality failures

Normal CI command scope reports eight findings, but this is incomplete because of the Ruff exclusion bug. Expanded G13 scope reports **22 total**:

- Ruff E501: `tests/conftest.py:23`; `tests/unit/test_geometry.py:91`; `tests/unit/test_synthetic.py:8,24,39`; `tests/unit/test_types.py:91,98`.
- Ruff B017: `tests/unit/test_geometry.py:149`, blind `pytest.raises(Exception)`; narrow to the intended validation exception.
- Format check: `tests/conftest.py` and all three unit test files.
- Additional source lint: `data/datasets/base.py:87,88` RUF046 redundant integer casts; `data/preprocess.py:21,97,101` E501; `data/synthetic.py:26` F401 unused `binary_dilation`, `:202` RUF059 unused `h`, `:164,259,292,322` E501; `data/types.py:95` B905 missing explicit `zip(strict=...)`, `:209,343` E501.
- Expanded formatting also flags `data/preprocess.py`, `data/synthetic.py`, and `data/types.py`: seven total files.
- Mypy: `data/types.py:140` variable-length tuple passed to fixed-length `spacing_xyz`; `data/synthetic.py:152` scalar loop name reused for an ndarray; `synthetic.py:272,274` float64 noise/products assigned to float32-inferred variable. Last two are typing/dtype-flow issues, not an observed non-finite runtime failure. Preserve final float32 output and avoid weakening checks indiscriminately.

Actual CI: [run 42527411743](https://github.com/EdwinChacko75/sonovision/actions/runs/42527411743). No claim of a green overall CI run is justified.

### Historical results versus independent results

Historical `IMPL:349`: 20 pass / 2 fail; `382`: 22 pass after expectation fixes. `496` already records the same remaining lint/mypy failures independently reproduced here. Historical dependency install and synthetic generation succeeded. Initial environment claims of three GPUs were superseded by explicit seven-GPU query and the current audit.

Scratch nnU-Net agent `agent-a016e16d8e162359f:407` records a synthetic one-epoch V0 run, a saved checkpoint, about 160 s wall time / 7.6 GB peak VRAM and low aggregate validation Dice. These are historical scratch experiments in a separate environment, not project tests, not useful trained anatomical models, and not rerun here. UltraGauss scratch microbenchmark diagnostics likewise do not establish correctness or paper performance.

**Last verified project workflow:** synthetic phantom generation → posed frames/masks → geometry/preprocessing/sampling checks. A metric-container JSON roundtrip was additionally audited. **There is no verified frames → reconstructed volume → segmentation → evaluation → viewer workflow**, historically or now.

Untested/unavailable: every concrete reconstruction/segmentation method; Lightning fitting through project code; checkpoint saving/loading through a project model; actual dataset adapters; reconstruction metrics and withheld-frame protocols; benchmark aggregation; all CLIs; SonoVision visualization/export; real-data registration/labels; full segmentation/reconstruction paper fidelity. No relevant tests were skipped: those tests do not exist. Fresh installation was not repeated, and research integrations/GPU workloads were deliberately not run during this recovery audit.

## H. Scientific and Technical Risks

1. **Registration is the central validity risk.** Rigid-looking source matrices alone do not define pixel spacing, probe geometry, coordinate origin, calibration chain, cross-sweep alignment, or motion compensation. Abdominal respiratory motion and probe deformation conflict with a static single-volume assumption. Record calibration and validation evidence, not just “poses available”.
2. **Linear/convex geometry cannot be mixed.** Canonical pixels currently lie on a Cartesian plane with depth along +y. LiverUSRecon uses a curvilinear source and lacks tracked plane poses in the archived description. Source images may be scan-converted. A sector mask is not a calibrated convex-probe ray model. Ultra-NeRF may also require unit conversion from project millimetres to its native field/rendering convention.
3. **Sparse images cannot uniquely determine arbitrary anatomy.** Three unposed partial views require anatomical priors and pose/shape inference, not ordinary dense compounding. Do not imply complete individualized anatomy in unobserved regions. Report coverage and extrapolation separately from interpolation.
4. **C3 requires pipeline enforcement.** A separated container/signature does not prevent evaluation-grid leakage, CT-derived initialization, use of frame masks during reconstruction, or reference-driven tuning. Default grids should derive from input sweep geometry, then resample references for evaluation. Mask-derived prompts need an explicit oracle label in reports. CT-derived priors need an approved protocol, not silent adoption from LiverUSRecon. The historical supervised segmentation plan also uses reference label volumes as training targets: whether real 3D label supervision is permitted under C3 must be resolved explicitly. Synthetic software-training fixtures do not authorize real CT supervision.
5. **Segmentation ground truth is unavailable for the current downloaded sweeps.** Generic phantom classes are not anatomical annotations. MedSAM2 pretrained weights do not validate liver ultrasound performance. A threshold mask is an intensity baseline, not expert anatomical segmentation. Evaluate single-organ and multiclass outputs with consistent class definitions.
6. **Subject/data leakage:** overlapping sweeps and neighboring frames are not independent subjects. Keep all related sweeps from one anatomy together. Two simulated upstream liver sweep folders may belong to the same synthetic organ; do not count them as two independent subjects without evidence. Fit/prompt/tune only on the allowed split; remove held-out frames before optimization. Held-out pose refinement against their pixels is not blind evaluation.
7. **Metric conventions affect conclusions.** SSIM/PSNR require explicit range/window/ROI. The plan's pooled HD95 differs from MONAI's directed-percentile convention; ASSD weighting is also library-dependent. Surface distances require array-order spacing and physical registration. CT and ultrasound intensity SSIM/PSNR are not meaningful by default; evaluate morphology or registered labels instead. Undefined metrics must retain reasons and denominator counts. Infinite PSNR policy needs documenting rather than silently averaging infinity.
8. **Coverage and empty-mask bias:** background-heavy volumes, synthetic regions outside the organ, holes filled from neighbors, absent classes, and nonoverlapping references can inflate scores. A coverage bounding box is not the same as a voxel mask for SSIM. Define the exact support and avoid threshold-tuning on evaluation references. Smooth across-slice predictions alone do not demonstrate anatomical accuracy.
9. **Research fidelity:** matching a network name/forward shape is insufficient. UltraGauss needs correct plane intersections and aggregation, Ultra-NeRF its acoustic model, ImplicitVol its pose/optimization assumptions; MedSAM2 and nnU-Net have preprocessing/training/inference protocols. Baselines/adaptations should retain truthful `IntegrationStatus` and list deviations. Do not report scratch speed as paper reproduction.
10. **Licensing/access:** public downloadability does not establish academic permission or redistribution rights. MIT project code does not relicense external code/data/weights. ImplicitVol/PlaneInVol lack local license files; LiverUSRecon has AGPL/noncommercial-no-derivatives assets; MedSAM2 model-card terms need review. Patient access/NDA/healthy-only criteria must be established separately. No access request or external message was sent by this audit.
11. **Compute/reproducibility:** per-subject INR/Gaussian optimization may take hours, conflicting with a minutes-per-subject objective; report quality/time curves. 8–10 GiB GPUs constrain patch sizes and SAM2 memory. Official large-scale MedSAM2 training is not feasible unchanged. Pin tested dependencies; broad torch resolution can select a different runtime. Existing import success is not evidence all model kernels work.
12. **Physical export fidelity:** rotated direction matrices, half-voxel origins, xyz/zyx ordering, VTK point-data flattening, NIfTI conventions and surface smoothing can move anatomy. Validate physical points and volume/mesh bounds after every serialization boundary. The wrappers' currently incomplete grid checks make this especially important.

## I. Bugs, Technical Debt, and Blockers

### Observed defects / broken promises

- **Seven installed entry points fail** because modules are absent. Reinstalling the editable package will not create missing code.
- **All data/recon/seg Hydra targets are missing.** Successful YAML composition is not an executable pipeline.
- **CI quality gate is red and incomplete:** ordinary CI reports eight lint findings/four unformatted tests; Ruff accidentally excludes `src/sonovision/data`, hiding another 14 lint findings/three unformatted source files. Expanded total is 22 lint findings/seven unformatted files, plus four mypy errors. No fix was applied by this audit.
- **Physical-grid validation bug:** `Reconstructor.fit` and `Segmenter.segment` compare shape only. Same-shaped results with incorrect spacing/origin/direction are silently accepted (G9). Add metadata equality with appropriate numerical tolerances.
- **Default real-data path does not point to downloaded files.** Environment override is supported; ensure future CLI/docs surface this clearly. Do not move/delete existing data to make defaults look valid.
- **Corrupt/incomplete downloaded arrays/images:** all spine arrays non-finite; only 273/1,341 PNGs. There is no adapter policy or complete manifest.
- **Experiment comments are misleading:** no experiment YAML exists; adding an experiment requires the `+` group syntax unless defaults are changed.
- **Documentation promised but absent:** README placeholder, missing design/research/dataset/assumption docs; LICENSE/data README link to nonexistent docs.

### Debt / behavior requiring design, not proved application failures

- NumPy/torch outside-grid boundary semantics differ (G8); documented convention currently lacks a unified support policy.
- The marker description says GPU tests are skipped automatically without CUDA, but `conftest.py` has no such hook. There are currently no GPU-marked tests; future tests need explicit `skipif` or a collection policy.
- Package metadata does not ship external `configs/`; no wheel/installed-CLI config discovery test. No lock committed; pre-commit/CI/local Ruff drift.
- Validation accepts more than documented types: float64 frames/intensity values outside `[0,1]` in `Volume`, negative integer labels, and some tuple/int coercions. Not all metadata is recursively JSON-safe. Prioritize cases that threaten scientific correctness.
- `subject_level_split` final assertion checks a triple intersection, not all pairwise intersections; current unique shuffled slicing is disjoint, so this is a weak safeguard, **not an observed leakage bug**. Test explicit zero fractions and small cohorts before changing documented behavior.
- `Reconstructor.fit` times `_fit` after grid construction; future end-to-end timers must include preprocessing/exports separately. `summary` filtering does not guarantee nested extras serialize safely.
- Seed helper sets hash seed at runtime and uses deterministic warnings rather than strict errors. Document reproducibility scope and stochastic operators.
- Planned `seg.train` keys must be excluded before instantiating a segmenter whose constructor does not accept them; design inference/training config separation deliberately.
- Planned scene mesh plane corners and point-centre grids need consistent half-pixel treatment. Planned duplicate NIfTI exporters should share one tested implementation where practical.

### Intentional simplifications / future research objectives

The phantom is deliberately generic; abstract `_fit`/`_segment` are not defective stubs masquerading as algorithms. A conventional splatting baseline, binary Otsu segmenter and adapted DynUNet are appropriate initial baselines if honestly labelled. They do not fulfill faithful research integration, expert segmentation, or full abdominal anatomical validation. Missing patient data/pose calibration is an external/scientific blocker; training more synthetic examples cannot resolve it.

## J. Prioritized Implementation Roadmap

New paths below are **proposed files, not existing files**. Preserve foundation APIs unless a measured defect requires a small compatible correction. All acceptance criteria are prospective; none should be recorded as achieved until run.

| Priority / task | Files and dependencies | Acceptance criteria | Recommended tests |
| --- | --- | --- | --- |
| **P0.1 Restore quality gate; fix physical-grid checks** | Existing tests, `pyproject.toml`, data-package files, `recon/base.py`, `seg/base.py` | Ruff checks include the data package; lint/format and mypy succeed; 22 current tests still pass; wrong origin/spacing/direction rejected without changing valid metadata behavior. | Add focused wrapper contract tests with equal shapes/different grids, plus valid rotated/anisotropic matching grids. Run G2–G4 and G13. Avoid hiding errors with blanket ignores. |
| **P0.2 Implement first reconstruction baseline** | New `recon/compounding.py`, `tests/unit/test_compounding.py`, existing config/interface/geometry | Hydra instantiate works; nearest/distance-weighted/Gaussian forward splatting; bounds-safe accumulators; normalization; explicit original coverage and hole-filled masks; finite float32 `[0,1]` volume with exact requested grid/provenance/timing. | Exact single-plane nearest reconstruction; all three modes on tiny fixture; out-of-grid handling; rotated anisotropic geometry; overlapping frames average correctly; holes/coverage; withheld-plane smoke. Historical proposed correlation >0.8 and MAE <0.12 on covered synthetic voxels are targets to measure, not established facts. |
| **P0.3 Add synthetic dataset + portable I/O** | New `data/datasets/synthetic.py`, `data/io.py`, tests; uses foundation only | Stable subject IDs/seeds; nested YAML args converted to dataclasses; `SweepCase` separates refs; dtype/geometry/provenance-preserving NPZ + NIfTI/JSON sidecar; no pickle required for normal data. | Adapter instantiate, deterministic seeds/cache policy, subject disjointness; intensity/labels roundtrips with rotated direction and anisotropic spacing; physical index/world checks; missing/corrupt file errors. |
| **P0.4 Define metrics and withholding protocol** | New `geometry/resample.py`, `eval/{metrics,protocols,report}.py`, tests | Dice/ASSD/HD95/SSIM/PSNR, undefined policies, time metrics and reports; one documented distance convention; withholding before fit; resample references in world space using label-nearest; aggregation includes defined/undefined counts. | Analytic masks/known physical displacement; empty/absent classes; identical/constant/small/non-finite images; anisotropic axes; split determinism and leave-at-least-one-frame-per-sweep; serialization. Resolve MONAI-vs-pooled HD95 conflict before writing an equivalence assertion. |
| **P0.5 Complete minimum executable synthetic pipeline** | New `seg/threshold.py`, `pipeline.py`, `utils/hydra.py`, `cli/*`, `configs/experiment/*`; depends P0.2–4 | Synthetic frames → reconstructed intensity → baseline labels → computed metrics → saved artifacts. Missing deps/data give actionable errors. CLI `--help` succeeds. `+experiment=synthetic_smoke` runs on CPU, reports synthetic/method/render/coverage provenance and disclaimer. | Constant Otsu input returns empty mask deliberately; class semantics whole organ vs tissue explicit; spy reconstructor receives only modelling inputs; outputs exist; no reference used for fit/grid. CLI/config integration and complete e2e <30–60 s with fixed tiny fixture. |
| **P1.1 Build educational viewer/export** | New `viz/{scene,viewer,compare,export}.py`, `scripts/demo_viewer.py`, tests; P0 outputs | Correct physical ImageData/meshes, rotate/zoom/slice, per-label visibility, original-frame comparison, disclaimer, VTI/NIfTI/STL/PNG + manifest. Keep reconstruction outputs separate from oracle demo references. | Point value at `(i,j,k)` matches source; rotated volume/mesh bounds; labels retain IDs; offscreen nonuniform screenshot; export/reload geometry. Only skip rendering on actual missing OpenGL context with reason. |
| **P1.2 Add Lightning DynUNet baseline** | New `training/{seg_module,seg_data}.py`, `seg/dynunet.py`, configs/tests; requires MONAI, P0 pipeline/I/O | Lightning module/data module, Dice+CE loss, validation logging, patch transforms, inference sliding window; safe checkpoint save/load; train on reconstructed training subjects. Status ADAPTED with explicit “not full nnU-Net” note. | Two-step CPU fit with finite loss; checkpoint reload and identical inference; valid shapes/classes; label/intensity grid validation; deterministic augmentation seed; train/val split enforcement. Oracle synthetic volumes only in explicitly tagged software smoke. |
| **P1.3 Resolve dataset/scientific protocol blockers** | Future adapters, `docs/{datasets,assumptions}.md`, manifests/configs | Verify liver data availability/licensing and pixel geometry; choose clean format for incomplete spine download; separate same-organ sweeps; establish valid reference registration. LiverUSRecon remains blocked until actual access and an appropriate unposed interface/protocol are agreed. | Tiny local format fixtures; incomplete/corrupt data rejected; known calibration landmark checks; manifest hashes/frame counts; no artificial identity poses; label availability controls metric definedness. |
| **P1.4 Integrate required research methods incrementally** | Future recon and seg method modules/configs plus `docs/research_methods.md`; depends P1.3 + baseline | Choose one method at a time. Pin authoritative code/weights and terms, document preprocessing/units/poses/rendering/optimization and deviations. Faithful only after numerical/reference validation; otherwise ADAPTED or UNIMPLEMENTED. Implement official nnU-Net and MedSAM2 separately from DynUNet baseline. | CPU forward/save-load where feasible; small marked GPU/external inference; analytic renderer tests; reference parity for fixed inputs; prompt/depth propagation; resource measurements on named hardware. No fabricated benchmark table. |
| **P1.5 Reproducible benchmarks + documentation** | Experiment YAMLs, benchmark CLI, README and missing design docs, dependency lock | Identical subjects/withheld planes/label support across methods, no CT intensity scoring by default, explicit processing/fit/inference times and uncertainty. Reproducible installation and CPU CI. | Experiment matrix compose; aggregate undefined counts; fresh environment/wheel config discovery; repeat seeded tiny run; all advertised commands exercised. |
| **P2.1 Pose refinement / advanced priors** | Future pose-estimation modules and configs; P1 protocol/method work | Document initialization, reference-free gauge/scale constraints, pose errors and coverage; unposed sparse-view mode needs a deliberately extended data interface. | Synthetic known-pose perturbations and rigid-gauge checks; held-out data never used to optimize evaluation poses; ablations versus known-pose baseline. |
| **P2.2 Broader validation and usability** | Profiling, viewer usability, optional alternative datasets/methods | Improve memory/performance, uncertainty/coverage display and educational evaluation after core validity. Alternative nonabdominal datasets require scope justification. | Memory/time budgets, mesh fidelity before/after smoothing, repeatability and approved user studies. Clinical text/M3 remains outside approved baseline scope. |

### First reconstruction implementation contract

The archived compounding assignment is concrete enough to start without more archaeology:

```python
CompoundingReconstructor(
    grid_spacing_xyz=(1, 1, 1), grid_margin_mm=2.0,
    method="distance_weighted", kernel_radius_mm=1.5,
    hole_fill_radius_vox=2, hole_fill_passes=1,
)
```

Use `frame_pixel_centers_world` → `grid.world_to_index` → bounds-checked, flattened accumulation (e.g. `np.bincount`). Nearest bins to one voxel; distance-weighted distributes within a physical-radius sphere with bounded inverse-distance denominator; Gaussian uses a declared sigma/truncation. Chunk frames/points to control peak memory. Return a `ReconstructionResult` with original pose provenance, a volume on the requested grid, and `extras` containing original weights/coverage, filled mask and fractions. Hole filling must not relabel filled voxels as originally observed data. Mark `IntegrationStatus.SIMPLIFIED`; do not call this a validated PLUS/IGSIO integration.

The threshold baseline should smooth → Otsu/fixed threshold → optional hole filling/component filtering/largest component, with constant-input behavior explicit. Its single foreground label cannot invent vessel/cyst classes. When computing whole-organ Dice on the phantom, remap reference labels deliberately rather than conflating `==1` with `>=1`.

## K. Immediate Next Steps

1. **Establish a green foundation preflight.** Read conventions and the two base interfaces. Fix the Ruff exclusion, all expanded lint/format/mypy failures and full-grid result validation in a small isolated change; run G2–G4/G13. Preserve existing synthetic/geometry behavior.
2. **Implement `CompoundingReconstructor` and its focused tests.** Match existing YAML and result contracts, including observed/filled coverage. Begin with exact single-plane nearest compounding, then add weighted kernels and controlled hole filling. This is the highest-priority missing core implementation.
3. **Implement `SyntheticSweepDataset` and data I/O.** Support both existing synthetic configs, preserve subject/ref separation and physical metadata, and add geometry roundtrips. This makes the baseline usable beyond direct fixture calls.
4. **Add threshold segmentation and the minimum valid evaluation protocol.** Decide binary organ definition, distance conventions, undefined metrics and withheld-frame handling before connecting report aggregation.
5. **Wire a small CPU pipeline/CLI/e2e experiment with saved artifacts, then viewer and Lightning training.** Do not broaden research methods until a saved synthetic run is reproducible and truthfully labelled.

**Exactly where Claude stopped:** the parent had committed/pushed the foundation and had just run mypy/lint/format checks (`IMPL:491→496`). It had not fixed the four type errors, eight test lint errors, or formatting. Its next recorded assistant response (`502`) was the usage-limit failure. Meanwhile five baseline module agents had only read files/probed libraries, and all failed before writing their assigned modules; integration never made a tool call. Research synthesis/verification also failed. There is no hidden finished pipeline to recover and no partially edited uncommitted algorithm to preserve from those tasks.

## L. Commands and Quick Start

### Current environment: verified usable commands

```bash
cd /home/edwin/capstone/sonovision
.venv/bin/python --version
.venv/bin/python -m pip check
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/python -m pytest -p no:cacheprovider -m 'not gpu and not slow and not external' -q
.venv/bin/ruff check --no-cache src tests
.venv/bin/ruff format --check --no-cache src tests
.venv/bin/mypy --cache-dir /tmp/sonovision-audit/mypy-cache
```

The test/pip commands succeed; the final three correctly reproduce the current failures, but their ordinary Ruff scope misses the data package. These **also-executed G13 commands** include it and expose all 22 lint findings/seven unformatted files:

```bash
.venv/bin/ruff check --show-files src tests
.venv/bin/ruff check --no-cache --output-format concise src tests src/sonovision/data/*.py src/sonovision/data/datasets/*.py
.venv/bin/ruff format --check --no-cache src tests src/sonovision/data/*.py src/sonovision/data/datasets/*.py
```

Activation (`source .venv/bin/activate`) is optional; explicit interpreter paths avoid the missing bare `python` alias. `make` targets were inspected, not separately exercised during the audit.

Verified direct synthetic generation API (same configuration executed in G8):

```python
from sonovision.data.synthetic import (
    PhantomConfig, FrameSimConfig, SweepSpec, generate_synthetic_case,
)
case = generate_synthetic_case(
    PhantomConfig(shape_zyx=(40, 48, 48), spacing_xyz=(1.6, 1.6, 1.6),
                  organ_radii_mm=(26, 17, 20)),
    [SweepSpec(n_frames=12, extent_mm=48),
     SweepSpec(n_frames=12, extent_mm=48, azimuth_deg=90)],
    FrameSimConfig(shape_hw=(40, 48), spacing_rc=(1.6, 1.6)), seed=7,
)
# case.sweep.images [24,40,48]; poses [24,4,4]; refs [40,48,48]
```

Verified Hydra/Lightning **configuration smoke only** (G11; this does not instantiate missing application targets):

```python
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate

with initialize_config_dir(version_base="1.3", config_dir="/home/edwin/capstone/sonovision/configs"):
    cfg = compose(config_name="config", overrides=["data=synthetic_tiny", "trainer=smoke"],
                  return_hydra_config=True)
    cfg.hydra.runtime.output_dir = "/tmp/sonovision-audit/hydra-output"
    HydraConfig.instance().set_config(cfg)
    trainer = instantiate(cfg.trainer, logger=False, enable_checkpointing=False,
                          default_root_dir="/tmp/sonovision-audit/lightning")
```

The need to supply runtime context applies to tests using Compose API; normal `@hydra.main` supplies it. Do not “fix” valid Hydra runtime interpolations merely because an incomplete test harness cannot resolve them.

### Installation commands and evidence boundaries

**Do not recreate the existing virtualenv merely to resume.** Installation was not rerun during this audit. Historical session `IMPL:144→177` successfully ran `python3.12 -m venv .venv`, pip/setuptools/wheel upgrade, and `pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cu126`; `239→244` ran an editable project install and imports/synthetic generation. Those historical commands produced the current functioning environment.

CI successfully executed these dependency installation commands for its test jobs (G12), from a fresh Python 3.11/3.12 environment:

```bash
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,viz,monai]"
```

**Suggested recreation, not independently rerun as a sequence:** use a new environment path, explicit known-working wheel versions and the existing constrained extras; record a lock after verification. CUDA variant example:

```bash
python3.12 -m venv /tmp/sonovision-new-venv
/tmp/sonovision-new-venv/bin/python -m pip install --upgrade pip setuptools wheel
/tmp/sonovision-new-venv/bin/python -m pip install \
  'torch==2.14.1+cu126' 'torchvision==0.29.1+cu126' \
  --index-url https://download.pytorch.org/whl/cu126
/tmp/sonovision-new-venv/bin/python -m pip install -e '.[dev,viz,monai]'
```

This new path has not been created by the audit. CPU installation uses the CPU index instead, as in CI. Project `.[all]` also requests nnU-Net, which is not needed for the first baseline and has not been installed into this `.venv`. System `uv` is absent. Scratch compatibility locks are candidates, not authoritative project releases.

### Training, inference, evaluation, visualization and experiments

**No working project commands exist yet for these operations.** Every declared CLI fails on import today (G6). The following are intended commands from the recovered design, **unverified and currently nonfunctional**; they require implementing the modules/configs in J. Do not cite them as successfully executed runs.

| Workflow | Intended command after implementation |
| --- | --- |
| Generate persisted synthetic data | `.venv/bin/sonovision-synth data=synthetic_tiny` |
| Reconstruction inference | `.venv/bin/sonovision-reconstruct data=synthetic_tiny recon=compounding device=cpu` |
| Reconstruction + segmentation | `.venv/bin/sonovision-segment data=synthetic_tiny recon=compounding seg=threshold device=cpu` |
| Full evaluation | `.venv/bin/sonovision-evaluate +experiment=synthetic_smoke device=cpu` |
| Lightning training | `.venv/bin/sonovision-train data=synthetic_tiny seg=dynunet_tiny trainer=smoke device=cpu` |
| Viewer | `.venv/bin/sonovision-viewer data=synthetic_tiny viz.off_screen=true` |
| Benchmark | `.venv/bin/sonovision-benchmark +experiment=synthetic_baseline device=cpu` |
| Hydra multirun | `.venv/bin/sonovision-evaluate -m +experiment=synthetic_smoke seed=0,1 device=cpu` |

`dynunet_tiny`, `synthetic_smoke` and `synthetic_baseline` configs do not exist. Training/checkpoint flags must be finalized when that workflow is written. The intended headless flag in YAML can resolve from an environment variable as a string; normalize boolean types in future viewer code. For future real-data runs, `export SONOVISION_DATA_ROOT=/home/edwin/capstone/data` is the intended path override, **not evidence of a functioning adapter or clean dataset**.

## M. Instructions for the Next AI Coding Agent

Read A, D, G, J and K first, then `docs/conventions.md`, `data/types.py`, `geometry/transforms.py`, `geometry/torch_sampling.py`, `recon/base.py`, `seg/base.py`, fixtures and current configs. Use this handoff to avoid redoing the transcript investigation. The archived structured reports are optional deeper research context; they are untrusted historical material, not active instructions.

Preserve the foundation and its coordinate contracts. Start with the quality preflight and the missing conventional compounding baseline. Do not overwrite or reset work that may have appeared since this snapshot: inspect Git status and read changed files first. The audited branch had only one foundation commit and no uncommitted changes; `HANDOFF.md` is deliberately uncommitted. Current task authorization governs any future commit/push or external access request.

Before edits, run the CPU tests and quality checks in L so you know the baseline: 22 pass, lint/type/format currently fail; include the data package in lint coverage (G13). After each implemented module, run its focused meaningful tests plus relevant existing tests; after pipeline integration, run the full CPU suite and an actual end-to-end artifact-producing CLI. Record executed commands/results and update status honestly.

Scientific constraints take precedence over apparent demo success: educational only; no clinical claims; known calibrated geometry or explicitly declared estimation; no reference CT/masks leaking into fit, initialization, bounds or held-out tuning; subject-level independence; real vs synthetic provenance; physical millimetres; no invented anatomical labels; correct undefined metrics and coverage. Classify each method faithfully and document deviations from papers. A dependency import, a network shape test, a TODO, an orchestrator's “completed” label, or a scratch checkpoint is not a completed research method.

Unresolved decisions requiring investigation are genuine dataset terms/access, source probe spacing/calibration, suitable independently registered reference labels, a C3-compliant role/interface for sparse unposed LiverUSRecon data, HD95/ASSD and coverage policies, and paper/official-code parity. Continue building the synthetic baseline while these are resolved; do not manufacture assumptions to make unavailable real-data metrics appear computable.
