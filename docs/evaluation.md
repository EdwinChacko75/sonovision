# Evaluation protocol

SonoVision is an educational research prototype. These metrics validate software and describe
experiments on synthetic data and on public research datasets; they do not establish clinical validity or real anatomical accuracy.

## Separation of fitting and evaluation

`split_withheld` removes held images, masks and poses before reconstruction. The pipeline uses
only retained images and poses to select its reconstruction lattice. Metadata passed to the
model excludes phantom configuration and references. Automatic selection is deterministic,
stratified by acquisition sweep, and retains at least one fitting frame per sweep. Explicit
indices that remove an entire acquisition sweep are rejected. A one-frame sweep cannot supply
a held frame. Selection uses a fixed seed and fraction, never reference-dependent tuning.

`evaluate_withheld` renders each excluded pose after fitting. Volume methods use trilinear
resampling; model renderers use their declared renderer. The report records `render_mode`.
Withheld image PSNR/SSIM score the entire frame, including missing reconstruction support as
zero. Whole-organ outline Dice uses nearest-neighbour label-plane resampling. These choices
penalize holes rather than silently removing them from the withheld evaluation denominator.

## Whole-organ and tissue semantics

Binary foreground uses `label > 0`. In the synthetic fixture this is the union of organ
parenchyma, vessels and cysts. The threshold baseline predicts only that union. Its label 1
must not be scored as parenchyma class 1 against a multiclass reference: it does not predict
tissue subclasses. The pipeline reports tissue Dice undefined for a binary method.

`per_class_dice` compares exact IDs supplied explicitly by the caller. It excludes background
unless requested. Individual label identities must match between predictions and references;
this utility does not infer a mapping or merge classes automatically.

For segmentation accuracy, predictions are resampled with nearest-neighbour interpolation
onto the **full reference lattice** after inference. Outside the reconstruction domain,
predicted labels are zero, so missed reference anatomy is penalized. The reference never
defines the reconstruction lattice or inference inputs.

## Surface convention and physical coordinates

Surfaces consist of foreground voxel centres removed by six-connected binary erosion, with
the image exterior treated as background. This is a discrete voxel-boundary convention,
not a subvoxel mesh distance. Both masks must lie on the same orthonormal physical lattice.
Euclidean distance transforms use `(sz, sy, sx)` millimetre sampling; rotation of the common
grid does not change distances.

- MSSD is `(mean(A to B) + mean(B to A)) / 2`, giving equal weight to each direction.
- HD95 is `max(percentile95(A to B), percentile95(B to A))`, using NumPy linear percentile
  interpolation. It is **not** the 95th percentile of pooled distances.

Direct metric users must avoid creating artificial surfaces by cropping to an incomplete
reference field of view. The synthetic pipeline scores segmentation on the full reference
lattice. This convention is explicit; no unverified equivalence to another library is claimed.

## Intensity similarity and support

PSNR uses a fixed intensity range of 1 for normalized ultrasound. SSIM uses scikit-image's
uniform window and sample covariance defaults. A requested odd window is reduced to the
largest odd size that fits every image dimension; at least three samples per axis are
required. Masked SSIM includes only windows fully contained within the support, excluding
boundary padding.

Physical reference resampling returns a separate support mask. Reference intensities are
trilinear and labels are nearest-neighbour. Values outside the reference centre domain are
zero for storage but excluded from reference intensity metrics by that mask. Synthetic
reference intensity is view-independent echogenicity, whereas simulated frames include
image degradations; their discrepancy is not a reconstruction-only error. CT intensity is
not treated as an ultrasound intensity ground truth.

Withheld frames are scored over every pixel (`withheld_psnr`, `withheld_ssim`); holes count as
zeros. `fov_psnr` keeps the non-zero measured pixels and `organ_psnr` the pixels inside the frame's
organ mask (needs frame masks; undefined on a frame without organ).

**Common support (since 2026-11-29, audit F-03 and F-11).** Whole-grid 3D scores and whole-sweep
withheld scores mix how well a method fills in between its frames with what it guesses where no
frame looked, in a proportion fixed by the geometry. Every run therefore also scores against one
footprint, the same for every method on a case: the voxels the locked compounding baseline
observes from the fitting frames (distance-weighted kernel of radius 1.5 mm, before hole filling;
`eval.reconstruction.common_support`, `support_kernel_mm`). It is built from the modelling sweep
only, never from a reference, on the baseline's own grid (1 mm, 2 mm margin around the fitting
frames; `support_grid_mm`, `support_margin_mm`). A method on another grid is scored on the footprint
resampled to its grid (nearest voxel), and every method's withheld frames are classified against
the baseline-grid footprint, so the inside/beyond split never depends on the method. A frame's
field of view is its non-zero measured pixels (the `fov_psnr` convention, so the zero padding of a
resliced frame does not count against it), whereas the footprint counts every fitting pixel.

| metric | support |
|---|---|
| `reference_common/psnr`, `reference_common/ssim` | source-volume voxels inside the footprint: the 3D score to compare methods on |
| `reference_unobserved/psnr`, `reference_unobserved/ssim` | source-volume voxels outside it: extrapolation, reported apart |
| `withheld_inside_psnr`, `withheld_inside_ssim` (`withheld_inside_count`) | withheld frames with at least `inside_fraction` (0.95) of their field of view in the footprint |
| `withheld_beyond_psnr`, `withheld_beyond_ssim` (`withheld_beyond_count`) | the other withheld frames |
| `common_support_fraction` | the footprint's share of the grid (78.1 % on every TRUSTED kidney) |

`scripts/rescore_common_support.py` adds the same metrics to runs made before they existed, from
the saved fitting frames, volume and scored withheld planes, without refitting.

**Conventions that change numbers.** PSNR uses a peak of 1.0 (the brightest withheld TRUSTED pixel
is 0.86), so absolute dB values do not compare with papers that use the image maximum. `mssd_mm`
averages the two directed mean surface distances; MONAI's symmetric ASSD pools them and runs 16 to
45 % higher on our masks. SSIM uses the uniform window above; with a Gaussian window, 3D SSIM
differences of 0.01 or less can change sign, so treat them as ties. Tables report the mean ± the
sample standard deviation (`ddof=1`) over subjects.

## Undefined metrics and reporting

- Dice is undefined when both masks have no foreground. If only one is empty, Dice is zero.
- Surface distances are undefined if either foreground is empty.
- Exact-match PSNR has an infinite mathematical value; finite JSON reporting represents it
  as undefined with the reason `zero MSE: exact-match PSNR is positive infinity`.
- SSIM is undefined for dimensions smaller than three or without a fully supported window.
- Missing masks/references and absent held frames are reported explicitly.
- Nonfinite arrays or mismatched shapes are errors, not scores.

`MetricValue` accepts finite defined values or an undefined null with a reason. JSON reports
reject NaN and infinity. Aggregate means/std use only defined subjects and retain separate
defined, undefined and missing counts. Undefined scores are never replaced by zeros.

Original observation coverage and hole-filled coverage are separate masks. Filled voxels do
not count as originally observed. Per-subject reconstruction fit and segmentation inference
seconds are recorded separately; overall processing time also includes evaluation and excludes
artifact serialization. These times are wall-clock measurements on the executing hardware,
not benchmark claims about another machine or dataset.

The Hydra evaluation switches control image similarity, geometry, tissue Dice, surface distances
and slice consistency. Disabled families are omitted. The implemented surface percentile is fixed
to the documented HD95 convention; requesting another percentile fails before model fitting.

## Paper-style protocol for reconstruction methods (UltraGauss "Dataset A" geometry)

The UltraGauss paper (Eid et al., ICLR 2026) benchmarked ImplicitVol, RapidVol and UltraGauss
on 160 x 160 x 160 fetal-brain volumes at 0.6 mm by fitting on 160 linearly spaced axial slices
and scoring 160 linearly spaced axial, coronal and sagittal slices resampled from the same
volume ("train" and "test" SSIM/PSNR at convergence). `+experiment=paper_protocol_{compounding,
implicitvol,ultranerf,ultragauss}` reproduces that geometry on TRUSTED kidneys so our adapted methods can
be checked against the published per-view numbers:

| element | setting | note |
|---|---|---|
| data | `data=trusted_paper_protocol`: 160 x 160 px frames at 0.6 mm (96 mm cube around the kidney), two linear sweeps of 160 frames at 0.6 mm spacing | the second sweep is orthogonal (azimuth 90) |
| fitting planes | sweep `linear0` ("axial") | scored with `eval.reconstruction.fitting_planes=true` as `fitting_psnr` / `fitting_ssim` (the papers' "train" columns); see the note below the table |
| test planes | sweep `linear1`, withheld whole via `withheld_sweep_ids=[linear1]` | the papers' orthogonal "sagittal" column; coronal (planes normal to depth) is not expressible as a probe-above-organ sweep and is omitted |
| metrics | PSNR, SSIM (`skimage`, window 7) | the papers do not state their SSIM implementation; UltraGauss reports PSNR divided by 10 |
| budget | Ultra-NeRF 100k, ImplicitVol 200k frame-steps per kidney; UltraGauss one hour | the published sizes and our convergence sweeps on 206L; "convergence" rows in the papers |

Remaining differences from the papers: organ (kidney vs fetal brain), an organ that may exceed
the 96 mm cube, and the SSIM implementation.

**What `fitting_psnr` averages.** `fitting_psnr` / `fitting_ssim` average every frame handed to the
method. The neural reconstructors optimise on 87.5 % of those frames and hold the rest out for their
own validation, so for them the figure mixes 140 optimised planes with 20 held-out ones. Its
definition is unchanged; the same switch also writes the two parts separately:
`fitting_optimised_psnr` / `_ssim` over the planes the optimiser saw (the papers' "train" quantity)
and `fitting_validation_psnr` / `_ssim` over the internal-validation planes. On the finished
paper-protocol runs the optimised planes alone score 0.13 to 0.19 dB (ImplicitVol), 0.22 to 0.28 dB
(UltraGauss, 60 min) and at most 0.05 dB (Ultra-NeRF) above `fitting_psnr`. For a method without an
internal split (compounding) `fitting_optimised_*` equals `fitting_*` and `fitting_validation_*` is
undefined.

**Memorisation caveat.** With slices 0.6 mm apart in all three families, every pixel of the
orthogonal test planes coincides with a fitted sample position, so the protocol measures how well a
method stores the seen lattice, not how it interpolates. Measured on kidney 263L, the adapted
ImplicitVol field scores 35.7 dB on a fitted plane and 25.0 dB on a plane 0.3 mm away (halfway to
the next slice), and its 1 mm-grid volume reaches only 0.36 SSIM against the source. Use
`data=trusted_paper_protocol_offlattice` (test sweep shifted by 0.3 mm) for an interpolation test,
and always read the 3D reference SSIM next to the plane scores. Whole-sweep withholding is implemented by
`split_withheld(..., indices=..., allow_empty_sweeps=True)` and recorded in each report's
`withheld_policy`.

## Coverage-gap protocol (Tanish's benchmark)

The second withholding protocol asks how fast a reconstructor degrades as the nearest fitted
frame moves away. `withheld_block: {sweep_id, test_start | test_frac, test_len, buffer, n_train}`
withholds a contiguous block of `test_len` frames of one acquisition sweep, removes `buffer`
further frames on each side, and fits on `n_train` frames spread evenly over what is left of
that sweep (all of them when `n_train` is null); frames of other sweeps are dropped so the block
is a genuine gap. `test_frac` places the block at `round(frac * (n - test_len))`. The split is
deterministic (`split_block`, equal frame for frame to `bench/splits.py`) and recorded in
`withheld_policy` with `mode: block`.

`eval.reconstruction.gap_diagnostics: true` adds his evidence to the report, computed over the
whole withheld block like his rows: `withheld_nearest_training_mm` (mean and `_p95` distance from
every withheld pixel centre to the nearest fitting pixel centre), `withheld_fov_psnr` (PSNR only
where the measured frame is non-zero, so black borders cannot inflate it), `withheld_label_transfer_dice`
(each withheld pixel takes its nearest fitting pixel's label, scored per class against the
withheld mask: the best case for any 3D label step) and `withheld_oracle_gain_{a,b,psnr,ssim}`
(the best global `a * rendered + b` fitted on the withheld images themselves; a jump after it
means the error was brightness, not structure; never a reported score). The whole-sweep
withholding above is his cross-sweep mode. `scripts/compare_bench_results.py` checks pipeline
runs against his `results/*/results.jsonl` rows; see `docs/results_bench.md`.

## Fixed protocol for TRUSTED kidney experiments (locked 2026-11-26)

Every number reported on TRUSTED uses these settings unless a table says otherwise. Changing
any of them creates a new protocol version; results across versions are not comparable.

| item | value | why |
|---|---|---|
| data | `data=trusted`, `annotator=GT_estimated_masksUS`, `downsample=2` (0.6 mm voxels) | STAPLE estimate is the paper's reference; 0.6 mm keeps a kidney at ~150 MB |
| inputs | the three `configs/data/trusted.yaml` sweeps: two orthogonal linear sweeps (96 frames, 130 mm) and one fan sweep at 45° azimuth (48 frames, 60°) | crossing trajectories so held-out planes are not parallel to all inputs |
| frames | 160 × 128 px at 0.6 mm | covers 96 mm depth × 77 mm width |
| withheld planes | `withheld_fraction=0.1`, deterministic, stratified per sweep (`seed=0`) | the fan sweep's planes are oblique to both linear sweeps |
| split | `split_seed=0`, fractions 0.7 / 0.15 / 0.15, **grouped by patient** (`dataset.groups`) | both kidneys of a patient stay together |
| reconstruction grid | from fitting frames only, 1.0 mm (`recon.grid_spacing_xyz`) | never from the reference |
| segmentation metrics | whole-kidney Dice, MSSD mm (mean symmetric surface distance), HD95 mm on the reference grid, after keeping the largest foreground component: 26-connected for DynUNet, nnU-Net, MedSAM2 and the frames route; the threshold baseline keeps its largest 6-connected component after hole filling and a size filter (`seg/threshold.py`) | surface distances in mm, not voxels; the same step for every learned segmenter |
| reconstruction metrics | withheld-plane PSNR/SSIM; 3D SSIM/PSNR to the source volume on the common support (`reference_common/*`), with the rest reported apart (`reference_unobserved/*`) | the source volume generated the frames, so 3D similarity is well defined; the common support is the same voxels for every method |
| prompts (MedSAM2 only) | `reference_oracle`, `margin_vox=3` | recorded in every report as a user-interaction stand-in |
| reporting | `sonovision-results` on the **test** split, common subjects, mean ± sample std (`ddof=1`), undefined counted | paired comparison |

**Revision 2026-11-29 (audit fixes).** Three settings changed after the audit of 2026-11-29:
DynUNet now keeps its largest foreground component like MedSAM2 and the threshold baseline
(F-02), the 3D reference scores compare methods on the common support (F-03), and the tables
report the sample standard deviation (F-07). Reconstructions, splits, inputs and withheld frames
are unchanged. Every table in `docs/results_trusted.md` was regenerated under these settings;
whole-grid 3D scores and the raw-argmax DynUNet rows stay in the run records.

Known caveats attached to every TRUSTED result: frames are resliced from one real volume
(artefacts frozen to the original probe direction; frames never disagree), so reconstruction
scores measure geometry and interpolation, not acoustic fusion; MedSAM2 is zero-shot on renal
ultrasound; the dataset's DUA requires citation and forbids redistribution.

## Frames route: 2D segmentation fused into 3D

A run labels its reconstruction grid by one of two routes, recorded as `segmentation_route` in its
metadata. The **volume route** (every result before 2026-11-30) segments the reconstructed volume.
The **frames route** (`seg=frames_*`, `seg/fusion.py`) segments each fitting frame in 2D and fuses
the per-frame foreground probabilities into a label volume by known-pose compounding. Proposal
reference [6] (Heyer et al.) motivates it.

- **Same inputs as the intensity fit.** The route receives the modelling sweep itself, the object
  the reconstructor saw (fitting frames, images and poses, no masks or label names), and the run's
  grid. Intensity and labels therefore share frames, withheld split, poses and lattice. A method that
  refines poses hands its final poses to the fusion (`frame_segmentation_poses` in the metadata).
- **C3 by construction.** Constraint C3 is defined in `docs/onboarding_reconstruction.md`, section
  1.3. `SweepSegmenter.segment_sweep` and `FrameSegmenter.predict_frames` refuse a
  sweep that carries masks or label names; the pipeline strips both (`modelling_sweep`) before the
  reconstructor or the route sees the sweep. Expert frame masks are used
  only to train a frame model (train and validation subjects) and to score.
- **Fusion.** The locked compounding baseline (distance-weighted, 1.5 mm kernel, hole fill radius 2,
  one pass) compounds probabilities, not hard masks (`fusion_input=hard` is an ablation). Exactly that
  compounder is accepted: the IDW-backfilled one would label voxels no frame observed. Voxels outside
  the hole-filled support stay background; hole filling gives voxels within 2 voxels of the observed
  footprint an averaged probability, as it does for intensities. The fused probability is thresholded
  (`threshold`, 0.5 unless a validation-tuned value is passed), then the shared largest-component step
  applies. `foreground_probability.nii.gz` and `label_coverage_mask.nii.gz` are saved beside
  `segmentation.nii.gz`, so other thresholds can be scored without rerunning.
- **The labels do not depend on the intensity method** while fusion is compounding: on a common grid
  every method gets the same label volume. Results report the frames route as one row, with this
  stated; a label head inside a neural method would be a separate fusion.
- **Scoring is shared.** `eval/segmentation.score_labels` scores both routes on the full reference
  lattice. It adds `false_positive_volume_ml`, `false_negative_volume_ml`, `predicted_volume_ml`,
  `reference_volume_ml`, `false_positive_beyond_10mm_fraction` (false positives more than 10 mm from
  the reference organ: leaks), `false_positive_within_3mm_fraction` (a loose boundary) and
  `predicted_components`. The frames route also
  reports `label_support_reference_fraction` (reference organ inside the fused label support) and
  `frame_segmentation/withheld_dice*`. That last score is the frame model applied to the withheld
  images after fusion, scored against their masks, and never fused.
- **Thresholds.** The headline uses 0.5. A validation-tuned threshold is chosen on the validation
  subjects only, applied to the test split once, and offered to the volume DynUNet
  (`seg.foreground_threshold`) as well, so neither route gets tuning the other lacks. On TRUSTED
  the two 3D comparators' thresholds were tuned on validation after those models' own test runs had
  been scored at 0.5; the times are in `docs/results_trusted.md` (frames-route section).
- **Tools.** All four score through `score_labels`. The variant and rescoring scripts (and
  `scripts/rescore_common_support.py`) merge into `<subject>/rescored.json`: they keep each other's
  metrics and never replace a metric the run recorded.
  - `scripts/tune_foreground_threshold.py <val run>` writes `<run>/threshold.json` (default grid
    0.20–0.80 in steps of 0.05, `--grid 0.05:0.80:0.05` for a wider one; ties go to the value nearest
    0.5). The run's split must equal the split the model was
    trained on (the `splits.json` beside its checkpoint, or `--model-splits`), and every subject must be
    in that split's validation list.
  - `scripts/score_threshold_variants.py <runs> --tau-from <threshold.json>` adds `tuned/*` and
    `nolcc/*` from the saved probability. It refuses runs that contain a tuning subject and checks a
    frames-route run reproduces its own labels. `--check-identical` checks the frames-route labels
    are bit-identical across runs per subject.
  - `scripts/rescore_label_errors.py <runs>` adds the label-error metrics to older runs, after
    checking that the recomputed `whole_organ_dice` equals the recorded one. Two options say where a
    route's false positives sit. `--shared-fp-with <run>` adds `false_positive_shared_fraction`: the
    share of a subject's false-positive voxels that the other run (for example the 3D DynUNet run)
    labels falsely too. `--empty-frames` adds the false positives on fitting frames whose expert mask
    is empty, the frames past the kidney's poles (`empty_frame_false_positive_pixel_fraction`,
    `empty_frames_with_false_positives_fraction`, `empty_fitting_frames`); it reloads the frames, about
    a minute per TRUSTED kidney.
  - `scripts/select_frame_checkpoint.py --tie-band B NAME=<val run> ...` chooses a frame model's
    checkpoint from its validation runs (`docs/training.md`, "Choosing a checkpoint and a model").
  - `scripts/paired_bootstrap.py <run> <run> --metric <name>` gives the per-subject difference of two
    runs with a seeded bootstrap 95% interval over subjects (10,000 resamples). The runs must score
    the same subjects.
    `--groups <splits.json>` resamples patients instead of kidneys, keeping both kidneys of a patient
    together (the split file's `groups` map); the 8 TRUSTED test kidneys come from 6 patients. At least
    two patients are needed. The result is kept beside the ungrouped one.
    `--sign-flip` adds an exact sign-flip test of the mean difference. Its unit is the patient with
    `--groups` and the kidney without it; 6 patients cannot give a p-value below 0.031. Only
    patient-level p-values are quoted in the docs, so read the entries marked `(clustered)`.
  - **Rule for claiming a difference: under review (2026-12-02).** With 8 test kidneys the mean
    alone says little. The rule used so far: a claim that one run is better needs an interval that
    excludes zero, and where the kidney-level and patient-clustered intervals disagree the claim
    follows the patient-clustered one (written down for the locked frames-route test before any of
    its scores was read). The second audit (pull request #29) enumerated what this rule does when
    there is no true difference, over the project's own 55 comparisons with 6 patients: the
    patient-clustered interval excludes zero in 13.8 % of cases on average and the kidney-level
    interval in 11.3 %, against 3.1 % for the sign-flip test over patients. A simulation with this
    project's functions agrees (13.3 %, 14.1 % and 2.5 %). No replacement has been decided. In
    `docs/results_trusted.md` the 3D nnU-Net and frames-route test comparisons that claim a
    difference also have patient-level p = 0.031. Other claims there do not: where one of the 6
    patients goes the other way (for example UltraGauss against compounding on withheld planes) the
    patient-level p cannot be below 0.062. On validation, the 2D mirroring-off result is the one
    frames-route comparison where the clustered interval excludes zero and the patient-level test
    does not (p = 0.22). Until the rule is decided, report the interval and the patient-level p
    together and say where they disagree. The code still states the old rule (the docstring of
    `src/sonovision/eval/paired.py` and the script's "Excludes 0" column) and changes with the
    decision.
  - `scripts/frame_route_ceiling.py <run> --out <dir>` computes the evaluation-only ceiling, expert
    frame masks fused on the run's grid, and writes `<dir>/ceiling.json` (not `rescored.json`; it is
    never a method row).

## Visual error reports

With `[viz]` installed and `diagnostics.enabled=true`, evaluation/reconstruction/checkpoint
inference writes `<subject>/diagnostics/` after scoring and artifact persistence. The smoke
presets `synthetic_smoke`, `synthetic_train_smoke`, `ultra_nerf_liver_smoke`, `trusted_smoke`,
`ultranerf_studio_smoke` enable this optional feature; the other smoke presets leave it off. Plotting does not change predictions, metric definitions,
fitting inputs, split selection or `processing_seconds` (which excludes export/plotting time).

- `frame_scores.png`: all withheld frames in acquisition order, with MAE and existing PSNR/SSIM.
  Disabled/undefined PSNR/SSIM values are omitted; display MAE is computed independently for
  ranking even if image metric scoring is disabled. It is not added to the scientific metric report.
- `frame_XXXX.png`: withheld image, reconstructed plane and absolute residual. Default selection
  is four worst full-frame MAEs plus three evenly spaced representative frames, deduplicated.
  Filenames use stable withheld indices; original frame IDs are shown and recorded in JSON.
- `segmentation_errors.png`: three orthogonal input/label-overlay/error rows, only when prediction
  and reference labels exist. Predictions are resampled onto the full reference grid, penalizing
  missing reconstruction as background like the existing metrics. Binary methods merge reference
  foreground, never claim tissue subclasses. Multiclass methods compare exact IDs.
- `report.json`: all per-frame errors/scores, selected/worst indices, full-volume segmentation
  error counts/geometry when available, and explicit unavailable-label reason otherwise.
- `index.html`: local gallery with relative PNG links and educational disclaimer.

Input/predicted image display uses `[0,1]`. All residual panels share a fixed default scale
`[0,0.25]` in normalized intensity units (`diagnostics.residual_max`); values above it saturate
visually, while JSON MAE remains unclipped. Full-frame MAE includes missing support as zero;
worst-MAE ordering is a qualitative inspection aid, not anatomical ranking or an additional
generalization benchmark. A simulated liver residual measures image consistency, not segmentation
correctness. Its absent masks/CT do not become fabricated error maps. Labelled procedural phantoms
can exercise segmentation reports but do not establish real anatomical accuracy.

Control volume with `diagnostics.worst_frames`, `diagnostics.representative_frames`, or disable
all reports with `diagnostics.enabled=false`. The existing interactive 3D viewer is a separate
command; these static diagnostic reports require Matplotlib/Agg, not VTK/EGL or a display server.
