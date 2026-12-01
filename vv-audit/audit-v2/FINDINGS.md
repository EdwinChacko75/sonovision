# SonoVision repo audit, second pass: findings (from 2026-11-30)

Arshan Ghanbari · started 2026-11-30 · code: `origin/main` = `6b58714`, open branches up to `d9cbd65`.
Plan: [PLAN.md](PLAN.md) (approved 2026-11-30). Status: [STATUS.md](STATUS.md). First pass:
[../audit/FINDINGS.md](../audit/FINDINGS.md) (F-01 to F-11; not edited). Findings here continue from F-12.

**Done:** A2.8 (B13), A2.1 (B9), D1 (session 3); A2.2, A2.3, A2.4 (B10), D2 (1), (3), (4) (session 4,
evening); A2.6 for nnU-Net 3D (B12; session 5, night: the test run arrived at 19:53); A2.6 for the frames
route, validation part (session 6, late night: the validation runs arrived at 20:51; F-16). **Not started:**
A2.5 (blocked: no 263R ImplicitVol checkpoints), A2.6 for the frames route on test (no test run yet), A2.7
(hand-over list), C2, D2 (2), (5), (6), D3.

## Summary

| ID | Severity | Finding | Where | Status |
|---|---|---|---|---|
| F-12 | Major (unmerged; no reported number uses it yet) | The new paired bootstrap's rule, "better if the 95 % interval excludes zero", declares a winner about 11 % of the time when there is no difference (median 12.5 %, nominal 5 %). On the 55 comparisons the docs quote now, it calls 10 more "better" than the exact patient-level sign-flip test supports | `eval/paired.py`, `scripts/paired_bootstrap.py`, `docs/evaluation.md` (branch `feat/frame-route-backbones`, `51de5d3`) | Open |
| F-13 | Minor (unmerged) | Both nnU-Net routes are labelled `FAITHFUL`: the 3D model is 1 fold × 250 epochs (official: 5 × 1000), and the team's own doc says the 2D route is "not official in two respects" | `seg/nnunet.py:34`, `seg/frame_nnunet.py:36` (PR #26 / #27) | Open |
| F-14 | Minor (unmerged) | The nnU-Net version in every training record is null: the code reads `nnunetv2.__version__`, which nnunetv2 2.8.1 does not define | `cli/nnunet.py` (`sonovision_training.json`) | Open |
| F-15 | Major for any pose-refinement claim (merged doc; no reported number uses it yet) | With the freehand variant's slowly drifting tracking error, withheld frames scored at their tracked pose share the error with neighbouring fitting frames: compounding beats the true volume itself (31.6 vs 30.1 dB, 8 of 8 kidneys). A method that recovered the true poses would lose about 1.5 dB on withheld frames; its gain shows only in the 3D scores | `docs/realism.md` "Tier 1 results" (the headroom sentence) | Open |
| F-16 | Minor (unmerged; validation file only) | `paired_bootstrap`'s `first_better_subjects` counts subjects where the first run is *higher*, whatever the metric's direction. For MSSD, HD95 and error volumes it reads backwards: `paired_val.json` gives ResNet34-UNet's MSSD "1" where it is better on 8 of 9 kidneys | `eval/paired.py:63` (`51de5d3`), `outputs/frame-route-comparison/paired_val.json` | Open |

A2.1 found no defect: `score_labels` reproduces every recorded Dice, MSSD and HD95 exactly (below).
A2.6 found none either: every nnU-Net test number reproduces exactly (21 of 21 gates), and nnU-Net 3D beats
DynUNet for all 6 test patients on Dice, MSSD and HD95 (0.920 / 1.45 mm / 4.3 mm vs 0.795 / 4.58 / 23.7).
The frames route's validation runs reproduce exactly too (A2.6 for the frames route): its best frame models
tie the volume DynUNet on validation and trail nnU-Net 3D for all 6 validation patients; no test run yet.

## A2.8 (audit B13): the repo's paired bootstrap

**Question.** `sonovision.eval.paired.paired_bootstrap` (`51de5d3`; file SHA-256 `a2214e79…33ab`)
resamples the test kidneys with replacement, 10,000 times, and takes the percentile 95 % interval
of the mean difference. `docs/evaluation.md` on the branch makes "the interval excludes zero" the
rule for "one run is better". The 8 test kidneys come from 6 patients (263 and 466 give both); the 9
validation kidneys also come from 6. Does resampling kidneys rather than patients, or the small
sample itself, distort that rule?

**Method** (`scripts/a28_bootstrap.py`, about 1 min on CPU; output `out/a28/`):

1. **Gate:** B2's 35 published sign-flip p-values and cluster-bootstrap intervals reproduce exactly
   from `records_long.csv` with B2's own functions (worst difference 0.0 for both).
2. For the 55 comparisons the docs quote now (DynUNet with the largest-component step from the
   `*-lcc` reruns, MedSAM2, the three seeds, locked withheld PSNR/SSIM, 3D common-support PSNR/SSIM),
   three verdicts: the repo's function as its script would call it; B2's patient-cluster bootstrap;
   the exact two-sided sign-flip test over the 6 patients (claim if p ≤ 0.05, which with 6 patients
   happens only when every patient favours the same side, p = 0.031).
3. **False-positive rate with no difference.** Each comparison's 8 kidney differences are centred
   to mean 0, and every patient's sign is flipped as a unit, all 2⁶ = 64 ways. The share of patterns
   a rule calls "better" is its exact false-positive rate for those 8 magnitudes. The cluster
   bootstrap is enumerated over all 6⁶ = 46,656 patient resamples here, so it carries no Monte Carlo
   error (B2's 20,000 draws sit within 3.6 % of an interval's width of the enumerated values). For
   reference, the same with each kidney flipped on its own (2⁸ = 256 patterns).

**Results.**

| Rule | Calls "better" (of 55) | False-positive rate with no difference: mean, median (range) |
|---|---|---|
| Repo: kidney percentile bootstrap, interval excludes 0 | 38 | 11.3 %, 12.5 % (0 to 25 %); above 5 % in 47 of 55 |
| B2: patient-cluster percentile bootstrap, interval excludes 0 | 40 | 13.8 %, 12.5 % (6.3 to 25 %) |
| Exact patient sign-flip test, p ≤ 0.05 | 28 | 3.1 % (always) |

- **Kidneys against patients barely matters here.** The repo's intervals are as wide as the
  patient-cluster ones (median ratio 1.00; range 0.80 to 2.18). With every kidney flipped on its own,
  the repo's rule still says "better" 11.3 % of the time.
- **The cause is the sample size.** A percentile bootstrap of a mean of n values acts like a z
  interval whose standard error is shrunk by √((n − 1)/n). With 6 patients the honest critical value
  is t₅ = 2.57; the bootstrap effectively uses 1.96 × √(5/6) = 1.79, which puts the false-positive
  rate near 13 %. That matches the enumeration.
- **The 10 comparisons the repo's rule calls and the exact test does not** (all p between 0.06 and 0.16):

  | Comparison | Metric | Mean difference | Repo interval | p (patients) | Patients |
  |---|---|---|---|---|---|
  | DynUNet + LCC: compounding vs UltraGauss-100k | MSSD | −0.90 mm | [−1.80, −0.18] | 0.125 | 4 of 6 |
  | DynUNet + LCC: compounding vs Ultra-NeRF | MSSD | −4.82 mm | [−6.07, −3.06] | 0.062 | 5 of 6 |
  | DynUNet + LCC: compounding vs Ultra-NeRF | HD95 | −11.4 mm | [−17.7, −2.8] | 0.125 | 5 of 6 |
  | MedSAM2: compounding vs Ultra-NeRF | MSSD | −4.20 mm | [−7.91, −0.84] | 0.156 | 4 of 6 |
  | MedSAM2: compounding vs ImplicitVol | HD95 | −2.06 mm | [−4.32, −0.06] | 0.094 | 5 of 6 |
  | MedSAM2: compounding vs UltraGauss-100k | HD95 | −6.50 mm | [−13.4, −0.3] | 0.094 | 5 of 6 |
  | DynUNet + LCC vs MedSAM2 (compounding) | MSSD | −1.79 mm | [−2.75, −0.50] | 0.062 | 5 of 6 |
  | DynUNet + LCC: seed 2 vs seed 1 | Dice | +0.041 | [+0.002, +0.080] | 0.094 | 5 of 6 |
  | Locked withheld: compounding vs UltraGauss-100k | PSNR | −1.08 dB | [−1.63, −0.55] | 0.062 | 5 of 6 (UltraGauss ahead) |
  | 3D common support: compounding vs UltraGauss-300k | SSIM | +0.016 | [+0.003, +0.032] | 0.125 | 4 of 6 |

  No comparison goes the other way (exact test yes, repo no).

**F-12 (Major; unmerged).** With 8 kidneys from 6 patients, "the 95 % percentile-bootstrap interval
excludes zero" is not a 5 % test: it fires about 11 % of the time on noise. The branch's docs make it
the claim rule for the coming frames-route, 2D-model and nnU-Net comparisons. **Fix:** claim "better"
only with the exact sign-flip test over patients (`p ≤ 0.05`, i.e. all 6 patients agree), and report
"k of 6 patients" beside the mean difference. Keep the bootstrap interval as description only, or
replace it with a t interval over the 6 patient means (5 degrees of freedom). In `paired_bootstrap`,
group subjects by patient (TRUSTED ids end in L/R) and count `first_better` per patient.

**What this means for the first pass.** B2 printed cluster-bootstrap intervals beside its p-values,
and those intervals share the same bias (13.8 % above). No first-pass claim rested on an interval
alone: F-01, B2's prose and B6 all quote the sign-flip p. But two B2 table rows show an interval that
excludes zero where p > 0.05: DynUNet vs MedSAM2 MSSD (−1.53 mm, p = 0.062) and seed 0 vs seed 2 Dice
(+0.016, p = 0.094). Read B2's intervals as descriptive. Recorded here, not in the first-pass files.

## A2.1 (audit B9): the shared label scorer

**Question.** `eval/segmentation.score_labels` (PR #23, `c5b8595`) now scores every label volume and
adds label-error metrics. No TRUSTED run had gone through it: the reported numbers came from the
pipeline's earlier path. Does it reproduce them, and are its new metrics right?

**Method** (`scripts/a21_scorer.py`; 72 segmentations, about 55 s each, run as 4 processes of 2
kidneys, 17 min; output `out/a21/`): the seven `*-lcc` reruns (DynUNet seeds 0/1/2 on compounding,
DynUNet on the four neural volumes), MedSAM2 (oracle box) and the threshold baseline, on all 8 test
kidneys. The reference is rebuilt as B6 did (STAPLE at 0.6 mm from the cache). `score_labels` runs from
a `git archive` copy of `6b58714`. The label errors are recomputed on the same resampled prediction by
other routes: SimpleITK voxel sums, a k-d tree from each false-positive voxel to the reference boundary
(not the distance transform), SimpleITK 26-connected components. The branch's `label_error_metrics`
(`d9cbd65`) is run beside `main`'s.

**Gates (all passed, every worst difference exactly 0.0):**

| Gate | Tolerance | Worst |
|---|---|---|
| Reference grid equals each run's recorded `segmentation_evaluation_grid` (72) | exact | equal |
| `score_labels` Dice, MSSD, HD95 equal the records (216 values) | 1e-9 | 0.0 |
| Label-error metrics equal the independent recomputation (volumes, leak share, components) | 1e-12 | 0.0 |
| The branch leaves `main`'s label-error metrics unchanged | exact | 0.0 |
| The branch's `false_positive_within_3mm_fraction` equals the k-d tree share | 1e-12 | 0.0 |

**No defect.** Every future Dice, MSSD and HD95 that goes through `score_labels` is the same number
the old path gave; the new label-error metrics (and the branch's 3 mm share) are right.

**What the label errors say** (test-split means; reference kidney 173.9 ml):

| Run | Dice | Extra (FP) ml | Missed (FN) ml | Extra > 10 mm from the kidney | Extra within 3 mm |
|---|---|---|---|---|---|
| DynUNet seed 0, compounding | 0.795 | 42.9 | 30.8 | 36 % | 36 % |
| DynUNet seed 1 | 0.743 | 86.7 | 19.8 | 48 % | 24 % |
| DynUNet seed 2 | 0.783 | 47.5 | 31.3 | 36 % | 35 % |
| DynUNet on ImplicitVol | 0.735 | 75.9 | 28.1 | 50 % | 25 % |
| DynUNet on UltraGauss-100k | 0.772 | 50.3 | 32.3 | 40 % | 32 % |
| DynUNet on UltraGauss-300k | 0.780 | 43.0 | 35.2 | 34 % | 37 % |
| DynUNet on Ultra-NeRF (striped export) | 0.473 | 80.6 | 98.0 | 62 % | 15 % |
| MedSAM2, oracle box | 0.661 | 90.6 | 44.6 | 33 % | 36 % |
| Threshold | 0.251 | 986.7 | 7.6 | 78 % | 5 % |

- **DynUNet's far errors are attached leaks, not islands.** Every one of the 72 segmentations is a
  single 26-connected component (all now keep their largest component), yet about a third of
  DynUNet's extra volume lies more than 10 mm from the kidney. That is why the largest-component step
  barely moved its HD95 (B6: 25.0 → 23.7 mm): the leaks are joined to the kidney.
- DynUNet adds more than it misses on 6 of 8 kidneys (MedSAM2 on 5 of 8). The exceptions for DynUNet
  are 263R (89 ml missed, 13 ml extra) and 443R.
- `predicted_components` is 1 on all 72, so on these runs it carries no information. The leak share
  and the branch's 3 mm share do.
- These are D2 (4)'s numbers (label errors per kidney); per-kidney values are in `out/a21/a21_scorer.json`.
- **Note (D2, same day): the leak share above is a mean of per-kidney fractions.** Weighted by volume, the
  share of all extra tissue that lies more than 10 mm from the kidney is larger, because the leakiest
  kidneys also add the most: DynUNet seed 0 42 % (17.9 of 42.9 ml per kidney; the mean of fractions is
  36 %), MedSAM2 50 % (45.5 of 90.6 ml; mean of fractions 33 %). The slide `d2_label_errors` quotes the
  volume-weighted share ("two fifths").

## A2.2: the frames route and the frame models (main `6b58714`, PR #27 `d9cbd65`)

**Question.** The frames route (merged in PR #23) segments every fitting frame in 2D and fuses the
per-frame probabilities into a label volume; PR #27 adds trained frame models (2D DynUNet, ResNet-34
U-Net, SAM 2.1 U-Net, nnU-Net 2D, 2.5D input) and the rules that choose a checkpoint, a model and a
threshold. No frames-route or frame-model run exists yet, so this is a code review plus runs with a known
answer. Does the route do what its docstring says (same grid, frames, poses and compounder as the
intensity reconstruction), can a test subject or a withheld frame leak in, and are the selection rules
validation-only?

**Method.** Code read of `seg/fusion.py`, `seg/frames.py`, `seg/frame_models/`, `seg/frame_nnunet.py`,
`training/frame_seg_data.py`, `eval/selection.py`, `eval/thresholds.py`, `scripts/select_frame_checkpoint.py`,
`scripts/tune_foreground_threshold.py`, `cli/nnunet_frames.py`, `docs/training.md`. Runs from a
`git archive` copy of `d9cbd65` through `scripts/a24_launch.py` (checks every file of the copy against
the commit's blobs; refuses unless sync and the reconstruction cache are off), checked by
`scripts/a22_identity.py`; outputs `out/a22/`, runs in `E:\MIE429-data\audit-v2\a22\outputs\`.

- **Identity test.** With `seg=frames_intensity low=0 high=1` the frame "probability" is the frame
  itself, so if the docstring holds, the fused probability must equal `reconstruction.nii.gz` voxel for
  voxel and the label support must equal the compounder's filled coverage.

**Results.**

| Check | Result |
|---|---|
| Synthetic smoke as configured (`+experiment=synthetic_smoke seg=frames_intensity`) | Runs end to end; frame Dice on withheld frames recorded |
| Identity, synthetic smoke (fusion kernel and grid set to the smoke's 2.4 mm / 1.6 mm) | fused − reconstruction = 0.0 at all 118,976 voxels; support = filled coverage |
| Identity, TRUSTED 263R (locked settings on both sides; 215 fitting frames) | 0.0 at all 1,858,950 voxels; support = filled coverage |
| That run's reconstruction against the reported locked baseline (263R) | 0.0 at every voxel, same grid |

So on TRUSTED the frames route fuses with exactly the locked compounder, frames and poses: any
difference between a frames-route run and a volume-route run will come from the 2D model alone.

**Code review (no defect found):**

- **Test subjects never reach training.** Frame training pins the split to a run's `splits.json` and
  raises on any mismatch; `setup("test")` raises; a per-subject check repeats it. The nnU-Net frames
  export accepts only `protocol=fixed` and reads the train and val subjects of the pinned split
  (`cli/nnunet.py` `protocol_folds`). This is the guard whose test can't run on Windows (no `fork`); it
  holds on reading. Evaluation refuses a frame model's training subjects (`cli/common.py`).
- **Withheld frames never reach the route.** It sees the images-only fitting sweep
  (`require_images_only`). 2.5D neighbours are the previous and next *fitting* frame of the same sweep,
  so withheld frames leave gaps; training imitates the gaps (`gapped_neighbours`, drop 0.1). A 2.5D
  model's per-frame withheld Dice is reported as undefined, correctly.
- **Selection is validation-only.** Checkpoints and models are scored on the 9 validation kidneys
  through the frames route (threshold 0.5, largest component kept); the tie band
  `B = max(2 × seed SD, 0.025)` comes from the parity control's validation seeds;
  `select_frame_checkpoint.py` and `tune_foreground_threshold.py` refuse runs whose `splits.json`
  differs from the model's or that score a non-validation subject. The doc commits to scoring test once,
  after the choice is written down. Validation numbers after this selection are optimistic by
  construction; only test numbers are unbiased.
- **Fusion can't extrapolate:** it accepts exactly `CompoundingReconstructor` (not the IDW-backfilled
  subclass), and the fused-probability cache key covers the probability values themselves.
- **Weights:** read from local files only, never downloaded; name, URL, SHA-256, licence and
  `research_only` go into the checkpoint and every run's metadata. ResNet-34 (BSD-3) is pinned by
  SHA-256; SAM 2.1 (Apache-2.0) is recorded on load but not pinned; the optional MedSAM2 start is
  "research and education use only" (C4/C5 note for C2).
- **Labels:** the Lightning frame models are `ADAPTED` (honest, with the simplifications listed); the
  nnU-Net 2D route is `FAITHFUL` against its own doc (F-13, below).

**Minor, no ID:**

- `eval/thresholds.choose_threshold` takes the best mean Dice over 13 thresholds on 9 kidneys, with ties
  broken only when exactly equal. It can chase noise, which is what the checkpoint and model rules'
  tie band exists to stop. Suggest the same band: keep 0.5 unless a threshold beats it by more than `B`.
- The fusion compounder is fixed to the locked settings in `configs/seg/frames_*.yaml` and does not
  follow `recon.*` overrides. On TRUSTED they agree; on `synthetic_smoke` (2.4 mm kernel) the label
  support and the reconstruction's coverage differ. By design ("the locked compounding baseline"), but
  any experiment that changes the compounder must change both.

## A2.3: nnU-Net 3D training data and validation numbers (PR #26, fold 0)

**Question.** The bucket holds one nnU-Net 3D training run (fold 0, `nnUNetTrainer_250epochs`, ResEnc M,
validation Dice 0.893) and no test run yet. Is its training data what the docs say (the right kidneys,
the right images and targets, the right orientation), is the validation number what it looks like, and
are the method label and provenance honest?

**Method** (`scripts/a23_nnunet.py`; part A reads text records in seconds; parts B and C take 3 min per
kidney; output `out/a23/a23_nnunet.json`, log `out/a23/a23_log.txt`):

- **A, records:** the export's split, manifest and digest, the training record, nnU-Net's own
  `summary.json` and training log (pulled 2026-11-30 to `E:\MIE429-data\audit-v2\{data,outputs}\nnunet\`).
- **B, data gate:** two kidneys rebuilt from the archive NIfTI with the export's own functions at
  `1a9c251` (`reconstructed_training_subject` with no cache, `reference_on_spacing`, `to_nnunet_labels`),
  compared with the bucket's training files as nnU-Net reads them (SimpleITK arrays). 200R because its
  `_rec` image came from a reconstruction-cache entry written by a dirty `6b58714` tree; 399R as a
  control computed fresh at `1a9c251`. Downloads (220 MB): the 8 training files of the two kidneys and
  their archive image and STAPLE mask (`E:\MIE429-data\audit-v2\trusted_a23\`).
- **C, geometry by an independent resampler** (SimpleITK in world coordinates, each with an x/y-mirrored
  control, the bug `1a9c251` fixed): the 0.6 mm expert mask onto the `_ref` grid, the `_ref` target onto
  the `_rec` grid, and the `_ref` image against the `_rec` image on observed voxels.

**Gates (all passed):**

| Gate | Result |
|---|---|
| Fold 0 train / val kidneys equal `trusted-dynunet-v1/splits.json` (42 / 9); no test kidney exported; both cases of a kidney on one side | equal |
| `splits_final.json` SHA-256 and the export digest (`cli/nnunet.py` `_export_digest`) equal the training record | equal: the files on E: are the export the model trained from |
| nnU-Net's 18 validation cases are the 9 validation kidneys × 2; their mean reproduces `foreground_mean` | to 1e-12 |
| B: rebuilt `_rec` and `_ref` images and labels equal the bucket's (200R, 399R) | max difference 0.0; labels equal; headers to 1.2e-5 mm; grids equal the manifest |
| C: expert mask onto the `_ref` grid | Dice 1.000 / 1.000 (mirrored 0.030 / 0.000) |
| C: `_ref` target onto the `_rec` grid | Dice 0.987 / 0.976 (mirrored 0.043 / 0.000) |
| C: `_ref` image against `_rec` image, observed voxels | NCC 0.986 / 0.992 (mirrored −0.14 / −0.47) |

**What this settles.**

- **The training data is right.** Both image sources sit in the same world orientation, and each target
  matches its image. The dirty-tree cache entry (200R, 1 of 51 `_rec` cases) equals a clean rebuild
  voxel for voxel. The other 50 come from clean commits (37 fresh at `1a9c251`, 13 cached by `6c90efd`),
  and `recon/`, `data/reslice.py`, `configs/recon/compounding.yaml` and `configs/data/trusted.yaml` are
  unchanged between all three commits.
- **The ignore label is never used.** `docs/nnunet.md` says `_rec` targets carry nnU-Net's ignore label
  "where the reference has no support"; all 102 cases have 0 ignore voxels (the reference covers every
  reconstruction grid, as B4 found). Harmless: the doc describes a path no TRUSTED case takes.
- **What 0.893 is.** The mean over 18 cases: 9 reconstructions (0.891) and 9 source volumes (0.894; higher
  on 5 of 9 kidneys, +0.004). On the reconstructions alone: the 7 healthy kidneys 0.924, the lesion
  kidneys 314L / 314R 0.739 / 0.812 (mean 0.775), patient mean 0.901. It under-segments on 7 of 9
  (predicted / expert volume 0.90). It is nnU-Net's own evaluation: on its 1 mm grid, argmax, no
  largest-component step, from reconstructions of all 240 frames (the pipeline fits 216). **It is not
  comparable with DynUNet's test Dice 0.795** (other kidneys, other scorer); the comparison waits for the
  test run (A2.6).
- **Schedule:** 250 epochs logged, 137 s each, 9.5 h; validation on the final checkpoint. Augmentation is
  nnU-Net's default, including mirroring along all three axes. That includes the beam axis, which flips
  the depth order of shadows and attenuation; `docs/nnunet.md` states it ("standard nnU-Net"), while the
  2D trainer deliberately avoids it. Worth one sentence in the report.
- **C3 (for C2):** source 3D volumes are training input for this model (Edwin's decision of 2026-11-29,
  documented). Test-time inputs stay reconstructions from the fitting frames.

**F-13 (Minor): both nnU-Net routes are labelled `FAITHFUL`.** `seg/nnunet.py:34` (3D) and
`seg/frame_nnunet.py:36` (2D frames). The code is official nnU-Net v2, but the 3D model is 1 fold of 250
epochs on the team's split (the official recipe ensembles 5 folds of 1000 epochs), and `docs/training.md`
itself says the 2D route is "Not official in two respects" (lateral-only mirroring, rotation within 15°).
HANDOFF §M asks for honest labels. Proposal: 3D `FAITHFUL` with "reduced schedule: 1 fold, 250 epochs" in
its notes and in every table row; 2D `ADAPTED`.

**F-14 (Minor): the nnU-Net version is always recorded as null.** `cli/nnunet.py` writes
`getattr(nnunetv2, "__version__", None)`; nnunetv2 2.8.1's `nnunetv2/__init__.py` is empty (checked in the
published wheel), so the field can never be filled. Fix: `importlib.metadata.version("nnunetv2")`. The
code pins 2.8.1 in `pyproject.toml`, so the training most likely used it, but the record can't show it.

Also noted: the evaluation guard (`cli/common.py`) refuses a model's training kidneys only when the model
folder has a `sonovision_training.json` with `train_subjects`; a folder trained outside
`sonovision-nnunet` is scored without the check (it fails open). This folder has the record.

## D1: the stale figures, redrawn

Nine `*_v2` figures, PNG 2666 × 1500 + SVG + JSON: charts in `presentation-figures/v2/`, patient
images in `presentation-figures/v2/trusted-images/` (DUA: slides and the report only, cited). The
first-pass figures and scripts are unchanged. Every figure gates its numbers against the records
(and against B3, B4, B6 where they apply) and asserts the claims in its text before drawing. Every
text line is checked to end inside the canvas (two footers ran off the right edge before the check).

| Figure | Kind | Script | What changed |
|---|---|---|---|
| `b2_postseg_delta_v2` | Re-caption | `scripts/d1_charts.py` | Drawn from the repo's `*-lcc` records, gated equal to B6 to 1e-9; subtitle: "Both keep only their largest component (the default since 29 Nov)"; UltraGauss-300k tie p = 0.16 (the doc's 0.156) |
| `b4_volume_support_v2` | Re-caption | `d1_charts.py` | Gate: the repo's `reference_common/*` and `reference_unobserved/*` test means equal B4's to 1e-6 for all 5 methods. The observed voxels are now drawn as "reported now" (blue) and every voxel as "reported until 29 Nov" (grey) |
| `g2_reconstructions_v2` | Re-caption | `scripts/d1_images.py` | Title "ImplicitVol's old 3D lead came from voxels no frame ever saw"; the dashed cross is "the only part now scored". Gate: the repo's `reference_common/psnr` on 263R equals B4's per-kidney value for 4 methods |
| `b2_segmenters_v2` | Re-render | `d1_charts.py` | DynUNet with its largest component: Dice 0.795, MSSD 4.6, HD95 23.7 mm. Title "DynUNet beats MedSAM2 on Dice (+0.13), not clearly on HD95 (−2.3 mm)": Dice higher on 7 of 8 kidneys (6 of 6 patients, p = 0.031); HD95 lower on 5 of 6 patients (p = 0.094) |
| `b2_seeds_v2` | Re-render | `d1_charts.py` | Seed means 0.795 / 0.743 / 0.783; 0.774 ± 0.028 over seeds with the sample std (the doc's row). Seed 0 beats seed 1 on 8 of 8 kidneys, seed 2 on 5 of 8; best of three on 5 of 8 |
| `b3_ceiling_v2` | Re-render | `d1_charts.py` | DynUNet dots with the step (0.80, 24 mm). Asserts that on HD95 both segmenters are worse than the annotators on every kidney, and on Dice on every kidney but DynUNet on 466L (0.923 vs 0.916; first pass B3 noted it) |
| `g1_gallery_v2` | Re-render | `d1_images.py` | Same picks (466L 0.92, 263R 0.77, 738R 0.73, asserted). DynUNet contours and shares from the scored `*-lcc` mask: 738R now 49 % extra (was 50 %); 263R 34 % missed |
| `g3_withheld_v2` | Re-render | `d1_images.py` | Frames grouped by the repo's own split (`support_fraction ≥ 0.95` from `rescored.json`; gate: reproduces every run's `withheld_inside/beyond_psnr` and counts exactly). 58 inside / 38 beyond on every kidney; inside compounding 35.6 dB, ImplicitVol 35.2 (ties, p > 0.2); 274 of 304 beyond frames show no kidney. The typical frames change: `linear1/0063` inside, `linear1/0010` beyond (were `0049`, `0093`) |
| `g4_surface_distance_v2` | Re-render | `d1_images.py` | New mesh cache from the `*-lcc` DynUNet masks (`E:\MIE429-data\audit-v2\derived\surfaces\`; both first-pass gates rerun and pass). HD95 under each panel 8, 19, 22 mm; the islands are gone, so the render scale is tighter. Title claims still hold (asserted) |

The chart footers now carry the TRUSTED citation (DUA Art. 5a), as `d1_psnr_vs_distance` does; the
first-pass charts predate that convention.

**How `d1_images.py` reuses the first pass.** It imports `audit/scripts/image_figures.py` and
`surface_figures.py` unchanged and, for its own run only, swaps four of their functions: the segmenter
list, the score lookup, the volume loader (pointed at the `*-lcc` segmentation) and the figure text.
So every first-pass gate and claim check runs again on the new inputs. g3 reads a B7-shaped JSON built
from the repo's split (`E:\MIE429-data\audit-v2\derived\g3_repo_split\b7\b7_crosssweep.json`). The
first-pass modules put `sonovision/src` (Arshan's checkout, `e4eeaa7`) on the path. The helpers they
use from it (`data/io.py`, `geometry/resample.py`, `eval/metrics.py`'s `psnr`, `dice` and
`surface_distances`) are unchanged on `6b58714` (`git diff` adds only `label_error_metrics`).

## A2.4 (audit B10): the freehand tier-1 table

**Question.** `docs/realism.md` ("Tier 1 results") reports compounding on four acquisitions of the 8 test
kidneys: legacy resliced sweeps, the same with the probe on the true side (`beam_world`), hand-held
sweeps with exact poses, and hand-held sweeps with tracking error. Its runs are not in the bucket. Do the
numbers reproduce, is "+1.4 dB with exact poses" an easier hold-out or a better reconstruction, and is the
3.9 dB tracking-error drop "the headroom a pose-refining method can show on this data"?

**Method.** The four runs were made locally from a `git archive` copy of `6b58714` through
`scripts/a24_launch.py` (blob-checked copy; sync and the reconstruction cache off), with the doc's commands
and `subjects=` the 8 test kidneys; the 0.6 mm volumes were built from the archive NIfTI into
`E:\MIE429-data\audit-v2\a24\data\cache\` (runs in `a24\outputs\`; 32 min for the three later runs in
parallel). Analysis: `scripts/a24_freehand.py` (about 4 min; `out/a24/a24_freehand.json`, log
`out/a24/a24_log.txt`):

1. per-frame withheld PSNR recomputed from `withheld.npz` against `withheld_rendered.npz`;
2. the table: mean ± sample std over kidneys of six recorded columns;
3. a **true-volume reference** for the tracked run: the source volume sampled at each withheld frame's
   observed (tracked) pose, scored against the frame (made at the true pose). Planned as a floor;
4. every withheld pixel by its distance to the nearest fitting pixel, at the poses the reconstructor
   knows (d1's method; band PSNR pooled over the 8 kidneys);
5. each withheld frame's tracking error at the frame centre against that of the fitting frame of the same
   sweep nearest in time (all true poses are in the withheld sweep's metadata).

**Gates (all passed):**

| Gate | Result |
|---|---|
| Legacy rerun = the reported locked baseline (`trusted-baseline-compounding-threshold`), every per-frame withheld PSNR | worst 7.1e-15 dB |
| Per-frame PSNR recomputes from the saved frames and renders, all 4 runs | 0.0 |
| Freehand withheld frames regenerate from the source volume at their true poses (`true_poses_of`, `resample_plane`) | worst 6.0e-8 |
| The doc's table: 4 rows × 6 columns, the PSNR std and the frame count, at printed precision | all equal (the freehand rows too, although the doc says its runs predate the `smooth_noise` fix) |

| Acquisition | Frames | Withheld PSNR (dB) | Withheld SSIM | 3D SSIM, whole grid | Observed | 3D SSIM, observed | 3D PSNR, observed (dB) |
|---|---|---|---|---|---|---|---|
| Legacy | 240 | 34.06 ± 0.78 | 0.873 | 0.842 | 0.78 | 0.945 | 35.4 |
| Legacy, probe on the true side | 240 | 34.52 ± 0.49 | 0.876 | 0.824 | 0.78 | 0.942 | 35.3 |
| Hand-held, exact poses | 693 | 35.45 ± 0.55 | 0.895 | 0.745 | 0.51 | 0.946 | 35.5 |
| Hand-held, tracking error | 693 | 31.60 ± 1.13 | 0.803 | 0.684 | 0.51 | 0.842 | 30.6 |

**Withheld PSNR by distance to the nearest fitting pixel** (pooled dB, with each band's share of pixels):

| Band (mm) | Legacy | Legacy, true side | Hand-held exact | Hand-held tracked | True volume at the tracked pose |
|---|---|---|---|---|---|
| 0–0.25 | 35.57 (24 %) | 35.75 | 35.36 (42 %) | 30.59 (42 %) | 28.70 |
| 0.25–0.5 | 35.14 (34 %) | 35.79 | 35.35 (48 %) | 30.97 (49 %) | 28.80 |
| 0.5–0.75 | 34.81 (13 %) | 35.44 | 34.95 (7 %) | 32.69 (7 %) | 28.55 |
| 0.75–1 | 33.94 (2 %) | 34.58 | 33.51 (2 %) | 32.26 (2 %) | 28.27 |
| 1–1.5 | 30.46 (28 %) | 30.83 | 33.02 (0.6 %) | 31.10 (0.6 %) | 28.48 |

The two legacy rows share their distances (same geometry); so do the two hand-held rows (median 0.27 mm,
p95 0.63 mm, against 0.42 and 1.37 mm for legacy).

**What this settles.**

- **"+1.4 dB with exact poses" is an easier hold-out, as the doc says, and only that.** At equal distance,
  hand-held exact sweeps score no better than resliced ones: against the like-for-like legacy row (probe
  on the true side), 0.4 to 0.5 dB *lower* in each of the three bands that hold at least 2 % of both runs'
  pixels (97 % of the hand-held pixels). Their lead comes from where the pixels are: 90 % within 0.5 mm
  against 57 %, and 0.6 % against 28 % in the 1–1.5 mm band, where legacy scores 30.5 dB.
- **The true volume is not a floor.** Sampled at the tracked pose, it scores 30.06 ± 1.49 dB per frame,
  below compounding's 31.60 on every kidney (by 0.5 to 2.7 dB); it beats compounding on only 140 of 555
  withheld frames. The tracking error drifts slowly (1 s time scale): each withheld frame's error at its
  centre is 1.44 mm (median, p95 2.5), but it differs from the nearest-in-time fitting frame's by only
  0.23 mm. The fitting frames around a withheld frame carry nearly the same offset, so the reconstruction
  there is shifted with the withheld frame's tracked pose, and the true volume is not.

**F-15 (Major for any pose-refinement claim; merged doc, no reported number uses it yet): with the
freehand variant's tracking error, withheld-frame scores reward sharing the tracker's drift.** Withheld
frames are scored at their tracked pose, as on real data. Because the drift is shared with neighbouring
fitting frames, the 3.9 dB withheld drop measures mostly the disagreement between passes, not the 1.4 mm
geometric error. A method that recovered the true poses would build something close to the true volume
and score near 30.1 dB on withheld frames, about 1.5 dB *below* unrefined compounding. So
`realism.md`'s "this is the headroom a pose-refining method can show on this data" holds for the 3D scores
(observed-region PSNR 35.5 → 30.6 dB, SSIM 0.946 → 0.842) and is backwards for withheld frames. The doc's
own twin section reaches the same conclusion for real data ("a pose-refining method … cannot show its gain
on real data through withheld frames: it needs a 3D truth"); tier 1 has the same property. **Fix:** score
pose refinement only with the 3D scores (`reference_observed/*`, or the common support); optionally add a
diagnostic withheld score at the true pose, which tier 1 carries in `metadata["frames"]`; reword the
headroom sentence. Slide: `d2_freehand`.

Not explained, recorded: on the tracked run, band PSNR rises from 30.6 dB within 0.25 mm to 32.7 dB at
0.5–0.75 mm. The nearest fitting pixel at the smallest distances may come from another pass (a revisit with
a different drift). Not tested.

## D2: new figures (1), (3) and (4)

Three new slide figures in `presentation-figures/v2/` (PNG 2666 × 1500 + SVG; numbers in `d2_charts.json`),
from `scripts/d2_charts.py`, which imports `d1_charts.py`'s style helpers so they match the `*_v2` charts.
Both cite TRUSTED in the footer. Neither shows a patient image, but both state TRUSTED numbers, so they
are for slides and the report, like the other charts.

| Figure | Plan item | Shows | Gates and asserted claims |
|---|---|---|---|
| `d2_pipeline` | D2 (1) | One kidney through the pipeline (source volume → reslice → hold out → reconstruct → segment), the four score families and what each compares, and the reference row that only scores. Title "Where each number comes from"; the subtitle names F-05 (the mask's bounding box places the sweeps) | Counts read from `trusted-dynunet-v1-seed1-test` and asserted identical on all 8 test kidneys: 240 frames (96 + 96 + 48), 215 fitting / 25 withheld, 160 × 128 px at 0.6 mm, 1 mm grid. Every text checked to stay inside its box and the canvas |
| `d2_label_errors` | D2 (4) | Per test kidney (g1's order), missed tissue left of zero and extra tissue right of it, the extra split by distance from the expert surface (≤ 3 mm, 3–10 mm, > 10 mm), for DynUNet seed 0 (largest component kept) and MedSAM2 (oracle box); a mean row with the only direct labels. Title "Two fifths of DynUNet's extra tissue is over 1 cm from the kidney" | A2.1's Dice and HD95 equal the run records; extra − missed = predicted − reference volume (1e-9); every segmentation one component; claims asserted (DynUNet's volume-weighted far share in [0.375, 0.425): 0.418; MedSAM2's larger, and more than twice the far volume: 45.5 vs 17.9 ml). No two texts overlap (checked) |
| `d2_freehand` | D2 (3) | Left: one hand-held sweep of the tracked run (263L): the probe's four passes over 130 mm, and its tracking error at the frame centre against time, withheld frames marked on the slowly drifting curve. Right: withheld PSNR by distance to the nearest fitting pixel for resliced (probe on the true side), hand-held exact and hand-held tracked, over a grey band for the true volume at the tracked pose. Title "Tracking error hides from withheld frames: compounding beats the true volume" (F-15) | From A2.4's gated JSON. Asserted: true volume below compounding on 8 of 8 kidneys; medians 1.4 / 0.2 mm; 30.1 vs 31.6 dB; hand-held exact ≤ resliced in every band with ≥ 2 % of both runs' pixels. Bands drawn only with ≥ 20,000 pixels |

Colours follow g4's diverging arms (missed = blue `#519ced`; extra = red, darker = farther: `#ee9b94`,
`#d04947`, `#721c1d`). The two poles pass the validator as a pair; the red ramp passes `--ordinal`
(monotone lightness, one hue). The two light steps sit below 3:1 against white, so the legend and the
labelled mean row carry the values.

## A2.6 (audit B12): nnU-Net 3D on the test split (fold 0; added 2026-11-30, night)

**Question.** The first nnU-Net test results reached the bucket on 30 Nov at 19:53 EST (listing
`listings/bucket_2026-11-30d.txt`, 863 new objects). Do the numbers reproduce from the saved files? Were
the test kidneys kept out of every choice? How does nnU-Net compare with DynUNet on the same kidneys,
reconstructions and post-processing?

**Runs** (each `<run>/<kidney>/` has `metrics.json`, `segmentation.nii.gz`, `foreground_probability.nii.gz`):

| Run | What |
|---|---|
| `trusted-nnunet3d-v1-val` | The 9 validation kidneys on compounding. `scripts/tune_foreground_threshold.py` (run from `eb5560f`, PR #25's head) chose the softmax threshold on it: `threshold.json`, 0.2 with the largest-component step |
| `trusted-nnunet3d-v1-test-lcc` | The 8 test kidneys on compounding, locked protocol v1, argmax labels + largest component |
| `postseg-{implicitvol,ultragauss100k,ultranerf}-nnunet3d-lcc` | The same model on the neural volumes the DynUNet post-segmentation runs used |
| `<test run>/<kidney>/rescored.json` | `scripts/score_threshold_variants.py`: `tuned/*` (p > 0.2 + largest component) and `nolcc/*` (p > 0.5, no component step) |
| `fp-analysis/nnunet3d_vs_dynunet.json`, `nnunet3d_true_volume_test.json` | The team's comparison and nnU-Net on the source volumes; no script for either in the bucket or any fetched branch |

**Method** (`scripts/a26_nnunet.py`; `score` 6 min per kidney, run as 4 processes, about 15 min in all;
`analyse` seconds; outputs in `out/a26/`). Downloaded 210 MB (records, segmentations, probabilities, the
test run's compounding volumes) to `E:\MIE429-data\audit-v2\outputs\`. The model checkpoint (816 MB) was
hashed while streaming from the bucket: not saved, never unpickled.

**Gates: 21 of 21 passed.**

- **Reproduction.** `score_labels` (identical in `6b58714`, `351afef` and `eb5560f`; A2.1 verified it) on 32
  segmentations × 3 label rules reproduces `metrics.json` and `rescored.json` exactly (difference 0.0):
  Dice, MSSD, HD95 and the six label-error metrics. A NumPy Dice agrees. Each run's own labels equal
  `threshold_probability(p, 0.5)` + largest component exactly, and an independent SimpleITK largest component.
- **Provenance.** All runs are at `2b8fe65`. The validation run is clean. The four test runs carry
  uncommitted edits to `cli/nnunet.py` and its test, and their recorded diff hash equals `git diff 2b8fe65
  351afef` byte for byte. That commit is Edwin's F-14 fix (committed 19:10, fetched 20:13). It changes only
  `train()`, so inference ran the committed code. The `git_diff.patch` the runs name is not in the bucket.
- **Model.** All 41 segmentations (9 validation + 32 test) record one checkpoint SHA-256 (`77f6df07…`). It
  equals the bucket's fold-0 `checkpoint_final.pth`, uploaded at 08:40 EST, a minute before the first run.
  Inference settings are identical throughout: `3d_fullres`, fold 0, mirroring on all three axes, tile step
  0.5, argmax, largest component.
- **Splits.** Every run's `splits.json` equals `trusted-dynunet-v1`'s (the split A2.3 matched to the training
  record). Test = the 8 test kidneys, none with a lesion. Validation = the 9 validation kidneys, including
  lesion kidneys 314L and 314R.
- **Config.** Against each DynUNet counterpart run, only `seg.*`, the run name and folders, and the last
  invocation's subject/checkpoint change. The keys the older runs predate (`nnunet.*`, support grid 1 mm,
  margin 2 mm, `label_errors`) are covered by the next gate.
- **Same reconstruction.** 3,756 non-segmentation metrics (withheld, 3D reference, coverage, common support)
  equal the DynUNet counterpart runs' exactly. The 24 neural kidneys name the same reconstruction checkpoint
  (path and SHA-256). The 8 compounding volumes equal the locked baseline's voxel for voxel.
- **Threshold.** The rule recomputes to 0.2 from `threshold.json`. It was tuned only on validation subjects of
  the model's split. Its 0.5 column equals the validation run's own Dice exactly (so the tuning script scored
  like the pipeline). Every `rescored.json` names this `threshold.json` by SHA-256.
- The run's `summary.json` means equal the per-kidney means; its std is the sample std (F-07's fix holds).

**Results** (8 test kidneys, 6 patients; exact patient sign-flip test, where p = 0.031 is the floor and means
all 6 patients agree):

| On compounding | Dice | MSSD (mm) | HD95 (mm) | Patients better than DynUNet (Dice / MSSD / HD95) |
|---|---|---|---|---|
| DynUNet seed 0, largest component | 0.795 | 4.58 | 23.7 | – |
| MedSAM2, oracle box | 0.661 | 6.37 | 25.9 | 0 / 1 / 1 of 6 |
| **nnU-Net 3D, argmax + largest component** | **0.920** | **1.45** | **4.3** | **6 / 6 / 6 of 6 (p = 0.031 each)** |
| nnU-Net 3D, threshold 0.2 (tuned on validation) | 0.923 | 1.40 | 4.2 | 6 / 6 / 6 of 6 |
| Annotator 1 vs Annotator 2 (B3, 0.6 mm) | 0.947 | 1.03 | 2.9 | |
| Each annotator vs STAPLE (B3, mean of the two) | 0.972 | 0.57 | 1.9 | |
| STAPLE through the 1 mm grid (B3, nearest) | 0.985 | 0.27 | 0.7 | |

1. **nnU-Net beats DynUNet on every metric for all 6 patients, on every reconstruction, and against each of
   DynUNet's three seeds.** Dice is +0.13 to +0.20 better and HD95 21 to 33 mm better. Seed 0 is DynUNet's
   best seed (F-04), so the comparison is conservative.
2. **Its errors are small and close to the kidney.** The prediction is one connected piece on 31 of 32
   volumes before the component step (Ultra-NeRF 263R has two), so the largest-component step changes
   nothing: own labels = `nolcc` on 31 of 32. No kidney has extra tissue more than 10 mm out (DynUNet: 42 %
   of its extra volume, A2.1). nnU-Net misses more than it adds on 6 of 8 kidneys (17.1 ml missed vs 9.4 ml
   extra on average; predicted volume 0.95 × the expert's).
3. **Against the annotators.** On average nnU-Net is below the two annotators' agreement (Dice 0.920 vs
   0.947, HD95 4.3 vs 2.9 mm). On all three metrics it is at or above that agreement on 3 of 8 kidneys
   (466L, 466R, 711L), the three where the annotators disagreed most (A1 vs A2 Dice 0.916, 0.958, 0.915).
   Caveat: nnU-Net is scored against STAPLE, which is built from A1 and A2. "Annotator vs STAPLE" is the
   like-for-like row but favours the annotators; "A1 vs A2" is the fairer human band.
4. **With nnU-Net, the choice of reconstructor nearly stops mattering.** Compounding vs ImplicitVol: Dice
   +0.003 (5 of 6 patients, p = 0.094), MSSD −0.06 mm (6 of 6, p = 0.031), HD95 −0.3 mm (5 of 6). Compounding
   vs UltraGauss-100k: Dice +0.001 (5 of 6, p = 0.094), HD95 −0.08 mm (4 of 6). With DynUNet the same gaps
   were +0.067 and +0.025 Dice (6 of 6). F-01's ranking survives (compounding never loses), but the gap
   shrinks to the size of the noise. Ultra-NeRF stays 0.035 lower (6 of 6; striped display surrogate).
   Caveat: nnU-Net's training reconstructions were compounding (A2.3), as DynUNet's were.
5. **The tuned threshold does not measurably help.** 0.2 is the lowest value on the grid (0.20 to 0.80), so
   the validation optimum may lie lower. The validation gain over 0.5 is +0.0044, mostly from the lesion
   kidneys (314L +0.015, 314R +0.009); the healthy validation kidneys alone also pick 0.2 (+0.0022). On test:
   +0.004 Dice, 4 of 6 patients, p = 0.25. The rescore log's "no-LCC" column is threshold 0.5 *without* the
   component step. Since nnU-Net's labels are one piece, the whole "tuned vs no-LCC" difference comes from
   the threshold and none from the component step.
6. **O2 and O4.** Withheld outline Dice: 0.900 (DynUNet 0.697). Inference: 2.8 s per kidney on an RTX 2070
   (DynUNet 1.6 s). *Corrected 2026-11-30 (late night): this line first said "on the L4". The L4 trained the
   model; every inference run's `environment.json` records an RTX 2070, as do DynUNet's.*
7. **The `fp-analysis` files.** In `nnunet3d_vs_dynunet.json`, Dice, MSSD and HD95 equal the nnU-Net own
   records and DynUNet seed 0's largest-component records exactly, so the comparison is like for like. Its
   `fp_ml`, `fn_ml` and `gt_ml` are not the pipeline's: `gt_ml` differs from the pipeline's reference volume
   by −0.07 to +1.62 ml (another grid). Quote `metrics.json`'s label errors instead.
   `nnunet3d_true_volume_test.json` (nnU-Net on the source volume: mean Dice 0.914; compounding is at or
   above it on 6 of 8 kidneys) cannot be checked: no segmentations and no script exist in the bucket or any
   fetched branch.

**No defect and no new numbered finding.** F-13 still applies (`segmentation.method.status` is
`faithful_integration`); F-14 is fixed on the branch (`351afef`), and every run's `environment.json`
records nnunetv2 2.8.1 anyway.

**How to quote it** (slides and report):

- "nnU-Net 3D (official nnunetv2 code, one fold of a reduced 250-epoch schedule), trained on the 42 training
  kidneys' reconstructions *and their source 3D volumes*: Dice 0.92 ± 0.03, MSSD 1.4 mm, HD95 4.3 mm on 8
  healthy test kidneys from 6 patients; better than DynUNet for all 6 patients."
- Put the two annotators beside it (0.947, 2.9 mm), and the healthy-only note.
- Headline the argmax result. The tuned 0.923 adds nothing measurable, and its threshold sits at the edge of
  the grid.
- The comparison with DynUNet changes the recipe and the training data together (nnU-Net also trained on
  source volumes, a C3 question for C2). It shows that nnU-Net's setup is better, not why.
- Never set nnU-Net's validation 0.893 against its test 0.920. They are different kidneys, and validation
  includes 314L/R.

**For Edwin (A2.7):** the `git_diff.patch` files weren't uploaded, although sync includes `*.patch`;
`rescored.json` doesn't record its commit (`threshold.json` does: `eb5560f`); extend the threshold grid
below 0.2 if tuning stays; the script and segmentations behind `nnunet3d_true_volume_test.json`; and
`fp-analysis`'s volumes come from another grid.

## A2.6 for the frames route: the validation runs (added 2026-11-30, late night)

**Question.** The frames-route runs reached the bucket on 30 Nov at 20:51–20:55 EST (listings `e`–`g`; 5,119
objects since 20:09, none removed or changed; see [STATUS.md](STATUS.md), "Fourth listing"). They were made
on 29–30 Nov and pushed by hand after their own sync failed. All are **validation runs**: the team's gate and
model choice use the 9 validation kidneys (6 patients), and no test kidney has been scored
(`selection.json`: `test_runs_started: false`). So the test-split part of A2.6 still waits. Checked here: do
the validation numbers reproduce, were the choices made on validation only and by rules written down first,
and what do the comparisons support?

**Runs:**

| Run | What |
|---|---|
| `trusted-frames-dynunet-v1{,-seed1,-seed2}` | The 2D DynUNet "parity" recipe, 50 epochs, 3 seeds (`eb5560f`, clean) |
| `trusted-frames-resnet34unet` | U-Net on an ImageNet ResNet-34 encoder, 40 epochs (`83663e6` + uncommitted edits; `git_diff.patch` uploaded) |
| `nnunet/Dataset511_TrustedKidneyFrames2D/…` | nnU-Net 2D, ResEnc M plans at a 5 GB target (batch 101, for an 8 GB RTX 2070), 250 epochs, lateral mirroring only, fold 0 |
| `frames-compounding-*-val*` (13 runs) | The frames route on the 9 validation kidneys: 2D DynUNet × 3 seeds (last) and seed 0 at epoch 19; ResNet34-UNet at 7 checkpoints; nnU-Net 2D best and final |
| `frame-route-comparison/` | `val_gate.json` (the frames-vs-volume gate), `selection.json` (checkpoint and model choice), `paired_val.json` (`scripts/paired_bootstrap.py --out`), `val_field_of_view.json` (314L). No script in the bucket or any fetched branch writes the first, the combined second or the last |

**Method** (`scripts/a26_frames.py`; `refs` 1.5 min per kidney, `score` about 17 min per kidney, run as 5
processes, about 50 min in all; `analyse` seconds; outputs in `out/a26f/`). The validation kidneys have no
0.6 mm cache on E:, so `refs` rebuilds each reference from the archive's STAPLE mask with the repo's
`downsample_volume(·, 2)` (B3 showed this equals the cache voxel for voxel), and both annotators' masks the
same way for the human band. `score` uses `score_labels` from `d9cbd65` (Dice, MSSD, HD95 and thresholding
are unchanged since `eb5560f`; the newer copy only adds `false_positive_within_3mm_fraction`, gated where a
record has it). The 13 checkpoints the runs name (2.3 GB) were hashed while streaming: not saved, never
unpickled.

**Gates: 29 of 29 passed** (`out/a26f/analyse_log.txt`).

- **Reproduction.** 126 segmentations (13 frames runs and the nnU-Net 3D validation run, × 9 kidneys)
  reproduce every recorded Dice, MSSD, HD95 and label-error value exactly (difference 0.0; the newer
  `false_positive_within_3mm_fraction` too, in the runs from `28badcd` on that record it). A NumPy Dice
  agrees. Each run's labels equal `threshold_probability(p, 0.5)` + largest component and an independent
  SimpleITK component, voxel for voxel. The 4 `threshold.json` files' whole grids (16 thresholds × 9 kidneys)
  reproduce exactly, and their 0.5 column equals each run's own Dice.
- **References.** The 0.6 mm STAPLE rebuilt from the archive lies on every run's recorded evaluation grid,
  and its volume equals every recorded `reference_volume_ml`.
- **Provenance, splits, model, reconstruction:** see items 7 and 8 below (all gated).
- **The team's comparison files.** `val_gate.json` (the four frames rows, the 3-seed mean and sample SD,
  the tuned thresholds), every validation entry in `selection.json`, every mean, difference and interval
  in `paired_val.json` (rerun with the repo's `paired_bootstrap`, same seed) and `val_field_of_view.json`'s
  volume, support and Dice columns reproduce from the records. The selection rules, re-applied with the
  repo's `tie_band`, `choose_checkpoint`, `choose_candidate` and `spearman`, give the recorded choices.

**Results** (9 validation kidneys from 6 patients; 314L and 314R have lesions, so the 7 healthy kidneys come
from 5 patients and the exact test's floor there is p = 0.0625; "patients" = patient-mean Dice better, exact
sign-flip p):

| Validation, on compounding | Dice (9) | Dice (7 healthy) | MSSD (mm) | HD95 (mm) | O2 withheld Dice | Seg. time (s) | Patients ahead of volume DynUNet | Patients ahead of nnU-Net 3D |
|---|---|---|---|---|---|---|---|---|
| Volume route, DynUNet seed 0 (`trusted-dynunet-v1-val`, **not in the bucket**) | 0.818 | 0.852 | 4.15 | 20.7 | – | – | – | 0 of 6 |
| Volume route, nnU-Net 3D (argmax + largest component) | **0.889** | **0.923** | **2.27** | **10.2** | **0.852** | **2.8** | 6 of 6 (p = 0.031; 9 of 9 kidneys) | – |
| Frames, 2D DynUNet parity, last epoch (seeds 0 / 1 / 2) | 0.690 / 0.750 / 0.699 | 0.802 / 0.831 / 0.758 | 6.36 / 5.14 / 5.38 | 24.5 / 21.2 / 20.8 | 0.648 / 0.713 / 0.631 | 43–54 | | |
| Frames, ResNet34-UNet, last (its chosen checkpoint) | 0.836 | 0.873 | 3.36 | 13.5 | 0.796 | 46 | 5 of 6 (p = 0.25) | 0 of 6 (p = 0.031) |
| Frames, nnU-Net 2D, final (**the team's choice**) | 0.822 | 0.851 | 4.12 | 18.7 | 0.772 | 59 | 4 of 6 (p = 1.0) | 0 of 6 (p = 0.031) |
| Annotator 1 vs Annotator 2 (0.6 mm) | 0.930 | 0.932 | 1.38 | 4.9 | | | | |

Every run, the inference runs of nnU-Net 3D included, records an NVIDIA RTX 2070, so the times compare. The
frames route segments 215 frames one at a time and then fuses them.

1. **The parity recipe fails the team's gate, as recorded.** Its three seeds score 0.690–0.750 against the
   volume route's 0.818, and it overfits (training 2D Dice 0.94, validation 0.70). Its collapse on 314L
   (0.04–0.28) pulls every mean down.
2. **The two better frame models tie the volume DynUNet and trail nnU-Net 3D for all 6 patients.**
   nnU-Net 3D beats nnU-Net 2D on 9 of 9 kidneys and ResNet34-UNet on 8 of 9 (314R: 0.809 vs 0.814). On the
   7 healthy kidneys the frame models are 0.050 and 0.072 lower (0 of 5 patients ahead; p = 0.0625, the
   floor). Validation chose the frame models' checkpoints and the model, so their validation scores are
   optimistic. nnU-Net 3D is scored at its untuned 0.5 rule and final checkpoint, so its lead is if anything
   understated. Only the test runs can settle it.
3. **The selection followed rules written down first, and the repo's own functions reproduce every choice.**
   The rules were committed in `0b870df` at 07:02 UTC on 30 Nov. That was after the three parity seeds'
   validation runs (started 04:38–04:57 UTC; the tie band needs their scores, and the unit test hard-codes
   them) and before any candidate's: ResNet34-UNet's checkpoint runs started from 07:17 UTC, nnU-Net 2D's at
   23:58 UTC, and the choice was locked at 00:23 UTC on 1 Dec. With the band
   B = max(2 × SD, 0.025) = 0.0646 (sample SD of the 3 seeds): ResNet34-UNet's 7 checkpoints all tie (0.832 to
   0.851), so the rule takes `last`; nnU-Net 2D's two tie, so `final`; the two models tie (gap 0.013), so the
   simpler, nnU-Net 2D; the SAM 2 U-Net is not trained (gap below B). The 2D-proxy Spearman ρ = 0.964
   reproduces. **A judgement, not a defect:** B is twice the seed spread of a recipe that overfits, from 3
   seeds, so it is wide. It swallows the whole checkpoint spread and nearly the gap to nnU-Net 3D (0.067).
   "Tie" here means "within the parity recipe's seed noise". The team states this in `selection.json`.
4. **F-12 in practice.** `paired_val.json`'s bootstrap "excludes zero" in 4 of its 9 comparisons. The exact
   patient-level test supports 3 of them, each with all 6 patients agreeing (p = 0.031): ResNet34-UNet over
   the parity seed 0, nnU-Net 3D over nnU-Net 2D, nnU-Net 3D over ResNet34-UNet. The fourth, ResNet34-UNet's
   lower MSSD than the volume DynUNet's, holds on 8 of 9 kidneys but 5 of 6 patients (p = 0.16). With the
   exact test the conclusions above stand; with the bootstrap one claim too many would be made.
5. **New F-16 (Minor):** `paired_bootstrap`'s `first_better_subjects` counts kidneys where the first run's
   value is *higher* (`eval/paired.py:63`), whatever the metric's direction. For MSSD, HD95 and the error
   volumes, lower is better, so the field reads backwards: `paired_val.json` gives ResNet34-UNet's MSSD
   `first_better_subjects: 1` where it is better on 8 of 9 kidneys, and 5 instead of 4 for both error
   volumes. Three of its nine entries are wrong; the Dice entries are right. Fix: pass the metric's
   direction, or rename the field `first_higher_subjects`.
6. **314L is a special case and the team treats it as one.** It is a lesion kidney of 452 ml (the others
   133–297 ml). Its mask touches the 96 × 77 mm frame's lateral edge in 85 % of its frames (the team's
   `val_field_of_view.json`, not recomputed; that file's volume, support and Dice columns match the records),
   only 94.4 % of it lies inside the frames route's label support (the other kidneys: 99.5–100 %), and the two annotators
   disagree on it (Dice 0.893, HD95 17.4 mm; on the others 0.889–0.964 and 2.0–5.5 mm). The team keeps it in
   every mean and reports with and without it.
7. **Provenance.** Every evaluation run is clean, at `eb5560f`, `28badcd`, `5abfdde` or `d9cbd65`, all in
   `d9cbd65`'s history, with one split file (`trusted-dynunet-v1`'s). Every frame model trained on the 42
   training kidneys and validated on the 9 validation kidneys; no test kidney was loaded (the data module
   refuses: `frame_seg_data.py:286-330`). The dirty ResNet34-UNet training run's uploaded `git_diff.patch`
   hashes to its recorded `diff_sha256`, and applied to `83663e6` it gives `f819e6f` exactly in all 31
   patched files. That commit landed 14 s after training started and adds only 7 test files besides, so the
   training ran committed code. Each run's recorded checkpoint SHA-256 (one per run, the same in all 9
   kidneys) equals the bucket file's. The reconstruction metrics are identical across the 14 runs and equal
   the locked compounding baseline's records.
8. **Smaller provenance slips (for A2.7).** The three frames-route `threshold.json` files record commit
   `65cb4c8`, a `main` merge that doesn't contain the tuning script: the script records `git rev-parse HEAD`
   of the folder it runs in, with no dirty flag. The values reproduce exactly anyway. nnU-Net 2D's export ran
   from a dirty `83663e6` with no diff recorded (the export isn't in the bucket, so its digest can't be
   checked), and its training record still says `nnunetv2: null` (it predates F-14's fix; the inference runs
   record 2.8.1).

**One new minor finding (F-16), no defect in any number.** F-13 applies to nnU-Net 2D too
(`faithful_integration`; the team's doc says the route is "not official in two respects").

**How to quote it** (validation only, until the test runs exist):

- "On the 9 validation kidneys (6 patients), the frames route with a ResNet-34 or nnU-Net 2D frame model
  ties the volume route's DynUNet (Dice 0.836 and 0.822 vs 0.818; 5 and 4 of 6 patients ahead) and trails
  nnU-Net 3D for all 6 patients (0.889)."
- Say that these kidneys chose the frame models, and put the annotator band (0.930) and the lesion note
  beside it.
- Never set these validation numbers beside test numbers (nnU-Net 3D: 0.889 validation vs 0.920 test).

**For Edwin (A2.7):** upload `trusted-dynunet-v1-val` (the comparison's volume-route reference row and 4 of
the 9 paired comparisons rest on it; they are internally consistent); F-16; F-12's fix before the test claims
(claim only what the exact patient test supports; with 6 test patients that means all 6 agree); the scripts
behind `val_gate.json`, the combined `selection.json` and `val_field_of_view.json`; record the commit (and
dirty flag) of the tuning script itself; record the nnU-Net 2D export's diff.

## Rerun

From `MIE429/`, Git Bash, `PY=.venv-sonovision/Scripts/python.exe`. Scratch copies of the repo:
`git -C sonovision archive <commit> | tar -x -C <scratch>/src_<commit>` for `6b58714` and `d9cbd65`.

```bash
# A2.8 (1 min)
"$PY" -I -B -u audit-v2/scripts/a28_bootstrap.py audit/out/b1/records_long.csv E:/MIE429-data/audit-v2/outputs \
  audit/out/b2/b2_paired.json <scratch>/src_d9cbd65/src audit-v2/out/a28 > audit-v2/out/a28/a28_log.txt
# A2.1 (about 17 min as 4 processes of 2 kidneys; 55 s per segmentation)
"$PY" -I -B -u audit-v2/scripts/a21_scorer.py E:/MIE429-data/audit-v2/outputs E:/MIE429-data/audit/outputs \
  E:/MIE429-data/audit/cache/trusted <scratch>/src_6b58714/src <scratch>/src_d9cbd65/src audit-v2/out/a21 --kidneys 263L,263R
"$PY" -I -B audit-v2/scripts/a21_scorer.py <same six arguments> --combine
# D1 charts (seconds) and images (g1 50 s, g2/g3 seconds, g4 40 s; --recompute rebuilds g4's cache, 3 min)
"$PY" -I -B audit-v2/scripts/d1_charts.py E:/MIE429-data/audit-v2/outputs audit/out presentation-figures/v2
"$PY" -I -B -u audit-v2/scripts/d1_images.py E:/MIE429-data/audit E:/MIE429-data/audit-v2 audit/out \
  presentation-figures/v2/trusted-images --only g1,g2,g3,g4
# Repo runs (A2.2, A2.4): always through the launcher, which checks the copy against the commit's blobs and
# refuses unless sync.after_run=null and cache.reconstructions=off are passed. <copy> = <scratch>/src_<commit>.
"$PY" -I -B -u audit-v2/scripts/a24_launch.py <copy> <commit> sonovision <hydra overrides...> \
  paths.data_root=E:/MIE429-data/audit-v2/a24/data paths.output_root=E:/MIE429-data/audit-v2/<a22|a24>/outputs \
  data.root=E:/MIE429-data/audit/trusted/TRUSTED_dataset_for_nsd experiment_name=<name> \
  cache.reconstructions=off sync.after_run=null          # TRUSTED runs also pass subjects=[263L,...]
# A2.2 identity check on a frames-route run with seg.frame_segmenter.low=0.0 high=1.0 (seconds)
"$PY" -I -B audit-v2/scripts/a22_identity.py <scratch>/src_d9cbd65 <run dir> audit-v2/out/a22/<name>.json
# A2.3 (part A seconds; parts B and C 3 min per kidney; needs src_1a9c251)
"$PY" -I -B -u audit-v2/scripts/a23_nnunet.py E:/MIE429-data/audit-v2 E:/MIE429-data/audit/outputs/trusted-dynunet-v1/splits.json \
  E:/MIE429-data/audit-v2/trusted_a23/TRUSTED_dataset_for_nsd <scratch>/src_1a9c251 audit-v2/out/a23   # --skip-rebuild: part A only
# A2.4 analysis of the four tier-1 reruns (--runs legacy,... for a subset)
"$PY" -I -B -u audit-v2/scripts/a24_freehand.py <scratch>/src_6b58714 E:/MIE429-data/audit-v2/a24 E:/MIE429-data/audit/outputs audit-v2/out/a24
# D2 figures (seconds)
"$PY" -I -B audit-v2/scripts/d2_charts.py audit-v2/out/a21/a21_scorer.json E:/MIE429-data/audit-v2/outputs \
  E:/MIE429-data/audit/outputs presentation-figures/v2      # --only label_errors,pipeline
# A2.6 nnU-Net (score: 6 min per kidney, run 4 processes; analyse: seconds; needs src_eb5560f).
# <sha> = the bucket's checkpoint, hashed while streaming:
#   aws s3 cp s3://<bucket>/outputs/nnunet/Dataset501_TrustedKidney3D/<trainer dir>/fold_0/checkpoint_final.pth - | sha256sum
"$PY" -I -B -u audit-v2/scripts/a26_nnunet.py score E:/MIE429-data/audit-v2/outputs E:/MIE429-data/audit/cache/trusted \
  <scratch>/src_eb5560f/src audit-v2/out/a26 --kidneys 263L,443R
"$PY" -I -B -u audit-v2/scripts/a26_nnunet.py analyse E:/MIE429-data/audit-v2/outputs E:/MIE429-data/audit/cache/trusted \
  <scratch>/src_eb5560f/src audit-v2/out/a26 --audit-outputs E:/MIE429-data/audit/outputs --repo sonovision \
  --b3 audit/out/b3/b3_ceilings.json --checkpoint-sha <sha>
# A2.6 frames route, validation (needs src_d9cbd65). refs: 1.5 min per kidney (3 GB each); score: about 17 min
# per kidney (run 3-5 processes; the 4 runs with a threshold.json take 2.5 min each); analyse: seconds
"$PY" -I -B -u audit-v2/scripts/a26_frames.py refs E:/MIE429-data/audit-v2/trusted_val/TRUSTED_dataset_for_nsd/US_DATA/US_masks \
  E:/MIE429-data/audit-v2/derived/val_refs <scratch>/src_d9cbd65/src audit-v2/out/a26f --kidneys 314L,314R
"$PY" -I -B -u audit-v2/scripts/a26_frames.py score E:/MIE429-data/audit-v2/outputs E:/MIE429-data/audit-v2/derived/val_refs \
  <scratch>/src_d9cbd65/src audit-v2/out/a26f --kidneys 314L,314R
"$PY" -I -B -u audit-v2/scripts/a26_frames.py analyse E:/MIE429-data/audit-v2/outputs E:/MIE429-data/audit-v2/derived/val_refs \
  <scratch>/src_d9cbd65/src audit-v2/out/a26f --repo sonovision \
  --baseline E:/MIE429-data/audit/outputs/trusted-baseline-compounding-threshold \
  --ckpt-sha E:/MIE429-data/audit-v2/listings/checkpoint_sha256_2026-11-30.txt
```

With `core.autocrlf=true`, `git archive` writes text files with CRLF; the launcher's blob check compares
after CRLF → LF (Python and YAML read both identically) and records how many files needed it.
