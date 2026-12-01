# SonoVision repo audit, second pass: status (2026-11-30, revised after the second fetch)

Arshan Ghanbari · 2026-11-30 · code at `origin/main` = `6b58714` (60 commits after the audited
`e4eeaa7`; unchanged by the second fetch at 13:52 EST and the third at 20:13); open branches up to `d9cbd65`
(and `feat/nnunet-3d` at `351afef` since the third fetch); bucket listed seven times on 2026-11-30 (the last at
20:55, with the frames-route validation runs). Shareable version (wins for wording):
[SonoVision repo audit, second pass: status and plan](https://claude.ai/artifact/VdtsZz2E49gxpZMYMccXxH)
(Claude Doc, private until Arshan shares it). Plan: [PLAN.md](PLAN.md) (approved 2026-11-30).
Results of the second pass: [FINDINGS.md](FINDINGS.md). First pass: [../audit/FINDINGS.md](../audit/FINDINGS.md) (not edited).

## Answer

The team fixed what the first pass found. PR #22 (`fix/audit-phase-a`, merged 2026-11-29 19:23)
addresses all eleven findings. Every regenerated TRUSTED number in `results_trusted.md` reproduces
from the run records and equals the first pass's independent recomputation (369 checks, all within
printed precision). 8 findings resolved, 3 partly; O2's outline Dice and the human band are open.
9 of 19 slide figures need a re-caption or re-render. Nine areas merged or opened since 2026-11-29
are new to the audit, so a second pass is worth running.

**Second fetch (2026-11-30 13:52 EST): this answer stands.** `main` did not move, no bucket object
changed, and the branch code leaves Dice, MSSD, HD95, the protocols, common support and the results
docs untouched. One candidate finding (the new paired bootstrap resamples kidneys, not patients) and
one new result (nnU-Net 3D, validation only) came in; see "Revision".

**Evening of 2026-11-30 (sessions 3 and 4): the new areas below are now audited.** A third bucket listing
(`listings/bucket_2026-11-30c.txt`) is byte-identical to the second; `main` still `6b58714`. Done:
`score_labels` (A2.1, no defect), the paired bootstrap (A2.8, F-12), the frames route and frame models
(A2.2, no defect), nnU-Net 3D (A2.3, F-13, F-14), freehand tier 1 (A2.4, reproduced locally, F-15), the 9
stale figures (D1) and three new ones (D2). Still unaudited: the UltraBones twin and bone segmenter. All
results are in [FINDINGS.md](FINDINGS.md); this file is kept as the status when the pass began.

## Revision: the second fetch (2026-11-30 13:52 EST)

**Refs** (reflog and `FETCH_HEAD`): `origin/main` still `6b58714`. `feat/nnunet-3d` `1a9c251` →
`2b8fe65` (+3: `5291f2d` CLI `finish_export` and a planner memory target; `f32562b` nnU-Net 2D
predicts one case per frame; `2b8fe65` loads a fold's weights once). New `feat/frame-route-backbones`
(`d9cbd65`; "Review fixes for PR #27" in `5abfdde`, so PR #27). It contains `feat/frame-route-model`
(PR #25, `eb5560f`, unchanged) and merges `feat/nnunet-3d`, so it is the superset of every open
branch. Its own commits: `b4ac8d0` backbones, `70d9e52` training, `f819e6f` nnU-Net 2D frames,
`51de5d3` paired bootstrap and label-error additions, `0b870df` selection and docs, `28badcd` SAM 2
Hydra state, `5abfdde` review fixes. No other branch moved. Local branches untouched.

**Does any first-pass verdict change if the branches merge?** Every file the first pass verified was
compared between `main` and `d9cbd65`:

| Area | Branch change | Effect |
|---|---|---|
| `eval/metrics.py` | `51de5d3`: adds `false_positive_within_3mm_fraction` to `label_error_metrics` (and `BOUNDARY_DISTANCE_MM = 3.0`) | Dice, MSSD, HD95 unchanged (`dice`, `surface_distances` untouched). A2.1 gains one metric |
| `eval/segmentation.py` | `51de5d3`: adds `shared_false_positive_fraction`, `empty_frame_false_positives` | `score_labels` unchanged. A2.1 gains two scoring-only extras |
| `eval/paired.py`, `scripts/paired_bootstrap.py` (new) | Percentile bootstrap of the mean per-subject difference, 10,000 resamples; rule "better only if the 95 % interval excludes zero"; subjects = the 8 test or 9 validation kidneys | **Candidate F-12** (below) |
| `eval/selection.py` (new), `select_frame_checkpoint.py` | Checkpoint and model choice on validation subjects; tie band max(2 × seed SD, 0.025); latest checkpoint / simplest model within the band | Helps F-04 going forward. Check where the seed SD comes from (A2.2) |
| `eval/thresholds.py`, `tune_foreground_threshold.py` | Requires the tuning run's split to equal the model's training split, and every subject to be in its validation list | Helps F-04 going forward |
| `training/seg_data.py` | `fb217d6` (already on PR #26 at the first status): DynUNet's subject preparation moved into `reconstructed_training_subject`, shared with the nnU-Net export | Pure refactor: same reconstruction, target and `-1` outside support. Recorded DynUNet results stand |
| `seg/fusion.py`, `seg/frames.py` | Training-subject guard, nnU-Net 2D frames, 2.5D | Frames route only (A2.2) |
| `configs/seg/nnunet.yaml`, `frames_*.yaml` | `keep_largest_component: true` on every new segmenter | F-02's fix carries over |
| `pipeline.py`, `eval/protocols.py`, `eval/support.py`, `eval/results_table.py`, `cli/results.py`, `configs/sync/default.yaml`, `configs/data/trusted.yaml`, `docs/results_trusted.md` | None | F-01, F-03, F-05 to F-11 unaffected; `DEFAULT_METRICS` and the `--split` bug unchanged |
| `docs/evaluation.md` | The "Tools" list under the frames route (rescoring scripts, the bootstrap, the ceiling) | The locked protocol section is unchanged |

**Candidate F-12 (statistics, unmerged).** `paired_bootstrap` resamples kidneys as independent. The 8
test kidneys come from 6 patients (263 and 466 give both kidneys); the 9 validation kidneys also come
from 6 (314, 418 and 948 give both). The first pass's B2 tests resampled patients and used the exact
sign-flip test, whose smallest possible p with 6 patients is 0.031. Kidney-level intervals are
narrower, so "the interval excludes zero" passes more easily, and a percentile bootstrap with 8
values under-covers anyway. Not yet measured: A2.8 recomputes B2's comparisons both ways. No
reported number uses the bootstrap yet.
**Update (A2.8, 2026-11-30): confirmed as F-12, with a different cause.** Kidney-level and
patient-level intervals are equally wide; the rule fires about 11 % of the time on noise because 6–8
values are too few for a percentile bootstrap. See [FINDINGS.md](FINDINGS.md).

**New result: nnU-Net 3D, fold 0** (`outputs/nnunet/Dataset501_TrustedKidney3D/`, 30 objects added
on 2026-11-30, 2.64 GB including two 816 MB checkpoints; none removed or changed). Text records
pulled to `E:\MIE429-data\audit-v2\{data,outputs}\nnunet\` (1.1 MB; no `.pth` downloaded).

- `nnUNetTrainer_250epochs`, `nnUNetResEncUNetMPlans`, `3d_fullres`, 1 mm. Trained 03:09–12:55 UTC on
  the L4 (9.8 h). The finish log's S3 sync failed (expired token); the bucket copy was pushed later
  (08:40 EST) and is complete.
- **Split gate passed:** `splits_final.json` = 42 train / 9 validation kidneys, equal to
  `trusted-dynunet-v1/splits.json`, no test kidney. Each kidney gives a `_rec` (compounding) and a
  `_ref` (source volume) case, and both stay on the same side.
- **Validation Dice 0.893** (nnU-Net's own `summary.json`: argmax, no largest-component step, 18
  cases). Reconstructions 0.891 (0.739 to 0.956), source volumes 0.895. The lowest are the lesion
  kidneys 314L (0.739) and 314R (0.812). It under-segments (mean FN 40.9k voxels vs FP 7.9k).
  **Not comparable with DynUNet's test Dice 0.80**: other kidneys, other scorer.
- Provenance: export from a clean `1a9c251`; the reconstruction cache it reused was built from a dirty
  tree at `6b58714`; `sonovision_training.json` has `"nnunetv2": null` (the code names 2.8.1).
- The code labels it `FAITHFUL` (`seg/nnunet.py:34`). The official recipe ensembles 5 folds of 1000
  epochs; this is 1 fold of 250 on the team's split. Training on source volumes is 3D ultrasound as
  training input (C3). Both are A2.3 and C2 items.

**Other new code (A2.2):** ResNet-34 U-Net on ImageNet weights (torchvision, BSD-3), SAM 2.1
Hiera-Tiny U-Net (Apache-2.0), 2.5D input, nnU-Net 2D frames with a lateral-mirror trainer, a per-epoch
curve and checkpoint cadence. Weights load from local files only, with name, URL, SHA-256 and licence
recorded. No frames-route or frame-model run is in the bucket.

**Shared docs:** the first-pass doc is still rev 35 and this doc was rev 10 before today's revision;
neither has comments or Responses.

## Third fetch and the nnU-Net test run (2026-11-30, night)

**Bucket first.** A read-only listing at about 20:00 EST (`listings/bucket_2026-11-30d.txt`, 20,685 objects)
showed 863 new objects, none removed or changed, all synced at 19:53–19:54 EST:

- `trusted-nnunet3d-v1-val` (9 validation kidneys; `threshold.json`) and `trusted-nnunet3d-v1-test-lcc`;
- `postseg-{implicitvol,ultragauss100k,ultranerf}-nnunet3d-lcc`;
- `trusted-nnunet3d-v1-val.tune.log`, `trusted-nnunet3d-v1-test-lcc.rescore.log`;
- `fp-analysis/nnunet3d_vs_dynunet.json`, `fp-analysis/nnunet3d_true_volume_test.json`.

The runs started at 08:41–09:04 EST (`environment.json` is in UTC), plus Ultra-NeRF at 19:06. Their
`environment.json` names `2b8fe65` with uncommitted edits to `cli/nnunet.py` and its test, which no fetched
commit held. No frames-route run, no freehand run and no 263R ImplicitVol checkpoint has arrived.

**Refs** (Arshan's fetch, 20:13 EST; `FETCH_HEAD` and reflog): only `feat/nnunet-3d` moved, `2b8fe65` →
`351afef` ("nnU-Net train: record the installed nnunetv2 version", Edwin, 19:10). That commit is F-14's fix
(`importlib.metadata.version("nnunetv2")`). `git diff --binary 2b8fe65 351afef` hashes to the runs' recorded
`diff_sha256` (`806a468d…`), so their uncommitted code is exactly this commit. It changes only `train()`.
`main` (`6b58714`) and `feat/frame-route-backbones` (`d9cbd65`) are unchanged. `d9cbd65` contains `2b8fe65`
but not `351afef`. No first-pass or second-pass verdict changes.

**Checked the same night: A2.6 for nnU-Net** ([FINDINGS.md](FINDINGS.md), "A2.6"). No defect; 21 of 21 gates.
nnU-Net 3D: Dice 0.920, MSSD 1.45 mm, HD95 4.3 mm on the 8 test kidneys, better than DynUNet (0.795 / 4.58 /
23.7) for all 6 patients. Shared doc rev 32 ("Third results").

## Fourth listing: the frames-route validation runs (2026-11-30, late night)

**Bucket only; no fetch needed.** Listings at 20:53 (`bucket_2026-11-30e.txt`, `f`) caught a push in progress;
a poll every 90 s found it stable at 20:55 (`g`, 25,804 objects). Against `d` (20:09): 5,119 new objects,
none removed or changed, all synced 20:51–20:55 EST. Edwin pushed them by hand: each run's own post-run sync
had failed on an expired token (`*.log`: "InvalidToken … push it later with sonovision-sync push").

- 13 frames-route runs on the 9 validation kidneys, `frames-compounding-*-val*` (2D DynUNet × 3 seeds + epoch
  19, ResNet34-UNet at 7 checkpoints, nnU-Net 2D best and final), each kidney with `metrics.json`,
  `segmentation.nii.gz`, `foreground_probability.nii.gz`, the reconstruction and the sweeps;
- 4 frame-model training folders, `trusted-frames-{dynunet-v1,dynunet-v1-seed1,dynunet-v1-seed2,resnet34unet}`
  (records, TensorBoard, 6 GB of `.ckpt`), and `nnunet/Dataset511_TrustedKidneyFrames2D/` (records, 2,160
  validation predictions, 1.15 GB of `.pth`);
- `frame-route-comparison/`: `val_gate.json`, `selection.json`, `paired_val.json`, `val_field_of_view.json`;
- 20 root logs and 20 zero-byte `*.log/` folder markers (the manual push).

No test run (`selection.json`: `test_runs_started: false`), no freehand run, no 263R ImplicitVol checkpoint.
The runs name `eb5560f`, `28badcd`, `5abfdde` and `d9cbd65`, all already fetched, so the refs need no fetch.
`trusted-dynunet-v1-val`, which the comparison files use as the volume-route reference, is not in the bucket.

**Checked the same night: A2.6 for the frames route, validation part** ([FINDINGS.md](FINDINGS.md), "A2.6 for
the frames route"). Downloaded (download only): records of every new run, the 117 validation segmentations and
probabilities, one run's reconstructions and masks (950 MB in all), the 27 validation-kidney masks from the
archive (111 MB, `E:\MIE429-data\audit-v2\trusted_val\`), and SHA-256 of the 13 checkpoints the runs name,
hashed while streaming (`listings/checkpoint_sha256_2026-11-30.txt`; nothing saved, nothing unpickled).

## What changed in the repo

- **Refs** (from the reflog; Arshan fetched with `--all` on 2026-11-30 00:23 EST): `origin/main`
  `e4eeaa7` → `65cb4c8` (fetched 2026-11-29 15:16) → `6b58714`. New branches `feat/frame-route-core`
  (merged as PR #23), `feat/frame-route-model` (`eb5560f`, PR #25, open), `feat/nnunet-3d`
  (`1a9c251`, PR #26, open). The other branches did not move. Local branches untouched
  (`arshan/eval-metrics` still at `e4eeaa7`, `explainers.py` and its test still untracked). The second
  fetch (13:52) is under "Revision".
- **Merged since `e4eeaa7`:** PRs #14 (docs/results-nov28), #15 (compounding_idwfill), #16 (UltraBones
  bone segmenter), #18 (web viewer, with #17's viewer-data commits), #19 (freehand realism +
  UltraBones twin), #22 (audit fixes), #23 (frames route core). 80 files, +8,695 / −221.
- **PR #22 commits:** `c09970d` (F-02), `70a7c06` (F-03, F-11), `3d756bf` (F-07), `a48041b` (F-10),
  `d4f71bf` (C4), `6be60cb` (rescore script), `c2b97b0` (test), `244c3d0` (docs, F-01 to F-11),
  `e0fd428` (review fixes).
- **Bucket:** 19,792 objects (17,056 on 2026-11-29); 19,822 at the second listing (the nnU-Net run).
  New by the first listing: seven `*-lcc` reruns × 8 kidneys (DynUNet seed 0/1/2 on compounding,
  DynUNet on the four neural volumes), 709 `rescored.json`, the regenerated team figures, and
  `data/nnunet/raw/Dataset501_TrustedKidney3D/` (102 images: 51 train/validation kidneys ×
  reconstruction + source volume; **no test kidney**). No freehand, realism, frames-route or nnU-Net
  test run folders.
- **Shared first-pass doc:** still rev 35, no Response set, no comments.

## Follow-through

Unchanged by the second fetch (`main` did not move; no bucket object changed).

| ID | What the team did | How verified | Status | Left |
|---|---|---|---|---|
| F-01 | Adopted the wording "as good or better, at 1/60 of the fit time"; UltraGauss-300k a tie (`results_trusted.md:357-362, 515-520`) | DynUNet Dice, compounding minus ImplicitVol / UG-100k / UG-300k, patient means +0.067 / +0.025 / +0.018; 6, 6, 4 of 6 patients; sign-flip p 0.031 / 0.031 / 0.156 | Resolved | |
| F-02 | `seg/postprocess.py` shared 26-connected step; `keep_largest_component: true` for the kidney configs; `*-lcc` reruns from `c2b97b0`, no refit | 7 runs × 8 kidneys × (Dice, MSSD, HD95) = 168 values equal B6's `lcc` values to 1e-9 | Resolved | |
| F-03 | `eval/support.py` (footprint = locked compounding's coverage before hole filling, 1 mm grid, 2 mm margin), `reference_common/*`, `reference_unobserved/*`, `withheld_organ_psnr`; `scripts/rescore_common_support.py` for old runs; locked table headlines the common support | `reference_common/*`, `reference_unobserved/*` and `withheld_organ_psnr` equal B4's observed / never-observed / in-kidney values to 1e-6 (5 methods × 8 kidneys) | Partly | `results_table.DEFAULT_METRICS` still lists the whole-grid `reference/ssim` and not `reference_common/ssim` |
| F-04 | † marks and a decisions table (`results_trusted.md:88-103`) | Same five decisions as the first-pass ledger | Partly | Line 67 headlines seed 0 ("Dice 0.80 ± 0.07"); line 80-81 says quote 0.77 ± 0.03 |
| F-05 | `onboarding_reconstruction.md:537`, `datasets.md:188` | Read | Resolved | |
| F-06 | "8 kidneys from 6 patients" | Read | Resolved | |
| F-07 | `ddof=1` in `results_table.py`, `report.py`, `viz/web.py`, the accuracy plot | All-59 and test tables recomputed with sample std | Resolved | |
| F-08 | Items 1–5, 7, 8 fixed; item 6's sentence fixed (`research_methods.md:57`) | Read | Partly | `research_methods.md:3` still "Updated November 17" |
| F-09 | Team figures regenerated 2026-11-29; three byte-identical, accuracy figure recaptioned; pre-fix copies in `outputs/figures/pre-fix-2026-11-27/` | Bucket sizes identical for the three; new accuracy PNG | Resolved | |
| F-10 | `git_diff.patch`, `tracked_changes`, porcelain status, untracked list in `environment.json`; records tier syncs `*.patch`; rescores record `commit` + `metrics_sha256` | `*-lcc`: commit `c2b97b0`, dirty with docs only (patch lists 6–9 doc files, no code); rescores: `e0fd428`; `per_frame_psnr_max_abs_diff_db` 0.0 | Resolved (forward) | Pre-fix dirty runs stay unrecoverable; say so in the report. nnU-Net training records lack the nnU-Net version (Revision) |
| F-11 | `withheld_inside_*` / `withheld_beyond_*` (≥ 95 % of the field of view in the footprint); rescored the cross-sweep runs; pitch sentence removed (`results_trusted.md:332-333`) | Repo's per-frame `support_fraction` regroups B7's per-frame PSNRs to the repo's inside means exactly; 58/38 on every kidney and method; 274 of 304 beyond frames have no kidney pixel | Resolved | |
| C1 / O2 | – (the frames route's `frame_segmentation/withheld_dice*`, merged, is an O2-style score for that route only) | `withheld_dice` in no default column or headline table (cross-sweep table dropped its Dice); no input-plane Dice | Open | Add both, or log O2 as a deviation |
| C1 / human band | "Not yet in this table" (`results_trusted.md:541-543`) | Read | Open | Annotators 0.947, 1 mm ceiling 0.987 beside every Dice |
| C4 | `viz/scene.py` shows each run's `dataset.json` citation; the web viewer listens on loopback with a per-launch key (`viewer.md:113-122`) | Read | Resolved | |

Also: the doc says every rerun reproduced its withheld scores "exactly". Six of seven did (0.0);
`postseg-ultragauss100k-dynunet-lcc` differs by 8.0e-7 dB and `-300k` by 3.2e-10 (GPU re-render).

**Doc numbers checked** (`scripts/v2_followthrough.py`, 369 checks): the test-split and all-59
segmentation tables (means and sample std), the raw-argmax note, the seed table, the locked
reconstruction table (withheld, in-kidney, 3D common support for all nine rows including the
UltraGauss 5 and 20 min snapshots), the cross-sweep table and its claims, the post-segmentation table
and its patient-level claims, the gap table's two 3D columns (40 cells, Tanish's fields averaged over
seeds first, the 263R reseed), the support fractions (83 / 80 / 75 / 65 %, paper protocol 91.3 %), the
paper-protocol 3D column, and the claims "highest common-support PSNR on all 8 kidneys, SSIM on 6",
"UltraGauss +1.9 / +2.5 dB in the kidney on all 8", "ImplicitVol 0.4 dB behind", "ImplicitVol ahead
inside on 4 of 8, 4.7 dB behind on 263R", "Ultra-NeRF trails inside by 8.7 dB". The only non-exact
value is the 8e-7 dB above. UltraGauss's 1 h stage rescores equal the post-segmentation reruns.
Not rerun after the second fetch: none of its inputs changed.

## How the first report holds up

No claim is contradicted, and the second fetch changes none of this. Refinements:

1. **F-11 counts depend on the footprint.** B7: compounding's hole-filled render, 62 inside / 34
   beyond. Repo: 1.5 mm kernel footprint before hole filling, 58 / 38. The 32 frames that differ
   (4 per kidney) are all B7-inside → repo-beyond. Group confusion: inside→inside 464, inside→beyond 32,
   partial→beyond 130, outside→beyond 142. Use the repo's split on slides.
2. **B7's ImplicitVol "tie inside" (−0.07 dB) hides 263R** (−4.10 dB in B7, −4.7 on the repo's split).
   Repo split: mean −0.39 dB, ahead on 4 of 8. 263R's ImplicitVol gap fit was reseeded for underfitting
   (development row); its cross-sweep fit was not. Plan item A2.5.
3. **Kidney vs patient means.** B6: Dice +0.061 / +0.023 / +0.015 (kidney means); the doc: +0.067 /
   +0.025 / +0.018 (patient means). B6's UG-300k HD95 −4.0 mm is a kidney mean; the patient mean is
   −6.0 mm (4 of 6, p = 0.34). Pick one convention for the report. (The branch's bootstrap is
   kidney-level: candidate F-12.)
4. FINDINGS.md's status column and "What remains" predate PR #22. Record the follow-up additively.

## Figures (19)

Unchanged by the second fetch: no branch commit touches a figure's inputs, and no new result is on
the test split yet. **Done (D1, 2026-11-30):** all nine below that need an action have `*_v2` versions
in `presentation-figures/v2/` (charts) and `presentation-figures/v2/trusted-images/` (patient images);
see [FINDINGS.md](FINDINGS.md), "D1".

| Figure | Action | Why |
|---|---|---|
| `m1`, `m2`, `m3`, `h1`, `h2`, `h3` | Current | Definitions and locked geometry unchanged |
| `p1_empty_pixels` | Current (caveat) | 7.3 % empty on TRUSTED (−0.37 dB): pair with `b4_withheld_support` or drop |
| `b4_withheld_support` | Current | Withheld unchanged; its kidney PSNR = `withheld_organ_psnr` |
| `b6_largest_component` | Current | Now the before/after of the F-02 fix |
| `d1_psnr_vs_distance` | Current | Optional: mark the repo's inside/beyond |
| `b2_postseg_delta` | Re-caption | B6 values = the repo's now; subtitle credits "audit B6" |
| `b4_volume_support` | Re-caption | "The reported score counts every voxel" is no longer true |
| `g2_reconstructions` | Re-caption | Explains a 3D lead the tables no longer show |
| `b2_segmenters` | Regenerate | Raw DynUNet 0.792 / 25.0 mm → 0.795 / 23.7 mm; HD95 gap to MedSAM2 −1.0 → −2.3 mm (B6, p = 0.094) |
| `b2_seeds` | Regenerate | Raw 0.792 / 0.733 / 0.776 + population std → 0.795 / 0.743 / 0.783, 0.774 ± 0.028 (ddof=1) |
| `b3_ceiling` | Regenerate | Raw DynUNet dots; "0.79" → 0.80 |
| `g1_gallery` | Regenerate | Picks hold (lcc order 466L, 466R, 263L, 711L, 263R, 443R, 721L 0.732, 738R 0.731; worst by 0.001), labels hold at 2 dp; contours and % extra from the raw segmentation |
| `g3_withheld` | Regenerate | B7's 62/34 groups and 34.6 dB inside vs the repo's 58/38 and 35.6 dB |
| `g4_surface_distance` | Regenerate | Islands the pipeline now removes; HD95 per panel (466L 8.38 → 8.36, 263R 18.98 → 18.97, 738R 22.15 → 21.80 mm) and shares change; render scale set by the islands |

The figure-viewer artifact (7 explainers) is current.

## New since the first pass (not audited)

| Area | State | Why look |
|---|---|---|
| `eval/segmentation.score_labels` + label-error metrics (`c5b8595`) | Merged in PR #23, after the `*-lcc` reruns (16:31 EST vs 18:17 EST); no TRUSTED run has used it. PR #27 adds three more metrics | Every future geometry number goes through it |
| Frames route (`seg/fusion.py`, `seg/frames.py`) | Merged; smoke config only | Proposal ref [6]; C3 guards; probabilities fused with hole fill; threshold rule |
| 2D frame model + threshold tuning (`feat/frame-route-model`, PR #25) | Open; contained in PR #27 | Train/val only; tuning on validation only |
| Frame backbones, selection, paired bootstrap (`feat/frame-route-backbones`, PR #27) | Open, pushed 2026-11-30; no runs | Selection on validation only; the tie band's seed SD; kidney-level bootstrap (candidate F-12); encoder licences (C4) |
| nnU-Net 3D (`feat/nnunet-3d`, PR #26) | Open (+3 commits); export and a fold-0 training run in bucket (validation Dice 0.893; same split as DynUNet; no test kidney) | Method label (`FAITHFUL` for 1 fold × 250 epochs); source volumes as training input (C3); nnU-Net version not recorded |
| Freehand realism tier 1 (`data=trusted_freehand`, `docs/realism.md`) | Merged with results (tracking error −3.9 dB) | Runs not in bucket; predate the `smooth_noise` fix; withheld scored at the noisy pose with no floor; 4 overlapping passes make random hold-out easier (+1.4 dB) |
| UltraBones twin + bone segmenter | Merged | One held-out specimen; donor question |
| `compounding_idwfill` | Merged | Already † |
| Web viewer | Merged | DUA-consistent (loopback, key, citation) |

**Tests on `6b58714`** (Windows, CPU, `git archive` copy in the scratchpad, venv `.venv-sonovision`):
526 pass, 7 fail, 13 skipped (2026-11-29 on `da72fb9`: 402 / 8 / 12). Failures: `test_recon_cache`
(truncated-npz replacement, Windows file handling), `test_results_table::test_cli_filters_by_split`
(the `C:` colon bug, open since 2026-11-26), four `test_shell_workflows` (bash stubs), `test_viewer`
(Linux-only render window). None in metric or eval code.

**Tests on `d9cbd65`** (PR #27 head, the superset of the open branches; same setup, 4 min 44 s):
598 pass, 11 fail, 19 skipped. Seven failures are the `6b58714` ones. The four new ones are also
Windows-only kinds: `test_nnunet_frames::…test_subjects_are_never_read` (`multiprocessing` has no
`fork` context on Windows) and `test_nnunet::test_parallel_export_matches_serial` (the export
subprocess with workers; its stderr wasn't captured, but it uses the same `fork` pool),
`test_frame_training::…links_and_bare_names` (symlink creation needs a privilege, WinError 1314),
`test_trusted_data::test_two_writers_of_one_cold_cache_entry_both_succeed` (`os.replace` onto a file
another thread is renaming, WinError 5). None is in metric or eval code. Caveat: the frames-export
test stops at the `fork` call before it asserts that test subjects are never read, so that guard is
untested on this machine (A2.2 reads it instead). New skips: `segmentation_models_pytorch`, `sam2`,
`nnunetv2` and `trame_pyvista` aren't in `.venv-sonovision`.

**Process notes:** `configs/sync/default.yaml` still pushes records after every run
(`after_run: records`). The nnU-Net export and model add derived TRUSTED volumes and TRUSTED-trained
weights to the bucket (DUA: every bucket user needs a signed agreement).

## Rerun

From `MIE429/`, Git Bash, `PY=.venv-sonovision/Scripts/python.exe`:

```bash
# records pulled 2026-11-30 (download only): *-lcc records + segmentations, every rescored.json
aws s3 sync s3://sonovision-capstone-216241083409/outputs/<run> E:/MIE429-data/audit-v2/outputs/<run> \
  --profile student-power-user-216241083409 --exclude "*" --include "*.json" --include "*.yaml" \
  --include "*.patch" --include "*.log" --include "*segmentation.nii.gz"
"$PY" -I audit-v2/scripts/v2_followthrough.py E:/MIE429-data/audit-v2/outputs E:/MIE429-data/audit/outputs \
  audit/out audit-v2/out/followthrough     # seconds; writes followthrough.json
# second fetch: nnU-Net text records only (never the .pth checkpoints)
aws s3 sync s3://sonovision-capstone-216241083409/data/nnunet/raw/Dataset501_TrustedKidney3D \
  E:/MIE429-data/audit-v2/data/nnunet/raw/Dataset501_TrustedKidney3D --profile student-power-user-216241083409 \
  --exclude "*" --include "*.json"
aws s3 sync s3://sonovision-capstone-216241083409/outputs/nnunet E:/MIE429-data/audit-v2/outputs/nnunet \
  --profile student-power-user-216241083409 --exclude "*" --include "*.json" --include "*.log" \
  --include "*.txt" --include "*.png"
# third pull (night): the nnU-Net test runs, 210 MB. <run> = trusted-nnunet3d-v1-val, trusted-nnunet3d-v1-test-lcc,
# postseg-{implicitvol,ultragauss100k,ultranerf}-nnunet3d-lcc; the test run also takes */reconstruction.nii.gz
aws s3 sync s3://sonovision-capstone-216241083409/outputs/<run> E:/MIE429-data/audit-v2/outputs/<run> \
  --profile student-power-user-216241083409 --exclude "*" --include "*.json" --include "*.yaml" --include "*.log" \
  --include "*.txt" --include "*.patch" --include "*/segmentation.nii.gz" --include "*/foreground_probability.nii.gz"
aws s3 sync s3://sonovision-capstone-216241083409/outputs/fp-analysis E:/MIE429-data/audit-v2/outputs/fp-analysis \
  --profile student-power-user-216241083409    # plus the two root logs (*.tune.log, *.rescore.log) with aws s3 cp
# fourth pull (late night): the frames-route runs. Turn globbing off (set -f) or quote every pattern, or bash
# expands "*" against the current folder and aws refuses the command. <run> = each frames-compounding-*-val*
# run, trusted-frames-*, frame-route-comparison; never the .ckpt or .pth files
aws s3 cp s3://sonovision-capstone-216241083409/outputs/<run>/ E:/MIE429-data/audit-v2/outputs/<run>/ --recursive \
  --profile student-power-user-216241083409 --exclude "*" --include "*.json" --include "*.yaml" --include "*.log" \
  --include "*.txt" --include "*.patch" --include "*/segmentation.nii.gz" --include "*/foreground_probability.nii.gz"
aws s3 cp s3://sonovision-capstone-216241083409/outputs/nnunet/Dataset511_TrustedKidneyFrames2D/ \
  E:/MIE429-data/audit-v2/outputs/nnunet/Dataset511_TrustedKidneyFrames2D/ --recursive --exclude "*.pth" \
  --profile student-power-user-216241083409
# the 20 root logs go to outputs/_run_logs/ one by one (aws s3 cp <key> <file>): a recursive copy of
# "<run>.log/" downloads the push's zero-byte folder marker as an empty folder
# validation masks from the archive (STAPLE + both annotators, 27 files): audit/scripts/zip_s3_members.py get
# checkpoint hashes: aws s3 cp s3://<bucket>/<key> - | sha256sum, for each checkpoint a run names
```

Bucket listings: `E:\MIE429-data\audit-v2\listings\bucket_2026-11-30.txt` (first) and
`bucket_2026-11-30b.txt` (after the second fetch; diff by key, size and time), `bucket_2026-11-30c.txt`
(evening, identical to b), `bucket_2026-11-30d.txt` (night: the nnU-Net test runs), and `e`, `f`, `g`
(late night: the frames-route runs; `e` and `f` caught the push in progress, `g` is the stable one). Test logs:
`out/tests/pytest_6b58714.txt`, `out/tests/pytest_d9cbd65.txt` (rerun: `git -C sonovision archive
<commit> | tar -x -C <scratch>`, then from that folder `PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 "$PY" -m
pytest -p no:cacheprovider -q -m "not gpu and not external"`, about 2.5 min). The old and new doc copies
were scratch only; regenerate them with `git -C sonovision show <commit>:docs/<file>`.
