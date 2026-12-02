# SonoVision repo audit, second pass: status (2026-11-30, revised after the second fetch; follow-through on 2026-12-01)

Arshan Ghanbari · 2026-11-30 · code at `origin/main` = `6b58714` (60 commits after the audited
`e4eeaa7`; unchanged by the second fetch at 13:52 EST and the third at 20:13); open branches up to `d9cbd65`
(and `feat/nnunet-3d` at `351afef` since the third fetch); bucket listed seven times on 2026-11-30 (the last at
20:55, with the frames-route validation runs). Shareable version (wins for wording):
[SonoVision repo audit, second pass: status and plan](https://claude.ai/artifact/VdtsZz2E49gxpZMYMccXxH)
(Claude Doc, private until Arshan shares it). Plan: [PLAN.md](PLAN.md) (approved 2026-11-30).
**1 Dec:** `main` = `371a4dc` after Arshan's 12:08 fetch; bucket listed at about 12:00 ("Fifth listing" below).
**1 Dec, 21:04:** sixth fetch, `main` unchanged; two branches moved, bucket unchanged ("Sixth fetch" below).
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

## Fifth listing and the 1 Dec fetch (2026-12-01)

**Bucket listed at about 12:00 EST** (`listings/bucket_2026-12-01.txt`, 29,308 objects; against `g`, 30 Nov 20:55:
3,504 new, none removed or changed). Synced between 30 Nov 21:16 and 1 Dec 11:17 EST:

- **The frames route's locked test run**, `frames-compounding-nnunet2d-test` (8 test kidneys, 06:41), with a
  DynUNet seed 0 rerun that saves probabilities (`trusted-dynunet-v1-test-prob`), a validation re-check of the
  chosen model (`frames-compounding-nnunet2d-val-final-recheck`) and new `frame-route-comparison/` files
  (`threshold_nnunet2d_val.json`, `paired_test_locked{,_secondary}.json`, `paired_val_ablations.json`);
- validation-only ablations: nnU-Net 2D with hard-mask fusion, without mirroring, and two memory runs
  (`frames-compounding-nnunet2d-val-final-{hard,nomirror,memrun,memprobe}`), ResNet34-UNet seeds 1 and 2
  (training + `-val-last`), nnU-Net 3D without mirroring (`trusted-nnunet3d-v1-val-nomirror`);
- **the team's own nnU-Net audit** (`audit-nnunet-{leak,placement,score,truevol,repro-dynunet,repro-nnunet,report}`,
  30 Nov 23:04; report amended 1 Dec 11:17) and an overnight validation folder (`validation-20261130/`: the
  definitions record and result of the locked 2D test, the seeds/fusion/mirroring report, reviews of the clustered
  bootstrap, the sign-flip test, the merged safeguards and the source-ablation study, a claim-wording review, a
  ledger);
- the source-ablation study's data (`data/nnunet/raw/Dataset503…`, 135 files); its runs were launching on the
  instance on 1 Dec (attempts at 13:54, 14:06 and 15:20 UTC), no result yet;
- UltraBones nnU-Net and DynUNet runs and `nnunet/Dataset502_UltraBonesBone3D/` (unaudited, team decision);
- the `git_diff.patch` of the four nnU-Net 3D test runs (30 Nov 21:39; a hand-over item, now resolved).

Still absent: `trusted-dynunet-v1-val`, the 263R ImplicitVol checkpoints, any freehand run.

**Downloaded** (download only, 0.3 GB + 1 MB of text, into `E:\MIE429-data\audit-v2\outputs\`): records,
segmentations, probabilities and the test runs' reconstructions of the test, `-prob` and re-check runs; records,
segmentations and probabilities of the validation ablations; records of the ResNet seed training, the 3D no-mirror
run and the team's audit folders; every new root log. No `fitting.npz`, no checkpoint, no placement segmentation.
The new runs name `f51cb1f` and `371a4dc`, so **Arshan fetched at 12:08 EST**: `main` moved `6b58714` → `371a4dc`
(PRs #25, #26, #27 merged; `f51cb1f`'s tree is identical), plus five new branches.

**Checked the same day:** A2.6 for the frames route on test (36 of 36 gates), A2.9 (the team's nnU-Net audit, 15 of
15 gates) in [FINDINGS.md](FINDINGS.md), and the follow-through below. The hand-over list for Edwin is
[HANDOVER.md](HANDOVER.md).

## Follow-through on the 1 Dec fetch (main 371a4dc)

Arshan fetched on 2026-12-01 at 12:08 EST. `origin/main` moved `6b58714` → `371a4dc` (merges PR #25
`2344753`, #26 `a985c92`, #27 `371a4dc`); its tree equals `f51cb1f`'s (`fa868b2e`), the commit every new
TRUSTED run records. New branches, all based on `371a4dc`: `feat/paired-bootstrap-clusters` (`c1f5eac`:
`0f03793` clustered bootstrap, `4dc1f4f` sign-flip test, `c1f5eac` review fixes; the team's PR #31),
`docs/frames-route-result` (`1414b93`), `docs/nnunet-claim-wording` (`2f554fe`), `feat/nnunet-source-ablation`
(`2da3708`; no results yet) and `feat/nnunet-ultrabones` (`cdb93fa`; UltraBones nnU-Net 0.795 vs DynUNet
0.527 on 9 records, not audited by team decision). Read with `git show/diff` only; nothing checked out.
Number checks: `<scratch>/ft/docs_check.py` (log `docs_check.log`, `docs_check_b.log`), from
`audit-v2/out/a26/a26_nnunet.json`, `audit-v2/out/a26f/a26f_frames.json`, the run records on E: and the
branch's own `eval/paired.py`.

### Status of the open items

| Item | `main` 371a4dc | Branches | Evidence |
|---|---|---|---|
| **F-12** claim rule = "interval excludes zero" | **Open** | **Partly** on `c1f5eac`: a patient-clustered bootstrap (`--groups`) and an exact sign-flip test (`--sign-flip`) are added; the claim rule is unchanged | main `docs/evaluation.md:281-283` and `eval/paired.py:5-6` ("A claim that one run is better holds only when that interval excludes zero"); `c1f5eac` keeps both (`evaluation.md:283`, `paired.py:5-6`) and documents `--groups` only (`evaluation.md:284-286`). The locked test record makes the **clustered interval** the claim rule ("if the two intervals disagree … the claim follows the patient-clustered interval"; `locked-2d-test-record.md`, "Primary analysis"). A2.8 measured that interval at 13.8 % false positives with 6 patients (median 12.5 %), so A2.8's result still applies. On today's results no claim depends on it: every claim the team makes also has sign-flip p = 0.031 (2D vs 3D nnU-Net; nnU-Net vs DynUNet, all four volumes; hard-mask fusion on validation). One validation sentence leans on it: "mirroring off: slightly lower" rests on a clustered interval ending at −0.00003 with patient p = 0.22 (the doc does call the evidence weak) |
| Kidney-unit sign-flip next to the patient one | – (new on the branch) | **Open** on `c1f5eac` | Every unclustered entry the script writes with `--sign-flip` carries `sign_flip` over the 8 kidneys as independent units (`paired.py:132-133`, `unit: "subjects"`): p = 0.0078 for 2D vs 3D nnU-Net (`paired_test_locked.json`), below the 6-patient floor of 0.031. The docs quote only the clustered p, but the kidney-level p sits in the shared file labelled "subjects", not "kidneys (not independent)". Suggest: no `sign_flip` without `--groups` on TRUSTED, or label it |
| **F-13** nnU-Net labelled `FAITHFUL` | **Open** | **Open**; `docs/nnunet-claim-wording` adds a `research_methods.md` row `NnUNetSegmenter` = `faithful_integration` with no schedule note | main `seg/nnunet.py:37`, `seg/frame_nnunet.py:36` (notes say only "official … training and inference"); the test run's metadata still records `faithful_integration` for the 2D route; branch `research_methods.md:13`. The branch's `nnunet.md:135-` does state one fold, 250 epochs, one seed, and "the paper's 5-fold protocol has not been run" (limit 6), so the doc text is honest where the label is not |
| **F-14** nnU-Net version null | **Resolved** | – | main `cli/nnunet.py:411,429` (`importlib.metadata.version("nnunetv2")`) |
| **F-15** freehand "headroom" sentence | **Open** | Not touched | main `docs/realism.md:200-202` unchanged ("this is the headroom a pose-refining method can show on this data") |
| **F-16** `first_better_subjects` ignores direction | **Open** | **Open** on `c1f5eac` | main `eval/paired.py:63`; branch `paired.py:93` (`differences > 0`). Harmless for every Dice entry; still wrong for MSSD/HD95/error volumes |
| F-03 `DEFAULT_METRICS` whole-grid `reference/ssim` | **Open** | Not touched | main `eval/results_table.py:22-32` (lists `reference/ssim`, not `reference_common/ssim`) |
| C1/O2 `withheld_dice` in default columns; input-plane Dice | **Open** | Not touched | same tuple has no `withheld_dice`; no input-plane Dice anywhere. The frames route records `frame_segmentation/withheld_dice` (its own route only) |
| Human band in the tables | **Open** in `results_trusted.md` | **Partly** on `docs/nnunet-claim-wording`: limit 3 gives A1 vs A2 0.947 and nnU-Net vs each annotator 0.910 / 0.914 | main `results_trusted.md:537-543` still "Not yet in this table"; `docs/frames-route-result`'s new table has no band |
| F-04 line 67 headlines seed 0 | **Open** | Not touched (the new nnU-Net sections do mark seed 0 "†, the best of its three seeds") | main `results_trusted.md:67` ("Dice 0.80 ± 0.07") vs `:81` ("quote … 0.77 ± 0.03") |
| F-08 "Updated November 17" | **Open** | **Open** on `docs/nnunet-claim-wording`, which edits the file (adds nnU-Net rows) but keeps line 3 | `research_methods.md:3` on both |
| "exactly" → "to 1e-6 dB" | **Open** | Not touched | main `results_trusted.md:20` |
| `--split` drive-colon bug | **Open** | Not touched | main `cli/results.py:17` (`spec.partition(":")`) |
| Stale `research_methods.md` "real references cannot become training targets" | Resolved (since `6b58714`) | – | main `research_methods.md:57` |
| 371R slip | Resolved | – | no "371R" left in main `results_trusted.md` |
| "Protocol v1.1" name | **Open** | Not touched | main `evaluation.md:208` still "Revision 2026-11-29 (audit fixes)" |
| A2.7: `git_diff.patch` not uploaded (nnU-Net 3D test runs) | **Resolved** | – | 4 patches uploaded 2026-11-30 21:39 (listing `bucket_2026-12-01.txt`) |
| A2.7: `rescored.json` lacks its commit | **Open** | – | new `rescored.json` files record `metrics_sha256`, `tau_from` + SHA-256, but no commit (`eval/thresholds.py:113-121`; `scripts/score_threshold_variants.py:126`) |
| A2.7: threshold grid's lower edge | **Partly** | – | the 2D tuning used 0.05–0.80 (interior 0.40, `threshold_nnunet2d_val.json`), but the default stays `--grid 0.20:0.80:0.05` (`scripts/tune_foreground_threshold.py:53`), so 3D nnU-Net's 0.20 is still an edge value, now reported as one |
| A2.7: tuning script records the folder's commit, no dirty flag | **Partly** | – | `_commit()` = `git rev-parse HEAD` of the script's own checkout (`tune_foreground_threshold.py:40-46`), still no dirty flag; the new 2D record was written from a clean `f51cb1f` |
| A2.7: script + segmentations behind `nnunet3d_true_volume_test.json` | **Partly** | – | `outputs/audit-nnunet-report/scripts/truevol.py` and `audit-nnunet-truevol/` are in the bucket, not in Git (`git grep` finds no true-volume script on any ref) |
| A2.7: `fp-analysis` volumes on another grid | Open (no change) | – | nothing new |
| A2.7: `trusted-dynunet-v1-val` missing | **Open** | – | still 0 objects in `bucket_2026-12-01.txt`. Two new claims rest on it: DynUNet's tuned threshold 0.45 (`rescored.json`: `tau_model_checked: false`) and "validation 0.889 against 0.818" (`nnunet.md:177`) |
| A2.7: scripts behind `val_gate.json`, combined `selection.json`, `val_field_of_view.json` | **Open** | Not on any branch | `git grep` on main and every new branch finds no writer (`scripts/select_frame_checkpoint.py` writes `checkpoint_selection.json`; `training/diagnostics.py`'s `selection.json` is another file) |
| A2.7: nnU-Net 2D export diff | Open (no change) | – | the export predates this fetch |
| New on main (PR #27 review): selection safeguards | – | – | `eval/thresholds.py`: tie-breaking distance rounded to 1e-9 (`:64-65`), `require_validation_run` refuses an incomplete validation run (`:212-217`), `model_fingerprint` / `run_model_fingerprint` (`:221-246`), atomic + locked `rescored.json` merge (`:84-136`). None changes a recorded number: the scorer, `score_labels` and `metrics.py` are byte-identical between `d9cbd65` and `371a4dc` (`git diff --stat`) |

### The two docs branches: every number checked

`docs/frames-route-result` adds a section to `results_trusted.md` (`:537-625`) and two lines to
`training.md`; `docs/nnunet-claim-wording` adds "TRUSTED kidney result" to `nnunet.md` (`:135-232`), a
subsection to `results_trusted.md` (`:374-400`), and updates the README, `research_methods.md` and
`training.md` (official nnU-Net no longer "unimplemented"). Both read as the team's final wording for the
slides and the report.

| Claim | Doc says | Audited value | Verdict |
|---|---|---|---|
| Frames route, test mean (Dice / MSSD / HD95 / FP / FN / FP > 10 mm) | 0.781 / 4.22 / 18.8 / 38.2 / 35.0 / 27 % | records: 0.7806 / 4.217 / 18.80 / 38.19 / 35.03 / 26.8 % (mean of per-kidney fractions) | Right |
| nnU-Net 3D, same row | 0.920 / 1.45 / 4.3 / 9.4 / 17.1 / 0 % | 0.9195 / 1.449 / 4.30 / 9.43 / 17.06 / 0 (A2.6) | Right |
| DynUNet, same row | 0.795 / 4.58 / 23.7 / 42.9 / 30.8 / 36 % | 0.7952 / 4.580 / 23.66 / 42.89 / 30.83 / 36.5 % (`-prob` rerun = `-lcc` Dice exactly; A2.1) | Right. The 36 % is the mean of per-kidney fractions; volume-weighted it is 42 % (A2.1 note) — say which |
| Times | 11.4 s model + 45.3 s fusion; 2.8 s; 1.6 s | 11.42 + 45.25 (`segmentation_inference_seconds` 56.69, the rest is overhead); 2.83; 1.49 (`-prob`) / 1.58 (`-lcc`) | Right (RTX 2070 in every run) |
| 2D vs 3D nnU-Net | −0.139, clustered [−0.229, −0.094], kidney [−0.212, −0.093], p = 0.031, lower on 8 / 8 kidneys, patient mean −0.152 | `paired_test_locked.json`: −0.1389 [−0.2288, −0.0935] / [−0.2117, −0.0928]; patient sign-flip 0.03125; 8 / 8; −0.1516 | Right; claim supported by the exact test |
| 443R | 0.530 vs 0.911, 120 ml missed | 0.530 / 0.911 / 120.3 ml | Right |
| 462 distinct resamples | 462 | C(11, 6) = 462 | Right |
| 2D vs DynUNet | −0.015 [−0.097, +0.050]; kidney [−0.087, +0.042]; p = 0.84; "no difference shown, not evidence of equivalence" | −0.0146 [−0.0968, +0.0499] / [−0.0875, +0.0421]; 0.844 | Right, well worded |
| Secondaries (tuned 0.40; no LCC) | 0.780, −0.143 [−0.222, −0.101]; 0.768, −0.152 [−0.242, −0.104]; vs DynUNet −0.013 [−0.082, +0.051], −0.024 [−0.102, +0.044] | `paired_test_locked_secondary.json`: all equal at printed precision; sign-flip 0.031 / 0.031 / 0.875 / 0.75 | Right |
| "all three thresholds … were fixed on validation before the test scores were read" (`:602-603`) | 2D 0.40, 3D nnU-Net 0.20, DynUNet 0.45 | 2D: written 05:00 UTC from the clean re-check, before any 2D test score (team record; the file reproduces, A2.6 test). 3D nnU-Net 0.20: tuned on validation, but after its own test run existed (13:53 UTC Nov 30; team audit item 7). DynUNet 0.45: `trusted-dynunet-v1-val/threshold.json` is not in the bucket; `tau_model_checked: false` | **Partly unverifiable.** True of the 2D test; for DynUNet's 0.45 the evidence is missing. Suggest "fixed before the 2D test scores were read" |
| "an equal-effort 3D nnU-Net" (`:548`) | equal effort | 3D: 84 cases incl. 42 source volumes, mirroring on all three axes, uncapped plan; 2D: frames, lateral mirroring, memory-capped batch 101. Same framework, schedule (250 epochs), fold (0) | **Overclaim.** The doc names only the memory cap. The team's own `nnunet.md` limit 4 calls the 3D comparison "two training recipes". Suggest "a 3D nnU-Net with the same framework and schedule (it also trained on source volumes)" |
| Missing caveats in the frames section | – | No mention of the healthy-only test set, one fold / one seed for either nnU-Net, or the annotator band (`git diff` greps empty) | **Add** (they are in `nnunet.md`, which the section links) |
| Validation bullet (`:610-618`): 0.822 vs 0.889; ResNet 0.836, seeds 0.844 / 0.839, mean 0.839, SD 0.004; tie band 0.065 | as stated, labelled "validation only, descriptive" | 0.8224 / 0.8892; 0.8355 / 0.8435 / 0.8392, mean 0.8394, SD 0.0040; band 0.0646 | Right, and kept apart from test |
| Hard-mask fusion "slightly worse, by 0.002" | clustered [−0.0026, −0.0007] | −0.0016; patient sign-flip p = 0.031 (0 of 6 patients higher) | Right (exact test supports it) |
| Mirroring off "slightly lower, by 0.005; the evidence is weak" | clustered [−0.0091, −0.00003], kidney [−0.0129, +0.0013], p = 0.22 | −0.0048; patient p = 0.219 (2 of 6 higher) | Numbers right; "slightly lower" is an F-12 claim (only the clustered interval excludes 0). Suggest "no difference shown (p = 0.22)" |
| "cuts 2D model inference from about 10 s to 6.4 s" | ~10 → 6.4 s | `frame_inference_seconds` on validation: 11.08 (original) / 10.82 (re-check) → 6.43 | Minor: "about 11 s" |
| nnU-Net 3D table (`nnunet.md`, `results_trusted.md:374-`), four volumes: Dice ± SD, DynUNet ± SD, clustered difference intervals | 0.920 ± 0.030 / 0.795 ± 0.065 / +0.124 [0.094, 0.153]; 0.917 ± 0.032 / 0.735 ± 0.085 / +0.182 [0.152, 0.231]; 0.918 ± 0.030 / 0.772 ± 0.072 / +0.146 [0.114, 0.183]; 0.879 ± 0.066 / 0.473 ± 0.159 / +0.407 [0.312, 0.503] | all equal at printed precision (A2.6 per-kidney values; the branch's own `paired_bootstrap(groups=…)`, seed 0) | Right |
| MSSD / HD95 (± SD) | 1.4 ± 0.5 / 4.3 ± 1.6; 1.5 / 4.5; 1.5 / 4.4; 2.2 ± 1.4 / 7.0 ± 4.9; DynUNet 4.6 / 23.7, 6.6 / 35.4, 5.5 / 29.0, 9.4 / 35.0 | 1.45 ± 0.47 / 4.30 ± 1.63; 1.50 / 4.54; 1.47 / 4.38; 2.18 ± 1.35 / 7.00 ± 4.92; 4.58 / 23.66, 6.61 / 35.36, 5.48 / 28.96, 9.40 / 35.03 | Right |
| Patient-weighted differences, 95 % t-interval on 6 patient means | +0.133 [0.096, 0.170], +0.197 [0.146, 0.248], +0.157 [0.114, 0.199], +0.406 [0.242, 0.571] | equal | Right (the team's own audit report, item 9, still mixes +0.124 with the patient interval; the doc branch fixed it) |
| 6 / 6 patients, 8 / 8 kidneys in every row; p = 0.031 | as stated | 6 / 6, 8 / 8, p = 0.031 on all four volumes | Right |
| Seeds | 0.795 / 0.743 / 0.783, mean 0.774; vs seeds 1, 2: +0.195 / +0.145 per patient (+0.177 / +0.136 per kidney) | 0.7952 / 0.7426 / 0.7834; +0.195 / +0.145; +0.177 / +0.136 | Right |
| Tuned 0.20 on test | 0.923 / 0.919 / 0.921 / 0.890 | 0.9227 / 0.9190 / 0.9209 / 0.8900 | Right |
| 17 held-out kidneys | 0.907 [0.875, 0.939] per patient (12), 0.904 over kidneys | 0.9070 [0.875, 0.939]; 0.9035 | Right. Note it pools validation kidneys, which chose nothing for the 0.5 headline (final checkpoint, untuned) |
| Lesion kidneys in validation | 0.73 and 0.81 | 314L 0.732, 314R 0.809 (pipeline scoring, A2.6 frames) | Right |
| "Validation (9 kidneys): 0.889 against 0.818" (`nnunet.md:177`) | labelled validation, own bullet | 0.8892 audited; DynUNet's 0.818 is from the team's `val_gate.json` (its run `trusted-dynunet-v1-val` is not in the bucket) | Right as labelled; DynUNet's side unverifiable |
| "Each row was scored once, after validation" | – | validation run 13:41 UTC, test 13:53 UTC on 30 Nov | Right |
| Placement 0.902 / 0.909 / 0.897, prior 0.58; freehand 0.904; annotators 0.910 / 0.914 / 0.947; true volume 0.913 / 0.914 | as stated | 0.947 = B3; the rest are the team audit's | Checked in A2.9: they reproduce from its files (one range, "3–10 points where truncated", is really 0.5–10.1) |
| "official nnU-Net v2 integration … supported" (README); `faithful_integration` row (`research_methods.md:13`) | – | one fold × 250 epochs | F-13 (label), see above; the README wording itself is fair |
| "beats the paper" | not claimed: "must not be described as better than the paper's" | – | Right |

**No wrong number in either docs branch.** Three wording points: "equal-effort" (overclaim), "all three
thresholds … fixed on validation" (DynUNet's evidence missing; 3D's was tuned after its test run existed),
"mirroring off: slightly lower" (F-12-style); and the frames section lacks the healthy-only, one-fold and
annotator caveats.

### Tests on `371a4dc`

From a `git archive 371a4dc` copy in the scratchpad (Windows, CPU, `-m "not gpu and not external"`, no `-x`):
**608 pass, 13 fail, 19 skipped** (10 deselected), 5 min 48 s. Log: `audit-v2/out/tests/pytest_371a4dc.txt`.
Against `d9cbd65` (598 / 11 / 19): every old failure still fails, no old failure is fixed, and the two new
failures are Windows-only, like the 11:

- `test_nnunet_export.py::test_export_fails_instead_of_hanging_when_a_worker_is_killed`:
  `multiprocessing.get_context("fork")` (`training/nnunet_volumes.py:189`) does not exist on Windows (the
  same cause as the frames export's guard test, A2.2).
- `test_threshold_tuning.py::test_concurrent_merges_keep_every_writers_metrics`: Windows has no `fcntl`, so
  the new case lock is a no-op (`eval/thresholds.py:91-95`), and two threads' `os.replace` onto the same
  `rescored.json` collide (`WinError 32`). On Linux the lock serialises them. Consequence for us only: never
  run two rescoring scripts on one run folder at once on Windows.

No failure is in the metric, scoring, bootstrap or selection code.

### For Edwin (still open)

1. **F-12:** make the exact patient sign-flip test the claim rule (`evaluation.md:283`, `paired.py:5-6`, and
   the study records' "the claim follows the patient-clustered interval"); keep intervals descriptive. Drop or
   relabel the kidney-unit `sign_flip` in unclustered entries (p floor 0.0078 is not a 6-patient p).
2. **F-16:** `first_better_subjects` direction (`paired.py:63` main, `:93` branch).
3. **F-13:** `FAITHFUL` → note "reduced schedule: 1 fold, 250 epochs" (3D), `ADAPTED` (2D) — and the new
   `research_methods.md:13` row.
4. **F-15:** `realism.md:200-202` headroom sentence.
5. **Docs branches:** "equal-effort" (`results_trusted.md:548` on `docs/frames-route-result`); "fixed on
   validation before the test scores were read" (`:602-603`); "slightly lower" → "no difference shown"
   (`:616`); add healthy-only / one fold / annotator band to the frames section; "about 11 s" (`:618`).
6. **Records:** upload `trusted-dynunet-v1-val` (DynUNet's 0.45 threshold and its validation 0.818 rest on
   it); commit (+ dirty flag) in `rescored.json` and the tuning script; the writers of `val_gate.json`,
   the combined `selection.json` and `val_field_of_view.json`; `truevol.py` and the other audit scripts into
   Git if their numbers stay in the docs.
7. **Carry-overs:** `DEFAULT_METRICS` (`reference_common/ssim`, `withheld_dice`), input-plane Dice or the
   O2 deviation, the annotator band in `results_trusted.md`, line 67's seed headline, "Updated November
   17", "exactly" → "to 1e-6 dB", the `--split` colon bug, "protocol v1.1" in `evaluation.md:208`.

## Sixth fetch (2026-12-01, 21:04 EST)

Arshan fetched again at 21:04. **`main` did not move** (`371a4dc`). Two branches moved and none is new (reflogs):

- `docs/nnunet-claim-wording` `2f554fe` → `a1e04a6` (PR #33): `c49e7f0` "mark the nnU-Net rows as development
  results; review fixes" and `a1e04a6` "auditor's corrections to the nnU-Net result wording". Docs only (README,
  `nnunet.md`, `research_methods.md`, `results_trusted.md`; +38 / −28).
- `feat/nnunet-ultrabones` `cdb93fa` → `ec7acad` (PR #30, review rounds 1 and 2): label-name and data-terms checks
  in the nnU-Net export, UltraBones provenance in `nnunet.md`. UltraBones stays unaudited by team decision; only the
  TRUSTED side of the code was checked.

`docs/frames-route-result` (`1414b93`), `feat/paired-bootstrap-clusters` (`c1f5eac`) and
`feat/nnunet-source-ablation` (`2da3708`) did not move. **The bucket did not change:** the listing at 21:06
(`listings/bucket_2026-12-01b.txt`) is byte-identical to the 12:00 one. So there is still no `Dataset503` result, no
`trusted-dynunet-v1-val` and no new team file. The "erratum of the audit report" that the branch now cites is the
one already in `audit-nnunet-report/report.md` (added 1 Dec, downloaded in session 2).

### `docs/nnunet-claim-wording` against the hand-over list

| HANDOVER item | Now | Evidence (`a1e04a6`) |
|---|---|---|
| 6 placement floor | **Resolved for the nnU-Net docs** | `results_trusted.md` nnU-Net subsection: "a predictor that ignores the image … scores 0.58 … the Dice values in this table start from that floor, not from 0"; `nnunet.md` limit 1 already had it. The frames-route section (`1414b93`) still lacks it (item 5) |
| 7 truncation range | **Resolved in the repo docs** | `nnunet.md` limit 1: "more than 3 % … outside … loses 2.6 to 10.1 points (7 cases), … 0.5 to 3 % outside loses 0.5 to 1.2 (5 cases)" = A2.9 exactly. The team's `report.md` in the bucket still says "3–10" (not re-uploaded); nothing quotes it now |
| 14 F-13 | **Partly** | `research_methods.md:13` now lists deviations ("one fold … no cross-validation, no ensemble", SonoVision's threshold and largest component instead of nnU-Net's post-processing) but not the 250-epoch schedule; still `faithful_integration`; `seg/nnunet.py:37`, `seg/frame_nnunet.py:36` still `FAITHFUL` |
| 17 carry-overs | **One fixed** | `research_methods.md:3` "Updated December 1, 2026". The others stand |
| C2 deviation 15 (test kidneys seen during development) | **Taken up for nnU-Net** | New sixth row in F-04's decision table ("3D nnU-Net trained as a second segmenter … every 3D nnU-Net row"); every nnU-Net column now carries †, with the reason as a bullet; `nnunet.md`'s status line says "development results". The frames-route section has no † although its 3D comparator (0.920) now has one; add it there (item 5) |
| 1–5, 8 | **Open, unchanged** | on `c1f5eac` and `1414b93`, which did not move ("equal-effort" `:548`, "all three thresholds" `:602`, "about 10 s" `:618` all still there) |

**Numbers on the branch:**

- The four clustered intervals changed from the project's 10,000-resample bootstrap to the erratum's values:
  [0.094, 0.153] → [0.095, 0.154], [0.114, 0.183] → [0.114, 0.182], [0.312, 0.503] → [0.312, 0.505]; ImplicitVol
  stays [0.152, 0.231].
- The erratum's table held as printed in A2.9, and A2.9 gated the team's cluster intervals against the exact
  enumeration of all 6⁶ patient resamples (1e-16). So the new bounds are the exact ones.
- "The project's own function gives the same bounds within 0.002" holds by the old values (largest gap 0.002,
  Ultra-NeRF upper).
- "Four of the five volumes (UltraGauss-300k was not run)" matches A2.6 (no `postseg-ultragauss300k-nnunet3d` run).
- The README's new sentence (the only freehand measurement is a bone model on one UltraBones100k specimen) matches
  main's `datasets.md:299-303` (specimen 02, bone Dice 0.53).
- **No wrong number.**
- `git merge-tree a1e04a6 1414b93` is clean, so the two docs branches merge without conflict.

**One small wording point** (in `nnunet.md` limit 1 since `2f554fe`, not new): "centred from the scan volume instead
of the mask, the audit measures … 0.897". In that variant only x and z come from the scan volume; depth is still the
mask's (A2.9, `volcentre`). Suggest "centred laterally from the scan volume (depth still from the mask)".

### `feat/nnunet-ultrabones`: the TRUSTED side

- `trusted.py` only moves the licence string into a `LICENCE` constant (identical text).
- `cli/nnunet.py`, `cli/nnunet_frames.py` and `training/nnunet_export.py` add `organ_name` / `data_terms` checks
  before any case is written.
- Checked from a `git archive ec7acad` copy:
  - with `configs/nnunet/default.yaml`, `export_description` gives exactly the old hard-coded string ("SonoVision
    export (fixed; sources reconstruction, reference); DUA-bound data");
  - the label stays `kidney`;
  - `check_export_labelling` raises nothing and warns nothing for TRUSTED's description.
- So a TRUSTED re-export writes the same `dataset.json`, and Dataset501 / 511 and every A2.3 / A2.6 result stand.
- `tests/unit/test_nnunet_export.py`: 37 pass, 1 fail (the known Windows-only `fork` test).
- The branch's "DynUNet validation run records 45f50be" refers to UltraBones' own `ultrabones-dynunet-v1-val-prob`,
  not TRUSTED's missing `trusted-dynunet-v1-val`.

## Seventh fetch (2026-12-02, 11:26 EST)

Arshan fetched again at 11:26 (`--all`). **`origin/main` moved `371a4dc` → `5acb04c`**: 32 commits, 24 of them
non-merge. They are 8 merged PRs:

- four we had read on their branches: #31 (`c1f5eac`, paired bootstrap), #33 (`a1e04a6`, nnU-Net wording), #30
  (`ec7acad`, UltraBones nnU-Net), #32 (`1414b93` + `43698e8` "correct four statements … audit v2 items 3, 4, 5, 8");
- four new hand-over docs PRs: #34 results docs (`e3b7d52`), #35 method docs (`5869723`), #36 entry-point docs
  and a new `docs/report_outline.md` (`cda1196`), #37 a new `docs/index.md` (`ee0e346`).

New branch: `docs/bughunt-fixes` (`089edfd`, PR #38, open). `FETCH_HEAD` lists only five remote branches
(`main`, `docs/vv-audit`, `docs/bughunt-fixes`, `docs/index`, `feat/nnunet-source-ablation`), so the merged branches
were deleted on GitHub. The local remote-tracking refs keep them, because the fetch didn't prune.

### Code: nothing new to audit

- All 11 code files that `main` gained are byte-identical to `c1f5eac` (`eval/paired.py`, the script, its tests)
  or `ec7acad` (the nnU-Net export checks, `trusted.py`'s `LICENCE` constant). Both were checked before
  ("Follow-through on the 1 Dec fetch", "Sixth fetch").
- `eval/`, `recon/`, `seg/`, `data/reslice.py`, `pipeline.py`, `configs/config.yaml`, `configs/data/trusted.yaml`
  and `configs/sync/` are unchanged since `371a4dc`, so no recorded number can have moved. Tests were not rerun.
- PR #38's code and config changes are comments only:
  - `seg/postprocess.py`'s docstring now says the threshold baseline keeps its largest *6-connected* component
    after hole filling (`seg/threshold.py`), not the shared 26-connected step;
  - `gap_trusted.yaml`'s pitch changes from 1.35 to 1.37 mm (= 130 / 95);
  - a GPU-memory note in `trusted_ultragauss_300k.yaml`.

  Its docs changes (18 files, +152 / −97) were not checked line by line. It answers the team's own "docs bug
  hunt", whose findings are numbered **F-01 to F-49** (`outputs/validation-20261130/docs-bughunt/findings.md`).
  The numbers collide with ours, so cite either set as "audit F-xx" or "bug hunt F-xx".

### Bucket

The listing at 11:50 (`listings/bucket_2026-12-02.txt`) has 29,690 objects: +382 since 1 Dec 21:52, none removed,
and 4 team files rewritten. Everything new was synced on 2 Dec at 00:07 EST.

- **`outputs/trusted-dynunet-v1-val`** (9 validation kidneys; `eb5560f`, clean; run 30 Nov 02:17 UTC; volumes,
  probabilities, records and `threshold.json`; 260 MB). This is HANDOVER item 9.
- **`outputs/postseg-ultragauss300k-nnunet3d-lcc`** (8 test kidneys; `9d00399`, clean; run 2 Dec 03:29 UTC; 226 MB).
  It is the new UltraGauss-300k row of `results_trusted.md`'s nnU-Net table.
- **Team files** in `outputs/validation-20261130/`:
  - `arshan-findings/audit-v2-triage.md`: the team's triage of HANDOVER group 1. It reads "all 8 hold; none changes
    a headline number". It notes that the review comments on PR #29 concern the audit scripts and the explainer
    captions, and that the 263R ImplicitVol checkpoints (A2.5) exist on Edwin's machine;
  - `compute-followup/`: a 5-fold cross-validation pilot (`cv-folds/fold-*.json`) and a reconstruction pilot on 3
    patients;
  - `coordinator/`: the UltraGauss-300k nnU-Net run's script and paired file, and the plan for a source-only nnU-Net
    (Dataset509);
  - `nnunet-auditor/`: four reviews; `trusted-implementation/`: study scripts and a PR #33 review; `ledger.json`;
  - `audit-nnunet-report/report.md`: a second erratum addition that fixes the truncation range (item 7).
- **Still absent:** any `Dataset503` or Dataset509 result, and the 263R ImplicitVol checkpoints.
- **Downloaded** to `E:\MIE429-data\audit-v2\outputs\`: the two runs' records (JSON, YAML, logs; no volumes) and
  every new team file.

### Record-level check of the two runs

From their `metrics.json`, `threshold.json` and `splits.json`. The segmentations were not rescored, unlike every run
before (A2.6). Script: `scripts/fetch7_records.py <E:/MIE429-data/audit-v2/outputs>` (seconds; output
`out/fetch7_records.json`). The 0.904 line came from a one-off check of the two nnU-Net runs' records.

| Claim on `main` | Records |
|---|---|
| nnU-Net on UltraGauss-300k: Dice 0.921 ± 0.029, MSSD 1.4 ± 0.4 mm, HD95 4.4 ± 1.7 mm | 0.9212 ± 0.0288, 1.416 ± 0.444, 4.366 ± 1.657 |
| DynUNet on the same volumes 0.780 ± 0.079 | 0.7804 ± 0.0791 (B6's largest-component value) |
| difference +0.141 [0.097, 0.177], nnU-Net higher for all 6 patients | +0.1407; exact 6⁶ enumeration [0.0973, 0.1775]; 6 of 6; patient p = 0.031 |
| against nnU-Net on compounding: +0.002 (−0.004 to +0.007 per kidney) | +0.0016 (−0.0037 to +0.0070) |
| "from the saved 300k fits that the DynUNet row used" | all 968 reconstruction metrics identical to `postseg-ultragauss300k-dynunet-lcc`'s; same fitting and withheld frame IDs |
| DynUNet validation Dice 0.818 | 0.8176 at threshold 0.5 |
| DynUNet threshold 0.45, tuned on validation | 0.45 is the grid's maximum (mean 0.8191; 0.40: 0.8182; 0.50: 0.8176). The grid means recompute from the per-kidney values, and its 0.5 column equals `metrics.json`. 9 validation kidneys, no test kidney; standard 42 / 9 / 8 split |
| "about 0.90 on unseen kidneys": 0.904 over 17 held-out kidneys, 0.907 weighted by patient | 0.9035 (validation 0.8892, test 0.9195); 12 patients, 0.907 |

Not checked: `rescored.json` records no threshold. So the claim that the `-prob` rerun's "tuned" rows used 0.45
still rests on A2.6's reproduction of the paired files. `threshold.json` records `65cb4c8`, not the run's
`eb5560f` (item 10).

### The hand-over list against `main` `5acb04c`

| HANDOVER item | Now | Evidence |
|---|---|---|
| 1 F-12 claim rule | **Partly** | `evaluation.md` § `paired_bootstrap.py`: the rule is "under review (2026-12-02)". It quotes A2.8 (13.8 / 11.3 / 3.1 %) and the team's own simulation (13.3 / 14.1 / 2.5 %), and until a decision it asks to "report the interval and the patient-level p together and say where they disagree". `paired.py`'s docstring keeps the old rule (the doc says so) |
| mirroring-off sentence | **Hedged, not reworded** | "slightly lower, by 0.005; the evidence is weak", with the clustered interval, the kidney-level interval and p = 0.22, plus "whether 'slightly lower' may be claimed depends on the rule". The team triage had suggested "no detectable difference" |
| 2 kidney-unit sign-flip p | **Resolved in the docs** | "only the entries marked `(clustered)` carry patient-level p-values; the sign-flip p of the other entries treats the kidneys as independent and is not quoted in any doc". The JSON is unchanged |
| 3 "equal-effort" | **Resolved** | removed, with a dated note ("removed on 2026-12-02. No number changed"); the training differences are listed |
| 4 thresholds sentence | **Resolved** | per-model timing: the 2D 0.40 was written after its test run, before any score was read; the 3D 0.20 and DynUNet 0.45 were tuned after their test runs; 0.20 is stated as a grid edge. DynUNet's 0.45 now checks out (above) |
| 5 frames-route caveats | **Resolved** | one fold and one run for each nnU-Net, the 0.947 band, a healthy-only test set, † on the 0.920 comparator |
| 6, 7 | **Resolved** | since `a1e04a6`; item 7 also in `report.md`'s second erratum addition |
| 8 "about 10 s" | **Resolved** | 11.4 s model + 45.3 s fusion; validation ablation times 6.4 / 9.4 / 10.8 / 11.1 s |
| 9 `trusted-dynunet-v1-val` | **Resolved** | uploaded (above) |
| 10–13 | Open | `threshold.json` still records the folder's HEAD |
| 14 F-13 | Open | `seg/nnunet.py:37`, `seg/frame_nnunet.py:36` still `FAITHFUL` |
| 15 F-15 | Open | `realism.md:202` unchanged |
| 16 F-16 | Open | `eval/paired.py:93` |
| 17 | Open | `DEFAULT_METRICS` unchanged; no "protocol v1.1" name in the docs |
| 18 | Open | `cli/results.py:17` `partition` |
| limit 1 "centred from the scan volume" | Open | `nnunet.md:375`. The team's `report.md` says "lateral centre taken from the scan volume", which is the accurate form |

**How our audit is cited on `main`:** `docs/index.md:225` ("a second audit by a teammate is in pull request #29
(`vv-audit/`), not yet on main"), `report_outline.md` § 6 (the same, after the nnU-Net audit) and
`implementation_plan.md:27-30` (whether audit reports move into Git; PR #29's open items). The PR copy no longer
holds the scripts (rewritten out on 2 Dec), so review comments on them refer to files that are gone.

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
