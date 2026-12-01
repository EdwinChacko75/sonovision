# SonoVision repo audit, second pass: plan (draft, revised 2026-11-30)

**Status: approved by Arshan on 2026-11-30 (after the revision).** Done on 2026-11-30: **A2.8** (new
finding F-12), **A2.1** (no defect) and **D1** (9 `*_v2` figures). Results in [FINDINGS.md](FINDINGS.md).
Done in the evening session (2026-11-30): **A2.2** (no defect; frames-route identity exact on TRUSTED),
**A2.3** (training data verified; F-13, F-14 minor), **A2.4** (reruns made locally, the bucket still had no
freehand runs; the table reproduces exactly; F-15, Major for pose-refinement claims) and **D2 (1), (3),
(4)**. Still open from step 2: D2 (2). A2.4's planned "perfect-reconstructor floor" turned out not to be a
floor (see F-15). Done at night (2026-11-30, after the nnU-Net test run reached the bucket at 19:53 and
Arshan's 20:13 fetch): **A2.6 for nnU-Net 3D** (no defect; 21 of 21 gates; nnU-Net beats DynUNet for all 6
test patients). Done late at night (the frames-route validation runs reached the bucket at 20:51, pushed by
hand): **A2.6 for the frames route, validation part** (every number reproduces; new minor F-16; the best frame
models tie the volume DynUNet on validation and trail nnU-Net 3D for all 6 validation patients). Its test part
waits for the test runs (`selection.json`: none started); D2 (6) can now be drawn for nnU-Net. The status that
motivates it is [STATUS.md](STATUS.md); the shareable version is the Claude Doc
[SonoVision repo audit, second pass: status and plan](https://claude.ai/artifact/VdtsZz2E49gxpZMYMccXxH).

**Done on 2026-12-01** (the frames route's test run reached the bucket at 06:41; Arshan fetched at 12:08, `main` = `371a4dc`): **A2.6 for the frames route on test** (36 of 36 gates; no defect), the new **A2.9** (the team's nnU-Net audit, 15 of 15 gates; no defect), **A2.7** ([HANDOVER.md](HANDOVER.md)), **C2**, **D2 (2), (5), (6)**, and the follow-through on `371a4dc` ([STATUS.md](STATUS.md)). Left: A2.5 (blocked), the source-volume ablation when it lands, D3. **Later on 2026-12-01:** D3 written (`presentation-figures/STORYBOARD.md`; talk on 3 Dec) and its two nnU-Net 3D image figures built (`g1_gallery_nnunet`, `g4_surface_distance_nnunet`; FINDINGS "D3").

Revised after Arshan's second fetch (2026-11-30 13:52 EST). `main` did not move (`6b58714`), so the
first pass's follow-through stands as written. The open branches grew: PR #26 `feat/nnunet-3d` gained 3
commits, and the new `feat/frame-route-backbones` (PR #27 by its review-fix commit, head `d9cbd65`)
contains PRs #25 and #26. The bucket holds the first nnU-Net 3D training run (fold 0, validation only).

## Revision (2026-11-30, second fetch)

| Item | Change | Why |
|---|---|---|
| A2.1 | Also covers `false_positive_within_3mm_fraction` and the shared and empty-frame false-positive metrics once they merge | `51de5d3` adds them to the scorer on the branch |
| A2.2 | Widened to PR #27: ResNet-34 and SAM 2.1 U-Nets, 2.5D input, nnU-Net 2D frames, and checkpoint and model selection (`eval/selection.py`) | New code since the draft |
| A2.3 | The split gate is done (checked today). What's left: the method label, the source-volume training cases, provenance. Effort 0.5 → 0.25 | The training run and its split are in the bucket |
| A2.6 | nnU-Net 3D comes first; add the validation-versus-test caution | The fold-0 model exists; no test run yet |
| **A2.8 (new)** | Statistics review of `eval/paired.py` | It resamples kidneys, not patients |
| A2.7 | Adds the nnU-Net provenance gap and the "faithful" label | A2.3 |
| C2 | Adds source volumes as training input (C3) and the pretrained encoders (C4) | A2.2, A2.3 |
| Order | A2.8 joins step 1 | The team's first frames-route and nnU-Net claims will go through it |

## Goals

1. **Accuracy:** the pipeline and the reported results are right, and every claim that reaches the
   slides or the report is supported (V&V, as in the first pass).
2. **Figures:** slide-ready visuals of inference and evaluation for the PechaKucha and the report,
   current with the pipeline (Arshan's presentation role).

## Rules (unchanged from the first pass)

- `sonovision/` is read-only: no checkout, commit, branch or push. Code runs from a `git archive`
  copy in the scratchpad (no worktree entry in the repo).
- Gate first: reproduce a recorded number exactly before changing one thing.
- Every repo run passes `sync.after_run=null`.
- Downloaded data: `-I`, `allow_pickle=False`, outputs outside the data folders. Downloads go to
  `E:\MIE429-data\audit-v2\`. Never download or unpickle `.pth` checkpoints.
- DUA: image figures on slides and in the report only, with the citation; never on a shared page.
- First-pass documents and figures are changed additively only. New figures get new file names
  (`*_v2`), in `presentation-figures/v2/` or beside the originals.
- New findings continue from F-12, in a new `audit-v2/FINDINGS.md`.

## Work packages

### Accuracy track

| ID | Work | Gate | Needs | Effort |
|---|---|---|---|---|
| A2.1 | **Scorer regression (B9).** Rescore the 56 `*-lcc` DynUNet, 8 MedSAM2 and 8 threshold test segmentations with `eval/segmentation.score_labels` from `6b58714`. Recompute the label-error metrics (FP/FN volume, leak share > 10 mm, components) independently (SimpleITK / NumPy). When PR #27 merges, add `false_positive_within_3mm_fraction`, `false_positive_shared_fraction` and the empty-frame false positives | Dice, MSSD, HD95 equal the records to 1e-9 | Nothing: segmentations and the 0.6 mm cache are on E: | 1 session (CPU ≈ 40 min) |
| A2.8 | **Statistics review (B13).** `eval/paired.py` (`scripts/paired_bootstrap.py`, on the branch) resamples the 8 test kidneys as independent. They come from 6 patients (two of them give both kidneys; the 9 validation kidneys likewise come from 6), and its rule is "better if the 95 % interval excludes zero". Recompute B2's comparisons three ways: the repo's kidney-level percentile bootstrap, a patient-cluster bootstrap and the exact patient-level sign-flip test. Report where the verdict differs | B2's patient-level p-values reproduce (`audit/out/b2/b2_paired.json`) | Nothing: records on E:, and the function is pure NumPy (run it from a `git archive` copy of `d9cbd65`) | 0.25 session |
| A2.2 | **Frames route and frame models.** `seg/fusion.py`, `seg/frames.py`, `pipeline.py` frames branch. PR #25's training data (train/val subjects only, pinned to `splits.json`) and `tune_foreground_threshold.py` (validation only). PR #27: the backbones (ResNet-34 U-Net on ImageNet weights, SAM 2.1 Hiera-Tiny U-Net, 2.5D neighbours, nnU-Net 2D), the training-subject guard (its test can't run on Windows: no `fork`, so read the code), and the selection rules in `eval/selection.py`: the latest checkpoint and the simplest model within a tie band of max(2 × seed SD, 0.025). Check which run the seed SD comes from, and that no test subject is involved | Code read + a synthetic smoke run (`+experiment=synthetic_smoke seg=frames_intensity`, sync off) | Nothing | 0.75 session |
| A2.3 | **nnU-Net review (PR #26).** Split gate **passed** on 2026-11-30: train 42 / val 9 kidneys equal `trusted-dynunet-v1/splits.json`, no test kidney, export from a clean `1a9c251`. What's left: (1) the `FAITHFUL` label: official nnunetv2 2.8.1 code, but one fold of 250 epochs on the team's split (the official recipe ensembles 5 folds of 1000 epochs). Propose "official code, reduced schedule". (2) Every kidney also adds its source 3D volume (`_ref`) as a second training case (C3; DynUNet trains on reconstructions only), and the validation Dice 0.893 pools both kinds (reconstructions 0.891, source volumes 0.895). (3) Provenance: `nnunetv2: null` in `sonovision_training.json`, and the reconstruction cache the export reused was built from a dirty tree at `6b58714` | – | Records pulled 2026-11-30 (`E:\MIE429-data\audit-v2\{data,outputs}\nnunet\`) | 0.25 session |
| A2.4 | **Freehand tier 1 (B10).** Reproduce the four-row table in `realism.md`. Add a perfect-reconstructor floor: the source volume sliced at the observed (noisy) pose, scored against the frame sampled at the true pose. Split withheld pixels by distance to the nearest fitting pixel (as `d1`) to separate "easier hold-out" from "better reconstruction" | The legacy row reproduces 34.063 dB exactly | **Done 2026-11-30 (evening).** The bucket had none of the runs, so we reran the four from a `git archive` copy with sync off (FINDINGS "A2.4") | 1–2 sessions |
| A2.5 | **ImplicitVol on 263R (B11).** The gap fit was reseeded because its fitting-frame validation was 19 dB instead of 32; the cross-sweep fit (−4.7 dB inside) was not checked. Apply one rule to every ImplicitVol fit | Fitting-frame validation per fit | **Blocked on Edwin:** the 263R ImplicitVol checkpoints (none in the bucket as of 2026-11-30 20:55), or renders of them on a GPU | 0.5 session |
| A2.6 | **New results (B12):** nnU-Net 3D first (the fold-0 model is trained; no test run yet), then the frames-route models when they land. B1-style reproduction, B2-style paired patient-level tests against DynUNet on the volume route, the human band and the healthy-only note. Compare on the same 8 test kidneys with the same largest-component step; never set nnU-Net's validation 0.89 against DynUNet's test 0.80 (different kidneys; validation includes lesion kidneys 314L/R, the lowest at 0.74 and 0.81) | First-pass B1/B2 gates | The test runs. **nnU-Net 3D: arrived 2026-11-30 19:53, done the same night** (`scripts/a26_nnunet.py`, FINDINGS "A2.6"). **Frames route: validation runs arrived 20:51, checked the same night** (`scripts/a26_frames.py`, FINDINGS "A2.6 for the frames route"); its test runs have not started. **Frames route on test: arrived 2026-12-01 06:41, done the same day** (`scripts/a26_frames_test.py`, FINDINGS "A2.6 for the frames route: the test run") | 1 session per method |
| A2.7 | **Carry-overs to hand to Edwin** (not ours to fix): `DEFAULT_METRICS` (`reference_common/ssim`, `withheld_dice`), the `--split` colon bug, the line-67 seed headline, the "Updated November 17" header, "exactly" → "to 1e-6 dB", the nnU-Net version in its training record, and the nnU-Net method label (A2.3). A2.8's result if it confirms. Added 2026-11-30 (night): F-12 to F-15 (F-14 now fixed on the branch, `351afef`), and from A2.6 the `git_diff.patch` files not uploaded, `rescored.json` without its commit, the threshold grid's lower edge (0.2 chosen), the script and segmentations behind `fp-analysis/nnunet3d_true_volume_test.json`, and `fp-analysis`'s volumes on another grid. Added late that night, from the frames route: F-16; `trusted-dynunet-v1-val` missing from the bucket (the comparison's volume-route reference); the scripts behind `val_gate.json`, the combined `selection.json` and `val_field_of_view.json`; `threshold.json` records the commit of the folder it ran in (`65cb4c8`), not the script's; the nnU-Net 2D export's diff | – | **Done 2026-12-01:** [HANDOVER.md](HANDOVER.md), checked against `main` `371a4dc` and the 1 Dec branches | In the findings doc |
| C2 | **Validation update.** Revise the C1 table and the deviation list: the frames route revives proposal ref [6] (Heyer et al.); nnU-Net is attempted (deviation 9) with a reduced schedule; source 3D volumes as nnU-Net training input (C3); ImageNet and SAM 2.1 pretrained encoders, licences recorded (C4: BSD-3 / Apache-2.0, non-commercial use fits); the freehand variant; name the 2026-11-29 revision "protocol v1.1" | Every proposal item maps to a recorded metric or a logged deviation | A2.2–A2.6. Ready now; the frames route's test result would add one row later. **Done 2026-12-01** (FINDINGS "C2"; the source ablation will add one row) | 0.5 session |
| A2.9 | **The team's nnU-Net audit (new, 2026-12-01).** `outputs/audit-nnunet-*`: leakage, placement (image-blind prior, moved / loosened / volume-centred boxes, crops), scorer, ground truth, fairness, statistics. Recompute every number from its own files and our records; read its scripts as text (never run) | Every number of its findings table reproduces | Records tier (1 MB) | **Done 2026-12-01** (`scripts/a29_team_audit.py`, FINDINGS "A2.9"): 15 of 15 gates; 11 of 17 sentences as printed, 6 slips in the third decimal or one range |

### Figures track (unchanged)

| ID | Work | Gate | Needs | Effort |
|---|---|---|---|---|
| D1 | **Fix the stale figures.** Re-render `b2_segmenters`, `b2_seeds`, `b3_ceiling`, `g1_gallery`, `g3_withheld`, `g4_surface_distance` as `*_v2` from the `*-lcc` records/segmentations and the repo's inside/beyond split (sample std). Re-caption `b2_postseg_delta`, `b4_volume_support`, `g2_reconstructions` as before/after-the-fix figures | Each figure checks its numbers against the records and asserts its title claims (as in the first pass) | Nothing: files on E: | 1 session |
| D2 | **New figures.** (1) Pipeline overview diagram: data → reslice → sweeps → reconstruct → segment (volume route, frames route) → score, with what each metric scores. (2) "What the audit changed": each finding's headline number before and after. (3) Freehand against resliced acquisition: trajectories and the tracking-error cost. (4) Label errors per kidney: leaks (> 10 mm) against boundary error. (5) Method × protocol summary on protocol v1.1. (6) nnU-Net and the frames route against DynUNet, per kidney | As D1 | A2.1 (4), A2.4 (3), A2.6 (6). **Done:** (1), (3), (4) on 2026-11-30; (2), (5), (6) on 2026-12-01 (`scripts/d2_summary.py`, `scripts/d2_models.py`) | 2 sessions |
| D3 | **Storyboard.** Every figure in PechaKucha order with one sentence each; Arshan's slides marked | One idea per slide at 20 s | D1, D2, and the presentation date | 0.5 session |

## Order

Updated 2026-11-30 (late night). The first two steps of the original order are done: D1, A2.1 and A2.8; then
A2.2, A2.3, A2.4 and D2 (1), (3), (4). A2.6 is done except the frames route's test part. What's left:

1. **Ready now, ours to do:** A2.7 (the hand-over list for Edwin), C2 (validation update), D2 (2), (5) and
   nnU-Net's part of (6).
2. **Blocked on Edwin:** A2.6 for the frames route on test (waits for the test runs with the chosen model,
   nnU-Net 2D `final`), A2.5 (waits for the 263R ImplicitVol checkpoints), then the frames route's part of D2 (6).
3. **Last:** D3, before the report and the presentation (needs the presentation date).

Updated 2026-12-01: steps 1 and 2 are done except A2.5 (still no 263R ImplicitVol checkpoints). New waits: the team's source-volume ablation (`Dataset503`, reconstructions only vs mixed) for C3 and the nnU-Net row. Step 3, D3, still needs the presentation date.

Not planned: the UltraBones twin and bone segmenter (merged in #16 and #19) were never audited. Whether they
need it depends on whether the report uses them; that's a team decision.

## Outputs

- `audit-v2/FINDINGS.md` (F-12 onwards), `audit-v2/scripts/`, `audit-v2/out/`.
- Figures: `presentation-figures/v2/` (PNG + SVG + JSON, the Nov 26 style).
- The shared second-pass doc, kept in step with this file.

## Open questions (block the order, not the start)

- ~~The presentation date.~~ 3 Dec 2026 (answered 2026-12-01).
- Edwin: the freehand runs in the bucket, or permission to rerun (we reran them; A2.4); whether more nnU-Net
  folds are planned (the test run landed 2026-11-30 and is checked, A2.6); the script and segmentations
  behind `nnunet3d_true_volume_test.json`; when the frames route's test runs come (its validation runs landed
  2026-11-30 at 20:51 and are checked; the model is chosen: nnU-Net 2D, `final`); ImplicitVol checkpoints for 263R.
- Team: responses to the audit, through the PR from `docs/vv-audit` since 2026-11-30 (not the first-pass doc's
  dropdowns); DUA signatures for every bucket user; Ultra-NeRF on slides. The last two are also rows of
  `vv-audit/README.md`'s "What's left".
