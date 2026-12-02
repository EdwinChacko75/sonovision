# V&V audit of the TRUSTED results

Arshan Ghanbari, 29 Nov – 1 Dec 2026, with Claude Code. The group asked for an audit of the repo's metrics,
protocols and results. It checks two things: that each reported number is computed the way the docs say
(verification), and that the numbers measure what the proposal's objectives O1–O4 need (validation). It
does not judge why the methods work; that is the methodology write-up.

- **First pass (29 Nov, `audit/`):** code and docs read against `e4eeaa7`; every TRUSTED number in
  `docs/results_trusted.md` recomputed from the run records in the bucket; the metric code re-implemented
  independently (k-d tree distances, array-shift surfaces, SimpleITK) on 32 segmentations and 600 frames.
  Findings F-01 to F-11. The team fixed them in PR #22.
- **Second pass (30 Nov, `audit-v2/`):** the PR #22 fixes checked against the regenerated records (369
  checks, all reproduce), then the code and runs added since: `score_labels`, the frames route, nnU-Net 3D
  and 2D, the freehand variant and the paired bootstrap. Findings F-12 to F-16.
- **1 Dec (`audit-v2/`, against `main` = `371a4dc`):** the frames route's locked test run (36 of 36 gates), the
  team's own nnU-Net audit (`outputs/audit-nnunet-*`, 15 of 15 gates), a follow-through on `371a4dc` and the new
  branches, the validation update for the report (C2) and the hand-over list (`audit-v2/HANDOVER.md`).

## Findings (status on 1 Dec, `main` = `371a4dc`)

| ID | Severity | Finding | Status |
|---|---|---|---|
| F-01 | Major | Under the team's own ranking rule (Dice and MSSD after segmentation), compounding is as good as or better than the neural reconstructors | Resolved (wording adopted) |
| F-02 | Major | DynUNet had no largest-component step while MedSAM2 and threshold did | Resolved (`seg/postprocess.py`, `*-lcc` reruns) |
| F-03 | Major | Withheld PSNR scored whole frames, and the 3D reference score included voxels no frame observed | Partly: the common-support scores exist, but the default columns still show the whole-grid `reference/ssim` |
| F-04 | Major | Five decisions were taken after seeing test-kidney results | Partly: `results_trusted.md:67` still headlines DynUNet seed 0 |
| F-05 | Minor | The expert mask's bounding box places every input sweep | Resolved (documented) |
| F-06 | Minor | "5 patients" in the test split should be 6 | Resolved |
| F-07 | Minor | Tables used the population std | Resolved (`ddof=1`) |
| F-08 | Minor | Eight slips across the docs | Partly: `research_methods.md:3` still says "Updated November 17" |
| F-09 | Minor | Figures predated three fixes | Resolved |
| F-10 | Minor | Most runs ran from a dirty tree and saved no diff | Resolved going forward (`git_diff.patch`) |
| F-11 | Major | The cross-sweep score mixed interpolation with guessing beyond every fitted frame | Resolved (`withheld_inside_*` / `withheld_beyond_*`) |
| F-12 | Major | `eval/paired.py`'s rule "better if the 95 % bootstrap interval excludes zero" fires about 11 % of the time on noise with 6 patients | Partly: `feat/paired-bootstrap-clusters` adds a patient-clustered bootstrap and the exact sign-flip test, but the claim rule is still "an interval excludes zero" (the clustered one fires about 14 % on noise) |
| F-13 | Minor | Both nnU-Net routes are labelled `FAITHFUL` (1 fold × 250 epochs; the 2D route is "not official in two respects") | Open (unchanged on `main`) |
| F-14 | Minor | The nnU-Net version in every training record is null | Resolved on `main` (`cli/nnunet.py:429`) |
| F-15 | Major for pose-refinement claims | With the freehand variant's drifting tracking error, withheld frames share the error with their fitting neighbours; compounding beats the true volume (31.6 vs 30.1 dB) | Open (`realism.md:200-202` unchanged) |
| F-16 | Minor | `paired_bootstrap`'s `first_better_subjects` counts "first higher" whatever the metric's direction (wrong for MSSD, HD95 and error volumes) | Open (`paired.py:63`) |

Also open from the first pass: O2's outline Dice (`withheld_dice`) and the annotator band are in no headline
table. Details, evidence and suggested fixes for each finding are in the two `FINDINGS.md` files.

## Results the audit reproduced

- nnU-Net 3D on the 8 test kidneys: Dice 0.920, MSSD 1.45 mm, HD95 4.3 mm, against DynUNet 0.795 / 4.58 /
  23.7; better for all 6 patients on all three (exact sign-flip p = 0.031, the floor with 6 patients).
  **Both are development results (†), not an untouched holdout:** the test kidneys were inspected in the
  29 Nov DynUNet diagnosis that led to the largest-component step and the nnU-Net retrain, and DynUNet seed 0
  is the best of three seeds on test (`audit-v2/FINDINGS.md`, "C2", deviation 15; F-04). The audit reproduces
  these numbers exactly from the run records; that confirms the arithmetic, not that the test set was untouched.
- Frames route, **test** (the locked 2D nnU-Net, same volume and largest-component step; the only one of the
  three whose model, threshold and checkpoint were all fixed before its test run): Dice 0.781, MSSD 4.22 mm,
  HD95 18.8 mm. Below nnU-Net 3D on all three for all 6 patients (p = 0.031). We **did not detect a difference**
  from DynUNet (Dice p = 0.84, HD95 p = 0.13); with 6 patients that is not evidence that the two are equal.
  On validation it had scored 0.822.
- Placement alone (the team's image-blind prior: an average training kidney pasted where the expert mask
  places the sweeps) scores Dice 0.58 on test. Quote it beside every Dice, as the annotator band.
- The two annotators agree at Dice 0.947 / HD95 2.9 mm on the test kidneys and 0.930 / 4.9 mm on the
  validation kidneys. Quote this band beside every Dice.

## Requests for the team

The full list, with file and line on `371a4dc` and the 1 Dec branches, is **`audit-v2/HANDOVER.md`** (18 items).
Its group 1 matters before more results reach slides: the F-12 claim rule (and the kidney-unit sign-flip p,
0.0078, in `paired_test_locked.json`), "an equal-effort 3D nnU-Net", "all three thresholds fixed on validation",
and the missing caveats in the frames-route section. The placement floor and the truncation range are fixed on
`docs/nnunet-claim-wording` (`a1e04a6`, 1 Dec); see the update at the top of `HANDOVER.md`. On `main` as of 2 Dec
(`5acb04c`), items 2–5, 8 and 9 are resolved and item 1 partly (the claim rule is under review); see the 2 Dec update
in `HANDOVER.md` and `audit-v2/STATUS.md`, "Seventh fetch". The list below is the 30 Nov version, kept for reference.

1. F-12: claim "better" only where the exact patient-level sign-flip test supports it (with 6 test patients,
   all 6 must agree), and report k of 6 patients.
2. F-16: pass the metric's direction to `paired_bootstrap`, or rename the field `first_higher_subjects`.
3. F-13: label the nnU-Net routes "official code, reduced schedule" (`ADAPTED`).
4. F-15: judge pose refinement on `trusted_freehand` by the 3D scores, not by withheld frames.
5. Upload `outputs/trusted-dynunet-v1-val` (the frame-route comparison's volume-route reference row; it is
   not in the bucket), and the scripts behind `frame-route-comparison/val_gate.json`, the combined
   `selection.json` and `val_field_of_view.json`.
6. Provenance: `scripts/tune_foreground_threshold.py` records `git rev-parse HEAD` of the folder it runs in
   (the frames-route `threshold.json` files say `65cb4c8`, which lacks the script); the nnU-Net 2D export
   ran dirty with no diff; `rescored.json` records no commit.
7. Carried over: `DEFAULT_METRICS` (common-support SSIM, `withheld_dice`), the `--split` drive-colon bug
   on Windows (`cli/results.py`: use `rpartition`), `results_trusted.md:67`, the "Updated November 17"
   header, and the threshold grid's lower edge (nnU-Net's tuned 0.2 is its lowest value).

## Layout

| Folder | Contents |
|---|---|
| `RESULTS.md` | What each script's raw output checked and found, with its gate counts |
| `audit/` | First pass: `PLAN.md`, `FINDINGS.md` (F-01 to F-11, Phases A–C) |
| `audit-v2/` | Second pass: `STATUS.md` (follow-through on PR #22, on `371a4dc` and on `5acb04c`), `PLAN.md`, `FINDINGS.md` (F-12 onwards), `HANDOVER.md` (what is still open, for Edwin) |

The files are copied unchanged from Arshan's workspace, so the paths inside them (`E:/MIE429-data/...`,
"from `MIE429/`") are that machine's, and the docs cite commits and bucket listings from 30 Nov to 2 Dec.

**Not included, on purpose:** figures, any image of patient data, derived masks or meshes, and the run
records themselves. The TRUSTED data use agreement forbids redistribution; images may appear only in
presentations and publications, with the citation (Ndzimbong et al., *Sci Data* 12:615, 2025). The
audit scripts and their raw outputs (the `scripts/` and `out/` folders the docs refer to) aren't included
either: the results are in the two `FINDINGS.md` files and `RESULTS.md`, Arshan can send a copy of
either, and `.gitignore` keeps both out.

## Rerunning

- The scripts aren't in the repo; ask Arshan for a copy. Every script takes its paths as arguments; each docstring has its command line, and both `FINDINGS.md`
  files end with a "Rerun" section. The inputs are run records pulled from the bucket (download commands in
  `audit-v2/STATUS.md`, "Rerun") and TRUSTED masks read from the archive with `audit/scripts/zip_s3_members.py`.
- Run Python with `-I` (and `-B`) because the scripts read downloaded data. The second-pass scripts take a
  `git archive` copy of the commit under test as their source tree; first-pass scripts fall back to the
  installed `sonovision` package.
- Repo runs push their records to the team bucket by default. Run repo code only through
  `audit-v2/scripts/a24_launch.py`, which checks the copy against the commit and refuses unless
  `sync.after_run=null` and `cache.reconstructions=off` are passed.

## What's left (as of 2 Dec)

The IDs match the work packages in `audit-v2/PLAN.md`.

| Item | What it is | State | Waiting on |
|---|---|---|---|
| Frames route on test (A2.6) | The validation checks on the 8 test kidneys, against DynUNet and nnU-Net 3D | Done 1 Dec (36 of 36 gates) | – |
| ImplicitVol on 263R (A2.5) | Apply one refit rule to every ImplicitVol fit; the cross-sweep fit was never checked | Blocked | Edwin: the 263R ImplicitVol checkpoints, or renders of them (the team's triage says both exist on his machine) |
| Hand-over list (A2.7) | The formal list of requests for Edwin | Done 1 Dec: `audit-v2/HANDOVER.md` | Edwin's responses |
| The team's nnU-Net audit (A2.9) | Its numbers against its own files and our records | Done 1 Dec (15 of 15 gates; no defect) | – |
| Source-volume ablation | nnU-Net 3D trained on reconstructions only vs with the source volumes (`Dataset503`), and a source-only model (Dataset509) | Waiting (no result in the bucket on 2 Dec) | The team's AWS runs |
| The 2 Dec fetch and bucket | `main` `5acb04c` against the hand-over list; the two new runs (`trusted-dynunet-v1-val`, nnU-Net 3D on UltraGauss-300k) | Done 2 Dec (`audit-v2/STATUS.md`, "Seventh fetch"): no new code; every new number reproduces from the records (segmentations not rescored) | – |
| Validation update (C2) | Proposal objectives against what is measured; the deviation list for the report | Done 1 Dec (`audit-v2/FINDINGS.md`, "C2"; 16 deviations) | The ablation will update one row |
| Figures (D2) | Before and after the audit fixes; method × protocol summary; nnU-Net and the frames route against DynUNet per kidney | Done 1 Dec (figures not in the repo, per the DUA) | – |
| Storyboard (D3) | Every figure in PechaKucha order; nnU-Net 3D versions of the gallery and the 3D surface figure | Done 1 Dec (`audit-v2/FINDINGS.md`, "D3"; `scripts/d3_nnunet_images.py`; the storyboard and figures stay outside the repo) | The team's speaker split |
| UltraBones twin and bone segmenter | Merged in #16 and #19; never audited | Not planned | A team decision on whether the report uses them |
| Ultra-NeRF on slides | Whether the slides and the report quote Ultra-NeRF's numbers at all. Its exported volume is the striped display surrogate (47–52 % empty), so its post-segmentation and 3D scores measure the export, not the method | Open (our storyboard leaves them off) | A team decision |
| TRUSTED data use agreement | The full archive sits in the team bucket. The DUA forbids sharing the access link (Art. 1) and redistribution (Art. 2), so everyone with bucket access needs a signed agreement sent to IRCAD | Open | Each bucket user confirming they signed |

`outputs/trusted-dynunet-v1-val` reached the bucket on 2 Dec (HANDOVER item 9): its tuned threshold (0.45, the grid's
maximum) and validation Dice (0.818) reproduce from its records.
