# V&V audit: what is still open (hand-over, 2026-12-01)

For Edwin, from the second audit pass (A2.7). Checked against `main` = `371a4dc` and the branches fetched on
1 Dec at 12:08 EST (`feat/paired-bootstrap-clusters` `c1f5eac`, `docs/frames-route-result` `1414b93`,
`docs/nnunet-claim-wording` `2f554fe`), and the bucket as listed on 1 Dec at 12:00. Line numbers are on those
refs. Details and evidence: [FINDINGS.md](FINDINGS.md) (F-12 to F-16, A2.6, A2.9) and [STATUS.md](STATUS.md)
("Follow-through on the 1 Dec fetch").

**The numbers hold.** Every TRUSTED number we re-derived reproduces: the frames-route test run, the DynUNet
`-prob` rerun, the validation re-check and the 2D threshold record (A2.6), and your nnU-Net audit (A2.9). Both docs
branches carry no wrong number. What is left is the claim rule, wording, labels and missing records.

**Update, 1 Dec 21:04 fetch** (`docs/nnunet-claim-wording` at `a1e04a6`, PR #33; details in
[STATUS.md](STATUS.md), "Sixth fetch"). Thank you, these are in:

- Item 6: the placement floor now sits beside the nnU-Net table.
- Item 7: the truncation range in `nnunet.md` now matches the files.
- Our C2 deviation 15 is now the sixth row of F-04's table, and the nnU-Net rows carry †.
- Item 14 is partly done: the provenance row lists the deviations, but not the 250-epoch schedule, and both routes
  are still `FAITHFUL` in code.
- Item 17: "Updated November 17" is fixed.
- The new intervals (from the erratum) are the exact 6⁶ enumeration, and no number on the branch is wrong.

Still open: items 1–5 and 8 (their branches did not move), 9–13, 15–18. Two additions:

- Item 5: the frames-route section should mark its 3D nnU-Net comparator (0.920) with † too, as `results_trusted.md`
  now does on the claim-wording branch.
- `nnunet.md` limit 1: in the "centred from the scan volume" variant, the depth still comes from the mask; say
  "centred laterally".

**Update, 2 Dec 11:26 fetch** (`main` = `5acb04c`, PRs #30–#37 merged; the bucket as listed at 11:50; details in
[STATUS.md](STATUS.md), "Seventh fetch"). Thank you, these are in:

- Items 2, 3, 4, 5 and 8 are resolved on `main`, and item 9 too: `trusted-dynunet-v1-val` is in the bucket, and
  its 0.45 threshold and validation 0.818 reproduce from its records.
- Item 1 is partly done. `evaluation.md` marks the claim rule "under review" and quotes the rates A2.8 measured.
  The decision is still open; `paired.py`'s docstring and the mirroring-off sentence wait on it.
- The new UltraGauss-300k row of the nnU-Net table (0.921, +0.141 [0.097, 0.177] over DynUNet) reproduces from its
  records. It used the same fits as the DynUNet row.
- No number on `main` is wrong.

Still open: items 1 (the decision), 10–18, and limit 1's wording.

## 1. Before more results go to slides or the report

| # | Item | Where | Suggested fix |
|---|---|---|---|
| 1 | **F-12, the claim rule.** "Better" is still decided by an interval that excludes zero, now the patient-clustered one. With 6 patients that interval fires about 14 % of the time on noise (A2.8; enumerated exactly). No current claim depends on it: every claim you make also has sign-flip p = 0.031. One sentence does: "mirroring off: slightly lower" (clustered interval ends at −0.00003; patient p = 0.22) | `docs/evaluation.md:281-283`, `eval/paired.py:5-6` (main and `c1f5eac`); the study record's "the claim follows the patient-clustered interval" | Claim only with the exact patient sign-flip test (p ≤ 0.05, i.e. all 6 patients agree) and report "k of 6 patients"; keep intervals as description |
| 2 | **Kidney-unit sign-flip p in the shared files.** Unclustered entries carry `sign_flip` over 8 kidneys as independent units: p = 0.0078 for 2D vs 3D nnU-Net, below the 0.031 that 6 patients allow. Labelled `unit: "subjects"` | `eval/paired.py:132-133` (`c1f5eac`); `outputs/frame-route-comparison/paired_test_locked.json` | Don't write `sign_flip` without `--groups` on TRUSTED, or label it "kidneys, not independent" |
| 3 | **"An equal-effort 3D nnU-Net."** The 3D model also trained on 42 source volumes, mirrored on all three axes and used an uncapped plan; the 2D model mirrored laterally with a capped batch. Same framework, schedule and fold only | `results_trusted.md:548` (`docs/frames-route-result`) | "a 3D nnU-Net with the same framework and schedule (it also trained on source volumes)" |
| 4 | **"All three thresholds were fixed on validation before the test scores were read."** True for the 2D model. The 3D nnU-Net's 0.20 was tuned after its own test run existed. DynUNet's 0.45 can't be checked: `trusted-dynunet-v1-val` isn't in the bucket, and its `rescored.json` says `tau_model_checked: false` | `results_trusted.md:602-603` (`docs/frames-route-result`) | "fixed before the 2D test scores were read"; upload the DynUNet validation run (item 9) |
| 5 | **Caveats missing from the frames-route section:** healthy-only test set, one fold and one training run for both nnU-Nets, the annotator band (0.947) | `results_trusted.md:537-625` (`docs/frames-route-result`) | One sentence each, as `nnunet.md` already has |
| 6 | **Placement floor.** Your image-blind prior (mean training kidney pasted at the mask-box anchor) scores Dice 0.58 on test. Every TRUSTED Dice starts from that floor | your audit, item 2b | Put "placement only: 0.58" beside the headline Dice, as the annotator band is, and say the sweeps are placed from the expert mask |
| 7 | **Your nnU-Net audit, one range to fix before it is quoted:** "where it is truncated the loss is 3–10 points". The files give 0.5–10.1: 2.6–10.1 points when more than 3 % of the kidney lies outside the swept volume, 0.5–1.2 below that. Five third-decimal slips besides (A2.9) | `outputs/audit-nnunet-report/report.md`, item 2b | Reword the range; the 0.995 "fully inside" cut-off and "one draw per kidney, depth moved farther only" belong in the text too |
| 8 | Minor: "about 10 s" for 2D model inference with mirroring | `results_trusted.md:618` | about 11 s (11.08 / 10.82 s) |

## 2. Records and provenance

| # | Item | Where | Suggested fix |
|---|---|---|---|
| 9 | `trusted-dynunet-v1-val` is still not in the bucket. The volume-route reference row of the frames comparison, DynUNet's 0.45 threshold and "validation 0.889 against 0.818" rest on it | bucket `outputs/` | Upload it |
| 10 | `rescored.json` and `threshold.json` record no commit or dirty flag of the script that wrote them (the tuning script records the HEAD of the folder it runs in) | `eval/thresholds.py:113-121`, `scripts/score_threshold_variants.py:126`, `scripts/tune_foreground_threshold.py:40-46` | Record the script's commit and dirty flag |
| 11 | No script in Git writes `val_gate.json`, the combined `selection.json` or `val_field_of_view.json`; the nnU-Net audit scripts (`truevol.py` and the rest) live only in the bucket | `outputs/frame-route-comparison/`, `outputs/audit-nnunet-report/scripts/` | Commit them if their numbers stay in the docs |
| 12 | The default threshold grid still starts at 0.20, so the 3D nnU-Net's 0.20 is an edge value (now reported as one) | `scripts/tune_foreground_threshold.py:53` | Default 0.05:0.80, as the 2D tuning used |
| 13 | Smaller: `fp-analysis` volumes come from another grid (quote `metrics.json`'s label errors); the nnU-Net 2D export ran dirty with no diff recorded | `outputs/fp-analysis/`, Dataset511 export | Note only |

## 3. Labels and docs

| # | Item | Where | Suggested fix |
|---|---|---|---|
| 14 | **F-13:** both nnU-Net routes are labelled `FAITHFUL` / `faithful_integration`; the 3D model is 1 fold × 250 epochs and your own doc calls the 2D route "not official in two respects". The new `research_methods.md` row repeats it | `seg/nnunet.py:37`, `seg/frame_nnunet.py:36`; `research_methods.md:13` (`docs/nnunet-claim-wording`) | 3D: keep `FAITHFUL` with "reduced schedule: 1 fold, 250 epochs" in its notes and every table row; 2D: `ADAPTED` |
| 15 | **F-15:** "this is the headroom a pose-refining method can show on this data" holds for the 3D scores and is backwards for withheld frames | `docs/realism.md:200-202` | Score pose refinement with the 3D scores; reword the sentence |
| 16 | **F-16:** `first_better_subjects` counts "first is higher" whatever the metric's direction (wrong for MSSD, HD95 and error volumes) | `eval/paired.py:63` (main), `:93` (`c1f5eac`) | Pass the direction, or rename it `first_higher_subjects` |
| 17 | First-pass carry-overs, all still open: `DEFAULT_METRICS` lists the whole-grid `reference/ssim` and no `withheld_dice`; no input-plane Dice (O2); the annotator band is "not yet in this table"; line 67 headlines seed 0 (0.80) while line 81 says to quote 0.77 ± 0.03; "Updated November 17"; "exactly" (should be "to 1e-6 dB"); the 29 Nov revision has no version name | `eval/results_table.py:22-32`; `results_trusted.md:20, 67, 81, 537-543`; `research_methods.md:3`; `evaluation.md:208` | As listed; call the revision "protocol v1.1" so the report can cite it |
| 18 | `sonovision-results --split C:\…\splits.json:test` splits at the drive colon on Windows | `cli/results.py:17` | `rpartition(":")` |

## 4. For information

- **Resolved since the audit PR:** F-14 (`cli/nnunet.py:429`), the nnU-Net 3D runs' `git_diff.patch` files (uploaded
  30 Nov 21:39), the 2D threshold grid (interior 0.40), the stale `research_methods.md` line, the 371R slip.
- **Tests on `371a4dc` (Windows, CPU):** 608 pass, 13 fail, 19 skipped. All 13 failures are Windows-only; the two new
  ones are the nnU-Net export's `fork` context and the `rescored.json` lock, which is a no-op without `fcntl` (so on
  Windows two rescoring scripts must never write one run folder at once). None is in metric, scoring, bootstrap or
  selection code.
- **Unaudited by team decision:** UltraBones (incl. `feat/nnunet-ultrabones`).
- **Still to come on our side:** the source-volume ablation (`Dataset503`) when it lands; A2.5 needs the 263R
  ImplicitVol checkpoints (or renders of them).
