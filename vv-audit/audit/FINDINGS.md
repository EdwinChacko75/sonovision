# SonoVision repo audit: findings

Arshan Ghanbari · started 2026-11-29 · code at `origin/docs/results-nov28` (`da72fb9`; the same code
as `main` at `e4eeaa7`, with newer docs). Plan: [PLAN.md](PLAN.md).

**Status:** Phase A is done. Phase B is done (2026-11-29): B1 and B2 from the run records, then
B3 to B6 and B1b from the artefacts, the TRUSTED cache and the archive (section "Phase B results").
Every check first reproduced the recorded numbers exactly (0 gate failures in B3, B4 and B6).
Session 4 (Nov 29, while making the image figures) added B7 and F-11 (cross-sweep composition) and
two ruled-out checks (burned-in scanner overlays; the Ultra-NeRF surrogate volume). Session 5 (Nov 29)
did Phase C: C1 (proposal objectives and constraints against what is measured, plus the deviation
list), C2 (secondary datasets) and C3 (the metric code against independent implementations: 0 gate
failures; one F-01 qualification from the SSIM window). No new finding ID. The shared doc has F-11 (rev 30).
Session 7 (Nov 29) added B8 (withheld PSNR by distance to the nearest input; it quantifies F-11; all
gates passed). No new finding ID; the shared doc doesn't have B8 yet.
Findings go to Edwin through Arshan, and nothing in `sonovision/` has been edited. Shareable version:
[SonoVision repo audit: Phase A findings](https://claude.ai/artifact/1cbNAzFvuwSoZ7uAGCLN3E).

Severity:
- **Critical:** a reported number is wrong, or a conclusion flips.
- **Major:** the number is right, but the claim is unsupported or misleading.
- **Minor:** a slip in the docs.

## Summary

| ID | Severity | Finding | Status |
|---|---|---|---|
| F-01 | Major | By the team's own pre-stated ranking rule, compounding, not UltraGauss, is the best reconstructor for the labelled organ | B2 confirmed; B6 qualifies: with equal post-processing, compounding beats ImplicitVol and UltraGauss-100k, ties UltraGauss-300k. No neural volume is better |
| F-02 | Major | DynUNet has no largest-component cleanup, while MedSAM2 and threshold do | B6: barely matters on compounding (HD95 25.0 → 23.7 mm), but halves HD95 on the neural volumes (58 → 28 mm), so it confounds the post-segmentation table |
| F-03 | Major | Withheld PSNR/SSIM and 3D reference scores include empty and never-observed pixels, and the docs disagree on what PSNR covers | B4: withheld planes barely move (−0.37 dB, no rank change); the 3D ranking flips on a common support |
| F-04 | Major | Five development decisions were made after seeing test-kidney results | Ledger below; needs labels |
| F-05 | Minor | The expert label places every input sweep; the leakage section doesn't list this | Code confirmed |
| F-06 | Minor | "8 kidneys from 5 patients" should read 6 patients | Confirmed |
| F-07 | Minor | Table "± std" is the population std (`ddof=0`) | Confirmed |
| F-08 | Minor | Stale or inconsistent numbers across the docs (8 items) | Confirmed |
| F-09 | Minor (Major for slides) | The figures made before the Nov 28 fixes may show other renders than the scored ones, or wrong captions | Regenerate before reuse |
| F-10 | Minor (reproducibility) | Most reported runs, including the compounding baseline, ran from uncommitted code, and no run saves the diff | B1b: the baseline reproduces exactly from clean `e4eeaa7`; the neural runs were not rerun |
| F-11 | Major | The cross-sweep score mixes interpolation with guessing: 35 % of the withheld frames lie beyond every fitted frame, and 93 % of those show no kidney | B7 (Nov 29, session 4): inside the fitted footprint compounding keeps its locked-protocol score (34.6 vs 34.1 dB) and ImplicitVol ties it; ImplicitVol's +3.0 dB lead is all from the frames beyond |

No **critical** finding so far: none of the Nov 28 fixes changes a reported TRUSTED number
(section "Checked and ruled out"), and **B1 reproduced every one of the 226 doc numbers it
checked from the run records** (section "Phase B results").

## Findings

### F-01 (Major): the chosen reconstructor and the evidence

- **The rule.** Onboarding §4.4 ranks reconstructors by Dice and MSSD after segmentation, with
  the segmenter fixed, and treats withheld-plane PSNR/SSIM as diagnostics. It was written on
  2026-11-26 at 22:20 (`57882fe`), before any neural or post-segmentation result, so it is a
  genuinely pre-stated criterion.
- **Under that rule, compounding wins.**
  - DynUNet Dice is 0.79 on the compounded volumes against 0.73 on UltraGauss-100k and 0.73 on
    UltraGauss-300k (`results_trusted.md`, post-segmentation table).
  - MedSAM2, which was trained on neither kind of volume, gives 0.66 against 0.61 and 0.64.
  - Compounding is 60 times cheaper (53 s against 60 min).
- **Where UltraGauss leads.** Only on in-sweep withheld planes. Recomputed from the doc's
  per-kidney table (`scripts/doc_table_check.py`, patient-level, exact sign-flip test):

  | Comparison | Mean Δ PSNR | Kidneys ahead | Patients ahead | p | Mean Δ SSIM |
  |---|---|---|---|---|---|
  | UltraGauss-300k, 1 h, vs compounding | +1.38 dB | 8/8 | 6/6 | 0.031 | +0.041, 8/8 |
  | UltraGauss-100k, 1 h, vs compounding | +1.09 dB | 7/8 | 5/6 | 0.062 | +0.028, 8/8 |

  With 6 patients, 0.031 is the smallest p-value the test can return.
- **Where it doesn't.** It ties or trails on the cross-sweep test (26.2 vs 26.5 dB, at t = 20 min),
  on the coverage gap (13.5 vs 15.9 dB at buffer 0), and on 3D SSIM (0.832 vs 0.842). C3 qualifies the
  last: with a Gaussian SSIM window the 3D gap to UltraGauss-100k is a tie (−0.002, p = 0.44), so it is
  not evidence either way.
- **Caveat that favours compounding:** DynUNet was trained on compounded volumes, so part of
  UltraGauss's Dice drop is domain shift. MedSAM2 shows a smaller gap.
- **B2 result (per kidney, patient-level):** with DynUNet, compounding beats ImplicitVol,
  UltraGauss-100k and UltraGauss-300k on 6 of 6 patients (Dice +0.085, +0.061, +0.064; MSSD
  4.1 to 4.8 mm lower; HD95 23 to 33 mm lower; p = 0.031 each, the floor). With MedSAM2, which saw
  neither kind of volume, there is no consistent difference (4 of 8 kidneys either way,
  p = 0.28 to 0.97). Only Ultra-NeRF is worse with both (Dice −0.37, −0.38). So no neural volume
  improves segmentation, and the "as good or better" wording below holds exactly.
  Figure: `presentation-figures/audit/b2_postseg_delta.png`.
- **B6 qualification:** most of that DynUNet gap is stray islands that DynUNet produces on the neural
  volumes (F-02). With the same largest-component step on both sides, compounding still beats
  ImplicitVol and UltraGauss-100k on 6 of 6 patients (Dice +0.061 and +0.023), but ties
  UltraGauss-300k (Dice +0.015, p = 0.16; HD95 −4.0 mm, p = 0.34). Don't quote "HD95 23 to 33 mm
  better": that is post-processing. The suggested wording still holds, because "as good or better"
  covers a tie.
- **Suggested wording:** "UltraGauss renders unseen planes inside a sweep best (+1.1 to 1.4 dB on
  every patient at N = 300k). For the labelled 3D organ, compounding is as good or better at
  1/60 of the cost."
- **Owner:** Jason and Arshan (the narrative), before the methodology slides are fixed.

### F-02 (Major): post-processing differs between segmenters

- **The difference.** `seg/dynunet.py:64` returns the raw argmax. MedSAM2 keeps the largest
  connected component (`research_methods.md`, MedSAM2 section), and so does the threshold
  baseline.
- **Why it matters.** DynUNet's HD95 is 25 mm at Dice 0.79, and 48 to 58 mm on the neural
  volumes. The docs read this as "far-away false positives", which is consistent with stray
  islands. HD95, and partly MSSD, therefore compare post-processing as well as segmenters.
- **B6 result: the expectation above was wrong for the headline, right for the comparison.**
  - *On compounding (the reported DynUNet row)* the step removes 0.85 % of predicted voxels: Dice
    0.792 → 0.795, MSSD 4.84 → 4.58 mm, HD95 25.0 → 23.7 mm (lower on 4 of 6 patients, p = 0.28).
    So the 25 mm HD95 is **not** stray islands. It comes from the main component's shape, as MedSAM2's
    26 mm does. The docs' "far-away false positives" reading is wrong for this row too.
  - *On the neural volumes* DynUNet makes 2 to 3 times as many components (122 to 152 on average,
    against 56; 377 on Ultra-NeRF), and the step removes 6.5 to 12.5 % of predicted voxels (23 % on
    Ultra-NeRF). HD95 falls by 13 to 30 mm and Dice rises by 0.03 to 0.05, on 6 of 6 patients.
  - *So the post-segmentation table compares islands.* With the step applied on both sides,
    compounding still beats ImplicitVol (Dice +0.061, HD95 −11.7 mm, 6 of 6) and UltraGauss-100k
    (Dice +0.023, HD95 −5.3 mm, 6 of 6). Against UltraGauss-300k it is a tie: Dice +0.015
    (4 of 6 patients, p = 0.16), HD95 −4.0 mm (p = 0.34). See F-01.
- **Fix:** apply the same largest-component step to every segmenter before scoring (it costs DynUNet
  nothing on compounding), or report both versions. Re-run the post-segmentation table with it.

### F-03 (Major): image scores include pixels that carry no information

- **Withheld planes.** They are scored over the whole frame (`eval/protocols.py:281`, no mask). The
  score includes pixels outside the source volume, which are zero in both images, and the
  TRUSTED volume's empty regions outside the original probe's sector. An empty share e raises
  PSNR by −10·log10(1 − e): +3 dB at 50 %, as the Nov 26 explainer `p1_empty_pixels` shows.
- **3D reference.** `reference/psnr` and `reference/ssim` are computed over every grid voxel inside
  the source volume (`pipeline.py:206-212`). That includes the 40 to 45 % of voxels that no frame
  touched, so the score mixes coverage and extrapolation with accuracy.
  `reference_observed/*` exists but isn't in any table.
- **Docs disagree.** Onboarding §4.1 says PSNR is computed "over the supported pixels";
  `evaluation.md` and the code say the whole frame.
- The ranking between methods may survive, since every method gets the same free pixels. The
  absolute dB values (34 dB) don't transfer to real acquisitions.
- **Correction (B4):** an earlier version of this finding said 40 to 45 % of the scored voxels were never
  observed. On the locked protocol the whole 1 mm grid lies inside the source volume
  (`reference_support_fraction` = 1.0), compounding observes 78.1 % of it, hole-fills 6.8 % more and
  leaves 15.1 % empty. So **22 %** of the scored voxels are unobserved.
- **B4 result: the two halves differ in size.**
  - *Withheld planes (small; Minor on its own).* 7.3 % of withheld pixels are empty (8.9 % on
    cross-sweep), and none lies outside the source volume, because every sweep is centred on the
    kidney (F-05). Scoring only the field of view lowers PSNR by 0.36 to 0.38 dB for every method,
    and no ranking changes on either protocol. The +3 dB of the v2 explainer needs a 50 % empty
    frame, which the locked protocol never produces.
  - *3D reference (Major; the ranking flips).* On the voxels compounding observed, compounding is
    closest to the source volume for every patient: 35.4 dB and SSIM 0.945, against ImplicitVol's
    33.2 dB and 0.913. ImplicitVol's reported lead (+7.2 dB, "best 3D SSIM" 0.844 vs 0.842) comes
    entirely from the 22 % of unobserved voxels (+8.2 dB, SSIM +0.17, 6 of 6 patients), where
    compounding has nothing. On all voxels its SSIM lead is a tie (+0.002, p = 0.84).
- **Fix:** report the 3D scores on a common support: the voxels the compounding baseline observed,
  for every method, plus the unobserved voxels as a separate extrapolation row. Keep whole-frame
  withheld PSNR, and add the in-kidney PSNR as the organ-focused diagnostic. This links to Changes 1
  and 2 of the v2 protocol doc.
- **Found in B1:** the code already has a masked score. `eval/protocols.py:167` defines
  `fov_psnr`, "PSNR restricted to pixels where the measured frame is non-zero", and the gap runs
  record it as `withheld_fov_psnr`. The locked-protocol runs don't, so the fix is mostly wiring
  that metric into the locked protocol and the default table columns.

### F-04 (Major, labelling): development decisions made on test kidneys

| Decision | Informed by | Rows affected |
|---|---|---|
| UltraGauss volume export with the shadow integral (`volume_shadow: auto`, `23e398d`, Nov 27 05:49) | 263L's 3D-vs-source score (8.5 dB plain, 23.0 dB shadowed) | UltraGauss "3D SSIM vs source" in every table |
| `compounding_idwfill` added (Nov 29) | The gap-protocol rows on the 8 test kidneys | Its gap rows (the top row at every buffer) |
| 263R ImplicitVol gap fit reseeded (`seed=1`) | The seed-0 fit's bad test score (6.3 dB) | ImplicitVol, buffer 10 |
| DynUNet seed quoted | Best of 3 on test. B2: seed 0 beats seed 1 on 8 of 8 kidneys and seed 2 on 5 of 8 (Dice 0.792, 0.733, 0.776) | The doc already says to quote 0.77 ± 0.03; the post-segmentation table still uses seed 0 |
| 721L-300k refit after a session restart | Not result-driven | None (fine) |

Done well: budgets and every UltraGauss default (opacity reset off, the extent cap, the gradient
threshold) were tuned on 206L, which is not a test kidney, and the ranking rule came before the
results.
**Fix:** mark these rows as development, chosen after seeing test results, or repeat the
decisions on validation kidneys.

### F-05 (Minor, labelling): the expert label places every input sweep

- **What happens.** `data/reslice.py:173-189` centres every trajectory on the bounding box of the
  expert mask, with the probe 5 mm above the kidney top (`probe_offset_mm`). So every input is
  perfectly centred on the kidney, and never cut off or deep the way a real scan would be.
- **Assessment.** It is a fair stand-in for a sonographer, but it is a second place, after
  MedSAM2's oracle box, where the reference shapes the inputs. Onboarding §5.4 (leakage guards)
  doesn't mention it.
- **Measured consequence (session 4):** the observed footprint is identical on all 8 test kidneys,
  and at most 0.23 % of any kidney's voxels go unobserved (0 on 6 of 8). Every input set covers the
  whole organ by construction (see B4, "Where the unobserved voxels are").
- **Fix:** one sentence in §5.4 and in the report's Data section.

### F-06 (Minor): six patients, not five

- **The error.** `results_trusted.md` lines 20 and 60 say "8 kidneys from 5 patients". The test
  kidneys are 263L, 263R, 443R, 466L, 466R, 711L, 721L and 738R, which is 6 patients (263, 443,
  466, 711, 721, 738).
- The code groups by ID prefix (`trusted.py:148`), so the grouping is right; only the sentence is
  wrong.

### F-07 (Minor): population std in the tables

- `eval/results_table.py:98` uses `std(ddof=0)`. With n = 8 that is 6.5 % below the sample std.
- **Fix:** say so in the table note, or switch to `ddof=1`. The report should give paired CIs anyway.

### F-08 (Minor): slips in the docs

1. `results_trusted.md:77` names 371R among the worst MedSAM2 cases, but it isn't in the table.
2. Onboarding §5.3 says UltraGauss on the paper protocol was "run 2026-11-28, not yet in
   results_trusted.md". It is in that doc, which dates the run 2026-11-27.
3. Onboarding §8's gap row says "ImplicitVol bridges the block (24.7 to 15.5)". After the 263R
   reseed, the doc's buffer-10 value is 16.94.
4. Onboarding §8 says the `compounding_idwfill` "gap rows pending". They are in the doc.
5. The `evaluation.md` paper-protocol table gives a budget of "100k frame-steps per kidney", but
   ImplicitVol used 200k there (onboarding §6.5).
6. `research_methods.md` still says "real evaluation references cannot become training targets"
   and "Updated November 17". TRUSTED opts in to training on its references.
7. In `results_trusted.md`, "Reading the numbers" quotes a 3D SSIM of "0.86". That is the
   all-59 value (0.855); the test split is 0.842.
8. Onboarding §4.1 says PSNR is computed "over the supported pixels" (see F-03).

### F-09 (Minor; Major for slides): figures made before the fixes

- **What was wrong.**
  - **SV-010:** before Nov 28 17:08, `scripts/recon_figures.py` fell back without warning to
    resampling the saved volume when it couldn't find a neural run's checkpoint. For UltraGauss,
    the volume export differs greatly from the model's own renders.
  - **R-17/R-18:** the accuracy figure's caption and reference line were mislabelled.
- **Figures affected.** The 263L `planes`, `volume` and `lattice` figures and the
  reconstruction-accuracy figure were made on Nov 27.
- **Fix:** regenerate them before any of them goes on a slide.

### F-10 (Minor, reproducibility): reported runs came from uncommitted code

- **What B1 found.** Each run's `environment.json` records the git commit and a `dirty` flag.
  The runs from committed code are MedSAM2 on all 59 (`93b5d37`), DynUNet seed 0 training and
  test (`bbe9f8c`, `6011b4c`), 63 of the 64 locked-protocol UltraGauss stages, three off-lattice
  paper-protocol runs and the `compounding_idwfill` gap runs. Every other reported run had
  uncommitted changes: the compounding baseline behind every compounding row (`e3ffea1`, dirty),
  Ultra-NeRF and ImplicitVol on the test split, the DynUNet seeds 1 and 2, cross-sweep,
  post-segmentation, the UltraGauss paper-protocol runs and nearly all gap runs. No run folder
  saves the diff.
- **Why it matters.** The exact code behind those numbers can't be recovered from Git, so the
  report can't claim that they reproduce from a commit.
- **Mitigation already in the data.** `compounding_idw` on `e4eeaa7` reproduced all 32
  compounding gap rows from `8a1444d` with zero difference (B1 confirmed this), so the dirty state
  didn't change compounding there.
- **B1b: the compounding baseline reproduces from a clean commit.** `e4eeaa7`, clean worktree, on
  Windows, rebuilding the 0.6 mm volumes from the archive NIfTI (no cache), against the reported
  `e3ffea1`-dirty run on Linux: all 96 metrics per kidney equal (largest difference 7e-15 dB, in
  one per-frame PSNR), reconstructions identical voxel for voxel, segmentations and withheld frames
  identical, on all 8 test kidneys. So the dirty state did not change the baseline behind every
  compounding row. The other dirty-tree runs (the neural ones) were not rerun.
- **Fix.** Make the runner refuse a dirty tree, or save `git diff` into the run folder.

### F-11 (Major): the cross-sweep score mixes interpolation with guessing

The cross-sweep protocol fits on `linear0` and the fan and withholds all 96 frames of `linear1`.
`results_trusted.md` ("Cross-sweep protocol") explains the 4 to 8 dB drop against the locked rows
as "the orthogonal planes cross regions the fitted frames only touch at 1.35 mm pitch". It credits
ImplicitVol's +3 dB to its smooth field extrapolating "into the direction no frame sampled, where
compounding and UltraGauss leave holes" (`results_trusted.md:258-262` on `da72fb9`). B7 confirms that mechanism
and shows it is the whole lead, on frames that barely show the kidney.

B7 splits each withheld frame by how much of its field of view compounding could fill (compounding
renders 0 where no fitted frame lies within its kernel and 2 mm hole fill):

- **62 of 96 frames per kidney are inside the fitted footprint** (≥ 95 % filled). There compounding
  scores **34.6 dB, the same as on the locked protocol (34.1 dB)**. So crossing the fitted frames at
  1.35 mm pitch costs nothing. ImplicitVol ties (−0.07 dB, p = 0.78); UltraGauss (t20) trails on 6 of
  6 patients (−0.8 dB).
- **34 of 96 lie beyond it**, at both ends of `linear1`, outside `linear0`'s extent. Compounding
  renders them nearly black (11.6 dB). **254 of these 272 frames on the test split contain no kidney.**
- **ImplicitVol's whole +3.0 dB lead comes from those frames** (+8.5 dB there, 6 of 6 patients,
  p = 0.031), where its smooth field extrapolates background texture.

So the reported cross-sweep number is two tests averaged by a geometry accident (how far `linear1`
reaches past `linear0`): interpolation, where the methods tie, and guessing away from the kidney.
It is F-03's support problem again, in 2D planes rather than 3D voxels.

B8 (session 7) measures the same thing per pixel, by distance to the nearest fitting pixel. 29.5 % of the
cross-sweep field of view lies 4 mm or more from every input, but only 0.47 % of its kidney pixels do.
There compounding scores exactly like an all-black frame, and ImplicitVol only −0.1 to +3.2 dB above a
flat grey guess at the inputs' mean intensity.

**Fix (team):** report cross-sweep scores on the inside frames, or on pixels within a stated
distance of a fitted frame, and report the guessing frames separately if at all. The v2 proposal's
Change 1 (block hold-outs scored by distance to the inputs) does this. The doc's explanation
sentence should go.

## Phase B results (2026-11-29)

Records tier pulled with `aws s3 sync … --exclude "*" --include "*.json" --include "*.yaml"
--include "*.csv" --include "*.md" --include "*.log"`: 9,593 files, 331 MB, to
`E:\MIE429-data\audit\outputs\` (the bucket's `outputs/` holds 15,797 files, 22 GB). Scripts and
outputs:

| Script | Output (in `audit/out/`) | What it does |
|---|---|---|
| `scripts/b1_recompute.py` | `b1/records_long.csv`, `group_summary.csv`, `doc_check.csv`, `b1_report.json` | Reads every `metrics.json` (932 records, 117 run groups) with the standard library, recomputes the doc's numbers, checks splits, cache, provenance |
| `scripts/b1_followups.py` | `b1/b1_followups.json` | Label-transfer Dice per gap group, the seed-row spread, provenance per reported group |
| `scripts/b1_configs.py` | `b1/b1_configs.json` | Compares the protocol-defining config keys of every run with the baseline's |
| `scripts/b2_paired.py` | `b2/b2_paired.json` | Paired patient-level tests (same tests as `doc_table_check.py`) |
| `scripts/b2_figures.py` | `presentation-figures/audit/b2_*.png/.svg` | Three slide-ready per-kidney figures |
| `scripts/zip_s3_members.py` | `E:\MIE429-data\audit\trusted\` | Lists or extracts members of the bucket's TRUSTED archive by range requests, CRC-checked; the presigned URL comes from `ZIP_URL` only |
| `scripts/b3_ceilings.py` | `b3/b3_ceilings.json`, `b3_rows.csv` | Annotator agreement and the 1 mm resampling ceiling |
| `scripts/b4_support.py` | `b4/b4_support.json`, `b4_plane_rows.csv` | Withheld-plane and 3D image scores on four / three supports |
| `scripts/b5_lesions.py` | `b5/b5_lesions.json` | Lesion vs healthy split of the all-59 runs (takes about 4 min: exact permutation over C(59, 6)) |
| `scripts/b6_largest_component.py` | `b6/b6_largest_component.json`, `b6_rows.csv` | DynUNet rescored with the largest-component step (about 35 min) |
| `scripts/b1b_launch.py`, `b1b_compare.py` | `b1b/b1b_compare.json` | The clean-commit rerun of the baseline and its comparison |
| `scripts/phaseb_figures.py` | `presentation-figures/audit/b3_*, b4_*, b6_*` | Four slide-ready figures from the B3, B4 and B6 outputs |

Rerun from `MIE429/`: `"$PY" -I audit/scripts/b1_recompute.py E:/MIE429-data/audit/outputs <rt.md>
audit/out/b1`, then the others with `E:/MIE429-data/audit/outputs audit/out/b1` (follow-ups,
configs) or `audit/out/b1/records_long.csv` (B2). Session 3 (with `O=E:/MIE429-data/audit`):

```bash
"$PY" -I audit/scripts/b3_ceilings.py $O/trusted/TRUSTED_dataset_for_nsd/US_DATA/US_masks $O/cache/trusted $O/outputs audit/out/b3
"$PY" -I audit/scripts/b4_support.py $O/outputs $O/cache/trusted audit/out/b4
"$PY" -I audit/scripts/b5_lesions.py audit/out/b1/records_long.csv $O/outputs/trusted-dynunet-v1/splits.json audit/out/b5
"$PY" -I audit/scripts/b6_largest_component.py $O/outputs $O/cache/trusted audit/out/b6
"$PY" -I audit/scripts/b1b_compare.py $O/b1b/outputs/b1b_clean_baseline/2026-11-29_12-23-19 $O/outputs/trusted-baseline-compounding-threshold audit/out/b1b
"$PY" -I audit/scripts/phaseb_figures.py audit/out presentation-figures/audit   # --only b3,b4,b6
```

The B1b rerun command (needs a fresh `git worktree add --detach <wt> e4eeaa7` first) is in
`scripts/b1b_launch.py`'s docstring and in the B1b section below.

### B1: the tables reproduce from the records

- **Doc numbers.** 226 means and stds across every TRUSTED table in `results_trusted.md` (all-59,
  test split, seeds, locked reconstruction, the 3D PSNR in the text, cross-sweep,
  post-segmentation, the coverage gap): **all 226 means match**. All stds match the population std
  (F-07), except the twelve seed-averaged gap rows (below).
- **Per-kidney table.** All 56 cells (7 methods × 8 kidneys, PSNR and SSIM) match exactly.
- **MedSAM2 on all 59.** Median 0.740, 19 above 0.8, best 0.938, and the worst-six table all match.
- **Smaller checks that match.** The DynUNet validation Dice (0.81, 0.77, 0.75, from
  `training_metrics.json`, which is the final epoch), the seed spread 0.767 ± 0.025, the
  UltraGauss 1 h vs 20 min gap values, the label-transfer Dice (0.943, 0.909, 0.864, 0.771 in every
  full gap group), and `compounding_idw` = `compounding` on all 32 gap rows.
- **Seed-averaged gap rows.** Their ± pools all 24 fits (8 kidneys × 3 seeds). All 12 match that
  definition; every other row's ± is across 8 kidneys. The difference is at most 0.17 dB, so it is
  only a labelling note for the table caption.
- **Splits.** 190 `splits.json` files share one test set: 263L, 263R, 443R, 466L, 466R, 711L, 721L,
  738R, from **6 patients** (confirms F-06). DynUNet's `training_data.json` lists the test kidneys
  only under `splits/test`.
- **Cache.** No record anywhere has `reconstruction_cache_hit` = 1. Only three gap runs and
  UltraBones carry cache metadata, and all are misses. So the Nov 28 cache-key fix (`dc84f35`)
  cannot have affected a reported number.
- **Configs.** Every locked-protocol run (baseline, MedSAM2, DynUNet and its seeds, Ultra-NeRF,
  ImplicitVol, UltraGauss, post-segmentation) has the baseline's data, split, hold-out, grid and
  evaluation settings. The only differences are keys added later (`data.cache_dir`,
  `eval.reconstruction.fitting_planes`, the prompt fields) and the per-invocation `subjects`.
- **Timing of the lock.** The lock commit (`354f18b`, Nov 25 22:51 EST) came about an hour after
  the threshold baseline started on all 59 kidneys (21:45 EST). Every later run kept those
  settings, and a Dice-0.25 baseline gives no reason to tune them, so this isn't a finding. The
  report should still say the protocol was fixed after the first full run.
- **New finding:** F-10 (provenance).

### B2: paired per-kidney tests

Exact two-sided sign-flip over 6 patients (minimum p = 0.031), and a cluster bootstrap over
patients. No multiplicity correction, so read p as descriptive.

| Comparison | Metric | Means | Δ (95% CI) | Better on | p |
|---|---|---|---|---|---|
| DynUNet: compounding vs ImplicitVol | Dice | 0.792 vs 0.707 | +0.085 (+0.055, +0.119) | 8/8 kidneys, 6/6 patients | 0.031 |
| DynUNet: compounding vs UltraGauss-100k | Dice | 0.792 vs 0.731 | +0.061 (+0.041, +0.091) | 8/8, 6/6 | 0.031 |
| DynUNet: compounding vs UltraGauss-300k | Dice | 0.792 vs 0.728 | +0.064 (+0.037, +0.091) | 7/8, 6/6 | 0.031 |
| DynUNet: compounding vs UltraGauss-300k | HD95 | 25.0 vs 58.1 mm | −33.2 (−35.7, −29.1) | 8/8, 6/6 | 0.031 |
| MedSAM2: compounding vs ImplicitVol | Dice | 0.661 vs 0.663 | −0.002 (−0.072, +0.055) | 4/8, 4/6 | 0.97 |
| MedSAM2: compounding vs UltraGauss-100k | Dice | 0.661 vs 0.613 | +0.047 (−0.025, +0.110) | 4/8, 3/6 | 0.28 |
| MedSAM2: compounding vs UltraGauss-300k | Dice | 0.661 vs 0.637 | +0.024 (−0.071, +0.097) | 4/8, 3/6 | 0.78 |
| DynUNet vs MedSAM2 (compounding) | Dice | 0.792 vs 0.661 | +0.131 (+0.067, +0.222) | 7/8, 6/6 | 0.031 |
| DynUNet vs MedSAM2 (compounding) | MSSD | 4.8 vs 6.4 mm | −1.53 (−2.69, −0.35) | 7/8, 5/6 | 0.062 |
| DynUNet vs MedSAM2 (compounding) | HD95 | 25.0 vs 25.9 mm | −1.0 (−5.2, +3.5) | 7/8, 5/6 | 0.31 |
| DynUNet seed 0 vs seed 1 | Dice | 0.792 vs 0.733 | +0.059 (+0.034, +0.095) | 8/8, 6/6 | 0.031 |
| DynUNet seed 0 vs seed 2 | Dice | 0.792 vs 0.776 | +0.016 (+0.004, +0.028) | 5/8, 5/6 | 0.094 |

Full list (36 comparisons, MSSD and HD95 included): `out/b2/b2_paired.json`.

- **F-01:** confirmed and sharpened (see F-01).
- **F-02:** DynUNet beats MedSAM2 clearly on Dice, less on MSSD, and not on HD95. That fits
  stray islands inflating DynUNet's HD95; B6 will measure it.
- **F-04:** seed 0 is the best of three, systematically against seed 1.
- **Figures** (2666 × 1500, Nov 26 style), in `presentation-figures/audit/`:
  `b2_postseg_delta` (Δ Dice vs compounding, per kidney, both segmenters), `b2_segmenters`
  (DynUNet vs MedSAM2 dumbbells for Dice, MSSD, HD95), `b2_seeds` (three seeds per kidney).

### B1b: the compounding baseline from a clean commit (F-10)

Launcher `scripts/b1b_launch.py` (runs the repo's evaluate CLI from a clean worktree under `-I`;
refuses a dirty tree or an enabled bucket push), comparison `scripts/b1b_compare.py`, output
`out/b1b/b1b_compare.json`. The rerun is in `E:\MIE429-data\audit\b1b\outputs\`.

- **Run:** `git worktree add --detach … e4eeaa7`, then `data=trusted seg=threshold`, the 8 test kidneys,
  `data.root` = the extracted archive (8 images + STAPLE masks), `data.cache_dir=null`,
  `cache.reconstructions=off`, `sync.after_run=null`. Recorded `git.commit` `e4eeaa7`, `dirty: false`.
  17 min on CPU for 8 kidneys, mostly reading the 0.3 mm NIfTI. The worktree was removed afterwards.
- **Result:** identical to the reported run on all 8 kidneys (see F-10). Reconstructions, segmentations,
  withheld frame ids and all 96 metrics per kidney match; the only metric present in one run and not
  the other is `reconstruction_cache_hit` (added after Nov 26). Config differences are keys added
  later, all off or empty, plus `trainer.deterministic`, which compounding doesn't use.
- **Also confirmed:** building the 0.6 mm volumes from the raw archive gives the same result as the
  bucket's NPZ cache.
- **Process note:** by default every run pushes its records to `s3://…/outputs/<run>/`
  (`configs/sync/default.yaml`, `after_run: records`). Anyone rerunning locally with SSO active
  should pass `sync.after_run=null`, or their test runs land in the team bucket.

### B6: DynUNet with a largest-component step (F-02)

Script `scripts/b6_largest_component.py`, outputs `out/b6/b6_largest_component.json` and
`b6_rows.csv`. Inputs: `segmentation.nii.gz` (+ sidecar) of 13 runs × 8 test kidneys and the 0.6 mm
STAPLE reference from the cache. Each segmentation is resampled onto the reference lattice with the
repo's `resample_volume` and scored with its `dice` / `surface_distances`, as `pipeline.py:237`
does. The step is the repo's own `seg.medsam2.largest_component` (26-connected), applied on the
segmentation's 1 mm grid.

- **Gate: 0 failures over 104 run-kidneys.** Recomputed Dice, MSSD and HD95 equal the records exactly
  (tolerance 1e-9), and each run's recorded `segmentation_evaluation_grid` equals the cache grid.
  On MedSAM2 and threshold, which already keep one component, the step changes nothing (control).
- **Mean over the 8 test kidneys, reported → largest component only:**

  | DynUNet run | Components | Voxels removed | Dice | MSSD (mm) | HD95 (mm) |
  |---|---|---|---|---|---|
  | compounding, seed 0 (reported) | 56 | 0.9 % | 0.792 → 0.795 | 4.84 → 4.58 | 25.0 → 23.7 |
  | compounding, seed 1 | 68 | 2.1 % | 0.733 → 0.743 | 6.43 → 5.91 | 31.0 → 29.0 |
  | compounding, seed 2 | 64 | 1.8 % | 0.776 → 0.783 | 5.16 → 4.76 | 26.3 → 24.4 |
  | ImplicitVol | 152 | 6.5 % | 0.707 → 0.735 | 8.96 → 6.61 | 48.3 → 35.4 |
  | UltraGauss-100k | 144 | 9.6 % | 0.731 → 0.772 | 9.15 → 5.48 | 55.8 → 29.0 |
  | UltraGauss-300k | 122 | 12.5 % | 0.728 → 0.780 | 9.63 → 5.24 | 58.1 → 27.7 |
  | Ultra-NeRF | 377 | 23.0 % | 0.419 → 0.473 | 11.58 → 9.40 | 45.1 → 35.0 |

  Dice rises on 6 of 6 patients in every run, so the removed islands are almost all false positives
  (summed over the 8 kidneys, at most 1,529 removed 0.6 mm voxels fall inside the reference in any
  run, Ultra-NeRF aside with 17,266).
- **Comparisons with the step on both sides** (patient-level sign-flip, as in B2):
  - DynUNet vs MedSAM2 on compounding: Dice +0.135 (6 of 6), HD95 −2.3 mm (5 of 6, p = 0.094).
    Unchanged in substance from B2: the two segmenters have similar HD95.
  - Compounding vs ImplicitVol: Dice +0.061, HD95 −11.7 mm (6 of 6 each).
  - Compounding vs UltraGauss-100k: Dice +0.023, HD95 −5.3 mm (6 of 6 each).
  - Compounding vs UltraGauss-300k: Dice +0.015 (4 of 6, p = 0.16), HD95 −4.0 mm (p = 0.34): a tie.
  - Compounding vs Ultra-NeRF: Dice +0.323 (6 of 6).
- **Seeds:** with the step, the seed means are 0.795, 0.743 and 0.783 (F-04 unchanged).
- **Figure:** `presentation-figures/audit/b6_largest_component`.

### B3: the reference's own ceiling

Script `scripts/b3_ceilings.py`, outputs `out/b3/b3_ceilings.json` and `b3_rows.csv`. Inputs: the
Annotator 1, Annotator 2 and STAPLE (`GT_estimated_masksUS`) US masks of the 8 test kidneys and the
archive README, extracted by range requests from the bucket's archive
(`scripts/zip_s3_members.py`, CRC-checked) to `E:\MIE429-data\audit\trusted\`.

- **Gate: 0 failures.** The repo's `downsample_volume(STAPLE, 2)` equals the cache's labels voxel
  for voxel, with the same grid, on all 8 kidneys. So the reference every run was scored against is
  exactly the archive's STAPLE mask at 0.6 mm. The annotator grids equal STAPLE's.
- **Results (mean over 8 kidneys, [min, max]):**

  | Comparison | Dice | MSSD (mm) | HD95 (mm) |
  |---|---|---|---|
  | Annotator 1 vs Annotator 2, 0.3 mm | 0.947 [0.915, 0.971] | 0.99 | 2.8 |
  | Annotator 1 vs Annotator 2, 0.6 mm (the scoring lattice) | 0.947 [0.915, 0.972] | 1.03 | 2.9 [1.3, 5.9] |
  | Annotator 1 or 2 vs STAPLE, 0.6 mm | 0.971, 0.973 | 0.58, 0.55 | 2.0, 1.7 |
  | Perfect mask through the 1 mm grid, nearest | 0.985 [0.983, 0.987] | 0.27 | 0.7 |
  | Perfect mask through the 1 mm grid, linear > 0.5 | 0.987 [0.985, 0.989] | 0.24 | 0.6 |
  | *DynUNet seed 0 (reported)* | *0.792* | *4.8* | *25.0* |
  | *MedSAM2, oracle box (reported)* | *0.661* | *6.4* | *25.9* |

- **What it means.**
  - The 1 mm reconstruction grid costs about 1.5 % Dice and 0.6 mm HD95; the 0.6 mm downsampling
    costs nothing measurable (annotator agreement is the same at 0.3 and 0.6 mm).
  - The methods sit far below the inter-annotator band (Dice 0.95, HD95 3 mm). The gap is
    segmentation error, not reference noise or resampling. One exception: on 466L DynUNet (0.92)
    matches the annotators' own agreement (0.91).
  - Annotator vs STAPLE (0.97) is optimistic, since STAPLE is built from those two masks. Use
    Annotator 1 vs Annotator 2 as the human band.
- **Figure:** `presentation-figures/audit/b3_ceiling`.

### B4: image scores on the supports that carry information (F-03)

Script `scripts/b4_support.py`, outputs `out/b4/b4_support.json` and `b4_plane_rows.csv`. Inputs (from
the bucket, under `E:\MIE429-data\audit\outputs\`): `withheld.npz` + `withheld_rendered.npz` (the
exact images each run scored) for the post-segmentation, cross-sweep and DynUNet seed 1/2 runs;
`reconstruction.nii.gz` for the baseline and the four neural post-segmentation runs; the
baseline's `coverage_mask.nii.gz`; the source intensity from the 0.6 mm cache.

- **Gate: 0 failures.** Whole-frame PSNR and SSIM recomputed with the repo's `psnr` / `ssim` equal
  the recorded `withheld_psnr` / `withheld_ssim` on all 72 run-kidneys. The stand-in renders are
  valid: each post-segmentation run's withheld scores equal its locked run's exactly (difference
  0.0), and DynUNet seed 1's equal the baseline's. The recomputed `reference/*` (5 methods) and
  compounding's `reference_observed/*` equal the records.
- **Withheld planes, mean over the 8 test kidneys (PSNR in dB / SSIM):**

  | Method (locked) | Whole frame (reported) | Field of view | Inside the kidney |
  |---|---|---|---|
  | compounding | 34.06 / 0.873 | 33.71 / 0.865 | 36.02 / 0.893 |
  | ImplicitVol | 33.76 / 0.871 | 33.39 / 0.858 | 35.65 / 0.907 |
  | UltraGauss-100k | 35.15 / 0.901 | 34.77 / 0.884 | 37.97 / 0.947 |
  | UltraGauss-300k | 35.44 / 0.913 | 35.06 / 0.899 | 38.56 / 0.960 |
  | Ultra-NeRF | 27.09 / 0.584 | 26.71 / 0.547 | 27.73 / 0.581 |

  - Every PSNR ranking is the same on all four supports (frame, inside the source volume, field of
    view, kidney); "inside the source volume" equals the whole frame because no withheld pixel
    leaves the volume.
  - Inside the kidney, UltraGauss's lead over compounding grows: +1.95 dB (100k) and +2.54 dB (300k),
    6 of 6 patients each, against +1.08 and +1.38 on the whole frame. This strengthens F-01's
    "UltraGauss renders in-sweep planes best".
  - Cross-sweep: ImplicitVol's +2.97 dB whole-frame lead over compounding shrinks to +0.26 dB inside
    the kidney (5 of 6 patients, p = 0.44). Its cross-sweep advantage is mostly outside the organ.
- **3D reference, mean over the 8 test kidneys (PSNR in dB / SSIM).** Observed = compounding's
  `coverage_mask`, 78.1 % of the grid; the same voxels are used for every method.

  | Method | All voxels (reported) | Observed (78 %) | Never observed (22 %) |
  |---|---|---|---|
  | compounding | 20.7 / 0.842 | **35.4 / 0.945** | 14.2 / 0.339 |
  | ImplicitVol | **27.8 / 0.844** | 33.2 / 0.913 | **22.4 / 0.510** |
  | UltraGauss-100k | 21.8 / 0.832 | 32.6 / 0.933 | 15.5 / 0.365 |
  | UltraGauss-300k | 20.6 / 0.817 | 31.3 / 0.929 | 14.3 / 0.335 |
  | Ultra-NeRF | 14.7 / 0.320 | 15.7 / 0.318 | 12.4 / 0.332 |

  On the observed voxels every neural method trails compounding on PSNR on 6 of 6 patients
  (−2.2, −2.8 and −4.1 dB). The reported ranking is a ranking of extrapolation into unobserved space.
- **Where the unobserved voxels are (session 4).** The observed footprint is *identical* on all 8
  test kidneys (1,451,901 voxels, 78.103 % of the 135×102×135 grid), because the expert label's
  bounding box places the sweeps (F-05). In every constant-depth plane it is a cross (the two
  linear sweeps); the corners, 19 % of each plane, are never observed. **The kidney itself is
  observed almost entirely: at most 0.23 % of its voxels are unobserved (263R), and 0 on 6 of 8.**
  So the 22 % never-observed voxels are background tissue, and full kidney coverage is guaranteed
  by construction (another face of F-05). Figure: `presentation-figures/trusted-images/g2_reconstructions`.
- **Figures:** `presentation-figures/audit/b4_withheld_support` and `b4_volume_support`.

### B5: lesion and healthy kidneys (constraint C2)

Script `scripts/b5_lesions.py`, output `out/b5/b5_lesions.json`. The lesion list is from the
archive's `README.txt` (line 70): renal lesions in 250R, 283L, 371R and 915L, and in both kidneys of
patient 314 (314L, 314R), so 6 kidneys from 5 patients.

- **The test split has no lesion kidney.** Every test-split number in the docs is on healthy
  kidneys. DynUNet trained on four lesion kidneys (250R, 283L, 371R, 915L) and was validated on two
  (314L, 314R). Training on them is fine under C2 if the report says so.
- **All-59 runs.** MedSAM2 scores lesion kidneys clearly worse: Dice 0.475 against 0.688 on the 53
  healthy (exact permutation p = 0.022, kidneys as units), MSSD 8.8 against 5.8 mm. 250R and 314L
  are among its worst six. Dropping the lesion kidneys moves the all-59 mean from 0.666 to 0.688.
  371R ranks 52 of 59, outside the worst six (consistent with F-08 item 1).
- The threshold baseline scores lesion kidneys *better* (Dice 0.339 against 0.247). It is an Otsu
  baseline with Dice 0.25, so this says nothing about the kidneys.
- Withheld PSNR/SSIM and 3D SSIM don't differ (p = 0.33 to 0.91): lesions change the label task,
  not the reslicing.
- **For the report:** quote the healthy subset next to any all-59 number, and state that the test
  split is healthy only.
- **Not a finding, a note:** the README also gives the dataset's official 5-fold patient splits. The
  repo uses its own seeded split, so its numbers aren't comparable fold-by-fold with the TRUSTED
  paper's.

### B7: what the cross-sweep score is made of (F-11; session 4)

Script `scripts/b7_crosssweep.py`, output `out/b7/b7_crosssweep.json` (per-kidney rows, a summary
and all 768 frames). Inputs: `withheld.npz` + `withheld_rendered.npz` of the four
`trusted-crosssweep-*` runs and of `trusted-dynunet-v1-seed1-test` (locked compounding).

- **Gate:** every recorded per-frame PSNR (768 frames × 4 methods, plus the 200 locked frames)
  equals the repo's `psnr` on the scored render, to 1e-4. Truth frames are identical across runs.
- **Frame groups** use the compounding render: the share of each frame's field-of-view pixels
  (truth > 1e-6) that compounding filled. Inside ≥ 95 %, outside ≤ 5 %, partial in between;
  "beyond" = partial + outside. The groups depend only on the fitted geometry, which is the same
  for every method and, on these 8 kidneys, the same for every kidney (62 / 34 frames).
- **Mean withheld PSNR (dB), 8 test kidneys:**

  | Group (frames) | compounding | ImplicitVol | UltraGauss-100k t20 | Ultra-NeRF |
  |---|---|---|---|---|
  | all, as reported (768) | 26.50 | **29.47** | 26.22 | 22.94 |
  | inside (496) | **34.65** | 34.58 | 33.85 | 26.11 |
  | partial (130) | 10.93 | **22.12** | 11.19 | 18.61 |
  | outside (142) | 12.24 | **18.41** | 13.30 | 16.01 |
  | beyond = partial + outside (272) | 11.64 | **20.17** | 12.30 | 17.16 |

  Locked-protocol compounding on the same kidneys: 34.06 dB.
- **Paired against compounding (patients ahead of 6, sign-flip p):** ImplicitVol inside −0.07 dB
  (5 of 6, p = 0.78), beyond +8.52 dB (6 of 6, p = 0.031). UltraGauss t20 inside −0.80 dB (0 of 6,
  p = 0.031), beyond +0.66 (p = 0.53). Ultra-NeRF inside −8.53 dB (0 of 6, p = 0.031).
- **Figure:** `presentation-figures/trusted-images/g3_withheld` (a typical inside and beyond frame of
  263R, with each method's scored render).

### B8: withheld PSNR against distance to the nearest input (F-11; session 7)

Script `scripts/distance_figures.py`, outputs `out/distance/psnr_vs_distance.json` (per kidney, per
fine distance band, per method: squared-error sums and pixel counts) and the figure's own JSON. This
is the Nov 26 synthetic `h3` measured on TRUSTED. Distance = from each withheld pixel centre to the
nearest fitting pixel centre, over every pixel of every fitting frame (`gap_diagnostics`' definition).
Inputs: `fitting.npz` of `trusted-dynunet-v1-seed1-test` (locked) and `trusted-crosssweep-compounding`
(pulled Nov 29, session 7), plus B4's and B7's renders.

- **Gates (all passed):**
  1. The distance code reproduces the recorded `withheld_nearest_training_mm` mean and p95 of
     `gap-trusted-compounding` buffer0 and buffer5 on all 8 kidneys, to 1e-6 mm (4.105 / 6.842 mm and
     10.947 / 13.684 mm, the same on every kidney, as F-05 predicts).
  2. Every recorded per-frame PSNR equals the recompute from the scored render (B7's gate).
  3. The fitting frame IDs are the same in every method's run (215 locked, 144 cross-sweep).
  4. Per-frame field-of-view PSNR reproduces B4's locked `fov_psnr` for all 5 methods. The cross-sweep
     frame groups and means equal B7's.
- **Where the scored pixels sit** (field of view = truth > 1e-6; pooled over 8 kidneys):

  | Test set | ≤ 1.5 mm | 1.5 to 4 mm | ≥ 4 mm |
  |---|---|---|---|
  | Locked, field of view (p5/p50/p95 0.11 / 0.40 / 1.37 mm) | 100 % | 0 | 0 |
  | Cross-sweep, field of view (0.13 / 0.49 / 21.4 mm) | 66.0 % | 4.5 % | **29.5 %** |
  | Cross-sweep, kidney pixels | 98.8 % | 0.7 % | **0.47 %** |

- **Pooled cross-sweep PSNR per zone (dB):** compounding 35.2 / 14.6 / 9.3; ImplicitVol 34.1 / 23.9 /
  19.4. Two guesses that never see the withheld frame, on the same pixels: an all-black frame scores
  8.8 / 9.1 / 9.3, and a flat grey at the fitting frames' mean intensity 20.4 / 19.0 / 18.4.
  - **≥ 4 mm, compounding is the black frame** (within 0.02 dB; it fills 0.14 % of those pixels). It is
    black on every kidney.
  - **ImplicitVol is −0.1 to +3.2 dB above the flat grey** band by band. The margin decays from +3.2 dB
    at 4 to 5 mm to −0.1 dB at 25 to 30 mm. It beats compounding there on 8 of 8 kidneys (+5.3 to
    +12.3 dB), but mostly by not being black.
  - **≤ 1.5 mm, compounding leads** (+1.0 dB pooled; on 6 of 8 kidneys; 466L and 721L favour
    ImplicitVol by 0.7 dB).
  - **At the same distance the two protocols give compounding the same score** within 1.3 dB
    (0 to 1.5 mm bands: locked 35.5 / 35.0 / 34.6 / 33.6 / 29.7, cross-sweep 35.6 / 35.4 / 35.2 / 32.3 /
    30.6). The protocols differ mainly in how far their pixels sit from the inputs.
- **Caveat:** distance bands also differ in content. The locked 1 to 1.5 mm band holds 24.5 % of the
  field of view but 2.2 % of the kidney pixels. There, kidney-only PSNR is 34.7 dB against 29.7 dB on
  the field of view. So the drop inside 1.5 mm is partly what the pixels show, not only distance. The
  far-zone claims don't depend on this, because the baselines are scored on the same pixels.
- **UltraGauss-100k (t20) near the inputs** (scratch check, pooled over 8 kidneys): within 0.75 mm of
  a fitting pixel it scores 31.0 dB on the inside frames (compounding 35.4) but **10.0 dB on the 130
  partial frames** (compounding 34.1, ImplicitVol 31.3). Its mean error there is −0.29: it renders a dim
  haze (mean ≈ 0.03) where the truth is bright, right beside the fitted frames. The 20-minute snapshot
  hasn't fitted the edges of the covered region. This qualifies B7's UltraGauss row ("beyond +0.66 dB"
  isn't extrapolation either). It's one snapshot, so it gets no finding ID; it is left off the slide.
- **Figure:** `presentation-figures/audit/d1_psnr_vs_distance` (PNG + SVG + JSON).

## Phase C results (2026-11-29, session 5)

### C1: what the proposal asked for and what the repo measures (validation)

Sources: the proposal (Oct 8, `proposal/Deaf_AI_&_SonoVision_Proposal.txt:38-54`), the team's own
metric-to-objective table (onboarding §4.2 on `da72fb9`), the run records (B1) and the DUA. Numbers
are test-split means (8 kidneys).

| Proposal item | What the repo measures | Gap | For the report |
|---|---|---|---|
| F1: labelled 3D reconstruction | A volume per kidney plus a segmentation of it | None, for one label | |
| F2: overlays of organ *parts* | Whole-kidney mask only (TRUSTED has one class) | No parts | Deviation: F2 shows the whole organ |
| O1: Dice and mean surface distance against an **independent** 3D reference | `whole_organ_dice`, `mssd_mm`, `hd95_mm` against the STAPLE mask of the volume the inputs were resliced from | The reference comes from the same acquisition as the inputs, and it also places the sweeps (F-05). TRUSTED's paired CT would be independent but needs registration; unused | Say what the reference is. Quote the human band (0.947) and the 1 mm ceiling (0.987) beside every Dice (B3). State the surface-distance convention (C3) |
| O2: Dice between the input's organ outline and the reconstruction slice, **at input and withheld planes** | `withheld_dice` is recorded in every run (DynUNet 0.663, MedSAM2 0.641; threshold 0.343) but appears only in the cross-sweep table. No input-plane Dice exists. The headline "O2" numbers are withheld PSNR/SSIM (onboarding §4.2) | Half measured; image scores stand in for outline Dice | Report `withheld_dice` beside withheld PSNR, and add the input-plane Dice (v2 doc) or log the deviation. The proposal's methods paragraph does name SSIM and PSNR for "consistency between reconstructed and original slices" |
| O3: per-class Dice against expert segmentation | `dice_class_1`, identical to `whole_organ_dice` | One class, so O3 = O1 | Deviation |
| O4: minutes per subject | `reconstruction_fit_seconds` + `segmentation_inference_seconds`: compounding 42–53 s + DynUNet 1.5 s (MedSAM2 9 s), so about 1 min with I/O; ImplicitVol 39 min, Ultra-NeRF 19 min, UltraGauss 60 min | The neural times are budgets chosen in advance, on a shared GPU (PLAN obs. 5), not times to convergence. Snapshot and post-segmentation runs record checkpoint-load time (1–11 s) as fit time; the doc says so for the snapshots (`results_trusted.md:157`) | Quote each time with its budget and hardware; never take fit time from a `postseg-*` or snapshot run |
| C1: no intrinsic motion | Kidney volumes resliced from static 3D scans | Breathing motion is absent by construction, so results won't transfer to freehand scans as they stand | Deviation (organ) plus a limitation |
| C2: healthy subjects only | 6 lesion kidneys of 59; none in test; 4 in DynUNet's training set, 2 in validation (B5) | Training and validation include lesions | Say so; quote the healthy subset beside all-59 numbers |
| C3: 2D images the only input; 3D data for evaluation only | The 2D inputs are planes resliced from the 3D volume, with **known poses** as input. The 3D expert mask places every sweep (F-05). MedSAM2's box prompt comes from the 3D reference. DynUNet trains on other patients' 3D masks | Four uses of 3D data beyond evaluation; only the last is ordinary training | Deviation list below; label MedSAM2 rows "oracle prompt" |
| C4: data licensed for non-commercial academic use | TRUSTED DUA: no distribution "with the exception of using small portions of data for the exclusive purpose of clarifying academic publications or presentations" (Art. 2); access link not to be shared (Art. 1); cite the paper in "all documents and published artefacts including presentations and educational material" (Art. 5a). No commercial clause | The full archive sits in the team bucket, so everyone with bucket access needs their own signed DUA | Cite on every image slide, in the report and in the viewer; confirm every bucket user signed |
| C5: educational use only | Slides, report, viewer | None | The viewer is "educational material" under Art. 5a: it must cite TRUSTED |

**Deviations from the proposal to log and justify in the report** (the guidebook requires it):

1. Organ: liver → kidney (no public liver set with posed frames and labels; LiverUSRecon access never came).
2. Acquisition: freehand 2D scans → planes resliced from 3D volumes, with the original probe's artefacts
   frozen in its direction.
3. Labels: one class, so F2 and O3 reduce to the whole organ.
4. Poses are inputs (the open C3 question for the client).
5. Lesion kidneys in training and validation (C2); the test split is healthy only.
6. The O1 reference is not independent of the inputs, and it places them (F-05).
7. MedSAM2 is prompted with a box taken from the reference (C3).
8. O2 is reported as image similarity; outline Dice exists only at withheld planes and is not in the
   headline tables.
9. Methods: 3D nnU-Net → DynUNet (adapted, no self-configuration); UltraGauss written from the paper (no
   official code); ImplicitVol with known poses (the paper estimates them); Ultra-NeRF through the
   UltraNeRF-Studio port. Each label (faithful, adapted, simplified) must match the code.
10. Data: neither proposal dataset carries the main track (the Ultra-NeRF liver set has 2 unlabelled
    sweeps; LiverUSRecon access "never came through", per Edwin; whether the request was ever sent is
    unconfirmed).

### C3: the metric code against independent implementations (verification)

Every Phase B check reused the repo's own `dice`, `surface_distances`, `psnr`, `ssim` and
`resample_reference`. C3 checks those functions against code that shares none of their path, on the
same real inputs. Scripts `scripts/c3_metric_crosscheck.py` (6 min) and `scripts/c3_followups.py`
(2 min); outputs `out/c3/c3_metric_crosscheck.json`, `c3_followups.json`, `c3_log.txt`.

Inputs: 4 segmentation runs × 8 test kidneys (DynUNet seed 0 and MedSAM2 on compounding, the threshold
baseline, DynUNet on UltraGauss-300k), every withheld frame of 3 locked-protocol runs (600 frames), and
the 3D reference score of 5 reconstructions × 8 kidneys.

| Check | Independent implementation | Result |
|---|---|---|
| Dice | NumPy count; SimpleITK `LabelOverlapMeasures` | Equal to the repo on 32 of 32 (< 1e-12); the repo equals the records |
| Surface voxels | 6-neighbour boundary by explicit array shifts | Identical sets to the documented erosion definition, 64 of 64 masks |
| MSSD, HD95 | k-d tree on physical voxel centres (not a distance transform) | Equal to the repo to < 1e-6 mm on 32 of 32; the repo equals the records |
| Spacing axis order | Synthetic ellipsoids at 0.5 × 0.8 × 1.3 mm | The repo matches the zyx-ordered k-d tree (HD95 3.40 mm); a swapped order would give 7.00 mm. TRUSTED (0.6 mm) and SegThy are isotropic, so no reported TRUSTED or SegThy number could be hit; UltraBones' scoring grid was not checked |
| Hausdorff (maximum) | SimpleITK `HausdorffDistance` | Equal to the surface-based maximum on 31 of 32. The exception (MedSAM2, 466R: 16.5 vs 8.9 mm) is 8 internal cavities in the prediction (398 voxels, all inside the reference): ITK scores voxels inside the other mask as 0, the surface convention scores the cavity walls |
| Label resampling 1 mm → 0.6 mm | SimpleITK nearest-neighbour `Resample` with the same origin, spacing and direction | Identical inside the repo's support on 32 of 32. All differences (0 to 57,170 voxels per mask) lie in the outer half-voxel rim of the 1 mm grid, which the repo excludes by design (support = the hull of voxel centres). Effect if included: Dice ≤ 0.0022, HD95 ≤ 0.57 mm |
| Intensity resampling 0.6 mm → 1 mm | SimpleITK linear `Resample` | Equal to the repo's trilinear output to 3e-8 on the support (8 of 8) |
| PSNR | Closed form | Equal (0.0 difference) on 600 frames and 40 volumes; the repo equals the records |
| SSIM | Box-window SSIM from cumulative sums (sample covariance, K1 0.01, K2 0.03, L 1, fully supported windows only) | Equal to the repo to 3e-13 on 600 frames and 40 volumes; the repo equals the records |

**Gate: 0 failures.** The metric code computes what `eval/metrics.py`'s docstring says it computes.

**How much the conventions matter** (8-kidney means; the repo's convention first):

| Run | MSSD → pooled ASSD (mm) | HD95 → pooled HD95 (mm) | 6- → 26-connected surface: MSSD, HD95 (mm) |
|---|---|---|---|
| DynUNet, compounding | 4.84 → 6.16 | 24.96 → 22.92 | 4.58, 24.48 |
| MedSAM2, compounding | 6.37 → 7.41 | 25.94 → 23.74 | 6.11, 25.55 |
| DynUNet, UltraGauss-300k | 9.63 → 13.97 | 58.13 → 55.28 | 9.18, 57.50 |
| threshold | 23.06 → 27.50 | 51.46 → 50.53 | 22.58, 51.03 |

- Pooled ASSD (MONAI's symmetric average surface distance) runs 16 to 45 % above the repo's MSSD,
  most where the prediction has islands, because it weights each direction by its surface size. So
  never set the repo's MSSD beside a MONAI or medpy ASSD. No paired comparison changes direction
  under either convention (DynUNet vs MedSAM2 on MSSD: p = 0.062 → 0.094).
- **SSIM window (this one qualifies F-01).** With Wang et al.'s Gaussian window (sigma 1.5, population
  covariance) instead of the repo's uniform 7-sample window:
  - UltraGauss-300k's withheld-plane lead over compounding holds (+0.041 → +0.045, 6 of 6 patients
    both ways).
  - Compounding vs ImplicitVol on withheld planes is a tie either way (+0.0015 → −0.0032, p ≈ 0.78).
  - **Compounding's 3D SSIM lead over UltraGauss-100k disappears:** +0.0097 (6 of 6 patients,
    p = 0.031) → −0.0016 (2 of 6, p = 0.44). Don't use the 3D SSIM gap (0.842 vs 0.832) as evidence
    either way; on all voxels it is an extrapolation score anyway (F-03).
- **PSNR peak.** Every PSNR uses a peak of 1.0, while the brightest withheld pixel on the test split
  is 0.86. So the absolute dB values are not comparable with papers that use the image maximum
  (20·log10 0.86 = −1.3 dB at most). Only ImplicitVol's renders go below 0 (141,375 of 4.1 M pixels);
  clipping them changes its PSNR by 0.006 dB.

### C2: secondary datasets

- **SegThy:** splits are grouped by volunteer (`datasets/segthy.py:144`). Network labels are a separate
  config (`data=segthy_network`) and carry `label_source` in each sweep's provenance. Only the
  8-scan reconstruction benchmark (E1) has run; there are no segmentation numbers on network labels.
  Nothing to report.
- **UltraBones bone segmenter** (`feat/ultrabones-bone-segmenter`, `9c41189`, unmerged): split by
  specimen, with one held-out specimen (02) and one seed, and the doc says so ("the first real-sweep
  bone number, not a benchmark"). Its ± is over the 9 records of that one specimen, not over
  independent subjects. Open question: do any two of the 14 cadaver limbs come from the same donor? If
  so, a split by specimen leaks.

## Checked and ruled out

| Check | Result |
|---|---|
| SV-007 (the segmentation split ignored patient groups) | Did not affect DynUNet: `cli/train.py` passed a grouped split from `e5ebb92` onwards |
| R-04 (UltraGauss used Rᵀ instead of R⁻ᵀ) | Matters only for non-orthonormal frames. TRUSTED reslices use rotation matrices |
| R-08 (per-frame fitting scores in `summary.json`) | Tables read each subject's `metrics.json` (`results_table.py:60`) |
| R-11 (snapshot name collisions) | Only fractional-minute budgets; the runs used [5, 20] |
| SV-005, R-06 (ImplicitVol pose refinement) | `refine_poses: false` by default |
| SV-003 (source-cache validation by file size) | TRUSTED sources never changed, and the key includes annotator and downsampling |
| SV-006 (shadow export taken from the caller) | Main rows have the shadow on in both places. Only the 206L shadow-off ablation could be affected |
| Label resampling before scoring | All segmenters tag their output `kind="label"`, so scoring uses nearest neighbour: no dilation |
| The tuning kidney 206L in test? | No |
| Off-lattice shift direction | Along the fitted sweep's normal (`lateral_offset_mm` of the azimuth-90 sweep), so it is a valid between-slice test |
| Per-kidney table vs its summary rows | Means agree, and stds agree to within rounding. Every "k of 8 kidneys" claim recounts correctly |
| The reference masks behind every run (B3) | The 0.6 mm cache equals `downsample_volume` of the archive's STAPLE mask on all 8 test kidneys; its recorded `source_sizes` match the archive members byte for byte |
| TRUSTED NIfTI headers store `vox_offset = 0` (invalid for a single-file NIfTI) | nibabel 5.5 reads the data at the 352-byte minimum, so the repo's loader reads the right voxels. A hand-written reader that trusts the header would shift every volume by 352 bytes |
| Post-segmentation runs as stand-ins for the locked runs (B4) | Their withheld PSNR/SSIM equal the locked runs' exactly for ImplicitVol, Ultra-NeRF and both UltraGauss sizes; DynUNet seeds 1 and 2 equal the baseline's for compounding |
| Test suite on `da72fb9` (Windows, CPU) | 402 pass, 8 fail, 12 skipped. All 8 failures are Windows-only (file-rename locking, bash stubs, the `C:` colon in `--split`); none is in metric or eval code |
| Burned-in scanner overlays in the TRUSTED volumes (session 4) | Every source volume is a screen capture: each axis-0 slice carries the settings text, grey bars, a 3D orientation icon and edge ticks (~7,900 pixels per slice, ~2.8 M voxels per volume; found as pixels non-zero and constant along axis 0). `scripts/overlay_check.py` → `out/overlay/overlay_check.json`: on all 8 test kidneys, **0** compounding-observed voxels, **0** withheld-frame pixels and **0** voxels of the scored 1 mm grid fall on an overlay. Positive control: the same lookup finds the kidney (1 mm count within 1 % of expected). Caveats: only the test kidneys' volumes were checked; a wider sweep geometry (such as v2's unseen tilted sweep) could reach them |
| Ultra-NeRF's volume (session 4) | Already documented by the team as a "display surrogate" (`reconstruction_training.md:102`, `onboarding_reconstruction.md:231`; `results_trusted.md:285` calls it unusable for segmentation): nearest compounding of rendered training planes with no hole fill. Measured: 47 to 52 % of each volume and 7.5 to 12 % of the kidney voxels are empty, in stripes. So the post-segmentation and 3D rows for Ultra-NeRF measure the export, not the method; its withheld scores use the native renderer and are unaffected. Slides must say so |
| The metric and resampling code itself (C3, session 5) | Dice, MSSD, HD95, PSNR, SSIM and both resamplers equal independent implementations (k-d tree, array shifts, cumulative-sum SSIM, SimpleITK) on 32 masks, 600 frames and 40 volumes; 0 gate failures. See "C3" |

## A5: which method wins under which test

Numbers come from `results_trusted.md`: mean over the 8 test kidneys, with withheld PSNR in dB.

| Method | Locked withheld | Cross-sweep | Gap, buffer 0 | 3D SSIM | DynUNet Dice | MedSAM2 Dice | Fit time |
|---|---|---|---|---|---|---|---|
| compounding | 34.06 | 26.50 | 15.92 | 0.842 | **0.792** | 0.661 | **53 s** |
| UltraGauss-100k, 1 h | 35.15 | 26.22* | 13.46* | 0.832 | 0.731 | 0.613 | 60 min |
| UltraGauss-300k, 1 h | **35.44** | – | – | 0.817 | 0.728 | 0.637 | 60 min |
| ImplicitVol | 33.76 | **29.47** | 24.74 | **0.844** | 0.707 | **0.663** | 39 min |
| Ultra-NeRF | 27.09 | 22.94 | – | 0.320 | 0.419 | 0.280 | 19 min |
| IDW (k = 4) | – | – | 27.78 | – | – | – | 1.5 s |
| compounding + IDW fill | – | – | **27.94**† | – | – | – | 64 s |

\* UltraGauss at t = 20 min. † A development row (F-04).

What the table shows: no single winner. Each protocol answers a different question. **But the
cross-sweep column is mostly a coverage test (F-11, B7):** on the 62 of 96 frames the fitted sweeps
cover, compounding scores 34.6 dB and ImplicitVol 34.6; ImplicitVol's lead is from frames beyond
every fitted frame.

## What remains

Phase B (B1 to B7, B1b) and Phase C (C1 to C3) are done. What remains is for the team:

- Apply one post-processing step to every segmenter and re-run the post-segmentation table (F-02).
- Score the 3D reference on a common support (F-03).
- Score cross-sweep (and any held-out sweep) on the frames or pixels the fitted sweeps cover, and
  drop the "1.35 mm pitch" explanation from `results_trusted.md` (F-11).
- Label the development rows (F-04) and fix the doc slips (F-06 to F-08).
- Report `withheld_dice` beside withheld PSNR and add an input-plane Dice, or log O2 as a deviation (C1).
- State the surface-distance and SSIM conventions in the report, and don't compare MSSD with a pooled ASSD (C3).
- Log the ten proposal deviations in C1 and confirm every bucket user signed the TRUSTED DUA.
