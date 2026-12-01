# SonoVision repo audit: plan

Arshan Ghanbari · 2026-11-29 · repo `EdwinChacko75/sonovision`, `main` at `e4eeaa7` plus five
unmerged branches (refs fetched 2026-11-29 09:44).

**Status: approved by Arshan on 2026-11-29 and carried out the same day.** Phases A, B (B1 to B7, B1b)
and C (C1 to C3) are done; results are in [FINDINGS.md](FINDINGS.md). The rest of this file is the plan
as approved.

## 1. Purpose and scope

The question: can the numbers the team will present be trusted, and do the docs describe them
honestly? In engineering terms this is a verification and validation (V&V) review.

- **Verification:** does the code compute what the docs say (metrics, splits, protocols, tables)?
- **Validation:** are those the right things to measure, given the proposal's objectives (O1–O4)
  and constraints (C1–C5)?

**In scope:** evaluation metrics and protocols, splits and leakage, results tables and the claims
drawn from them, method labels (faithful, adapted, simplified), uncertainty.
**Out of scope:** code style, refactoring, the viewers, AWS tooling, speed. A code issue matters
here only if it changes a number or a claim.
**Boundary with Jason:** Jason explains why and how the methods work. This audit checks whether
the numbers are right and whether each method's label matches its code.

Every finding should be reusable for the slides and the report (see section 6).

## 2. What is in the repo now

Since the Nov 26 handoff (`05d5d17`), `main` has gained 125 commits, almost all Edwin's, with
Tanish's benchmark merged in.

| Area | On `main` now |
|---|---|
| Reconstruction | compounding (plus IDW and nearest); Ultra-NeRF (adapted, Studio); ImplicitVol (adapted, known poses); **UltraGauss (written from the paper; no official code exists)**; Tanish's Fourier MLP, hash grid and Gaussian field |
| Segmentation | threshold; MedSAM2 (faithful, oracle box); DynUNet (adapted, trained on 42 TRUSTED kidneys, 3 seeds) |
| Protocols | locked v1 (random 10 % in-sweep); paper-style (UltraGauss "Dataset A" geometry, on and off the lattice); cross-sweep; coverage gap (Tanish's, buffers 0/2/5/10) |
| Datasets | TRUSTED (main track); simulated liver; SegThy thyroid; UltraBones100k (real tracked sweeps of cadaver legs) |
| Results | `docs/results_trusted.md`, `docs/results_bench.md`, `docs/onboarding_reconstruction.md` §8, `results/` (Tanish's) |

Unmerged branches (Edwin, Nov 29):
- `docs/results-nov28`: the newest results write-up, read for this plan;
- `feat/compounding-idw-fill`: the hybrid reconstructor;
- `feat/ultrabones-bone-segmenter`;
- `feat/viewer-data`;
- `feat/web-viewer`.

`feat/ultragauss` and `merge/tanish-benchmark` are fully merged.

Edwin has already run two AI "bug-hunter" rounds (PRs #11 and #13, Nov 28; findings SV-001 to
SV-012 and R-01 to R-18). They found code-level bugs and are recorded only in commit messages.
This audit does not repeat them. It checks whether they invalidate numbers reported before the
fixes (A1).

## 3. Early observations from the survey

These are unverified unless marked "checked".

1. **The chosen reconstructor and the evidence disagree.**
   - UltraGauss beats compounding only on in-sweep withheld planes: +1.1 dB at 1 h, on 7 of
     8 kidneys, one fit each.
   - Everywhere else the repo measures, it ties or trails compounding:

     | Measure | UltraGauss | Compounding |
     |---|---|---|
     | Coverage gap, buffer 0 | 13.5 dB | 15.9 dB |
     | Cross-sweep | 26.2 dB | 26.5 dB |
     | 3D SSIM | 0.832 | 0.842 |
     | DynUNet Dice after segmentation | 0.73 | 0.79 |

   - Edwin's own write-up concludes that "compounding is still the reconstructor to beat".
   - A talk that says "we chose UltraGauss" needs careful framing. Raise this with Jason early.
2. **"8 kidneys from 5 patients" is probably wrong.** The test IDs (263L, 263R, 443R, 466L, 466R,
   711L, 721L, 738R) have 6 patient prefixes, and `trusted.py:148` groups subjects by prefix.
   Confirm against the run's `splits.json`.
3. **Thirty fixes landed on Nov 28, after most TRUSTED rows had been run (Nov 26–27).** Only the
   `compounding_idw` gap rows were re-checked on the fixed code.
   *Checked:* SV-007, where the segmentation split ignored patient groups, did not affect the
   DynUNet run, because `cli/train.py` at `e5ebb92` already passed a grouped split.
4. **The test kidneys were also used for development.**
   - The hybrid `compounding_idwfill` was written after seeing the gap results on them.
   - 263R's ImplicitVol gap fit was reseeded after a bad score.
   - The quoted DynUNet seed is the best of three; the doc already says to quote 0.77 ± 0.03.
5. **Close calls rest on thin evidence.**
   - n = 8 kidneys from 6 patients, with both kidneys for two of them.
   - Results are mean ± std only, with one fit per neural method per kidney.
   - UltraGauss's wall-clock rows ran on a shared GPU (2.3k to 5.0k steps in the first 5 min), so
     the time-budget comparisons are confounded.
6. **The reference shapes the inputs in a second place.** MedSAM2's oracle box is one. The other
   is `reslice.py`, which centres every probe trajectory on the expert label's bounding box. That
   is a fair stand-in for a sonographer, but onboarding §5.4 (leakage guards) does not list it.
7. **DynUNet's HD95 is about 25 mm at Dice 0.79**, which points to stray components far from the
   kidney. MedSAM2 keeps only the largest component; whether DynUNet does has not been checked.
8. The 371R slip in `results_trusted.md` (named as a worst case but missing from the table) is
   still there.

## 4. Checks, in priority order

Severity of a finding:
- **Critical:** a reported number is wrong, or a conclusion flips.
- **Major:** the number is right but the claim is unsupported or misleading (missing
  uncertainty, selection on the test set, wrong label).
- **Minor:** a slip in the docs, or an inconsistency.

### Phase A: code and docs (local, can start now)

| # | Question | How | Output |
|---|---|---|---|
| A1 | Were any reported numbers produced by code that was later fixed? | Date the runs behind each results table. Map every fix since `05d5d17` to the code paths those rows used. First suspects: **R-04** (UltraGauss plane bounds; the fix claims bit-identical output for orthonormal frames, so check that TRUSTED poses are exactly orthonormal); **R-08** (fitting scores leaking into `summary.json` means); **SV-003** (stale source caches); **SV-005/R-06** (ImplicitVol pose refinement); **SV-010** (figures drawn from other predictions than the scored ones) | Table: row, affected?, rerun needed? |
| A2 | Are splits and inputs free of leakage? | Trace every path a reported run used (eval, train, gap, cross-sweep, post-segmentation). Confirm patient grouping, that 206L (the tuning kidney) is not in test, and that DynUNet's checkpoint was chosen on validation only. List every place the reference touches an input | Leakage ledger |
| A3 | Do the metrics measure what the docs say? | Withheld PSNR: whole frame or "supported pixels" (the docs disagree), and pixels outside the volume, which are zero in both images. 3D SSIM: what "support" means and how much of it is empty. Segmentation: scored after 1 mm → 0.6 mm nearest-neighbour resampling. Post-processing for each segmenter | Findings, plus small synthetic demos where useful |
| A4 | Which numbers are held-out and which are development? | Ledger of decisions taken after seeing test-split results (observation 4, plus any others in the git log) | A label for each headline number |
| A5 | Does the evidence support each method claim? | A method × protocol matrix: locked withheld, cross-sweep, gap, 3D SSIM, Dice/MSSD after segmentation, fit time. For each: who wins, by how much, on what n. Flag claims resting on < 1 dB, n = 8 or one seed | One-page matrix; the basis of the results slides |
| A6 | Do the docs agree with each other? | Cross-check numbers quoted in more than one place: `results_trusted.md`, onboarding §8, `evaluation.md`, `results_bench.md`, `results/`, README | A list of slips for Edwin |
| A7 | Does current `main` still pass its tests on Windows? | pytest, ruff and mypy, as for the Nov 26 baseline | One line. Only failures in metric or eval code matter |

### Phase B: recompute from run outputs (needs S3 or Edwin's outputs)

| # | Question | How | Output |
|---|---|---|---|
| B1 | Do the tables match the raw outputs? | Pull `metrics.json` and `report.json` for every reported run (the small "records" tier). Rerun `sonovision-results` and diff against the docs, kidney by kidney | Pass or fail per table |
| B2 | Which differences survive the uncertainty? | Paired differences per kidney, with bootstrap CIs resampled by patient: UltraGauss vs compounding, DynUNet vs MedSAM2, compounding vs neural volumes after segmentation, DynUNet across seeds | Paired dot plots with CIs (**slide-ready**) |
| B3 | What is the best achievable score? | Annotator 1 vs Annotator 2 vs STAPLE on the test kidneys. Resampling ceiling: STAPLE → 1 mm grid → 0.6 mm and back. Needs only the TRUSTED masks | A ceiling band on the Dice and MSSD plots (**slide-ready**) |
| B4 | Do empty pixels flatter withheld PSNR? | Recompute PSNR inside the volume only, from `withheld_rendered.npz`. Check whether any ranking changes | A finding, linked to Change 2 of the v2 doc |
| B5 | Do lesion kidneys drive the failures? | Split the headline metrics by the TRUSTED README's lesion list (C2) | A healthy-subset row |

### Phase C: if time allows

- **C1.** Map O1–O4 and C1–C5 to what is actually measured. List the proposal deviations for the
  report:
  - liver → kidney;
  - resliced acquisition;
  - one class;
  - poses as input;
  - lesion kidneys;
  - an O1 reference that is not independent of the inputs.
- **C2.** Secondary datasets:
  - SegThy E6–E8: are the splits grouped by volunteer, and are network labels marked as model-made?
  - The UltraBones bone segmenter (one held-out specimen).
- **C3.** Cross-check Dice, MSSD and HD95 against SimpleITK or SciPy on a few real masks.

## 5. Dependencies and blockers

- **Run outputs.**
  - Nothing from TRUSTED is on this machine, and there is no AWS CLI or credential here.
  - Phase B needs read access to the team bucket (see `docs/aws_walkthrough.md`), and before that
    a signed TRUSTED DUA.
  - Some UltraGauss runs are in a worktree on Edwin's machine. Ask whether they were synced to S3.
- **Disk.** C: had 18 GB free on Nov 25. Put pulled outputs and TRUSTED masks in
  `E:\MIE429-data\audit\`.
- **Fetching.** `git fetch` fails from Claude's shell (no SSH key loaded). Arshan fetches, and
  Claude reads the refs.

## 6. Deliverables and working rules

- **Files:**
  - `MIE429/audit/PLAN.md` (this file);
  - `MIE429/audit/FINDINGS.md`, one entry per finding: ID, severity, claim, evidence, affected
    numbers, suggested fix, status. Findings go to Edwin through Arshan. Nobody edits the repo
    for them unless asked;
  - `MIE429/audit/scripts/` for check code;
  - `E:\MIE429-data\audit\` for anything derived from TRUSTED.
- **Figures.** The ones the checks produce (A5, B2, B3) are built slide-ready, in the style of the
  Nov 26 explainers, so they can be reused.
- **TRUSTED images stay private.** The DUA forbids redistribution. Metric plots can be published,
  but no TRUSTED frame or volume goes into a published artifact or a git repo. Check slides that
  show TRUSTED images against the DUA's wording, and cite the paper on them.
- **The repo is read-only.**
  - Inspect branches with `git show` and `git diff`.
  - If code from a branch has to run, use a temporary worktree in the scratchpad.
  - No commits, pushes or new files in `sonovision/`.
