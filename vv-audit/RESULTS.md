# What the audit's raw outputs showed

The audit scripts write their raw outputs to an `out/` folder next to `scripts/`: per-kidney and per-frame JSON, CSV and logs (135 files, 6.3 MB as of 2 Dec). They aren't in the repo, for three reasons: they're large, they
contain paths on Arshan's machine, and the numbers that matter are already in the two `FINDINGS.md` files.
This page lists what each output checked and what it found. To regenerate one, use the command in its
script's docstring or in the "Rerun" sections of `FINDINGS.md`. The scripts aren't in the repo either;
Arshan can send a copy of the scripts or their outputs.

A *gate* is an assertion a script checks before it reports anything, usually that it reproduces a recorded
number exactly. If a gate fails, the script stops.

## First pass: `audit/out/` (against `e4eeaa7`)

| Output | What it checked | Result | `audit/FINDINGS.md` |
|---|---|---|---|
| `doc_table_check.json` | The summary rows of `results_trusted.md` against that doc's own per-kidney table, plus patient-level paired tests | 14 of 14 means match; 10 of 14 stds match `ddof=0`, and the other 4 are off by 0.01 | Phase A, F-07 |
| `b1/` | Every TRUSTED number in `results_trusted.md`, recomputed from 932 run records in 117 run groups | All 226 means and all 56 per-kidney cells match. Every std is the population std except the 12 seed-averaged gap rows, which pool 24 fits. No duplicate records, no cache hits | B1, F-10 |
| `b1b/` | The compounding baseline, rerun from a clean `e4eeaa7` | Largest metric difference 7e-15 over 8 kidneys; reconstructions identical; 0 segmentation voxels differ | B1b |
| `b2/` | 35 paired comparisons: exact sign-flip test over the 6 test patients, plus a cluster bootstrap | With DynUNet, compounding leads ImplicitVol and both UltraGauss sizes for 6 of 6 patients (Dice +0.06 to +0.09); DynUNet leads MedSAM2 by +0.13. B6 later turns UltraGauss-300k into a tie | B2, F-01 |
| `b3/` | Annotator 1 against Annotator 2, and a perfect mask resampled through the 1 mm grid | 0 gate failures. The annotators agree at Dice 0.947; a perfect mask scores 0.987 | B3 |
| `b4/` | Image scores restricted to the field of view, the kidney and the observed voxels | 0 gate failures. Field-of-view withheld PSNR is 0.37 dB lower, with no ranking change. On the voxels compounding observed, the 3D ranking flips: compounding 35.4 dB, ImplicitVol 33.2 dB | B4, F-03 |
| `b5/` | Lesion kidneys | None is in the test split. MedSAM2 over all 59 kidneys: Dice 0.475 on the lesion kidneys, 0.688 on the healthy ones | B5 |
| `b6/` | DynUNet with a largest-component step (104 rows) | 0 gate failures. HD95 goes from 25.0 to 23.7 mm, Dice from 0.792 to 0.795 | B6, F-02 |
| `b7/` | The 768 cross-sweep withheld frames, grouped by where they sit relative to the fitted sweeps | Inside the fitted footprint, compounding and ImplicitVol both score 34.6 dB; ImplicitVol's lead comes only from frames outside it | B7, F-11 |
| `distance/` | Withheld PSNR against distance to the nearest input pixel | The distance code reproduces all 16 recorded gap distances. At 4 mm or more from any input, compounding scores exactly like an all-black frame | B8 |
| `c3/` | The metric code against independent implementations (32 segmentations, 600 frames, 40 volumes) | 0 gate failures; largest deviation 3e-8 | C3 |
| `overlay/` | The scanner overlays burned into the TRUSTED images | No scored voxel and no withheld pixel touches them | Checked and ruled out |
| `extra_missed/` | Extra and missed tissue per kidney, DynUNet and MedSAM2 on compounding | The error is mostly extra tissue on 6 of 8 kidneys for DynUNet and 5 of 8 for MedSAM2 | Not in FINDINGS; it backs the gallery figure |
| `surfaces/` | Run logs of the 3D surface-distance figure | Gates passed (logs only) | |

## Second pass: `audit-v2/out/` (against `6b58714` and branches up to `d9cbd65`; from 1 Dec `371a4dc`)

| Output | What it checked | Result | Where |
|---|---|---|---|
| `followthrough/` | The numbers PR #22 regenerated, against the new records and the first pass | 369 checks, 368 exact. The remaining one, UltraGauss-100k's re-rendered withheld score, is off by 8e-7 dB | `STATUS.md`, "Follow-through" |
| `a28/` | The "better" rule in `eval/paired.py` (F-12) | 2 of 2 gates (B2 reproduces). Of 55 comparisons, the rule calls 38 "better" and the exact patient test supports 28. On pure noise the rule fires 11.3 % of the time | A2.8 |
| `a21/` | `score_labels` and the label-error metrics on 72 segmentations | 5 of 5 gates. All 216 recorded Dice, MSSD and HD95 values reproduce with a difference of 0.0 | A2.1 |
| `a22/` | An identity test of frames-route fusion | The fused probability equals the reconstruction exactly (0.0), on the synthetic smoke case and on 263R (1,858,950 voxels) | A2.2 |
| `a23/` | The nnU-Net 3D export and training records | 12 of 12 record gates. 200R and 399R, rebuilt from the archive, are identical (0.0) | A2.3 |
| `a24/` | The freehand tier-1 reruns (4 runs, 8 kidneys each) | Every per-frame PSNR recomputes exactly (0.0). The legacy run equals the reported baseline (7e-15 dB). The `realism.md` table reproduces | A2.4, F-15 |
| `a26/` | The nnU-Net 3D test runs | 21 of 21 gates | A2.6 |
| `a26f/` | The frames-route validation runs (13 runs plus nnU-Net 3D, 9 kidneys) | 29 of 29 gates. All 126 segmentations reproduce exactly | A2.6, frames route; F-16 |
| `a26t/` | The frames route's locked test run, the DynUNet `-prob` rerun (3 label rules each, 8 kidneys), the validation re-check, the 2D threshold record and the team's paired files | 36 of 36 gates. Every recorded value reproduces (0.0); the `-prob` labels equal the audited `-lcc` labels voxel for voxel; the team's clustered intervals reproduce exactly with the branch's function | A2.6, frames route on test |
| `a29/` | The team's nnU-Net audit (`outputs/audit-nnunet-*`), from its own files and our records | 15 of 15 gates. 11 of 17 report sentences hold as printed; the others differ in the third decimal, except one range ("3–10 points" is 0.5–10.1) | A2.9 |
| `tests/` | pytest on Windows, CPU only | `6b58714`: 526 pass, 7 fail, 13 skipped. `d9cbd65`: 598 pass, 11 fail, 19 skipped. `371a4dc`: 608 pass, 13 fail, 19 skipped. Every failure is Windows-specific (file locking, bash stubs, no `fork`, symlink rights, the drive colon in `--split`) | `STATUS.md` |
| `d1_images_log*.txt` | Run logs of the redrawn image figures | Gates passed (logs only) | D1 |
| `d3/` | Run logs of the nnU-Net 3D gallery and 3D surface figures, and their printed shares | Gates passed: both runs' recorded Dice, MSSD and HD95 reproduce to 1e-9 (logs only) | D3 |
| `fetch7_records.json` | The two runs that reached the bucket on 2 Dec, from their records only: nnU-Net 3D on UltraGauss-300k, and `trusted-dynunet-v1-val`'s threshold record | Every number on `main` reproduces: 0.921 ± 0.029, +0.141 [0.097, 0.177] over DynUNet (exact 6⁶), the same 968 reconstruction metrics as the DynUNet row; 0.45 is the grid's maximum, validation 0.818. Segmentations not rescored | `STATUS.md`, "Seventh fetch" |

The "Where" column refers to `audit-v2/FINDINGS.md` unless it names another file.
