# SonoVision: Reconstruction Benchmark

**MIE429 Machine Intelligence Capstone, University of Toronto, Fall 2026**
**Author:** Tanish Sharma. Part of the SonoVision team project (client: Deaf AI Inc. & SonoVision).

> Educational research prototype using simulated and public research ultrasound. It is not clinically validated and
> must never be used for diagnosis. The client project is under NDA, so this repository is
> private: please do not share it without team and client approval.

All paths in this document are relative to the repository root.

> **Status (2026-11-27):** this harness has been merged into the main package and is kept as the
> record of the runs under `results/`. The same experiments now run through the team pipeline:
> `bench/data.py` -> `data=ultra_nerf_bench`, `bench/segthy.py` -> `data=segthy`,
> `bench/splits.py` -> `withheld_block`, `bench/metrics.py` + the evidence in `bench/run.py` ->
> `eval.reconstruction.gap_diagnostics`, `bench/methods/*` -> `recon=nearest|idw|fourier_mlp|
> hashgrid|gaussian_field|compounding_gaussian|compounding_idw`. `scripts/compare_bench_results.py`
> checks the new runs against the rows here; `docs/results_bench.md` has the reproduction table.

## Purpose

SonoVision aims to turn a set of 2D ultrasound images into a labelled 3D visualization that helps
medical students understand anatomy. Before choosing a reconstruction method, we need a fair way
to tell whether a method is actually better. This benchmark provides that evaluation.

It asks one question: **how well does each method predict ultrasound frames it has never seen, as
the nearest observed frame gets further away?** Every method receives exactly the same training
frames, poses and test planes, and is scored with the same metrics (PSNR, SSIM, fit time).

It then asks two follow-up questions on real thyroid ultrasound with expert labels (SegThy):
**how far apart can frames be before the 3D thyroid volume becomes unreliable**, and **can the
labels themselves be predicted from the images**.

This covers my responsibilities in the team proposal: investigating alternative reconstruction
methods, developing the SSIM, PSNR and processing-time evaluation, and assessing how segmentation
fits into the pipeline.

## Relationship to the team repository

This repository is built on the team repository
[`EdwinChacko75/sonovision`](https://github.com/EdwinChacko75/sonovision), written by Edwin Chacko.
It keeps that repository's full git history, so the two can be reconciled in either direction:

- **Edwin's pipeline** (compounding, segmentation, 3D viewer) is unchanged in `src/`, `configs/`,
  `tests/` and `docs/`. The only edits to his files are a pointer at the top of `README.md` and
  one extra line in `.gitignore`.
- **This benchmark** lives entirely in new folders: `bench/`, `analysis/`, `scripts/`,
  `experiments/` and `results/`. It imports the `sonovision` package from `src/` instead of
  duplicating it, so the team's method is tested exactly as written.

Keeping in sync with the team repository:

```bash
git fetch upstream                # Edwin's latest commits
git merge upstream/main           # bring them in (benchmark folders never conflict)
```

To share benchmark work back with the team, push a branch to this repository and open a pull
request against `EdwinChacko75/sonovision`, or ask Edwin to add this repository as a remote.

## Repository layout

```
.
├── src/sonovision/             Team pipeline package (Edwin Chacko): reconstruction,
│                               segmentation, evaluation, viewer, CLIs
├── configs/  tests/  docs/     Team Hydra configs, test suite and documentation
├── README.md  HANDOFF.md       Team overview and development handoff
│
├── bench/                      Benchmark code (Tanish Sharma)
│   ├── README.md               This document
│   ├── data.py                 Loads a simulated sweep and places every pixel in 3D (mm)
│   ├── splits.py               Chooses training frames and a withheld test block
│   ├── problem.py              One fair task: training frames in, test planes out
│   ├── metrics.py              PSNR and SSIM (same definitions as the Nov 5 progress update)
│   ├── run.py                  Runs methods over splits and seeds, writes results.jsonl
│   ├── candidates.py           Loads candidate datasets into one common format
│   ├── screen.py               Checks which proposal goals each dataset can measure
│   ├── segthy.py               SegThy adapter: 3D thyroid volumes -> 2D sweeps in the team format
│   ├── volumetry.py            E7: thyroid volume error vs frame spacing
│   ├── segment2d.py            E8: 2D U-Net thyroid segmentation, then 3D rebuild
│   └── methods/
│       ├── idw.py              Nearest neighbour and inverse-distance weighting (spatial baselines)
│       ├── team_compounding.py The team's compounding method, imported unchanged
│       ├── fourier_mlp.py      Coordinate network with Fourier features
│       ├── hashgrid.py         Multiresolution hash-grid network (Instant-NGP style, pure PyTorch)
│       └── gaussian_field.py   Field of 2,048 scalar Gaussians (not UltraGauss)
├── analysis/
│   ├── compare_legacy.py       Confirms the new code reproduces the Nov 5 results
│   ├── check_r2_overlap.py     Tests whether the two simulated sweeps image the same region
│   ├── summarize.py            Turns result files into the tables in results/*SUMMARY.md
│   ├── figures.py              Report figures (PNG montages) and CSV tables for charts
│   └── charts.py               SVG line and dot charts for the report (standard library only)
├── experiments/legacy/         Original Nov 5 progress-update scripts, kept unchanged
├── scripts/
│   ├── dgx.sh                  Sends code to the DGX Spark, runs jobs, copies results back
│   ├── queue.sh                Runs all experiments one after another; logs to results/QUEUE_STATUS.md
│   └── monitor.sh              Every minute: GPU use and job progress to results/PROGRESS.md
└── results/                    Summaries, logs and per-run JSON (large arrays are git-ignored)
```

## Data

| Dataset | Status | Notes |
|---|---|---|
| UltraNeRF-Studio bundled sweeps `l2`, `r2` ([repo](https://github.com/mfazampour/UltraNeRF-Studio), commit `ec78eac`) | Used | Simulated, 200 frames each, 512 × 256, known probe poses. Downsampled to 128 × 64. No anatomical labels. |
| Team synthetic phantom (team repo) | Used for software checks | Generated organ with known labels. Useful for testing, not anatomy. |
| [SegThy](https://www.cs.cit.tum.de/camp/publications/segthy-dataset/) (TUM CAMP, CC BY; Krönke et al., PLOS ONE 2022) | Used | Real tracked 3D thyroid ultrasound of volunteers. 32 scans with expert labels (thyroid, carotid, jugular), about 500 with the authors' network labels. |
| LiverUSRecon, TUS-REC 2024, full Ultra-NeRF liver set | Screened, not used | See `results/screening/SCREENING.md`. |

**Important caveat for SegThy.** The release contains compounded 3D volumes, not the raw 2D
frames. `bench/segthy.py` reslices each volume into parallel 2D frames 1 mm apart with exact
poses. These frames are cleaner than real freehand frames, so absolute scores are optimistic.
The comparisons between methods and between gap sizes are still fair, because every method gets
the same frames.

Data files are never committed. They stay on the DGX and are mounted read-only. Each run records
SHA-256 hashes of its input files in `run_config.json`.

Probe geometry follows UltraNeRF-Studio's linear-probe convention: 80 mm wide, 139 mm deep.

## Experiments and results so far

**Start here:** [`results/README.md`](results/README.md) walks through every chart and what it means.

Full tables: [`results/E0_SUMMARY.md`](results/E0_SUMMARY.md), [`results/SUMMARY.md`](results/SUMMARY.md)
(simulated), [`results/SEGTHY_ALL_SUMMARY.md`](results/SEGTHY_ALL_SUMMARY.md) (real thyroid, all 32
expert scans), [`results/E6_SCALE_SUMMARY.md`](results/E6_SCALE_SUMMARY.md) (all 504 scans),
`results/e7_volumetry_*/VOLUMETRY.md` and
[`results/e8_segmentation/SEGMENTATION.md`](results/e8_segmentation/SEGMENTATION.md). Report figures
are in `results/figures/`. Job history: `results/QUEUE_STATUS.md`.

### Simulated sweeps (UltraNeRF-Studio)

**E0: Reproduction.** The refactored code reproduces all 18 Nov 5 runs exactly. It also showed that
sweep `r2` covers the same region as `l2` but with the beam tilted 13° differently.

**E1: Coverage benchmark** (5 test blocks × 5 gap sizes × 3 seeds, 95% bootstrap CIs over test blocks).
- **Small gaps (≈1.7 mm):** the team's compounding scores highest, at 31.8 dB.
- **Larger gaps:** compounding falls sharply (to 14.0 dB at 10.5 mm) because it leaves unobserved space empty.
- **Across gap sizes:** simple inverse-distance weighting is the most robust (31.5 to 24.6 dB).
- **Learned methods:** none beats it in this setting.

**E3: Cross-sweep test** (fit on one sweep, predict the other).
- Every method drops to about 23–26 dB, even though the observed points are on average only about 1 mm away.
- Correcting overall brightness recovers only about 1 dB.
- This suggests that beam direction changes the image itself, which is what ultrasound-specific
  methods such as Ultra-NeRF are designed to model.

### Real thyroid ultrasound (SegThy)

**E1 on SegThy** (32 expert scans × 2 test blocks × 4 gap sizes, 3,302 runs, 0 failures).
- **The simulated ranking holds on real anatomy.** IDW is best at every gap size: 24.8 dB at
  2.4 mm, falling to 18.9 dB at 11.6 mm.
- **The team's compounding** scores 21.1 dB at 2.4 mm, then drops to about 16 dB once the gap
  exceeds its kernel.
- **The learned methods** (Fourier MLP, hash-grid, Gaussian field) do not beat IDW on PSNR or SSIM.
- **Labels fall off faster than images.** Copying expert labels from the nearest training frame
  gives a mean Dice of 0.59 at 2.4 mm, 0.40 at 4.2 mm and 0.04 at 11.6 mm. For anatomy
  labels, frames need to be within a few millimetres.
- PSNR is also reported inside the scanned area only, so the black background does not inflate it.

**E7: How sparse can a sweep be?** We keep every k-th sagittal frame, rebuild the 3D thyroid label
and compare its volume with the full label.
- **With 501 network-labelled scans:** the same lobe scanned by different physicians varies by a
  median of 12% in volume. We treat that spread as the clinical tolerance.
- **Nearest-frame filling** stays well within it, with a median error of 1.1% at 4 mm and 4.5% at 8 mm.
- **Shape blending** looks smoother but adds bias, with a median error of 14% at 6 mm.
- **The 32 expert scans** give the same trend, but they have no repeat scans, so they cannot
  estimate the tolerance.

**E6: Does it hold at scale?** We reran nearest and IDW on all 504 network-labelled scans
(1,008 test blocks, 7,960 runs, 0 failures).
- **The results match the 32-scan run closely,** and the confidence intervals are much narrower:
  IDW scores 24.4 dB at 2.4 mm and 18.8 dB at 11.7 mm.
- **The 32-scan findings are not an artifact of a small sample.**
- **Labels:** here, label transfer uses the network labels on both sides, falling from 0.59 at 2.4 mm
  to 0.07 at 11.7 mm.

**E8: Can the labels be predicted from the images?** A small 2D U-Net is trained on 234
network-labelled scans. It is tested on the 32 expert scans, which come from 16 different
volunteers, so no person appears in both training and testing.
- **2D accuracy:** median Dice against the expert labels is **0.86**, versus 0.21 for an Otsu
  threshold (the team repo's threshold idea).
- **Speed:** 0.05 s per scan (objective O4). Training took 25 minutes on the GB10.
- **3D:** rebuilding the thyroid from U-Net masks every 4 mm gives a 3D Dice of 0.81 and a median
  volume error of 8.5%. With expert masks, the same rebuild scores 0.89 and 1.3%.
- **What limits accuracy:** the gap between the two is the cost of segmenting automatically. It is
  larger than the cost of sparse frames, but it stays inside the 12% variation between physicians.
- Example outlines (expert in green, U-Net in red): `results/figures/e8_segmentation_*.png`.

The SegThy release has three label files with typos in their names (for example `005_P2_3_lett`).
`bench/segthy.py` maps them to their scans (`LABEL_TYPOS`), so all 504 scans are used.

### Limitations

- **Simulated data:** one phantom and two sweeps, downsampled 4×.
- **SegThy:** frames are resliced from compounded volumes (see Data above), and the scans come from
  healthy volunteers.
- **Metrics:** PSNR and SSIM measure image agreement, not anatomical correctness. That is why
  SegThy adds label Dice and volume error.
- **Seeds:** they capture training variability, not variation between patients.

## How to run

All experiments run on the DGX Spark (NVIDIA GB10) inside the container
`nvcr.io/nvidia/vllm:26.10.pre1-py3` (PyTorch 2.15, SciPy 1.18, NumPy 2.1).

```bash
scripts/dgx.sh push        # copy code (and the team source) to the DGX
scripts/dgx.sh run e1_benchmark "python -m bench.run within --data-root /data --sweep l2 \
    --methods all --test-starts 20,50,90,130,160 --buffers 0,5,10,20,30 --seeds 0,1,2 \
    --out results/e1_benchmark"
scripts/dgx.sh status      # running jobs and GPU use
scripts/dgx.sh pull        # copy results back to this computer
```

Other entry points:

```bash
python -m bench.run cross --data-root /data --train-sweep l2 --test-sweep r2 --methods all --out results/e3_l2_to_r2
python -m bench.screen --candidates all --out results/screening
python -m analysis.summarize results/e1_benchmark results/e3_l2_to_r2 results/e3_r2_to_l2 > results/SUMMARY.md
python -m bench.run segthy --data-root /data --cases all --label-source expert --test-fracs 0.35,0.65 \
    --buffers 0,2,5,10 --test-len 6 --n-train 30 --seeds 0,1,2 --methods all --out results/e1_segthy_all
python -m bench.run segthy --data-root /data --cases all --label-source network --test-fracs 0.35,0.65 \
    --buffers 0,2,5,10 --test-len 6 --n-train 30 --seeds 0 --methods nearest,idw --out results/e6_scale_network
python -m bench.volumetry --source network --out results/e7_volumetry_network
python -m bench.segment2d --out results/e8_segmentation
python -m analysis.figures
```

To run everything unattended, use the queue. It skips jobs already marked OK:

```bash
scripts/dgx.sh push
ssh dgx-spark 'tmux new-window -t bench -n queue "bash ~/sonovision/scripts/queue.sh"'
ssh dgx-spark 'cat ~/sonovision/results/QUEUE_STATUS.md'   # check on it
```

## Next steps

1. **E2:** train the actual Ultra-NeRF model on the simulated splits to test whether modelling beam
   direction closes the cross-sweep gap.
2. **E5:** export a SegThy reconstruction with labels to the team viewer for the final presentation.

## Acknowledgements

Team members Arshan Ghanbari, Jason You and Edwin Chacko. Edwin Chacko wrote the team pipeline that
this benchmark builds on. UltraNeRF-Studio (Azampour et al.) provided the simulated sweeps, and
TUM CAMP (Krönke et al.) provided SegThy.
