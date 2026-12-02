# Coverage benchmark: reproduction through the package (2026-11-27)

Tanish's benchmark (`bench/`, `bench/README.md`, rows in `results/*/results.jsonl`) asked how fast
each reconstructor degrades as the nearest fitted frame moves away, on the bundled simulated liver
and on real thyroid ultrasound (SegThy). Its loaders, split, metrics and methods were merged into
the package so that the same experiments run through one entry point and can be extended to
TRUSTED and to UltraGauss, Ultra-NeRF and ImplicitVol. Nothing of his was dropped: every option
became a config value with its provenance written next to it, and the table below is the proof
that the package reproduces his rows.

## Where each piece went

| benchmark | package | parity evidence |
|---|---|---|
| `bench/data.py` (simulated liver, 4x block mean, 139 mm depth, l2 admitted) | `data=ultra_nerf_bench` (`UltraNerfDataset` options `downsample`, `probe_depth_mm`, `rigid_atol`) | images bit-identical, pixel positions within 1e-13 mm on the real files |
| `bench/methods/team_compounding.py` (`validate_sweep` monkeypatch) | `Sweep.metadata["rigid_atol"]`, carried through subsets, saves and the modelling sweep | `tests/unit/test_ultra_nerf_data.py` |
| `bench/segthy.py` | `data=segthy`, `data=segthy_network` (`SegThyDataset`) | images and masks equal frame for frame on a fixture, `tests/unit/test_segthy_data.py` |
| `bench/splits.py` (block + buffer + evenly spaced `n_train`) | `withheld_block` (`split_block`) | frame indices equal to `make_split`, `tests/unit/test_gap_protocol.py` |
| `bench/metrics.py` | `eval/metrics.py` (same statistic: 7 x 7 uniform SSIM, sample covariance, 3-px border; PSNR range 1) | row-level equality below |
| `evidence`, `label_evidence`, `fov_psnr`, `oracle_gain` in `bench/run.py` | `eval.reconstruction.gap_diagnostics` (`gap_diagnostics`) | equal to 1e-9 on a fixture, `tests/unit/test_gap_protocol.py` |
| `bench/methods/idw.py` | `recon=idw`, `recon=nearest` (`IDWReconstructor`) | bitwise, `tests/unit/test_point_methods.py` |
| `bench/methods/fourier_mlp.py` | `recon=fourier_mlp` | bitwise on CPU |
| `bench/methods/hashgrid.py` | `recon=hashgrid` | within one float32 ulp |
| `bench/methods/gaussian_field.py` | `recon=gaussian_field` | within one float32 ulp |
| `compounding_gaussian`, `compounding_idw` | `recon=compounding_gaussian`, `recon=compounding_idw` | rows below |
| "cross" mode (fit one sweep, predict the other) | `withheld_sweep_ids` (`+experiment=bench_e3_cross`) | same split by construction |
| `bench/volumetry.py` (E7) | `scripts/segthy_volumetry.py` on `SegThyDataset`; `eval/volumetry.py` | `rebuild`, rows and `VOLUMETRY.md` equal to his functions, `tests/unit/test_segthy_experiments.py` |
| `bench/segment2d.py` (E8) | `scripts/segthy_segment2d.py` on `SegThyDataset`; `seg/unet2d.py` | same weights, loss, Otsu and predictions as his module on CPU, `tests/unit/test_segthy_experiments.py` |
| `analysis/*`, `scripts/queue.sh`, `dgx.sh`, `monitor.sh` | `sonovision-results`, Hydra multirun, `make aws-*` | |

## Reproduction of `results/e1_benchmark` (simulated liver, block of 20 at frame 90)

`sonovision-reconstruct -m +experiment=bench_e1_simulated withheld_block.test_start=90
withheld_block.buffer=0,10,30 recon=... seed=...` then
`python scripts/compare_bench_results.py outputs/multirun/<dir> results/e1_benchmark/results.jsonl`.
Withheld-plane PSNR (dB) and SSIM, his row / ours. Deterministic methods ran once; learned methods
are his seed 0, 1, 2 rows against ours. His runs were on an NVIDIA GB10 (arm64), ours on an RTX
2070, so the learned methods are expected to agree to GPU floating-point order, not bitwise.

Deterministic methods, his PSNR (dB) at buffers 0 / 10 / 30 and the largest difference to ours:

| method | buffer 0 | buffer 10 | buffer 30 | max abs difference |
|---|---|---|---|---|
| compounding_gaussian | 32.055 | 16.170 | 13.935 | 3e-6 dB, 0 SSIM |
| compounding_idw | 32.063 | 16.168 | 13.935 | 3e-6 dB, 0 SSIM |
| nearest | 30.689 | 27.907 | 24.327 | 3e-6 dB, 0 SSIM |
| idw | 31.841 | 29.220 | 25.012 | 3e-6 dB, 0 SSIM |

Learned methods, his mean over seeds 0-2 with his seed-to-seed spread, ours, and the largest
single-seed difference. Where the hardware difference moves a result, it moves it by less than his
own seeds do, except the Gaussian field at the two largest gaps, where both are unstable:

| method | buffer | his mean ± spread | ours mean | max abs dPSNR | max abs dSSIM |
|---|---|---|---|---|---|
| fourier_mlp | 0 | 31.00 ± 0.43 | 31.04 | 0.12 | 0.003 |
| fourier_mlp | 10 | 28.51 ± 0.46 | 28.51 | 0.20 | 0.003 |
| fourier_mlp | 30 | 23.81 ± 0.35 | 23.90 | 0.23 | 0.011 |
| hashgrid | 0 | 27.91 ± 0.23 | 27.92 | 0.04 | 0.002 |
| hashgrid | 10 | 22.89 ± 0.27 | 22.91 | 0.03 | 0.002 |
| hashgrid | 30 | 19.07 ± 1.24 | 19.05 | 0.03 | 0.004 |
| gaussian_field | 0 | 31.30 ± 0.25 | 31.31 | 0.17 | 0.005 |
| gaussian_field | 10 | 24.94 ± 0.65 | 25.41 | 1.14 | 0.015 |
| gaussian_field | 30 | 16.25 ± 1.28 | 16.17 | 1.33 | 0.176 |

The gap evidence (`nearest_mm_mean` 1.527 / 4.286 / 9.878 mm and p95 2.780 / 5.528 / 11.217 mm
for the three buffers), the in-scan PSNR and the oracle gain are identical to his rows to six
decimals for every method, because they depend on the split and the frames, not on the fit. The
unit tests show the learned methods are bitwise (Fourier MLP) or one-ulp (hash grid, Gaussian
field) identical to his code on the same device, so the row differences above are GPU
floating-point order on different hardware, not a port error. `compare_bench_results.py` passes
learned rows within 0.3 dB or within his own seed spread.

## Reproduction of `results/e1_segthy` (real thyroid, 8 spread scans, 2 block positions x 4 gaps)

`sonovision-reconstruct -m +experiment=bench_e1_segthy subjects=[...8 cases...] withheld_block.test_frac=0.35,0.65
withheld_block.buffer=0,2,5,10 recon=...` on the SegThy release downloaded 2026-11-27, checked
against his 832 rows. Two adapter details had to be made bench-exact before the rows matched, and
both are now defaults with the alternative selectable: the frames live in bench's voxel-index world
(`world: index`; the NIfTI flips mirror the coordinates and change how nearest-neighbour ties
between two equidistant frames resolve, which moved 11 % of neighbour choices although every
distance was equal), and the compounding grid follows bench's per-scan rule `min(1 mm, pixel size)`
(`grid_spacing_cap_mm`; one of the eight scans has 0.11 mm voxels).

| methods | runs | withheld PSNR / SSIM / in-scan PSNR / distances / oracle gain |
|---|---|---|
| nearest, idw | 128 | equal to his rows: 3e-6 dB, 0 SSIM, 0 elsewhere |
| compounding_gaussian, compounding_idw | 128 | equal to his rows: 2e-6 dB, 0 SSIM, 0 elsewhere (with the per-scan grid rule) |
| fourier_mlp, hashgrid, gaussian_field (seed 0, scan 001_P1_1_left) | 24 | GPU floating-point order on different hardware: hash grid within 0.05 dB on every row, Fourier MLP within 0.22 dB except two rows at 0.6 and 1.1 dB, Gaussian field within 0.35 dB; his three seeds spread by the same order on these rows |

Label-transfer Dice is the one column that does not match his file, by up to 0.02. Running his own
code at today's commit on these files gives exactly our value (0.68732 on the first scan; his row
says 0.69278), so that column of his results predates his later label fixes (the misnamed-file map
and the 4/5 vessel merge). The package reproduces his current code, not that older state.

## Not yet in the package

- `results/e1_segthy_all` (all 32 expert scans) and `results/e6_scale_network` (504 network-labelled
  scans, nearest and IDW only): same configs with `subjects=null` and `data=segthy_network`; not rerun,
  since the 8-scan reproduction above already matches row for row and the full grids are hours of
  compute. The SegThy release and both NPZ caches (expert and network, 4.6 GB) are mirrored in the S3
  bucket under `data/raw/segthy` and `data/cache/segthy`; `make aws-pull-data` fetches them.
- E7 volumetry and E8 segmentation ports (`scripts/segthy_volumetry.py`, `scripts/segthy_segment2d.py`)
  have parity tests against his functions on fixtures but have not been rerun on the real release.
- Deleting `bench/`, `analysis/`, `experiments/` and moving the logs and large JSONL files out of
  `results/` once this document is accepted as the record.

Done since: the gap protocol on resliced TRUSTED kidneys (`+experiment=gap_trusted`), the experiment
his harness could not run and the reason for the merge, has been run with compounding, UltraGauss,
ImplicitVol and the benchmark's own methods. The rows are in
[results_trusted.md](results_trusted.md#coverage-gap-protocol-on-trusted-gap_trusted-8-kidneys-buffers-0--2--5--10-2026-11-28).
That table has no Ultra-NeRF row.
