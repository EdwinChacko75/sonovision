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
| `bench/volumetry.py` (E7), `bench/segment2d.py` (E8) | not yet ported: label-interpolation and 2D U-Net studies on `data=segthy`, see below | |
| `analysis/*`, `scripts/queue.sh`, `dgx.sh`, `monitor.sh` | `sonovision-results`, Hydra multirun, `make aws-*` | |

## Reproduction of `results/e1_benchmark` (simulated liver, block of 20 at frame 90)

`sonovision-reconstruct -m +experiment=bench_e1_simulated withheld_block.test_start=90
withheld_block.buffer=0,10,30 recon=... seed=...` then
`python scripts/compare_bench_results.py outputs/multirun/<dir> results/e1_benchmark/results.jsonl`.
Withheld-plane PSNR (dB) and SSIM, his row / ours. Deterministic methods ran once; learned methods
are his seed 0, 1, 2 rows against ours. His runs were on an NVIDIA GB10 (arm64), ours on an RTX
2070, so the learned methods are expected to agree to GPU floating-point order, not bitwise.

| method | buffer 0 | buffer 10 | buffer 30 | max abs difference |
|---|---|---|---|---|
| compounding_gaussian | 32.055 / 0.884 = ours | 16.170 = ours | 13.935 = ours | 3e-6 dB, 0 SSIM |
| compounding_idw | 32.063 = ours | 16.168 = ours | 13.935 = ours | 3e-6 dB, 0 SSIM |
| nearest, idw | running | | | |
| fourier_mlp, hashgrid, gaussian_field (3 seeds) | running | | | |

The gap evidence (`nearest_mm_mean` 1.527 / 4.286 / 9.878 mm and p95 2.780 / 5.528 / 11.217 mm
for the three buffers) is identical to his rows to six decimals.

## Not yet in the package

- SegThy rows (`results/e1_segthy`, `e1_segthy_all`, `e6_scale_network`): the 19.7 GB release is
  being downloaded (2026-11-27 evening) and will be mirrored to the S3 bucket under
  `data/raw/segthy` with its NPZ cache; `+experiment=bench_e1_segthy` is ready.
- E7 volumetry (shape-based label interpolation vs physician variability) and E8 (2D U-Net on
  network-labelled frames, tested on expert scans): scripts to port onto `SegThyDataset`.
- The gap protocol on resliced TRUSTED kidneys with compounding, UltraGauss, ImplicitVol and
  Ultra-NeRF: the experiment his harness could not run and the reason for the merge.
