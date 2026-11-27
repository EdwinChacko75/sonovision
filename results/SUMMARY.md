## E1: within-sweep coverage benchmark

PSNR (dB), mean over test blocks of the seed-averaged value, with 95% bootstrap CI over test blocks.

| Method | buffer 0 (1.7 mm) | buffer 5 (3.0 mm) | buffer 10 (4.4 mm) | buffer 20 (7.7 mm) | buffer 30 (10.5 mm) | mean fit time (s) |
|---|---:|---:|---:|---:|---:|---:|
| nearest | 30.37 [29.93, 30.81] | 28.64 [28.08, 29.21] | 27.18 [26.72, 27.61] | 24.99 [24.34, 25.55] | 24.05 [23.59, 24.44] | 0.3 |
| idw | 31.51 [31.15, 31.86] | 29.61 [29.20, 30.02] | 28.05 [27.62, 28.65] | 25.72 [25.02, 26.36] | 24.58 [24.15, 25.00] | 0.3 |
| compounding_gaussian | 31.76 [31.35, 32.16] | 23.78 [23.15, 24.32] | 15.97 [15.41, 16.38] | 14.03 [13.68, 14.39] | 14.03 [13.68, 14.39] | 4.5 |
| compounding_idw | 31.71 [31.30, 32.11] | 23.76 [23.13, 24.29] | 15.97 [15.41, 16.37] | 14.03 [13.68, 14.39] | 14.03 [13.68, 14.39] | 4.4 |
| fourier_mlp | 30.66 [30.28, 31.05] | 29.03 [28.57, 29.49] | 27.58 [27.11, 28.06] | 23.90 [21.93, 25.49] | 22.51 [20.86, 23.99] | 3.9 |
| hashgrid | 27.32 [26.92, 27.72] | 24.59 [24.19, 24.99] | 22.10 [21.65, 22.60] | 18.97 [18.05, 19.73] | 18.39 [17.66, 19.01] | 15.7 |
| gaussian_field | 31.06 [30.57, 31.55] | 28.97 [28.55, 29.38] | 24.59 [24.31, 24.87] | 17.89 [17.27, 18.51] | 16.75 [16.25, 17.30] | 24.8 |

SSIM, same aggregation:

| Method | buffer 0 (1.7 mm) | buffer 5 (3.0 mm) | buffer 10 (4.4 mm) | buffer 20 (7.7 mm) | buffer 30 (10.5 mm) |
|---|---:|---:|---:|---:|---:|
| nearest | 0.740 | 0.697 | 0.653 | 0.570 | 0.533 |
| idw | 0.792 | 0.750 | 0.707 | 0.627 | 0.583 |
| compounding_gaussian | 0.803 | 0.478 | 0.113 | 0.007 | 0.007 |
| compounding_idw | 0.804 | 0.479 | 0.113 | 0.007 | 0.007 |
| fourier_mlp | 0.769 | 0.727 | 0.684 | 0.573 | 0.523 |
| hashgrid | 0.574 | 0.461 | 0.364 | 0.294 | 0.290 |
| gaussian_field | 0.788 | 0.742 | 0.670 | 0.454 | 0.393 |

Test blocks: 5. Rows: 325 ok, 0 failed.

## E3: cross-sweep, fit on all of l2 → r2

Mean nearest training sample: 1.06 mm (p95 6.87 mm).

| Method | PSNR (dB) | SSIM | PSNR after oracle gain | SSIM after oracle gain | fit time (s) |
|---|---:|---:|---:|---:|---:|
| nearest | 25.60 | 0.630 | 26.72 | 0.657 | 1.1 |
| idw | 25.92 | 0.672 | 27.02 | 0.691 | 1.2 |
| compounding_gaussian | 24.00 | 0.645 | 25.10 | 0.688 | 7.4 |
| compounding_idw | 23.97 | 0.644 | 25.05 | 0.685 | 7.4 |
| fourier_mlp | 25.64 | 0.673 | 26.73 | 0.691 | 3.7 |
| hashgrid | 24.63 | 0.615 | 25.23 | 0.636 | 30.3 |
| gaussian_field | 24.87 | 0.672 | 26.06 | 0.690 | 39.4 |

## E3: cross-sweep, fit on all of r2 → l2

Mean nearest training sample: 1.35 mm (p95 8.21 mm).

| Method | PSNR (dB) | SSIM | PSNR after oracle gain | SSIM after oracle gain | fit time (s) |
|---|---:|---:|---:|---:|---:|
| nearest | 25.07 | 0.616 | 26.12 | 0.648 | 1.5 |
| idw | 25.51 | 0.673 | 26.48 | 0.689 | 1.8 |
| compounding_gaussian | 22.94 | 0.646 | 23.80 | 0.664 | 7.3 |
| compounding_idw | 22.97 | 0.646 | 23.78 | 0.662 | 7.3 |
| fourier_mlp | 25.61 | 0.687 | 26.36 | 0.692 | 4.4 |
| hashgrid | 24.14 | 0.599 | 25.15 | 0.631 | 29.9 |
| gaussian_field | 20.66 | 0.663 | 23.49 | 0.653 | 39.1 |
