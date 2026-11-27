## E1: within-sweep coverage benchmark

PSNR (dB), mean over test blocks of the seed-averaged value, with 95% bootstrap CI over test blocks.

| Method | buffer 0 (2.4 mm) | buffer 2 (4.2 mm) | buffer 5 (7.1 mm) | buffer 10 (11.7 mm) | mean fit time (s) |
|---|---:|---:|---:|---:|---:|
| nearest | 23.83 [23.68, 23.98] | 21.13 [20.99, 21.28] | 19.60 [19.46, 19.73] | 18.39 [18.26, 18.53] | 0.2 |
| idw | 24.42 [24.26, 24.57] | 21.72 [21.58, 21.87] | 20.12 [19.98, 20.26] | 18.76 [18.63, 18.90] | 0.2 |

SSIM, same aggregation:

| Method | buffer 0 (2.4 mm) | buffer 2 (4.2 mm) | buffer 5 (7.1 mm) | buffer 10 (11.7 mm) |
|---|---:|---:|---:|---:|
| nearest | 0.675 | 0.553 | 0.466 | 0.394 |
| idw | 0.690 | 0.570 | 0.483 | 0.406 |

PSNR inside the scanned field of view only (dB), 95% bootstrap CI over test blocks:

| Method | buffer 0 (2.4 mm) | buffer 2 (4.2 mm) | buffer 5 (7.1 mm) | buffer 10 (11.7 mm) |
|---|---:|---:|---:|---:|
| nearest | 22.16 [22.03, 22.30] | 19.56 [19.43, 19.68] | 18.09 [17.96, 18.21] | 16.95 [16.83, 17.07] |
| idw | 22.78 [22.65, 22.92] | 20.16 [20.03, 20.28] | 18.62 [18.49, 18.74] | 17.31 [17.19, 17.44] |

Label transfer at withheld frames (expert labels on training frames, mean Dice over classes):

| | buffer 0 | buffer 2 | buffer 5 | buffer 10 |
|---|---:|---:|---:|---:|
| nearest-label Dice | 0.587 | 0.432 | 0.231 | 0.068 |

Test blocks: 1008. Rows: 7960 ok, 0 failed.
