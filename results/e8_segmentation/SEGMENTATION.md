# E8: thyroid segmentation from the images, then 3D

Trained on 234 network-labelled scans from volunteers not in the test set (25 min on the GB10); best validation Dice 0.848.
Tested on 32 expert-labelled scans (sagittal sweep, 1 mm frames).

| Method | Median 2D Dice vs expert |
|---|---:|
| Otsu threshold (no learning) | 0.212 |
| 2D U-Net | 0.864 |

3D thyroid rebuilt from every k-th frame (nearest-frame fill), compared with the expert 3D label:

| Frame gap (mm) | Input masks | Median 3D Dice | Median abs. volume error (%) |
|---:|---|---:|---:|
| 1 | expert (best case) | 1.000 | 0.0 |
| 1 | U-Net predictions | 0.864 | 8.6 |
| 2 | expert (best case) | 0.944 | 0.3 |
| 2 | U-Net predictions | 0.849 | 8.6 |
| 4 | expert (best case) | 0.892 | 1.3 |
| 4 | U-Net predictions | 0.811 | 8.5 |
| 8 | expert (best case) | 0.780 | 5.7 |
| 8 | U-Net predictions | 0.732 | 10.6 |

Median segmentation time per scan: 0.05 s (objective O4).
