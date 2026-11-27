# E7: sparse-sweep thyroid volumetry (501 scans, labels: network)

Between-scan variability of the same lobe (different physicians / repeats): median CV **12.0%** over 56 lobes (IQR 8.7–18.1%).

| Frame gap (mm) | Fill | Median abs. volume error (%) | 90th pct error (%) | Median 3D Dice | Within physician variability? |
|---:|---|---:|---:|---:|---|
| 1 | nearest | 0.09 | 0.23 | 0.968 | yes |
| 1 | shape | 2.51 | 3.56 | 0.982 | yes |
| 2 | nearest | 0.28 | 0.85 | 0.937 | yes |
| 2 | shape | 3.20 | 5.52 | 0.961 | yes |
| 4 | nearest | 1.07 | 3.63 | 0.879 | yes |
| 4 | shape | 7.48 | 15.01 | 0.914 | yes |
| 6 | nearest | 2.42 | 8.16 | 0.810 | yes |
| 6 | shape | 14.05 | 30.17 | 0.833 | no |
| 8 | nearest | 4.47 | 13.81 | 0.761 | yes |
| 8 | shape | 19.16 | 38.89 | 0.760 | no |
| 12 | nearest | 9.96 | 30.02 | 0.668 | yes |
| 12 | shape | 29.54 | 59.45 | 0.610 | no |

Volume error and Dice compare the rebuilt label with the full label of the SAME scan, so they isolate the effect of frame spacing. The variability column compares against between-scan spread, the clinically relevant tolerance.
