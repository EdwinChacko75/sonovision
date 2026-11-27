# E7: sparse-sweep thyroid volumetry (32 scans, labels: expert)

Not enough repeat scans to estimate between-scan variability.

| Frame gap (mm) | Fill | Median abs. volume error (%) | 90th pct error (%) | Median 3D Dice | Within physician variability? |
|---:|---|---:|---:|---:|---|
| 1 | nearest | 0.13 | 0.27 | 0.972 | n/a (no repeat scans) |
| 1 | shape | 2.06 | 2.42 | 0.985 | n/a (no repeat scans) |
| 2 | nearest | 0.42 | 0.75 | 0.943 | n/a (no repeat scans) |
| 2 | shape | 2.53 | 3.86 | 0.966 | n/a (no repeat scans) |
| 4 | nearest | 1.18 | 2.82 | 0.885 | n/a (no repeat scans) |
| 4 | shape | 5.69 | 9.60 | 0.920 | n/a (no repeat scans) |
| 6 | nearest | 2.36 | 10.51 | 0.830 | n/a (no repeat scans) |
| 6 | shape | 9.80 | 26.78 | 0.864 | n/a (no repeat scans) |
| 8 | nearest | 4.58 | 13.67 | 0.773 | n/a (no repeat scans) |
| 8 | shape | 14.43 | 29.14 | 0.797 | n/a (no repeat scans) |
| 12 | nearest | 8.65 | 28.96 | 0.690 | n/a (no repeat scans) |
| 12 | shape | 22.05 | 43.55 | 0.665 | n/a (no repeat scans) |

Volume error and Dice compare the rebuilt label with the full label of the SAME scan, so they isolate the effect of frame spacing. The variability column compares against between-scan spread, the clinically relevant tolerance.
