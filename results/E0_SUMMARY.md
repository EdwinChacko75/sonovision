# E0: harness reproduction and r2 overlap (2026-11-25)

## 1. Reproduction of the Nov 5 coverage study: PASS

The new harness (`bench/`) re-ran the Nov 5 protocol on the DGX GB10. The setup was the same
container build, l2 sweep, test frames 90–109, 120 training frames, buffers {0, 10, 30} and
seeds {0, 1, 2}.
Compared against `coverage_study/results.json` from the progress update:

| Buffer | IDW PSNR (dB) | Fourier MLP PSNR, mean of 3 seeds (dB) | Max diff vs Nov 5 |
|---:|---:|---:|---:|
| 0 | 31.84 | 31.00 | 0.0000 |
| 10 | 29.22 | 28.51 | 0.0000 |
| 30 | 25.01 | 23.81 | 0.0000 |

All 18 rows match to 4 decimals in PSNR and SSIM, including the neural runs (same seed, same build).
Command: `python -m analysis.compare_legacy results/e0_reproduce/results.jsonl <legacy results.json>`.
**The refactored code is a faithful replacement for the Nov 5 scripts**, so E1 can extend it safely.

## 2. Does r2 overlap l2? Yes, the same region seen at a different beam angle

From `results/e0_r2_overlap/r2_overlap.json`:

- **Spatial overlap is high.** 88.5% of r2 pixels lie within 2 mm of an l2 pixel (92.8% within 5 mm),
  with a median distance of 0.32 mm. The pixel bounding boxes almost coincide.
- **The beam direction differs.** The depth (beam) axis tilts about −8° out of plane in l2 and
  about +5.5° in r2. The angle between the two imaging planes is 13.2°.
- **Brightness differs slightly.** Mean intensity is 0.175 in l2 and 0.190 in r2.
- **Pose quality differs.** The l2 rotations deviate from orthonormal by up to 0.010, r2 by 1e-7.

**IDW fitted on all of l2, evaluated on every r2 frame: 25.9 dB PSNR, SSIM 0.672.** A constant
mean-intensity guess gives 19.9 dB and SSIM 0.566.

### Why this matters

Inside l2, IDW reaches 31.8 dB at a mean nearest-sample distance of 1.5 mm. On r2 the samples are
*closer* (median 0.3 mm), yet agreement is about 6 dB *worse*. So in this data, being near observed
points is not enough when the beam comes from another direction.

Possible explanations, **not yet separated**:
1. view-dependent ultrasound appearance: shadowing, attenuation and reflection depend on beam direction
   (the effect Ultra-NeRF models);
2. a global brightness or gain difference between the sweeps;
3. registration or calibration error between the two sweeps' poses.

**Next checks (cheap, do in E1/E3):**
- Rescale r2 to l2's intensity statistics and recompute. This tests (2).
- Plot PSNR against per-frame tilt and against nearest distance. r2's per-frame distance falls from
  5.5 mm at the start to about 0.2 mm in the middle.
- Look at error maps: errors concentrated below bright reflectors (shadows) would point to (1).
- E2: compare Ultra-NeRF, which models direction, on r2.

**Decision: E3 (novel-sweep test, fit on l2 and test on r2) is feasible and goes ahead.**

## Caveats

- One simulated phantom, two sweeps, downsampled 4×. Seeds measure initialisation variance, not
  population uncertainty.
- PSNR and SSIM measure image agreement, not anatomical correctness. There are no labels in this data.
