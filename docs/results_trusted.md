# TRUSTED kidney results (protocol locked 2026-11-26)

Educational research prototype; see [evaluation.md](evaluation.md#fixed-protocol-for-trusted-kidney-experiments-locked-2026-11-26)
for the fixed protocol and [datasets.md](datasets.md#trusted-kidney-ultrasound-real-anatomy-resliced-acquisition)
for the data caveats. Inputs are frames **resliced** from each real 3D volume (two orthogonal linear
sweeps plus one oblique fan sweep, 0.6 mm), reconstructed by compounding on a 1 mm grid chosen from
the fitting frames only, then segmented on that grid. All numbers below come from
`sonovision-results` over `outputs/trusted-baseline-compounding-threshold` and
`outputs/trusted-medsam2-oracle-all` (run 2026-11-26 on an RTX 2070 / CPU workstation).

## Segmentation and reconstruction, all 59 kidneys (paired)

Subjects: 59 (common to all runs). Cells are mean ± std over defined subjects (n); undefined metrics are counted, not imputed.

| run | methods | whole_organ_dice | mssd_mm | hd95_mm | withheld_psnr | withheld_ssim | reference/ssim | reconstruction_fit_seconds | segmentation_inference_seconds |
|---|---|---|---|---|---|---|---|---|---|
| threshold | compounding + Binary threshold | 0.256 ± 0.057 (n=59) | 23.303 ± 4.108 (n=59) | 50.792 ± 4.030 (n=59) | 33.943 ± 0.840 (n=59) | 0.878 ± 0.009 (n=59) | 0.855 ± 0.031 (n=59) | 51.904 ± 3.459 (n=59) | 0.138 ± 0.016 (n=59) |
| medsam2_oracle | compounding + MedSAM2 (reference_oracle prompts) | 0.666 ± 0.216 (n=59) | 6.080 ± 4.198 (n=59) | 23.939 ± 14.612 (n=59) | 33.943 ± 0.840 (n=59) | 0.878 ± 0.009 (n=59) | 0.855 ± 0.031 (n=59) | 51.861 ± 2.709 (n=59) | 9.320 ± 0.583 (n=59) |

## Test split only (patient-grouped, `split_seed=0`: 8 kidneys from 5 patients)

Subjects: 8 (common to all runs). Cells are mean ± std over defined subjects (n); undefined metrics are counted, not imputed.

| run | methods | whole_organ_dice | mssd_mm | hd95_mm | withheld_psnr | reference/ssim | segmentation_inference_seconds |
|---|---|---|---|---|---|---|---|
| threshold | compounding + Binary threshold | 0.251 ± 0.062 (n=8) | 23.058 ± 4.877 (n=8) | 51.461 ± 4.741 (n=8) | 34.063 ± 0.732 (n=8) | 0.842 ± 0.019 (n=8) | 0.145 ± 0.008 (n=8) |
| medsam2_oracle | compounding + MedSAM2 (reference_oracle prompts) | 0.661 ± 0.147 (n=8) | 6.366 ± 2.668 (n=8) | 25.935 ± 11.966 (n=8) | 34.063 ± 0.732 (n=8) | 0.842 ± 0.019 (n=8) | 9.121 ± 0.243 (n=8) |
| dynunet_trained | compounding + dynunet | 0.792 ± 0.061 (n=8) | 4.841 ± 1.645 (n=8) | 24.963 ± 9.913 (n=8) | 34.063 ± 0.732 (n=8) | 0.842 ± 0.019 (n=8) | 1.525 ± 0.067 (n=8) |

The trained row is the adapted MONAI DynUNet (`seg=dynunet_kidney`: three levels 32/64/128,
64³ patches, Dice+CE, AdamW 5e-4, batch 2, 8 patches per subject per epoch, 60 epochs, 1.37 M
parameters) trained on the 42 train kidneys with the 9 validation kidneys for monitoring
(final validation Dice 0.81, which was also its best epoch). It is **automatic**: no prompt
and no reference touches it at inference. Checkpoint: `outputs/trusted-dynunet-v1/last.ckpt`
(not in Git).

## Reading the numbers

- **Threshold** (Otsu + largest component on the compounded volume) is the floor: Dice 0.26 and
  surface errors of tens of millimetres, because kidney and surrounding tissue overlap in
  intensity. It exists only to show what "no model" achieves.
- **MedSAM2 with the oracle box** reaches median Dice 0.74 (mean 0.67 ± 0.22, 19 of 59 above 0.8,
  best 0.94) and a mean surface distance of 6 mm, zero-shot: the released weights never saw renal
  ultrasound. The box is the only reference-derived input and is recorded in every report; a
  clinician drawing one box per kidney is the intended use, so this is the realistic prompted
  setting, not an automatic result.
- **The supervised DynUNet** reaches Dice 0.79 ± 0.06 and MSSD 4.8 mm on held-out patients,
  above the prompted zero-shot MedSAM2 (0.66 ± 0.15) and with a tighter spread, at 1.5 s per
  kidney. One training run, one seed, eight test kidneys: a first result, not a benchmark.
- **Reconstruction metrics are identical across rows** by construction (same frames, same
  compounding); they are the fidelity of the compounded volume to the source: 34 dB on withheld
  planes and 3D SSIM 0.86 to the real volume. Because the frames are resliced from that volume
  this measures geometry and interpolation, not acoustic fusion.

## Where MedSAM2 fails (worst 6 of 59)

| kidney | Dice | MSSD mm | predicted voxels |
|---|---|---|---|
| 348R | 0.008 | 23.5 | 923 |
| 250R | 0.011 | 14.5 | 61,837 |
| 348L | 0.012 | 22.5 | 1,614 |
| 398R | 0.187 | 6.9 | 37,075 |
| 314L | 0.264 | 12.8 | 443,577 |
| 738R | 0.425 | 7.5 | 96,510 |

Three of the five worst (250R, 314L, 371R) are kidneys the dataset README lists as having renal
lesions; 348L/348R collapse to near-empty masks (the propagated object dies away from the key
slice). Failures are therefore a specific mode, lesion-bearing or low-contrast kidneys under a
single box, rather than noise. These cases are the obvious targets for (a) a second box, (b) the
supervised DynUNet trained on the TRUSTED train split, and (c) comparing annotators.

## Neural reconstruction on one kidney (206L, locked protocol, RTX 2070)

One-kidney convergence sweeps set each method's per-subject budget before the test split is run.
Withheld-plane PSNR / SSIM are the protocol scores (`withheld_psnr`, `withheld_ssim`); wall-clock
is the fit time on one RTX 2070 with the GPU otherwise idle.

| method | budget | withheld PSNR | SSIM | note |
|---|---|---|---|---|
| compounding | 45 s | 34.36 dB | 0.869 | reference |
| Ultra-NeRF (Studio, published size) | 200k steps, 30 min | 26.08 dB | 0.494 | plateau from 100k steps |
| ImplicitVol (published size) | 200k steps, 37 min | 33.94 dB | 0.868 | still rising at 100k |
| UltraGauss r1, 3DGS opacity reset on | stopped at 30 min | n/a | n/a | internal validation collapsed to 11-19 dB at every reset (every 3,000 steps); 100k run recovered to 25, 22, 19 dB |
| UltraGauss r1, reset off, N 100k to 400k | t = 5 min | 28.66 dB | 0.833 | 3DGS size prune deleting background Gaussians every event |
| | t = 20 min | 31.90 dB | 0.841 | |
| | 1 h (24.8k steps) | 34.18 dB | 0.870 | densification stops at 15k steps; the fit then recovers |
| UltraGauss r1, densification off, N = 100k | 1 h (5.1k steps) | 33.40 dB | 0.888 | uncapped Gaussians grew to whole-frame size: up to 135 M pixel pairs per frame, 0.7 s per step |
| UltraGauss r2 (extent cap, `sigma_max_fraction` 0.1) | 3,000 steps, 4.6 min | 33.36 dB | 0.871 | PR #2 default; 1 h rows at N = 100k and 300k pending |

What the sweeps changed in the UltraGauss defaults, with the evidence in `docs/research_methods.md`:
the 3DGS opacity reset is off (r1), and the Gaussian extent is capped through the paper's
`Lambda = L L^T + epsilon I` instead of the 3DGS size prune (r2). Snapshots at t = 5 and t = 20
minutes come from the same one-hour fit, scored with `recon.checkpoint_path`.

## Not yet in this table

- Neural reconstruction on the test split (adapted UltraNeRF-Studio at the published size, adapted
  ImplicitVol, UltraGauss from the paper): the 206L sweeps above set the budgets; UltraGauss rows
  follow the paper's reporting at t = 5 min, t = 20 min and budget end, N = 100k and 300k.
- Tanish's coverage benchmark on the resliced sweeps.
