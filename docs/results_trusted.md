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

## Reconstruction methods (2026-11-27)

Three reconstructors on the same resliced inputs: conventional compounding, the adapted
UltraNeRF-Studio field at the published size (8 x 128, 10 bands, MSE, 100k frame-steps) and the
adapted ImplicitVol field (SIREN 128, 10 bands, SSIM-5 loss, 200k frame-steps). Both neural
methods fit one model per kidney; their fit time is the method's O4 cost. Budgets come from
one-kidney convergence sweeps on 206L (`outputs/trusted-{ultranerf,implicitvol}-sweep-206L`):
Ultra-NeRF plateaus at ~26 dB from 100k steps (26.25 best at 175k of 200k); ImplicitVol is still
noisy at 100k (SSIM 0.75) and settles at ~0.87 only after 150k as its learning rate decays.

### Locked protocol, test split (8 kidneys, 10% withheld in-sweep planes)

| method | withheld PSNR (dB) | withheld SSIM | 3D SSIM vs source | fit time |
|---|---|---|---|---|
| compounding | 34.06 ± 0.73 | 0.873 ± 0.006 | 0.842 ± 0.019 | 53 s |
| Ultra-NeRF (adapted, 100k steps) | 27.09 ± 1.27 | 0.584 ± 0.059 | 0.320 ± 0.082 | 19 min |
| ImplicitVol (adapted, 200k steps) | 33.40 ± 0.02 (n=2, running) | 0.854 ± 0.003 (n=2) | 0.825 ± 0.016 (n=2) | 44 min |

Ultra-NeRF's fitted-plane and withheld-plane scores are within 0.5 dB on every kidney, so it is
capacity-limited (the stochastic speckle renderer and the ~12 mm shortest encoded wavelength),
not under-trained: more steps do not move it. Its withheld SSIM range (0.50-0.69) brackets the
0.45-0.54 the MIDL paper reports for itself on novel views (Wysocki et al. 2024, Table 1).
ImplicitVol, a plain intensity field with no acoustic renderer, lands within 1 dB of
compounding; the 7 dB between the two neural rows is the cost of the renderer on data whose
frames never disagree.

### Paper-style protocol (UltraGauss "Dataset A" geometry; 3 kidneys: 263L, 443R, 711L)

160 fitted slices of 160 x 160 px at 0.6 mm (96 mm cube), 160 orthogonal test slices
(`docs/evaluation.md`, paper-style protocol). Published reference points (fetal brain,
Eid et al. 2026, Appendix A, "convergence"): ImplicitVol seen-plane SSIM 0.960 / PSNR 39.4 dB,
orthogonal 0.685 / 26.8 dB (sagittal); UltraGauss-2M 0.995-1.000 / 46-54 dB; RapidVol 0.977.

| method | fitted planes PSNR / SSIM | orthogonal planes, on-lattice PSNR / SSIM | orthogonal, 0.3 mm off-lattice PSNR / SSIM | 3D SSIM |
|---|---|---|---|---|
| compounding (n=3) | 35.9 / 0.905 | 35.9 / 0.907 | 35.6 / 0.904 | 0.938 |
| Ultra-NeRF (n=3) | 28.6 / 0.659 | 28.4 / 0.651 | 28.3 / 0.648 | 0.573 |
| ImplicitVol (n=3) | 36.9 / 0.944 | 36.9 / 0.934 | 23.7 / 0.528 | 0.383 |

**Memorisation, not interpolation.** With 0.6 mm slices in every family, the orthogonal test
planes sample exactly the fitted lattice. ImplicitVol scores 35.7 dB on a fitted plane and
25.0 dB on a plane 0.3 mm away (263L); shifting the whole test sweep by half a slice
(`data=trusted_paper_protocol_offlattice`) drops it from 0.93 to 0.53 SSIM on all three kidneys,
and its 1 mm volume reaches only 0.38 SSIM against the source. Compounding and Ultra-NeRF are
indifferent to the shift. So our on-lattice ImplicitVol (0.93) is at or above the published
0.685/0.960, but the published protocol cannot tell storage from reconstruction; the
off-lattice column and the 3D SSIM are the honest numbers, and they put ImplicitVol below
compounding on this data. Remaining differences from the papers: organ, SSIM implementation,
and the absent coronal family.

### UltraGauss on one kidney (206L convergence sweeps, RTX 2070)

One-kidney convergence sweeps set each method's per-subject budget before the test split is run.
Withheld-plane PSNR / SSIM are the protocol scores (`withheld_psnr`, `withheld_ssim`); wall-clock
is the fit time on one RTX 2070 with the GPU otherwise idle. The other reconstructors' 206L
numbers are listed for scale (same protocol, same kidney).

| method | budget | withheld PSNR | SSIM | 3D vs source PSNR / SSIM | note |
|---|---|---|---|---|---|
| compounding | 45 s | 34.36 dB | 0.869 | 17.71 / 0.826 | reference |
| Ultra-NeRF (Studio, published size) | 200k steps, 30 min | 26.08 dB | 0.494 | 12.17 / 0.246 | plateau from 100k steps |
| ImplicitVol (published size) | 200k steps, 37 min | 33.94 dB | 0.868 | 27.69 / 0.830 | still rising at 100k |
| UltraGauss r1, 3DGS opacity reset on | stopped at 30 min | n/a | n/a | n/a | internal validation collapsed to 11-19 dB at every reset (every 3,000 steps); 100k run recovered to 25, 22, 19 dB |
| UltraGauss r1, reset off, N 100k to 400k | t = 5 min | 28.66 dB | 0.833 | n/a | 3DGS size prune deleting background Gaussians every event |
| | t = 20 min | 31.90 dB | 0.841 | n/a | |
| | 1 h (24.8k steps) | 34.18 dB | 0.870 | n/a | densification stops at 15k steps; the fit then recovers |
| UltraGauss r1, densification off, N = 100k | 1 h (5.1k steps) | 33.40 dB | 0.888 | n/a | uncapped Gaussians grew to whole-frame size: up to 135 M pixel pairs per frame, 0.7 s per step |
| UltraGauss r2 (extent cap), N = 100k | t = 5 min (3.6k steps) | 34.02 dB | 0.879 | 19.24 / 0.788 | current default; N grows to 248k |
| | t = 20 min (12.1k steps) | 35.42 dB | 0.898 | 19.24 / 0.812 | |
| | 1 h (28.4k steps) | 36.12 dB | 0.902 | 19.26 / 0.816 | 1.0 GB peak |
| UltraGauss r2 (extent cap), N = 300k | t = 5 min | 33.07 dB | 0.883 | 17.89 / 0.761 | N grows to 415k |
| | t = 20 min | 35.26 dB | 0.906 | 17.98 / 0.806 | |
| | 1 h (19.6k steps) | 36.21 dB | 0.917 | 17.97 / 0.809 | 1.3 GB peak; best withheld score of every method on this kidney |
| UltraGauss r2, shadow term removed (ablation), N = 100k | t = 5 min | 32.24 dB | 0.838 | 22.07 / 0.764 | `recon.model.shadow=false`; N grows to 244k |
| | t = 20 min | 34.15 dB | 0.888 | 22.29 / 0.813 | |
| | 1 h (15.0k steps) | 35.69 dB | 0.900 | 22.32 / 0.823 | the plain colour volume is this model's full render |

What the sweeps changed in the UltraGauss defaults, with the evidence in `docs/research_methods.md`:
the 3DGS opacity reset is off (r1), and the Gaussian extent is capped through the paper's
`Lambda = L L^T + epsilon I` instead of the 3DGS size prune (r2). Snapshots at t = 5 and t = 20
minutes come from the same one-hour fit, scored with `recon.checkpoint_path`. With r2 the
ordering the paper reports holds here too: 100k is ahead at t = 5 min, 300k at convergence, and
both pass compounding (34.4 dB) by t = 20 min. The one-hour budget is close to converged for
both (internal validation moves < 0.3 dB over the last 20 minutes).

The 3D-vs-source column scores the exported volume against the source volume over the whole grid,
so the 40-45 % of voxels that no frame touches count. UltraGauss's column uses the shadowed export
of 2026-11-27 (`volume_shadow: auto`; the plain colour volume scored 10.2 dB / 0.54 here, see
`docs/research_methods.md`) and lands next to compounding (19.3 vs 17.7 dB, 0.816 vs 0.826 SSIM).
Its lead on the voxels the frames observe (33.7 dB on 263L against 23.0 dB over the whole grid)
does not reach the untouched region, where its Gaussians keep their initial values, whereas
ImplicitVol's smooth field extrapolates into it and takes this column by 8 dB. Removing the
shadow term (ablation row) costs 0.4 dB on withheld planes and gains 3 dB on the volume: resliced
frames carry no attenuation, so what the model learns as attenuation has to be undone at export.
The default stays the paper's model (shadow on); the ablation is the setting to prefer if the
3D volume is the product rather than the planes.

### What to take from this

- Rank reconstructors by what the labelled visualisation needs: 3D agreement with the source
  and post-segmentation Dice/MSSD, with withheld-plane PSNR/SSIM as diagnostics. On resliced
  real volumes, compounding is the strongest and cheapest reconstructor; neither neural method
  beats it, and both are 20-50x slower.
- Ultra-NeRF behaves as published; its premise (beam-direction dependence) has nothing to
  exploit in resliced data. Tanish's cross-sweep test is where it should be judged.
- UltraGauss's published 0.99 SSIM is on the same storage-style protocol; see the UltraGauss
  section for the from-paper implementation's rows as they land.

## Not yet in this table

- ImplicitVol test split (6 of 8 kidneys): running.
- UltraGauss rows (from-paper implementation) at t = 5 min, t = 20 min and budget end.
- Ultra-NeRF with the paper's 0.9 SSIM + 0.1 L2 loss (ablation; adaptation uses MSE).
- Tanish's coverage benchmark on the resliced sweeps.
