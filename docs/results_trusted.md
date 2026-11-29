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
  kidney. Two more training runs with the same recipe and seeds 1 and 2 (2026-11-27,
`outputs/trusted-dynunet-v1-seed{1,2}{,-test}`) give the spread of that result:

| seed | validation Dice (best epoch) | test Dice | MSSD mm | HD95 mm |
|---|---|---|---|---|
| 0 (the row above) | 0.81 | 0.792 ± 0.061 | 4.8 ± 1.6 | 25.0 ± 9.9 |
| 1 | 0.77 | 0.733 ± 0.082 | 6.4 ± 1.5 | 31.0 ± 6.7 |
| 2 | 0.75 | 0.776 ± 0.069 | 5.2 ± 1.2 | 26.3 ± 6.2 |
| mean ± std over seeds | | 0.767 ± 0.025 | 5.5 ± 0.7 | 27.4 ± 2.6 |

The cited seed is the best of three, so quote the model as Dice 0.77 ± 0.03 on held-out
patients. Eight test kidneys from five patients: a first result, not a benchmark.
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
| ImplicitVol (adapted, 200k steps) | 33.76 ± 0.46 | 0.871 ± 0.019 | 0.844 ± 0.019 | 39 min |
| UltraGauss-100k (from paper), t = 5 min | 32.45 ± 1.05 | 0.874 ± 0.013 | 0.799 ± 0.021 | 5 min (2.3k-5.0k steps) |
| UltraGauss-100k, t = 20 min | 34.60 ± 0.71 | 0.897 ± 0.009 | 0.825 ± 0.026 | 20 min (7.4k-14.8k steps) |
| UltraGauss-100k, 1 h budget | 35.15 ± 0.63 | 0.901 ± 0.010 | 0.832 ± 0.026 | 60 min (17.8k-35.6k steps) |
| UltraGauss-300k, t = 5 min | 31.82 ± 1.08 | 0.875 ± 0.015 | 0.771 ± 0.018 | 5 min (1.4k-2.7k steps) |
| UltraGauss-300k, t = 20 min | 34.35 ± 0.63 | 0.909 ± 0.007 | 0.810 ± 0.041 | 20 min (5.2k-9.6k steps) |
| UltraGauss-300k, 1 h budget | 35.44 ± 0.54 | 0.913 ± 0.008 | 0.817 ± 0.037 | 60 min (13.5k-21.8k steps) |

Ultra-NeRF's fitted-plane and withheld-plane scores are within 0.5 dB on every kidney, so it is
capacity-limited (the stochastic speckle renderer and the ~12 mm shortest encoded wavelength),
not under-trained: more steps do not move it. Its withheld SSIM range (0.50-0.69) brackets the
0.45-0.54 the MIDL paper reports for itself on novel views (Wysocki et al. 2024, Table 1).
ImplicitVol, a plain intensity field with no acoustic renderer, lands within 1 dB of
compounding; the 7 dB between the two neural rows is the cost of the renderer on data whose
frames never disagree.

UltraGauss (from the paper, `trusted_ultragauss`: N = 100k, one-hour budget per kidney on one RTX
2070, snapshots at 5 and 20 minutes scored from the same fit; 1.2 GB peak; N grows to 226k-400k)
is the first method to beat compounding on withheld planes: ahead on 7 of 8 kidneys at t = 20 min
and at 1 h (mean +1.1 dB at 1 h; 738R is the exception, 0.05 dB behind), and ahead of ImplicitVol
on every kidney (+0.3 to +2.9 dB). At t = 5 min it is behind compounding on 7 of 8: the fit has
done 2.3k-5.0k steps and densification (start 500, every 100) has barely begun. Per kidney,
withheld PSNR / SSIM:

| kidney | compounding | Ultra-NeRF | ImplicitVol | UltraGauss-100k t = 5 | t = 20 | 1 h | steps at 5 / 20 / 60 min | UltraGauss-300k 1 h | steps (300k) |
|---|---|---|---|---|---|---|---|---|---|
| 263L | 34.21 / 0.864 | 27.30 / 0.572 | 33.38 / 0.857 | 31.45 / 0.853 | 34.28 / 0.889 | 34.42 / 0.891 | 2.6k / 8.5k / 19.8k | 34.66 / 0.905 | 1.6k / 5.9k / 15.5k |
| 263R | 34.97 / 0.876 | 26.75 / 0.527 | 33.43 / 0.851 | 33.49 / 0.889 | 36.03 / 0.901 | 36.36 / 0.902 | 5.0k / 14.8k / 35.6k | 36.16 / 0.916 | 2.7k / 9.6k / 21.4k |
| 443R | 34.34 / 0.872 | 29.25 / 0.686 | 32.87 / 0.846 | 33.57 / 0.884 | 34.82 / 0.894 | 34.99 / 0.894 | 3.8k / 12.5k / 28.8k | 35.62 / 0.909 | 2.1k / 8.3k / 21.8k |
| 711L | 34.59 / 0.879 | 25.57 / 0.499 | 34.17 / 0.885 | 33.11 / 0.880 | 35.27 / 0.899 | 35.49 / 0.905 | 3.8k / 11.0k / 23.4k | 35.44 / 0.910 | 2.1k / 8.3k / 19.6k |
| 738R | 34.72 / 0.867 | 28.89 / 0.656 | 34.18 / 0.860 | 32.75 / 0.867 | 34.24 / 0.883 | 34.67 / 0.885 | 3.5k / 11.7k / 27.8k | 35.34 / 0.901 | 2.1k / 7.7k / 19.8k |
| 466L | 32.76 / 0.877 | 26.31 / 0.603 | 34.04 / 0.901 | 30.49 / 0.875 | 34.08 / 0.914 | 35.19 / 0.921 | 2.3k / 7.4k / 18.4k | 34.91 / 0.929 | 1.4k / 5.2k / 13.5k |
| 466R | 33.78 / 0.882 | 25.76 / 0.550 | 33.84 / 0.889 | 33.15 / 0.885 | 34.43 / 0.901 | 35.63 / 0.908 | 3.5k / 10.7k / 25.5k | 36.31 / 0.922 | 2.0k / 7.4k / 17.1k |
| 721L | 33.12 / 0.865 | 26.89 / 0.582 | 34.18 / 0.882 | 31.62 / 0.856 | 33.66 / 0.892 | 34.43 / 0.902 | 2.4k / 7.6k / 17.8k | 35.06 / 0.915 | 1.4k / 5.3k / 14.0k |

Where it is weak, and why the t = 5 row has the widest spread: the rows are wall-clock on a shared
machine, and the step count reached in 5 minutes ranged from 2.3k to 5.0k (206L alone on its GPU:
3.6k). The three kidneys with the fewest steps (263L, 466L, 721L) are the three lowest t = 5 scores,
so that row is a lower bound for them; by 1 h the spread (0.63 dB) is the second-smallest of any
method. On the 3D-vs-source column UltraGauss (0.832 ± 0.026 SSIM, 21.8 ± 2.0 dB with the
shadowed export) sits within one standard deviation of compounding (0.842, 20.7 ± 2.5 dB) and
ImplicitVol (0.844, 27.8 ± 1.0 dB):
its lead on observed voxels does not reach the 40-45 % of the grid no frame touches, where its
untouched Gaussians keep their initial values (see the 206L section and `docs/research_methods.md`).
The plain colour export would have scored 9.5 ± 0.9 dB / 0.49 here.

N = 300k (`trusted_ultragauss_300k`, 1.7 GB peak, N grows to 333k-1.2M with two kidneys at the 4N
cap) reproduces the ordering the paper reports: behind 100k at t = 5 min (31.8 vs 32.5 dB, half the
steps per minute), level at t = 20 min, and ahead at the one-hour budget (35.44 ± 0.54 vs 35.15 ±
0.63 dB, 0.913 vs 0.901 SSIM; ahead on 5 of 8 kidneys, and above compounding on all 8). Its
3D-vs-source SSIM (0.817) is below 100k's (0.832) for the same reason as above: more Gaussians
never touched by a frame. The 721L-300k fit was restarted after a session restart killed the
queue; its scored checkpoint is `last-v1.ckpt` (13,983 steps), and the killed fit's files sit in
`killed_run_before_restart/` next to it. The ImplicitVol row is the other agent's run
(`outputs/trusted-implicitvol-test`); the UltraGauss runs are under
`outputs/trusted_ultragauss{,_300k}/<kidney>{_t05,_t20,_final}` in the `feat/ultragauss` worktree. The
table above is `sonovision-results` over the four run directories with `--split <run>/splits.json:test`
(UltraGauss stages collected as `<subject>` symlinks under `outputs/tables/ultragauss-100k-<stage>`);
its `reconstruction_fit_seconds` for the snapshot stages is checkpoint-load time, not the budget.
`scripts/plot_reconstruction_accuracy.py` draws this table as a figure (per-kidney dots and means for
PSNR and SSIM, the UltraGauss wall-clock curve against the compounding mean, and one withheld plane
of 263L as measured and as each method rendered it, with error maps); every run now writes the
renders it was scored on to `withheld_rendered.npz`. The PNG stays under `outputs/figures/` (TRUSTED
frames are not redistributable), the script and numbers are in Git.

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
| UltraGauss-100k, t = 5 min (n=3) | 36.2 / 0.958 | 35.8 / 0.952 | not scored | 0.936 |
| UltraGauss-100k, t = 20 min (n=3) | 38.7 / 0.977 | 38.5 / 0.975 | 38.3 / 0.973 | 0.956 |
| UltraGauss-100k, 1 h (n=3) | 40.8 / 0.983 | 40.5 / 0.981 | 39.9 / 0.979 | 0.959 |

**Memorisation, not interpolation.** With 0.6 mm slices in every family, the orthogonal test
planes sample exactly the fitted lattice. ImplicitVol scores 35.7 dB on a fitted plane and
25.0 dB on a plane 0.3 mm away (263L); shifting the whole test sweep by half a slice
(`data=trusted_paper_protocol_offlattice`) drops it from 0.93 to 0.53 SSIM on all three kidneys,
and its 1 mm volume reaches only 0.38 SSIM against the source. Compounding and Ultra-NeRF are
indifferent to the shift. UltraGauss (run 2026-11-27, `outputs/paper-protocol-ultragauss*`, one
hour per kidney, snapshots scored from the same fit) is the only method that scores above 39 dB
and stays there off the lattice: per kidney on / off, 263L 38.97 / 39.29, 443R 42.71 / 41.74,
711L 39.69 / 38.65 dB, so the shift costs it 0.6 dB on average, and its 1 mm volume reaches
0.96 SSIM against the source. On this protocol UltraGauss interpolates where ImplicitVol stored. So our on-lattice ImplicitVol (0.93) is at or above the published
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

### Cross-sweep protocol (fit `linear0` and the fan, withhold all of `linear1`; 8 kidneys, 2026-11-28)

The locked protocol withholds 10 % of the planes of every sweep, so the fitted frames always
bracket a withheld one at 1.35 mm. `withheld_sweep_ids=[linear1]` instead withholds the whole
orthogonal linear sweep and fits on the other two families, which is the cross-sweep test of
Tanish's benchmark at the locked geometry (`outputs/trusted-crosssweep-<method>/`). Same test
kidneys, same budgets as the locked rows; `withheld Dice` and `organ Dice` are the threshold
segmenter on the withheld planes and on the volume, diagnostics only.

| method | withheld PSNR (dB) | withheld SSIM | 3D SSIM vs source | withheld Dice | organ Dice | fit time |
|---|---|---|---|---|---|---|
| compounding | 26.50 ± 1.39 | 0.643 | 0.692 | 0.294 | 0.312 | 41 s |
| UltraGauss-100k, t = 20 min | 26.22 ± 1.27 | 0.667 | 0.673 | 0.264 | 0.302 | 20 min |
| Ultra-NeRF (adapted, 100k steps) | 22.94 ± 1.58 | 0.483 | 0.275 | 0.309 | 0.359 | 18 min |
| ImplicitVol (adapted, 200k steps) | 29.47 ± 0.90 | 0.732 | 0.754 | 0.262 | 0.233 | 38 min |

Resliced data does show a cross-sweep penalty: every method loses 4 to 8 dB against its
in-sweep row because the orthogonal planes cross regions the fitted frames only touch at
1.35 mm pitch. ImplicitVol is the one method that beats compounding here, by about 3 dB on
every kidney (28.2 to 31.0 dB, the lowest spread of the four): its smooth field extrapolates
into the direction no frame sampled, where compounding and UltraGauss leave holes. UltraGauss
and compounding are level, and Ultra-NeRF stays 3.5 dB below compounding.

### Segmentation on the reconstructed volumes (8 kidneys, 2026-11-27)

The ranking rule above asks what the labelled model sees. The DynUNet checkpoint (seed 0) and
MedSAM2 with the oracle box were run on the volumes rendered from each neural method's saved
test-split checkpoint (`recon.checkpoint_path`, no refit; UltraGauss with the shadowed export),
`outputs/postseg-<method>-<segmenter>/`. The compounding rows are the locked-protocol rows above.

| volume | DynUNet Dice | DynUNet MSSD mm | DynUNet HD95 mm | MedSAM2 Dice | MedSAM2 MSSD mm |
|---|---|---|---|---|---|
| compounding | 0.792 ± 0.061 | 4.8 ± 1.6 | 25.0 ± 9.9 | 0.661 ± 0.147 | 6.4 ± 2.7 |
| ImplicitVol | 0.707 ± 0.086 | 9.0 ± 2.6 | 48.3 ± 11.3 | 0.663 ± 0.136 | 7.3 ± 3.7 |
| UltraGauss-100k, 1 h | 0.731 ± 0.085 | 9.2 ± 2.6 | 55.8 ± 6.0 | 0.613 ± 0.142 | 8.3 ± 3.7 |
| UltraGauss-300k, 1 h | 0.728 ± 0.090 | 9.6 ± 2.6 | 58.1 ± 6.9 | 0.637 ± 0.124 | 7.8 ± 3.4 |
| Ultra-NeRF | 0.419 ± 0.142 | 11.6 ± 2.2 | 45.1 ± 4.4 | 0.280 ± 0.197 | 10.6 ± 5.1 |

A higher withheld-plane PSNR does not carry into the labelled model. DynUNet was trained on
compounded volumes, so part of its drop on the neural volumes is domain shift (the HD95 column,
twice compounding's, says the errors are far-away false positives, not boundary noise); MedSAM2,
which saw none of them, treats ImplicitVol and compounding alike and loses 2 to 5 Dice points
on UltraGauss. Training the segmenter on the volumes it will be used on is the open follow-up.
Ultra-NeRF's striped export is unusable for either segmenter.

### Coverage-gap protocol on TRUSTED (`gap_trusted`; 8 kidneys, buffers 0 / 2 / 5 / 10, 2026-11-28)

Tanish's protocol, ported with his benchmark (`docs/results_bench.md`): withhold a contiguous
block of 10 frames in the middle of `linear0` (13.5 mm), drop `buffer` more frames on each side,
fit on the rest of that sweep only, and score the block. The nearest fitted frame is then
4.1 / 6.8 / 11.0 / 17.8 mm from the block centre. Point methods on CPU, neural methods at their
cited budgets (UltraGauss t = 20 min, ImplicitVol 200k steps), `outputs/gap-trusted-<method>/
buffer<b>/<kidney>/`. `label-transfer Dice` (nearest fitted frame's label carried to the block)
and the nearest-frame distance depend on the split only and are identical across methods:
0.94 / 0.91 / 0.86 / 0.77 at the four buffers.

| method | buffer | withheld PSNR (dB) | withheld SSIM | 3D SSIM vs source | fit time |
|---|---|---|---|---|---|
| compounding + IDW backfill (`compounding_idwfill`) | 0 | 27.94 ± 0.61 | 0.67 | 0.91 | 64 s |
| | 2 | 25.35 ± 0.70 | 0.56 | 0.89 | 42 s |
| | 5 | 23.35 ± 0.86 | 0.48 | 0.86 | 38 s |
| | 10 | 20.38 ± 1.52 | 0.42 | 0.78 | 38 s |
| IDW (k = 4) | 0 | 27.78 ± 0.59 | 0.66 | 0.94 | 1.5 s |
| | 2 | 24.94 ± 0.68 | 0.54 | 0.91 | 1.7 s |
| | 5 | 23.01 ± 0.85 | 0.46 | 0.88 | 2.5 s |
| | 10 | 20.14 ± 1.49 | 0.40 | 0.80 | 5.0 s |
| nearest (k = 1) | 0 | 27.50 ± 0.55 | 0.64 | 0.92 | 1.2 s |
| | 2 | 24.67 ± 0.65 | 0.51 | 0.90 | 1.4 s |
| | 5 | 22.81 ± 0.83 | 0.43 | 0.86 | 2.2 s |
| | 10 | 20.02 ± 1.48 | 0.37 | 0.78 | 4.8 s |
| ImplicitVol (200k steps) | 0 | 24.74 ± 0.66 | 0.53 | 0.81 | 36 min |
| | 2 | 22.01 ± 1.18 | 0.42 | 0.79 | 36 min |
| | 5 | 19.76 ± 1.93 | 0.36 | 0.74 | 36 min |
| | 10 | 16.94 ± 1.79 | 0.33 | 0.66 | 36 min |
| hash grid (Tanish, 3 seeds) | 0 | 25.66 ± 0.42 | 0.54 | 0.91 | 41 s |
| | 2 | 18.92 ± 1.73 | 0.37 | 0.87 | 32 s |
| | 5 | 18.27 ± 1.79 | 0.34 | 0.83 | 30 s |
| | 10 | 16.10 ± 2.26 | 0.28 | 0.74 | 34 s |
| Fourier MLP (Tanish, 3 seeds) | 0 | 22.44 ± 2.27 | 0.55 | 0.78 | 11 s |
| | 2 | 18.17 ± 2.92 | 0.45 | 0.76 | 7 s |
| | 5 | 15.64 ± 2.72 | 0.38 | 0.72 | 7 s |
| | 10 | 14.24 ± 2.45 | 0.32 | 0.66 | 9 s |
| Gaussian field (Tanish, 3 seeds) | 0 | 21.60 ± 0.88 | 0.60 | 0.75 | 40 s |
| | 2 | 16.01 ± 1.52 | 0.48 | 0.73 | 32 s |
| | 5 | 13.18 ± 1.84 | 0.38 | 0.70 | 30 s |
| | 10 | 12.65 ± 1.91 | 0.35 | 0.64 | 37 s |
| compounding | 0 | 15.92 ± 1.34 | 0.30 | 0.84 | 17 s |
| | 2 | 9.14 ± 1.80 | 0.04 | 0.81 | 17 s |
| | 5 | 8.84 ± 1.80 | 0.01 | 0.75 | 16 s |
| | 10 | 8.84 ± 1.80 | 0.01 | 0.65 | 13 s |
| compounding, Tanish's Gaussian kernel | 0 | 15.98 ± 1.33 | 0.31 | 0.86 | 75 s |
| | 2 | 9.14 ± 1.80 | 0.04 | 0.83 | 47 s |
| | 5 | 8.84 ± 1.80 | 0.01 | 0.77 | 34 s |
| | 10 | 8.84 ± 1.80 | 0.01 | 0.66 | 38 s |
| UltraGauss-100k, t = 20 min | 0 | 13.46 ± 1.44 | 0.34 | 0.84 | 20 min |
| | 2 | 9.66 ± 1.77 | 0.07 | 0.79 | 20 min |
| | 5 | 9.20 ± 1.77 | 0.02 | 0.73 | 20 min |
| | 10 | 9.12 ± 1.77 | 0.02 | 0.64 | 20 min |

What the gap shows, which the locked protocol could not:

- Of the single methods, the point methods win at every buffer, IDW ahead of nearest by at most
  0.3 dB, in seconds.
  They render every withheld plane from the closest fitted frames and never leave a hole.
- The hybrid (`recon=compounding_idwfill`, 2026-11-29: compounding wherever the kernel or the local
  hole fill touched a voxel, IDW in every other voxel) takes the top row at every buffer, 0.2 to
  0.4 dB above IDW on the block, with a 3D SSIM between IDW's and compounding's (0.91 to 0.78):
  observed voxels keep compounding's averaging, the hole takes IDW. Fit times are under a shared
  CPU; alone it is compounding plus a few seconds.
- ImplicitVol is the only one of our neural methods that bridges the block (24.7 dB at buffer 0 on
  every kidney; Tanish's learned fields, below, also bridge it but degrade faster), 3 dB behind
  IDW at buffers 0 to 5 and 3.2 dB behind at buffer 10, where its fits split into two groups
  (per kidney 14.6 to 14.7 and 18.1 to 18.6 dB). The buffer-10 row uses a reseeded fit for
  263R (`seed=1`, `outputs/gap-trusted-implicitvol-reseed/`): the seed-0 fit had underfit its
  own fitting frames (internal validation 19 dB instead of 32) and scored 6.3 dB, a convergence
  failure of that one fit, not a property of the gap.
- Compounding leaves the block as a hole wherever it is beyond the 1.5 mm kernel: a hole frame
  scores 8.8 dB, and its 3D SSIM falls from 0.84 to 0.65 as the gap widens.
- UltraGauss at t = 20 min does not extrapolate: 13.5 dB at buffer 0 (below compounding) and the
  hole floor beyond, with a 3D SSIM that tracks compounding buffer for buffer. Densification
  places Gaussians at observed pixels, so the mixture stays where the frames were. This is
  structural, not a budget effect: with the full one-hour budget at buffer 0
  (`outputs/gap-trusted-ultragauss-1h/`) 263L, 443R and 711L score 12.75, 15.78 and 11.86 dB
  against 12.81, 15.86 and 11.87 at twenty minutes.
- The 3D SSIM against the full-sweep source ranks IDW (0.94 to 0.80) above compounding
  (0.84 to 0.65) and ImplicitVol (0.81 to 0.64) at every buffer: on this protocol ImplicitVol's
  gap gain does not carry over to the whole volume.

Tanish's three learned fields and his compounding kernels ran on the same rows (2026-11-29,
`outputs/gap-trusted-<method>-seed<s>/`, seeds 0 to 2 averaged, seed-to-seed spread of the mean
at most 0.9 dB except the Fourier MLP at buffer 2, 1.5 dB), so this table matches
`docs/results_bench.md` method for method. His ranking from the simulated liver transfers to
real kidneys: the point methods lead at every gap, every learned field sits between them and the
kernel methods, and compounding collapses past its kernel whichever kernel it uses (his Gaussian
kernel is within 0.1 dB of ours, 0.02 higher in 3D SSIM). The hash grid is the best of his fields
at buffer 0 (25.7 dB, above ImplicitVol's 24.7 at 40 s instead of 36 min) but loses 7 dB by
buffer 2, where ImplicitVol loses 2.7; the Fourier MLP and the Gaussian field degrade faster
still. `compounding_idw`, parameter-identical to our compounding row, reproduced all 32 of its
pre-audit rows with zero difference on the current code.

### Figures

`scripts/recon_figures.py` renders side-by-side comparisons from finished runs without refitting
(neural methods render through their saved checkpoints, exactly as the evaluation did). The
figures contain TRUSTED-derived images, so they live under `outputs/figures/` (gitignored), never
in Git. Three views were generated for 263L on 2026-11-27:

- `planes`: one withheld frame per sweep family (the frame with most kidney pixels), source vs
  each method's rendering with absolute-error maps. Ultra-NeRF's error is speckle everywhere;
  compounding and ImplicitVol differ from the source only at frame edges.
- `volume`: orthogonal source-lattice slices through the kidney centre vs each reconstructed
  volume. Ultra-NeRF's exported volume is a compounding of its rendered fitting planes on a 1 mm
  grid, so planes 1.35 mm apart leave visible stripes; its 3D SSIM (0.32) is partly that export,
  not only the renderer. Rendering a denser plane set at export would be the fix.
- `lattice`: the paper-protocol orthogonal test plane on the fitted 0.6 mm lattice and 0.3 mm
  off it. ImplicitVol is sharp on-lattice (35.7 dB) and blotchy off-lattice (20.8 dB); the other
  two methods are unchanged by the shift. This is the memorisation finding as a picture.

```
python scripts/recon_figures.py planes --subject 263L --out outputs/figures/263L_withheld_planes.png \
    compounding=outputs/trusted-baseline-compounding-threshold \
    ultranerf=outputs/trusted-ultranerf-test implicitvol=outputs/trusted-implicitvol-test
python scripts/recon_figures.py volume  --subject 263L --out outputs/figures/263L_volume_slices.png <same runs>
python scripts/recon_figures.py lattice --subject 263L --out outputs/figures/263L_paper_protocol_lattice.png \
    compounding=outputs/paper-protocol-compounding,outputs/paper-protocol-offlattice-compounding \
    ultranerf=outputs/paper-protocol-ultranerf,outputs/paper-protocol-offlattice-ultranerf \
    implicitvol=outputs/paper-protocol-implicitvol,outputs/paper-protocol-offlattice-implicitvol
```

### What to take from this

- Rank reconstructors by what the labelled visualisation needs: 3D agreement with the source
  and post-segmentation Dice/MSSD, with withheld-plane PSNR/SSIM as diagnostics. On those two
  numbers compounding is still the reconstructor to beat on resliced real volumes: no neural
  volume improves DynUNet or MedSAM2 Dice, and compounding is 20 to 60 times cheaper.
- On withheld planes the picture depends on the sampling. Densely sampled in-sweep planes:
  UltraGauss leads compounding by about 1 dB at one hour and interpolates off the lattice;
  ImplicitVol ties compounding and memorises the lattice under the paper-style protocol.
  Orthogonal sweep withheld: ImplicitVol leads by 3 dB, the others tie or trail compounding.
  A 13.5 mm block with a growing buffer: the compounding + IDW hybrid leads at every gap with IDW
  and nearest just behind, ImplicitVol is the best neural method from buffer 2 on (the hash grid
  leads it at buffer 0), and compounding and UltraGauss leave it as a hole.
- Ultra-NeRF behaves as published and trails on every protocol; its premise (beam-direction
  dependence) has nothing to exploit in resliced data, and its striped volume export is not a
  usable 3D product.
- Every number here comes from frames resliced from a real volume: no acquisition physics,
  pose error or out-of-plane motion. UltraBones100k (`docs/datasets.md`) is where the same
  methods meet real tracked sweeps.

## Not yet in this table

- Ultra-NeRF with the paper's 0.9 SSIM + 0.1 L2 loss (ablation; adaptation uses MSE).
- Segmenters trained on the neural volumes rather than on compounded ones.
- The inter-annotator ceiling (Annotator1 vs Annotator2 vs STAPLE) for the segmentation table.
