# TRUSTED kidney results (protocol locked 2026-11-26)

Educational research prototype; see [evaluation.md](evaluation.md#fixed-protocol-for-trusted-kidney-experiments-locked-2026-11-26)
for the fixed protocol and [datasets.md](datasets.md#trusted-kidney-ultrasound-real-anatomy-resliced-acquisition)
for the data caveats. Inputs are frames **resliced** from each real 3D volume (two orthogonal linear
sweeps plus one oblique fan sweep, 0.6 mm), reconstructed by compounding on a 1 mm grid chosen from
the fitting frames only, then segmented on that grid. The first two tables come from
`sonovision-results` over `outputs/trusted-baseline-compounding-threshold` and
`outputs/trusted-medsam2-oracle-all` (run 2026-11-26 on an RTX 2070 / CPU workstation); the
`dynunet_trained` row of the second table comes from `outputs/trusted-dynunet-v1-test-lcc`
(2026-11-29). Every later section names its own runs.

**Revision 2026-11-29 (audit fixes).** Every table here was regenerated after the audit of
2026-11-29. Three settings changed (`docs/evaluation.md`, "Revision 2026-11-29"):
- DynUNet keeps its largest foreground component, as MedSAM2 and the threshold baseline already did
  (F-02; `outputs/*-dynunet*-lcc/` reruns, no refit).
- 3D scores compare methods on the **common support**: the 78.1 % of the grid the compounding
  baseline observes from the fitting frames, the same voxels for every method (F-03). Runs made
  earlier were rescored from their saved files (`scripts/rescore_common_support.py`).
- ± is the sample standard deviation over kidneys (`ddof=1`, F-07).
Reconstructions, inputs, splits and withheld frames did not change, and every rerun reproduced
its recorded withheld scores exactly. Rows marked † are development results (section "Decisions
made after seeing test-kidney results").

## Segmentation and reconstruction, all 59 kidneys (paired)

Subjects: 59 (common to all runs). Cells are mean ± sample std (ddof=1) over defined subjects (n); undefined metrics are counted, not imputed.

| run | methods | whole_organ_dice | mssd_mm | hd95_mm | withheld_psnr | withheld_ssim | reference/ssim | reference_observed/ssim | reconstruction_fit_seconds | segmentation_inference_seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| threshold | compounding + Binary threshold | 0.256 ± 0.058 (n=59) | 23.303 ± 4.143 (n=59) | 50.792 ± 4.065 (n=59) | 33.943 ± 0.847 (n=59) | 0.878 ± 0.010 (n=59) | 0.855 ± 0.032 (n=59) | 0.946 ± 0.008 (n=59) | 51.904 ± 3.489 (n=59) | 0.138 ± 0.017 (n=59) |
| medsam2_oracle | compounding + MedSAM2 (reference_oracle prompts) | 0.666 ± 0.218 (n=59) | 6.080 ± 4.235 (n=59) | 23.939 ± 14.738 (n=59) | 33.943 ± 0.847 (n=59) | 0.878 ± 0.010 (n=59) | 0.855 ± 0.032 (n=59) | 0.946 ± 0.008 (n=59) | 51.861 ± 2.733 (n=59) | 9.320 ± 0.588 (n=59) |

`reference_observed/ssim` scores the compounded volume against the source on the voxels compounding
observed, which for compounding is the common support; `reference/ssim` is the whole grid, where
the 22 % no frame touches counts as an empty volume.

## Test split only (patient-grouped, `split_seed=0`: 8 kidneys from 6 patients)

Subjects: 8 (common to all runs). Cells are mean ± sample std (ddof=1) over defined subjects (n); undefined metrics are counted, not imputed.

| run | methods | whole_organ_dice | mssd_mm | hd95_mm | withheld_psnr | reference_observed/ssim | segmentation_inference_seconds |
|---|---|---|---|---|---|---|---|
| threshold | compounding + Binary threshold | 0.251 ± 0.066 (n=8) | 23.058 ± 5.214 (n=8) | 51.461 ± 5.068 (n=8) | 34.063 ± 0.783 (n=8) | 0.945 ± 0.003 (n=8) | 0.145 ± 0.009 (n=8) |
| medsam2_oracle | compounding + MedSAM2 (reference_oracle prompts) | 0.661 ± 0.157 (n=8) | 6.366 ± 2.852 (n=8) | 25.935 ± 12.792 (n=8) | 34.063 ± 0.783 (n=8) | 0.945 ± 0.003 (n=8) | 9.121 ± 0.260 (n=8) |
| dynunet_trained † | compounding + dynunet | 0.795 ± 0.065 (n=8) | 4.580 ± 1.737 (n=8) | 23.664 ± 10.268 (n=8) | 34.063 ± 0.783 (n=8) | 0.945 ± 0.003 (n=8) | 1.577 ± 0.131 (n=8) |

The DynUNet row is `outputs/trusted-dynunet-v1-test-lcc`, the same checkpoint and volumes as the
earlier `outputs/trusted-dynunet-v1-test` with the largest-component step added; the raw argmax
scored 0.792 ± 0.065 Dice and 25.0 ± 10.6 mm HD95, so the step removes almost nothing here.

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
- **The supervised DynUNet** reaches Dice 0.80 ± 0.07 and MSSD 4.6 mm on held-out patients,
  above the prompted zero-shot MedSAM2 (0.66 ± 0.16) and with a tighter spread, at 1.6 s per
  kidney. Two more training runs with the same recipe and seeds 1 and 2 (2026-11-27,
`outputs/trusted-dynunet-v1-seed{1,2}{,-test}`) give the spread of that result:

| seed | validation Dice (best epoch) | test Dice | MSSD mm | HD95 mm |
|---|---|---|---|---|
| 0 (the row above) † | 0.81 | 0.795 ± 0.065 | 4.6 ± 1.7 | 23.7 ± 10.3 |
| 1 | 0.77 | 0.743 ± 0.090 | 5.9 ± 1.9 | 29.0 ± 8.9 |
| 2 | 0.75 | 0.783 ± 0.073 | 4.8 ± 1.4 | 24.4 ± 6.4 |
| mean ± std over seeds | | 0.774 ± 0.028 | 5.1 ± 0.7 | 25.7 ± 2.9 |

Test scores keep the largest component (`outputs/trusted-dynunet-v1-seed{1,2}-test-lcc`); validation
Dice is the training-time monitor on the raw argmax. The cited seed is the best of three, so quote
the model as Dice 0.77 ± 0.03 on held-out patients. Eight test kidneys from six patients: a first result, not a benchmark.
- **Reconstruction metrics are identical across rows** by construction (same frames, same
  compounding); they are the fidelity of the compounded volume to the source: 34 dB on withheld
  planes and 3D SSIM 0.945 to the real volume on the voxels the frames observe (0.84 over the
  whole grid, 0.85 over all 59 kidneys). Because the frames are resliced from that volume
  this measures geometry and interpolation, not acoustic fusion.

## Decisions made after seeing test-kidney results

The ranking rule (post-segmentation Dice and MSSD, with withheld-plane scores as diagnostics) and
every method budget were fixed before the test split was scored; budgets and the UltraGauss
defaults (opacity reset off, extent cap, densification threshold) were tuned on 206L, a training
kidney. Six later decisions were made after test-kidney results had been seen (audit F-04,
2026-11-29; the sixth from the nnU-Net audit of 2026-12-01). The rows they touch are marked † below; read them as development results, not as
held-out test results.

| decision | what informed it | rows marked † |
|---|---|---|
| UltraGauss volume export with the shadow integral (`volume_shadow: auto`, 2026-11-27) | 263L's 3D-vs-source score (8.5 dB plain, 23.0 dB shadowed) | every UltraGauss 3D column |
| `recon=compounding_idwfill`, compounding with IDW in unobserved voxels (2026-11-29) | the gap-protocol rows on the 8 test kidneys | its gap rows |
| 263R ImplicitVol gap fit reseeded (`seed=1`) | the seed-0 fit's 6.3 dB test score (its own fitting-frame validation, 19 dB instead of 32, confirmed the underfit) | ImplicitVol, buffer 10 |
| DynUNet seed 0 quoted as the trained segmenter | best of three seeds on test (seed 0 beats seed 1 on 8 of 8 kidneys, seed 2 on 5 of 8) | every DynUNet row; the seed table gives the three-seed mean to quote |
| 721L UltraGauss-300k refit after a session restart | not result-driven (the queue was killed) | none |
| 3D nnU-Net trained as a second segmenter (2026-11-30) | the DynUNet false-positive diagnosis on the 8 test kidneys (2026-11-29), which led to the largest-component step and to this retraining | every 3D nnU-Net row |

## Where MedSAM2 fails (worst 6 of 59)

| kidney | Dice | MSSD mm | predicted voxels |
|---|---|---|---|
| 348R | 0.008 | 23.5 | 923 |
| 250R | 0.011 | 14.5 | 61,837 |
| 348L | 0.012 | 22.5 | 1,614 |
| 398R | 0.187 | 6.9 | 37,075 |
| 314L | 0.264 | 12.8 | 443,577 |
| 738R | 0.425 | 7.5 | 96,510 |

Two of the six worst (250R, 314L) are kidneys the dataset README lists as having renal
lesions; 348L/348R collapse to near-empty masks (the propagated object dies away from the key
slice). Failures are therefore a specific mode, lesion-bearing or low-contrast kidneys under a
single box, rather than noise. These cases are the obvious targets for (a) a second box, (b)
supervised segmenters trained on the TRUSTED train split (since trained: the DynUNet rows above
and the 3D nnU-Net section below), and (c) comparing annotators.

## Reconstruction methods (2026-11-27)

Three reconstructors on the same resliced inputs: conventional compounding, the adapted
UltraNeRF-Studio field at the published size (8 x 128, 10 bands, MSE, 100k frame-steps) and the
adapted ImplicitVol field (SIREN 128, 10 bands, SSIM-5 loss, 200k frame-steps). Both neural
methods fit one model per kidney; their fit time is the method's O4 cost. Budgets come from
one-kidney convergence sweeps on 206L (`outputs/trusted-{ultranerf,implicitvol}-sweep-206L`):
Ultra-NeRF plateaus at ~26 dB from 100k steps (26.25 best at 175k of 200k); ImplicitVol is still
noisy at 100k (SSIM 0.75) and settles at ~0.87 only after 150k as its learning rate decays.

### Locked protocol, test split (8 kidneys, 10% withheld in-sweep planes)

| method | withheld PSNR (dB) | withheld SSIM | in-kidney withheld PSNR (dB) | 3D SSIM / PSNR (dB), common support | fit time |
|---|---|---|---|---|---|
| compounding | 34.06 ± 0.78 | 0.873 ± 0.007 | 36.02 ± 0.59 | 0.945 ± 0.003 / 35.40 ± 0.76 | 53 s |
| Ultra-NeRF (adapted, 100k steps) | 27.09 ± 1.35 | 0.584 ± 0.063 | 27.73 ± 1.55 | 0.318 ± 0.087 / 15.68 ± 2.23 | 19 min |
| ImplicitVol (adapted, 200k steps) | 33.76 ± 0.49 | 0.871 ± 0.020 | 35.65 ± 0.81 | 0.913 ± 0.016 / 33.20 ± 0.63 | 39 min |
| UltraGauss-100k (from paper), t = 5 min | 32.45 ± 1.13 | 0.874 ± 0.014 | not saved | 0.892 ± 0.016 / 30.66 ± 1.24 † | 5 min (2.3k-5.0k steps) |
| UltraGauss-100k, t = 20 min | 34.60 ± 0.75 | 0.897 ± 0.009 | not saved | 0.924 ± 0.009 / 31.97 ± 1.17 † | 20 min (7.4k-14.8k steps) |
| UltraGauss-100k, 1 h budget | 35.15 ± 0.67 | 0.901 ± 0.011 | 37.97 ± 0.77 | 0.933 ± 0.009 / 32.62 ± 0.86 † | 60 min (17.8k-35.6k steps) |
| UltraGauss-300k, t = 5 min | 31.82 ± 1.16 | 0.875 ± 0.016 | not saved | 0.874 ± 0.020 / 29.40 ± 1.08 † | 5 min (1.4k-2.7k steps) |
| UltraGauss-300k, t = 20 min | 34.35 ± 0.67 | 0.909 ± 0.007 | not saved | 0.921 ± 0.031 / 30.97 ± 2.33 † | 20 min (5.2k-9.6k steps) |
| UltraGauss-300k, 1 h budget | 35.44 ± 0.58 | 0.913 ± 0.009 | 38.56 ± 0.77 | 0.929 ± 0.025 / 31.27 ± 2.10 † | 60 min (13.5k-21.8k steps) |

Each kidney has 25 withheld planes: 24 lie inside the fitted sweeps and one `linear1` plane (frame
0007) is beyond them by the 95 % rule. That plane is included in every withheld mean of this table. In-kidney PSNR and the
one-hour and compounding rows come from the post-segmentation reruns (the volumes rendered from
each saved checkpoint, `outputs/postseg-<method>-dynunet-lcc`, `outputs/trusted-dynunet-v1-test-lcc`),
which reproduce the withheld scores of the original fits exactly; the 5- and 20-minute snapshot
runs saved no renders.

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
on every kidney (+0.3 to +2.9 dB). At t = 5 min it is behind compounding on all 8: the fit has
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
so that row is a lower bound for them; by 1 h the spread (0.67 dB) is the third-smallest of any
method (ImplicitVol 0.49, UltraGauss-300k 0.58). Inside the kidney the lead grows: UltraGauss scores 1.9 dB (100k) and 2.5 dB (300k) above
compounding on the organ pixels of the withheld planes, on all 8 kidneys, against 1.1 and 1.4 dB
over the whole frame; ImplicitVol is 0.4 dB behind.

**3D agreement with the source: compounding is closest on the common support.** On the voxels
the frames observe, compounding scores 0.945 SSIM / 35.4 dB (highest PSNR on all 8 kidneys,
highest SSIM on 6), then UltraGauss-100k (0.933 / 32.6 dB, shadowed export †), UltraGauss-300k
(0.929 / 31.3 dB) and ImplicitVol (0.913 / 33.2 dB). The whole-grid scores reported before
(compounding 0.842 / 20.7 dB, UltraGauss-100k 0.832 / 21.8 dB, ImplicitVol 0.844 / 27.8 dB) were
decided by the 22 % of the grid no frame touches: there ImplicitVol's smooth field extrapolates
(0.51 SSIM, 22.4 dB), compounding is empty (0.34, 14.2 dB) and UltraGauss's untouched Gaussians
keep their initial values (0.37, 15.5 dB; see the 206L section and `docs/research_methods.md`).
ImplicitVol's "best 3D SSIM" and 7 dB PSNR lead came entirely from those voxels. The plain colour
export would have scored about 9.5 dB / 0.49 over the whole grid.

N = 300k (`trusted_ultragauss_300k`, 1.7 GB peak, N grows to 333k-1.2M with two kidneys at the 4N
cap) reproduces the ordering the paper reports: behind 100k at t = 5 min (31.8 vs 32.5 dB, half the
steps per minute), level at t = 20 min, and ahead at the one-hour budget (35.44 ± 0.58 vs 35.15 ±
0.67 dB, 0.913 vs 0.901 SSIM; ahead on 5 of 8 kidneys, and above compounding on all 8). On the
common support it is level with 100k (0.929 against 0.933 SSIM); its lower whole-grid score
(0.817 against 0.832) came from more Gaussians never touched by a frame. The 721L-300k fit was restarted after a session restart killed the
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

| method | fitted planes PSNR / SSIM | orthogonal planes, on-lattice PSNR / SSIM | orthogonal, 0.3 mm off-lattice PSNR / SSIM | 3D SSIM, common support (whole grid) |
|---|---|---|---|---|
| compounding (n=3) | 35.9 / 0.905 | 35.9 / 0.907 | 35.6 / 0.904 | 0.946 (0.938) |
| Ultra-NeRF (n=3) | 28.6 / 0.659 | 28.4 / 0.651 | 28.3 / 0.648 | 0.591 (0.573) |
| ImplicitVol (n=3) | 36.9 / 0.944 | 36.9 / 0.934 | 23.7 / 0.528 | 0.381 (0.383) |
| UltraGauss-100k, t = 5 min (n=3) | 36.2 / 0.958 | 35.8 / 0.952 | not scored | 0.953 (0.936) † |
| UltraGauss-100k, t = 20 min (n=3) | 38.7 / 0.977 | 38.5 / 0.975 | 38.3 / 0.973 | 0.971 (0.956) † |
| UltraGauss-100k, 1 h (n=3) | 40.8 / 0.983 | 40.5 / 0.981 | 39.9 / 0.979 | 0.974 (0.959) † |

Here the fitted sweep observes 91.3 % of the grid, so the common-support and whole-grid columns
agree in ranking.

**Memorisation, not interpolation.** With 0.6 mm slices in every family, the orthogonal test
planes sample exactly the fitted lattice. ImplicitVol scores 35.7 dB on a fitted plane and
25.0 dB on a plane 0.3 mm away (263L); shifting the whole test sweep by half a slice
(`data=trusted_paper_protocol_offlattice`) drops it from 0.93 to 0.53 SSIM on all three kidneys,
and its 1 mm volume reaches only 0.38 SSIM against the source. Compounding and Ultra-NeRF are
indifferent to the shift. UltraGauss (run 2026-11-27, `outputs/paper-protocol-ultragauss*`, one
hour per kidney, snapshots scored from the same fit) is the only method that scores above 39 dB
and stays there off the lattice: per kidney on / off, 263L 38.97 / 39.29, 443R 42.71 / 41.74,
711L 39.69 / 38.65 dB, so the shift costs it 0.6 dB on average, and its 1 mm volume reaches
0.97 SSIM against the source on the observed voxels. On this protocol UltraGauss interpolates where ImplicitVol stored. So our on-lattice ImplicitVol (0.93) is above the published
orthogonal 0.685 and below the published seen-plane 0.960, but the published protocol cannot tell storage from reconstruction; the
off-lattice column and the 3D SSIM are the honest numbers, and they put ImplicitVol below
compounding on this data. Remaining differences from the papers: organ, SSIM implementation,
and the absent coronal family.

### UltraGauss on one kidney (206L convergence sweeps, RTX 2070)

One-kidney convergence sweeps set each method's per-subject budget before the test split is run.
Withheld-plane PSNR / SSIM are the protocol scores (`withheld_psnr`, `withheld_ssim`); wall-clock
is the fit time on one RTX 2070 with the GPU otherwise idle. The other reconstructors' 206L
numbers are listed for scale (same protocol, same kidney). 206L is the development kidney and its
3D column is the whole-grid score of the time; it was not rescored on the common support.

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
so the 22 % of voxels that no frame touches count (the baseline observes 78.1 % of the grid on every one of
the 59 kidneys). UltraGauss's column uses the shadowed export
of 2026-11-27 (`volume_shadow: auto`; the plain colour volume scored 10.2 dB / 0.54 here, see
`docs/research_methods.md`) and lands next to compounding (19.3 vs 17.7 dB, 0.816 vs 0.826 SSIM).
Its quality where the frames observe (32.7 dB on 263L on the common support, against 23.0 dB over the
whole grid) does not extend to the untouched region, where its Gaussians keep their initial values, whereas
ImplicitVol's smooth field extrapolates into it and takes this column by 8 dB. Removing the
shadow term (ablation row) costs 0.4 dB on withheld planes and gains 3 dB on the volume: resliced
frames carry no attenuation, so what the model learns as attenuation has to be undone at export.
The default stays the paper's model (shadow on); the ablation is the setting to prefer if the
3D volume is the product rather than the planes.

### Cross-sweep protocol (fit `linear0` and the fan, withhold all of `linear1`; 8 kidneys, 2026-11-28)

The locked protocol withholds 10 % of the planes of every sweep, so the fitted frames always
bracket a withheld one at 1.37 mm. `withheld_sweep_ids=[linear1]` instead withholds the whole
orthogonal linear sweep and fits on the other two families, which is the cross-sweep test of
Tanish's benchmark at the locked geometry (`outputs/trusted-crosssweep-<method>/`). Same test
kidneys, same budgets as the locked rows.

The whole-sweep score mixes two tests (audit F-11), so the table splits the 96 withheld frames of
each kidney. 58 lie **inside** the fitted sweeps (at least 95 % of the frame's field of view within
the common support, `docs/evaluation.md`) and 38 lie **beyond** every fitted
frame, at both ends of `linear1` past `linear0`'s extent. The split depends only on the fitted
geometry, so it is the same for every method and every kidney (`scripts/rescore_common_support.py`
on the saved runs).

| method | withheld PSNR, all 96 frames | inside (58 frames): PSNR / SSIM | beyond (38 frames): PSNR / SSIM | 3D SSIM, common support | fit time |
|---|---|---|---|---|---|
| compounding | 26.50 ± 1.48 | 35.56 ± 0.55 / 0.900 | 12.67 ± 3.44 / 0.250 | 0.949 | 41 s |
| UltraGauss-100k, t = 20 min | 26.22 ± 1.36 | 35.12 ± 1.41 / 0.936 | 12.63 ± 2.68 / 0.256 | 0.930 † | 20 min |
| Ultra-NeRF (adapted, 100k steps) | 22.94 ± 1.69 | 26.85 ± 1.73 / 0.591 | 16.98 ± 1.86 / 0.318 | 0.313 | 18 min |
| ImplicitVol (adapted, 200k steps) | 29.47 ± 0.96 | 35.17 ± 1.72 / 0.911 | 20.78 ± 2.13 / 0.460 | 0.928 | 38 min |

- **Inside the fitted sweeps, crossing them costs nothing and no method beats compounding.**
  Compounding scores 35.6 dB on the orthogonal frames it is fitted around, above its 34.1 dB on
  the locked protocol. ImplicitVol (35.2 dB; ahead on 4 of 8 kidneys, 4.7 dB behind on 263R) and
  UltraGauss (35.1 dB) tie or trail it on PSNR; UltraGauss leads on SSIM (0.936 against 0.900).
- **ImplicitVol's 3 dB whole-sweep lead is extrapolation.** Beyond every fitted frame,
  compounding and UltraGauss render holes (12.7 dB) and ImplicitVol continues smooth background
  texture (20.8 dB), on frames that mostly show no kidney (274 of the 304 beyond frames have an
  empty organ mask). The whole-sweep mean is
  (58 x inside + 38 x beyond) / 96, so the size of that lead is set by how far `linear1` reaches
  past `linear0`, not by the method. Read the inside rows for interpolation and treat the beyond
  rows as guessing. (The earlier reading, that the orthogonal planes cross regions the fitted
  frames touch only at 1.37 mm pitch, was wrong.)
- The audit's split (field of view in compounding's hole-filled support) gives 62 inside and 34
  beyond and the same reading: ImplicitVol 34.58 against compounding 34.65 dB inside.
- Ultra-NeRF trails compounding inside by 8.7 dB; its striped volume export is not a 3D product.
- The threshold-segmenter Dice diagnostics of the earlier version of this table stay in the run
  records.

### Segmentation on the reconstructed volumes (8 kidneys, 2026-11-27)

The ranking rule above asks what the labelled model sees. The DynUNet checkpoint (seed 0) and
MedSAM2 with the oracle box were run on the volumes rendered from each neural method's saved
test-split checkpoint (`recon.checkpoint_path`, no refit; UltraGauss with the shadowed export †).
Both segmenters keep their largest foreground component (DynUNet since the revision:
`outputs/postseg-<method>-dynunet-lcc/` and `outputs/trusted-dynunet-v1-test-lcc/`; MedSAM2
always did: `outputs/postseg-<method>-medsam2/`, compounding from the locked-protocol run).

| volume | DynUNet Dice † | DynUNet MSSD mm | DynUNet HD95 mm | MedSAM2 Dice | MedSAM2 MSSD mm |
|---|---|---|---|---|---|
| compounding | 0.795 ± 0.065 | 4.6 ± 1.7 | 23.7 ± 10.3 | 0.661 ± 0.157 | 6.4 ± 2.9 |
| ImplicitVol | 0.735 ± 0.085 | 6.6 ± 2.6 | 35.4 ± 14.9 | 0.663 ± 0.146 | 7.3 ± 3.9 |
| UltraGauss-100k, 1 h | 0.772 ± 0.072 | 5.5 ± 2.5 | 29.0 ± 15.3 | 0.613 ± 0.152 | 8.3 ± 3.9 |
| UltraGauss-300k, 1 h | 0.780 ± 0.079 | 5.2 ± 3.1 | 27.7 ± 18.2 | 0.637 ± 0.133 | 7.8 ± 3.7 |
| Ultra-NeRF | 0.473 ± 0.159 | 9.4 ± 2.5 | 35.0 ± 9.7 | 0.280 ± 0.211 | 10.6 ± 5.4 |

- **No neural volume segments better than compounding by more than 0.003 Dice.** The one cell above
  compounding is MedSAM2 on ImplicitVol (0.663 against 0.661, +0.0023), with a worse MSSD (7.3 against 6.4 mm).
  With DynUNet, per patient (6 patients, kidneys of one
  patient averaged), compounding beats ImplicitVol (Dice +0.067, HD95 11.9 mm lower) and
  UltraGauss-100k (+0.025, 5.4 mm lower) on all 6 patients, and ties UltraGauss-300k (+0.018 Dice,
  ahead on 4 of 6; the audit's paired test gives p = 0.16). A higher withheld-plane PSNR does not
  carry into the labelled model: on the post-segmentation ranking rule compounding is as good or
  better, at 1/60 of the fit time.
- **Before the revision DynUNet's argmax went unprocessed** (Dice 0.792 / 0.707 / 0.731 / 0.728 /
  0.419, HD95 25.0 / 48.3 / 55.8 / 58.1 / 45.1 mm in the table's order; `outputs/postseg-<method>-dynunet/`),
  so the comparison measured stray islands as much as reconstructions. On compounding the step
  changes almost nothing: there the errors are leaks attached to the kidney, not islands. On the
  neural volumes DynUNet makes two to three times as many components; the step raises their Dice by
  0.03 to 0.05 and cuts their HD95 by a quarter to a half (UltraGauss by about half, ImplicitVol and
  Ultra-NeRF by about a quarter).
- DynUNet was trained on compounded volumes, so part of what remains is domain shift; MedSAM2,
  which saw none of them, treats ImplicitVol and compounding alike and loses 2 to 5 Dice points on
  UltraGauss. Training the segmenter on the volumes it will be used on is the open follow-up.
- Ultra-NeRF's striped export is unusable for either segmenter.

### 3D nnU-Net on these volumes (8 kidneys, 2026-11-30 and 2026-12-02)

The official nnU-Net v2 model (`seg=nnunet`, one model, one unseeded training run) was scored on the
five volumes above with the same threshold (0.5) and largest-component step. Three rows were scored
on 2026-11-30; the Ultra-NeRF row was started then and finished on 2026-12-01 (five of its kidneys,
00:00 to 00:07 UTC). The UltraGauss-300k row was added on 2026-12-02 with the same model and settings,
from the saved 300k fits that the DynUNet row used (`outputs/postseg-ultragauss300k-nnunet3d-lcc`).
Mean ± SD over the 8 test kidneys (their spread, not an uncertainty of the mean). The difference is
the mean over the 8 kidneys, with the 95 % interval of a paired bootstrap that resamples the 6
patients (all 6^6 resamples; values from the audit's erratum, and the UltraGauss-300k row computed
the same way):

| volume | nnU-Net Dice † | DynUNet Dice † | difference [95 % interval] † | nnU-Net MSSD mm † | nnU-Net HD95 mm † |
|---|---|---|---|---|---|
| compounding | 0.920 ± 0.030 | 0.795 ± 0.065 | +0.124 [0.095, 0.154] | 1.4 ± 0.5 | 4.3 ± 1.6 |
| ImplicitVol | 0.917 ± 0.032 | 0.735 ± 0.085 | +0.182 [0.152, 0.231] | 1.5 ± 0.5 | 4.5 ± 1.7 |
| UltraGauss-100k, 1 h | 0.918 ± 0.030 | 0.772 ± 0.072 | +0.146 [0.114, 0.182] | 1.5 ± 0.5 | 4.4 ± 1.6 |
| UltraGauss-300k, 1 h | 0.921 ± 0.029 | 0.780 ± 0.079 | +0.141 [0.097, 0.177] | 1.4 ± 0.4 | 4.4 ± 1.7 |
| Ultra-NeRF | 0.879 ± 0.066 | 0.473 ± 0.159 | +0.407 [0.312, 0.505] | 2.2 ± 1.4 | 7.0 ± 4.9 |

- † Development results, like every DynUNet row. The test kidneys had been looked at before this
  model was trained: the DynUNet false-positive diagnosis of 2026-11-29 led to the largest-component
  step and to this retraining. The DynUNet row is also the best of its three seeds (mean of the
  three on compounding: 0.774).
- The nnU-Net is higher for all 6 patients in every row. Weighted by patient, the difference on
  compounding is +0.133 (95 % t-interval on the 6 patient means: 0.096 to 0.170).
- This compares two training recipes, not two architectures: the nnU-Net also trained on the source
  volumes, with a larger network and patch and about six times the training steps
  ([nnunet.md](nnunet.md#trusted-kidney-result-fixed-split-2026-11-30), limit 4, lists every
  difference).
- **The rows do not rank the reconstruction methods.** Both segmenters were trained on compounded
  volumes (the nnU-Net also on source volumes) and on no neural volume, so each row measures how a
  compounding-trained model transfers to that reconstruction. This favours compounding by an unknown
  amount. Within that limit, the nnU-Net scores 0.917 to 0.921 on compounding, ImplicitVol and both
  UltraGauss volumes; on UltraGauss-300k it differs from compounding by +0.002 on average (-0.004 to
  +0.007 per kidney).
- **A segmenter that saw no reconstruction gives the same picture.** A 3D nnU-Net trained on the
  source volumes only (Dataset509; same recipe, one seed, also a development result) scores 0.899 on
  compounding, 0.895 on ImplicitVol, 0.899 on UltraGauss-100k, 0.900 on UltraGauss-300k and 0.825 on
  Ultra-NeRF. ImplicitVol and both UltraGauss volumes are within 0.005 of compounding on average
  (UltraGauss-300k +0.001), with patient-clustered intervals that include zero; Ultra-NeRF is lower
  on 8 of 8 kidneys (-0.074 [-0.115, -0.030], p = 0.031). So under neither nnU-Net does a neural
  volume score measurably above compounding. This shows the near-tie does not depend on training on
  compounded volumes; it does not remove the caveat, since compounding is also the reconstruction
  closest to the source volumes. The source-only model is about 2 points below the model of the
  table on every reconstruction (5 on Ultra-NeRF): the intervals exclude zero, but the patient-level
  p is 0.062 to 0.094 on four of the five rows (Ultra-NeRF 0.031), so whether this counts as shown
  depends on the open claim rule, and its cause is not isolated. On the source volumes the two score
  0.908 and 0.913. Table, intervals and limits:
  [nnunet.md](nnunet.md#source-only-segmenter-dataset509-2026-12-02).
- The figure to expect on unseen TRUSTED kidneys is about 0.90: the mean over all 17 held-out
  kidneys (validation and test, 12 patients) is 0.904, with a 95 % patient-clustered bootstrap
  interval of 0.865 to 0.931 (weighted by patient: 0.907, t-interval 0.875 to 0.939). The test set
  has no kidney with a lesion.
- The sweeps are resliced from the labelled volumes and placed around the expert mask. A predictor
  that ignores the image and pastes the mean training mask at that position scores 0.58 on these
  kidneys, so the Dice values in this table start from that floor, not from 0. Nothing here was
  measured on freehand ultrasound.
- It is not comparable with the TRUSTED paper's 0.807 (5-fold cross-validation, its own pipeline);
  the gap is not explained and the 5-fold protocol has not been run (deferred, see nnunet.md).
- The run description and all limits are in [nnunet.md](nnunet.md#trusted-kidney-result-fixed-split-2026-11-30).

### Coverage-gap protocol on TRUSTED (`gap_trusted`; 8 kidneys, buffers 0 / 2 / 5 / 10, 2026-11-28)

Tanish's protocol, ported with his benchmark (`docs/results_bench.md`): withhold a contiguous
block of 10 frames in the middle of `linear0` (13.7 mm), drop `buffer` more frames on each side,
fit on the rest of that sweep only, and score the block. The block's pixels are then on average
4.1 / 6.8 / 11.0 / 17.8 mm from the nearest fitted frame. Point methods on CPU, neural methods at their
cited budgets (UltraGauss t = 20 min, ImplicitVol 200k steps), `outputs/gap-trusted-<method>/
buffer<b>/<kidney>/`. `label-transfer Dice` (nearest fitted frame's label carried to the block)
and the nearest-frame distance depend on the split only and are identical across methods:
0.94 / 0.91 / 0.86 / 0.77 at the four buffers.

| method | buffer | withheld PSNR (dB) | withheld SSIM | 3D SSIM, common support | 3D SSIM, unobserved voxels | fit time |
|---|---|---|---|---|---|---|
| compounding + IDW backfill (`compounding_idwfill`) † | 0 | 27.94 ± 0.65 | 0.67 | 0.95 | 0.59 | 64 s |
| | 2 | 25.35 ± 0.75 | 0.56 | 0.95 | 0.51 | 42 s |
| | 5 | 23.35 ± 0.92 | 0.48 | 0.95 | 0.45 | 38 s |
| | 10 | 20.38 ± 1.62 | 0.42 | 0.95 | 0.38 | 38 s |
| IDW (k = 4) | 0 | 27.78 ± 0.63 | 0.66 | 0.98 | 0.59 | 1.5 s |
| | 2 | 24.94 ± 0.72 | 0.54 | 0.98 | 0.51 | 1.7 s |
| | 5 | 23.01 ± 0.90 | 0.46 | 0.98 | 0.45 | 2.5 s |
| | 10 | 20.14 ± 1.60 | 0.40 | 0.98 | 0.38 | 5.0 s |
| nearest (k = 1) | 0 | 27.50 ± 0.59 | 0.64 | 0.96 | 0.56 | 1.2 s |
| | 2 | 24.67 ± 0.69 | 0.51 | 0.96 | 0.48 | 1.4 s |
| | 5 | 22.81 ± 0.89 | 0.43 | 0.96 | 0.43 | 2.2 s |
| | 10 | 20.02 ± 1.58 | 0.37 | 0.96 | 0.36 | 4.8 s |
| ImplicitVol (200k steps) | 0 | 24.74 ± 0.71 | 0.53 | 0.86 | 0.43 | 36 min |
| | 2 | 22.01 ± 1.26 | 0.42 | 0.86 | 0.36 | 36 min |
| | 5 | 19.76 ± 2.07 | 0.36 | 0.85 | 0.28 | 36 min |
| | 10 † | 16.94 ± 1.91 | 0.33 | 0.85 | 0.25 | 36 min |
| hash grid (Tanish, 3 seeds) | 0 | 25.66 ± 0.40 | 0.54 | 0.97 | 0.47 | 41 s |
| | 2 | 18.92 ± 1.81 | 0.37 | 0.97 | 0.26 | 32 s |
| | 5 | 18.27 ± 1.88 | 0.34 | 0.97 | 0.28 | 30 s |
| | 10 | 16.10 ± 2.37 | 0.28 | 0.97 | 0.21 | 34 s |
| Fourier MLP (Tanish, 3 seeds) | 0 | 22.44 ± 2.25 | 0.55 | 0.82 | 0.44 | 11 s |
| | 2 | 18.17 ± 2.94 | 0.45 | 0.83 | 0.36 | 7 s |
| | 5 | 15.64 ± 2.86 | 0.38 | 0.83 | 0.30 | 7 s |
| | 10 | 14.24 ± 2.59 | 0.32 | 0.84 | 0.25 | 9 s |
| Gaussian field (Tanish, 3 seeds) | 0 | 21.60 ± 0.91 | 0.60 | 0.81 | 0.42 | 40 s |
| | 2 | 16.01 ± 1.63 | 0.48 | 0.81 | 0.30 | 32 s |
| | 5 | 13.18 ± 1.96 | 0.38 | 0.82 | 0.27 | 30 s |
| | 10 | 12.65 ± 2.03 | 0.35 | 0.83 | 0.25 | 37 s |
| compounding | 0 | 15.92 ± 1.43 | 0.30 | 0.95 | 0.02 | 17 s |
| | 2 | 9.14 ± 1.92 | 0.04 | 0.95 | 0.02 | 17 s |
| | 5 | 8.84 ± 1.93 | 0.01 | 0.95 | 0.01 | 16 s |
| | 10 | 8.84 ± 1.93 | 0.01 | 0.95 | 0.01 | 13 s |
| compounding, Tanish's Gaussian kernel | 0 | 15.98 ± 1.43 | 0.31 | 0.97 | 0.02 | 75 s |
| | 2 | 9.14 ± 1.92 | 0.04 | 0.97 | 0.02 | 47 s |
| | 5 | 8.84 ± 1.93 | 0.01 | 0.97 | 0.01 | 34 s |
| | 10 | 8.84 ± 1.93 | 0.01 | 0.97 | 0.01 | 38 s |
| UltraGauss-100k, t = 20 min | 0 | 13.46 ± 1.54 | 0.34 | 0.95 † | 0.09 | 20 min |
| | 2 | 9.66 ± 1.89 | 0.07 | 0.95 | 0.03 | 20 min |
| | 5 | 9.20 ± 1.90 | 0.02 | 0.95 | 0.02 | 20 min |
| | 10 | 9.12 ± 1.90 | 0.02 | 0.95 | 0.02 | 20 min |

± is the sample standard deviation over the 8 kidneys; for Tanish's fields each kidney's value is
first averaged over the three seeds. The common support is the footprint of the fitting frames
(83 / 80 / 75 / 65 % of the grid at buffers 0 / 2 / 5 / 10); the unobserved voxels hold the
block and the rest of the source volume. 3D scores come from `scripts/rescore_common_support.py`
on the saved runs.

What the gap shows, which the locked protocol could not:

- Of the single methods, the point methods win at every buffer, IDW ahead of nearest by at most
  0.3 dB, in seconds.
  They render every withheld plane from the closest fitted frames and never leave a hole.
- The hybrid (`recon=compounding_idwfill`, 2026-11-29: compounding wherever the kernel or the local
  hole fill touched a voxel, IDW in every other voxel) takes the top row at every buffer, 0.2 to
  0.4 dB above IDW on the block. In 3D it is compounding on the observed voxels (0.95) and IDW in
  the rest (0.59 to 0.38). It was designed after the test-kidney gap rows had been seen (†). Fit times are under a shared
  CPU; alone it is compounding plus a few seconds.
- ImplicitVol is the only one of our neural methods that bridges the block (24.7 dB at buffer 0 on
  every kidney; Tanish's learned fields, below, also bridge it but degrade faster), 2.9 to 3.3 dB behind
  IDW at every buffer. At buffer 10 its fits split into two groups
  (per kidney 14.6 to 14.7 and 18.1 to 18.6 dB). The buffer-10 row uses a reseeded fit for
  263R (`seed=1`, `outputs/gap-trusted-implicitvol-reseed/`, †): the seed-0 fit had underfit its
  own fitting frames (internal validation 19 dB instead of 32) and scored 6.3 dB. The reseed was
  triggered by that test score, so the row is a development result.
- Compounding leaves the block as a hole wherever it is beyond the 1.5 mm kernel: a hole frame
  scores 8.8 dB and its unobserved voxels score 0.02 SSIM, while the voxels it observes stay at
  0.95 (the whole-grid score falls from 0.84 to 0.65 only because the hole grows).
- UltraGauss at t = 20 min does not extrapolate: 13.5 dB at buffer 0 (below compounding) and the
  hole floor beyond, with a 3D SSIM that tracks compounding buffer for buffer. Densification
  places Gaussians at observed pixels, so the mixture stays where the frames were. This is
  structural, not a budget effect: with the full one-hour budget at buffer 0
  (`outputs/gap-trusted-ultragauss-1h/`) 263L, 443R and 711L score 12.75, 15.78 and 11.86 dB
  against 12.81, 15.86 and 11.87 at twenty minutes.
- In 3D the two regions rank differently. On the common support IDW (0.98) and the hash grid
  (0.97) agree with the source best, compounding, the hybrid and UltraGauss sit at 0.95, and
  ImplicitVol (0.85 to 0.86), the Fourier MLP and the Gaussian field (0.81 to 0.84) blur what the
  frames saw. In the unobserved voxels IDW and the hybrid lead (0.59 to 0.38), ahead of every
  learned field (ImplicitVol 0.43 to 0.25); compounding and UltraGauss leave them empty. On this
  protocol ImplicitVol's gap gain does not carry over to the volume.

Tanish's three learned fields and his compounding kernels ran on the same rows (2026-11-29,
`outputs/gap-trusted-<method>-seed<s>/`, seeds 0 to 2 averaged, seed-to-seed spread of the mean
at most 0.9 dB except the Fourier MLP at buffer 2, 1.5 dB), so this table matches
`docs/results_bench.md` method for method. His ranking from the simulated liver transfers to
real kidneys: the point methods lead at every gap, every learned field sits between them and the
kernel methods, and compounding collapses past its kernel whichever kernel it uses (his Gaussian
kernel is within 0.1 dB of ours, 0.02 higher in 3D SSIM on the common support). The hash grid is the best of his fields
at buffer 0 (25.7 dB, above ImplicitVol's 24.7 at 40 s instead of 36 min) but loses 7 dB by
buffer 2, where ImplicitVol loses 2.7; the Fourier MLP and the Gaussian field degrade faster
still. `compounding_idw`, parameter-identical to our compounding row, reproduced all 32 of its
pre-audit rows with zero difference on the current code.

### Figures

`scripts/recon_figures.py` renders side-by-side comparisons from finished runs without refitting
(neural methods render through their saved checkpoints, exactly as the evaluation did). The
figures contain TRUSTED-derived images, so they live under `outputs/figures/` (gitignored), never
in Git. Three views were generated for 263L on 2026-11-27 and regenerated with the current code on
2026-11-29 (audit F-09): all three are byte-identical to the originals, because the 263L
checkpoints were present and the pre-fix fallback to the saved volume never triggered (the
originals are kept in `outputs/figures/pre-fix-2026-11-27/`). The reconstruction-accuracy figure
was regenerated the same day with the corrected caption and reference line
(`outputs/figures/reconstruction_accuracy_test_split.png`).

- `planes`: one withheld frame per sweep family (the frame with most kidney pixels), source vs
  each method's rendering with absolute-error maps. Ultra-NeRF's error is speckle everywhere;
  compounding and ImplicitVol differ from the source only at frame edges.
- `volume`: orthogonal source-lattice slices through the kidney centre vs each reconstructed
  volume. Ultra-NeRF's exported volume is a compounding of its rendered fitting planes on a 1 mm
  grid, so planes 1.37 mm apart leave visible stripes; its 3D SSIM (0.32) is partly that export,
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
  numbers compounding is still the reconstructor to beat on resliced real volumes: on the common
  support it is closest to the source (0.945 SSIM against 0.91 to 0.93), and with the same
  post-processing for every segmenter no neural volume improves DynUNet or MedSAM2 Dice by more
  than 0.003 (UltraGauss-300k ties it). Compounding is 20 to 60 times cheaper. The 3D nnU-Net (development
  rows, †) scores within 0.005 Dice across compounding, ImplicitVol and both UltraGauss volumes;
  the DynUNet and nnU-Net rows carry the training-domain caveat of the nnU-Net section. A
  source-only nnU-Net, which saw no reconstruction in training, gives the same picture (one seed,
  development result).
- On withheld planes the picture depends on the sampling. Densely sampled in-sweep planes:
  UltraGauss leads compounding by about 1 dB at one hour and interpolates off the lattice;
  ImplicitVol ties compounding and memorises the lattice under the paper-style protocol.
  UltraGauss renders unseen planes inside a sweep best (+1.1 to 1.4 dB, +1.9 to 2.5 dB inside the
  kidney). Orthogonal sweep withheld: inside the fitted sweeps no method beats compounding;
  ImplicitVol's 3 dB whole-sweep lead is extrapolation beyond them.
  A 13.7 mm block with a growing buffer: the compounding + IDW hybrid leads at every gap with IDW
  and nearest just behind, ImplicitVol is the best neural method from buffer 2 on (the hash grid
  leads it at buffer 0), and compounding and UltraGauss leave it as a hole.
- Ultra-NeRF behaves as published and trails on every protocol; its premise (beam-direction
  dependence) has nothing to exploit in resliced data, and its striped volume export is not a
  usable 3D product.
- Every number here comes from frames resliced from a real volume: no acquisition physics,
  pose error or out-of-plane motion. UltraBones100k (`docs/datasets.md`) is where the same
  methods meet real tracked sweeps.

## Frames route (2D segment, then compound): locked test (8 kidneys, 2026-12-01)

The frames route (`docs/evaluation.md`, "Frames route") labels each fitting frame with a 2D model and
compounds the per-frame foreground probabilities into a label volume on the run grid. Two 2D models
were candidates, the official nnU-Net v2 `2d` configuration and a ResNet-34 U-Net; a SAM 2 U-Net was
gated out by the selection rules and not trained. They were compared on the 9 validation kidneys
only, and the nnU-Net 2D was locked before any test kidney was scored (`docs/training.md`, "Choosing
a checkpoint and a model"). It was then scored once on the 8 test kidneys with compounding
(`outputs/frames-compounding-nnunet2d-test`).

On the 8 TRUSTED test kidneys (6 patients), the frames route with a 2D nnU-Net (threshold 0.5,
largest component kept) had a mean Dice of 0.781, against 0.920 for a 3D nnU-Net applied to the
compounded volume: a paired difference of -0.139 (95% patient-clustered bootstrap interval -0.229
to -0.094; kidney-level -0.212 to -0.093). In this setting, segmenting frames in 2D
and compounding the probabilities was worse than segmenting the reconstructed volume with a 3D
nnU-Net.

TRUSTED frames are exact reslices of each 3D volume, and the sweeps are placed on the expert mask's
bounding box, so these results may not transfer to real freehand sweeps. The 2D nnU-Net used a
memory-capped plan (batch 101) on an 8 GB GPU; the 3D nnU-Net did not. The model was selected on the
9 validation kidneys and evaluated once on the test kidneys.

The two nnU-Nets did not have equal training effort, so the comparison is between two routes as
they were built, not between 2D and 3D segmentation alone. The 3D nnU-Net trained on the
reconstructed volumes and on the source volumes of the training kidneys, with nnU-Net's default
mirroring on all three axes; the 2D nnU-Net trained on the sweep frames, with lateral mirroring
only. Further limits on what the numbers support:

- Each nnU-Net is one fold of the fixed split and one training run, so there is no seed variance
  for either.
- The reference is the consensus of two annotators, who agree with each other at Dice 0.947
  on the 8 test kidneys ([nnunet.md](nnunet.md), limit 3). That is the band to read 0.781 and 0.920 against.
- According to the team's V&V audit, none of the 8 test kidneys has a lesion (two of the 9
  validation kidneys do), so the test result says nothing about kidneys with lesions.

The 3D nnU-Net result and its own caveats are in
[nnunet.md](nnunet.md#trusted-kidney-result-fixed-split-2026-11-30) ("TRUSTED kidney result").

Mean over the 8 test kidneys, threshold 0.5, largest component kept, compounded volume:

| segmenter | Dice | MSSD mm | HD95 mm | FP ml | FN ml | FP beyond 10 mm | labelling time per kidney |
|---|---|---|---|---|---|---|---|
| 2D nnU-Net, frames route | 0.781 | 4.22 | 18.8 | 38.2 | 35.0 | 27% | 11.4 s model + 45.3 s fusion |
| 3D nnU-Net | 0.920 | 1.45 | 4.3 | 9.4 | 17.1 | 0% | 2.8 s |
| 3D DynUNet | 0.795 | 4.58 | 23.7 | 42.9 | 30.8 | 36% | 1.6 s |

- **Comparator rows.** The 3D nnU-Net row is a development result (†, as in its own section: the
  test kidneys had been looked at before that model was trained). The 3D DynUNet row is seed 0, the
  best of its three seeds on these kidneys; the three-seed mean is 0.774, below the 2D route's 0.781
  (seed table above). Its Dice, MSSD, HD95 and time come from `outputs/trusted-dynunet-v1-test-lcc`;
  its FP, FN and 10 mm share come from `outputs/trusted-dynunet-v1-test-prob`, a rerun of the same
  checkpoint that saved probabilities and scores the same Dice.

- **Statistics, 2D nnU-Net against 3D nnU-Net.** The patient-clustered bootstrap resamples the 6
  patients and keeps both kidneys of a patient together (10,000 resamples, seed 0, percentile
  interval); the kidney-level bootstrap is the plan's original method. The exact sign-flip test over
  the 6 patients gives p = 0.031, the smallest value 6 patients can give. The 2D route is lower on
  all 8 kidneys and all 6 patients. The patient-weighted mean difference is -0.152; it differs from
  the kidney-weighted -0.139 because the largest loss (443R, 0.530 against 0.911) belongs to a
  one-kidney patient. Six patients give only 462 distinct resamples, so the clustered interval is
  coarse. No kidney is excluded.
- **Against the existing 3D DynUNet.** On the 8 TRUSTED test kidneys (6 patients), the frames route
  with a 2D nnU-Net (threshold 0.5, largest component kept) had a mean Dice of 0.781, against 0.795
  for the existing 3D DynUNet with the largest component kept, applied to the compounded volume: a
  paired difference of -0.015 (95% patient-clustered bootstrap interval -0.097 to +0.050;
  kidney-level -0.087 to +0.042). The test set does not show a difference between the two routes.
  With 6 patients the interval is wide, and this result is not evidence that the routes are
  equivalent. The two models differ in training effort as well as route, so this is a comparison
  with the existing baseline, not a test of the route. Sign-flip p = 0.84 over 6 patients.

  TRUSTED frames are exact reslices of each 3D volume, and the sweeps are placed on the expert
  mask's bounding box, so these results may not transfer to real freehand sweeps. The 2D nnU-Net
  used a memory-capped plan (batch 101) on an 8 GB GPU; the 3D nnU-Net did not. The model was
  selected on the 9 validation kidneys and evaluated once on the test kidneys.
- **Labelling time** is the segmenter's time on an already reconstructed case: 11.4 s of 2D nnU-Net
  inference on the 215 fitting frames plus 45.3 s to compound the probabilities, against model
  inference on the volume for the 3D models.
- **Secondary, descriptive:** with a threshold tuned on the 9 validation kidneys (threshold 0.40),
  the 2D route's mean test Dice was 0.780 (paired difference against the 3D nnU-Net at its own
  validation-tuned threshold: -0.143, interval -0.222 to -0.101). Without the largest-component step
  at threshold 0.5, it was 0.768 (difference -0.152, interval -0.242 to -0.104).
- **Secondary, descriptive:** with a threshold tuned on the 9 validation kidneys (threshold 0.40),
  the 2D route's mean test Dice was 0.780 (paired difference against the 3D DynUNet at its own
  validation-tuned threshold: -0.013, interval -0.082 to +0.051). Without the largest-component step
  at threshold 0.5, it was 0.768 (difference -0.024, interval -0.102 to +0.044). All three
  thresholds were tuned on validation kidneys only. The 2D threshold (0.40) was written at 05:00 UTC
  on 2026-12-01, after the 2D test run had finished (04:20 UTC); by the session record no test score
  had been read by then, which file times cannot show. The 3D nnU-Net's 0.20 and the 3D DynUNet's
  0.45 were tuned after those models had already been scored on the test kidneys at 0.5 (threshold
  files of 2026-12-01 00:18 UTC and 2026-11-30 08:51 UTC, against test runs of 2026-11-30 13:53 UTC
  and 2026-11-29 21:31 UTC). Both were fixed before the 2D test. The 3D nnU-Net's 0.20 is the lower
  edge of its grid (0.20 to 0.80); the 2D and DynUNet thresholds were tuned on 0.05 to 0.80. The
  headline rows use threshold 0.5 and do not depend on any tuned threshold. The intervals are
  patient-clustered.
- **Order of events.** The test run was launched before the validation re-check that was meant to
  precede it. This was a deviation from the pre-specified order, in which the validation re-check
  comes before any test kidney is scored; the re-check passed (0.822399 vs 0.822394) and no score
  was read before it. It was also launched about two minutes before the analysis definitions were
  written down (04:02 against 04:04 UTC); the run folder held no result at that time and no score
  had been read.
- **Validation only, descriptive** (9 kidneys, 6 patients). The locked 2D nnU-Net scores 0.822
  there, against 0.889 for the 3D nnU-Net. The ResNet-34 U-Net scored 0.836 with the seed used for
  selection; both lie within the pre-set tie band (0.065), so the selection rule chose the nnU-Net
  2D. Two further ResNet-34 seeds, run after the choice was locked and not used for selection, score
  0.844 and 0.839 (mean of the three 0.839, sample SD 0.004). Hard-mask fusion (per-frame masks
  compounded, not probabilities): slightly worse, by 0.002 Dice (patient-clustered interval -0.0026
  to -0.0007). Test-time mirroring off: slightly lower, by 0.005; the evidence is weak
  (patient-clustered interval -0.0091 to -0.00003, kidney-level -0.0129 to +0.0013, sign-flip p =
  0.22 over 6 patients), and it cuts 2D model inference to 6.4 s per kidney, from 9.4 s in the
  mirrored run made in the same session (two earlier mirrored runs measured 10.8 s and 11.1 s;
  means over the 9 validation kidneys). Whether "slightly lower" may be claimed depends on the
  rule for claiming a difference, which was an open decision on 2026-12-02 (the rule is the
  `scripts/paired_bootstrap.py` entry of `docs/evaluation.md`, "Frames route: 2D segmentation fused
  into 3D"): the patient-clustered interval excludes zero, the kidney-level interval and the
  patient-level test do not. Run-to-run noise of the same model is up to 0.00004 Dice per kidney.
- **Wording changed after the test.** The sentence written down before the test called the
  comparator "an equal-effort 3D nnU-Net". The two models were not trained with equal effort (see
  above), so "equal-effort" was removed on 2026-12-02. No number changed.
- **The frames route stops here.** No further 2D models, test runs, 2.5D input, freehand check or
  other reconstruction methods are planned for it.

Intervals come from `scripts/paired_bootstrap.py --groups <splits.json> --sign-flip`
(`docs/evaluation.md`); the records are `outputs/frame-route-comparison/paired_test_locked.json`,
`paired_test_locked_secondary.json` and `paired_val_ablations.json`. In those files only the entries
marked `(clustered)` carry patient-level p-values; the sign-flip p of the other entries treats the
kidneys as independent and is not quoted in any doc.

## Not yet in this table

- Ultra-NeRF with the paper's 0.9 SSIM + 0.1 L2 loss (ablation; adaptation uses MSE).
- Segmenters trained on the neural volumes rather than on compounded ones. Apart from single
  development fits, the neural methods were fitted on the 8 test kidneys only, so this needs fits of
  the 42 training and 9 validation kidneys first.
- **Pending on 2026-12-02, no result yet** ([nnunet.md](nnunet.md#pending-as-of-2026-12-02-no-result-yet)):
  the source-data ablation (Dataset503: reconstructions only against reconstructions plus source
  volumes). Its compounding rows are scored but not quoted until an independent check of the
  scoring is done.
- Five-fold cross-validation on TRUSTED: deferred.
- The inter-annotator ceiling (Annotator1 vs Annotator2 vs STAPLE) for the segmentation table,
  run through the package (the audit measured Annotator 1 against Annotator 2 at Dice 0.947,
  HD95 2.9 mm).
