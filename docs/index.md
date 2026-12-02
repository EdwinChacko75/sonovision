# Index: results, metrics and docs

Written 2026-12-02. This page is the entry point for a teammate: where each result is, what its
headline number is, how each metric is defined, what every doc is for, and where the evidence is
stored. It adds nothing new. Every number here is copied from the doc linked beside it; if the two
ever differ, the linked doc is right. Work that has no result yet is listed in section 6 and is not
quoted anywhere on this page.

Read first, depending on what you need:

- Writing the report or slides: [report_outline.md](report_outline.md) (what each section may say).
- A number and its protocol: section 2 below, then the linked table.
- What a metric means: section 3.
- What is still open: [implementation_plan.md](implementation_plan.md).

Three limits apply to every kidney number on this page: the TRUSTED sweeps are **resliced** from the
labelled volumes, not freehand; the 8 test kidneys come from 6 patients and were inspected during
development; and each nnU-Net is one training run.

## 1. Experiments at a glance

| Question | Data | Answer in one line | Full write-up |
|---|---|---|---|
| Which reconstruction method is best? | TRUSTED, 8 test kidneys | No method wins on every metric; compounding is the cheapest by 20 to 60 times | [results_trusted.md](results_trusted.md#reconstruction-methods-2026-11-27) |
| How well can the reconstructed volume be segmented? | TRUSTED, 8 test kidneys | 3D nnU-Net 0.920 Dice against DynUNet 0.795 (development results) | [nnunet.md](nnunet.md#trusted-kidney-result-fixed-split-2026-11-30) |
| Does segmenting frames in 2D and fusing work better? | TRUSTED, 8 test kidneys | No: 0.781 against 0.920 for the 3D nnU-Net; the route was stopped | [results_trusted.md](results_trusted.md#frames-route-2d-segment-then-compound-locked-test-8-kidneys-2026-12-01) |
| Does it work on real freehand sweeps? | UltraBones100k, 9 records of one specimen | Bone: nnU-Net 0.795 against DynUNet 0.527; no kidney number exists on freehand data | [nnunet.md](nnunet.md#result-one-run-2026-12-01) |
| How far are resliced sweeps from real ones? | TRUSTED and UltraBones100k | Real frames score about 7 dB lower than resliced frames of the same tissue | [realism.md](realism.md#same-anatomy-ultrabones-against-its-own-resliced-twin) |
| Did an audit confirm the nnU-Net result? | TRUSTED | Numbers reproduced and no bug found; one part of the leakage check could not be verified; six limits stated; the report carries a dated erratum | [nnunet.md](nnunet.md#trusted-kidney-result-fixed-split-2026-11-30), audit report (section 5) |

## 2. Headline metrics

Dice is whole-organ Dice; MSSD and HD95 are in millimetres; ± is the sample standard deviation over
kidneys or records (their spread, not an uncertainty of the mean). Intervals in square brackets are
95 % intervals of a paired bootstrap that resamples patients; p is the exact sign-flip test over the
6 patients, whose smallest possible value is 0.031.

### 2.1 Segmentation on TRUSTED (8 test kidneys, compounded volume)

The three trained models are scored at threshold 0.5 with the largest component kept. The threshold
baseline uses an Otsu threshold with the largest component; MedSAM2 is prompted with a box.

| Segmenter | Dice | MSSD | HD95 | Notes | Table |
|---|---|---|---|---|---|
| Binary threshold | 0.251 ± 0.066 | 23.1 | 51.5 | baseline | [test split](results_trusted.md#test-split-only-patient-grouped-split_seed0-8-kidneys-from-6-patients) |
| MedSAM2, oracle box prompts | 0.661 ± 0.157 | 6.4 | 25.9 | the box comes from the reference mask | [test split](results_trusted.md#test-split-only-patient-grouped-split_seed0-8-kidneys-from-6-patients) |
| 3D DynUNet | 0.795 ± 0.065 | 4.6 | 23.7 | seed 0, the best of three seeds; three-seed mean 0.774 | [seed table](results_trusted.md#reading-the-numbers) |
| 3D nnU-Net | 0.920 ± 0.030 | 1.4 | 4.3 | development result; one unseeded run | [nnunet.md](nnunet.md#trusted-kidney-result-fixed-split-2026-11-30) |
| 2D nnU-Net, frames route | 0.781 | 4.22 | 18.8 | model chosen on validation, scored once | [frames route](results_trusted.md#frames-route-2d-segment-then-compound-locked-test-8-kidneys-2026-12-01) |

| Comparison (test kidneys) | Difference in Dice | p | Reading |
|---|---|---|---|
| 3D nnU-Net minus DynUNet | +0.124 [0.095, 0.154] | 0.031 | nnU-Net higher for 6 of 6 patients; two training recipes, not two architectures |
| 2D frames route minus 3D nnU-Net | -0.139 [-0.229, -0.094] | 0.031 | frames route lower on all 8 kidneys; the two models did not have equal training effort |
| 2D frames route minus DynUNet | -0.015 [-0.097, +0.050] | 0.84 | no difference shown; not evidence of equivalence |

Sources: the first row is from [nnunet.md](nnunet.md#trusted-kidney-result-fixed-split-2026-11-30), the other two from the
[frames-route section](results_trusted.md#frames-route-2d-segment-then-compound-locked-test-8-kidneys-2026-12-01).

Numbers that put 0.920 in context, all from [nnunet.md](nnunet.md#trusted-kidney-result-fixed-split-2026-11-30):

| What | Value |
|---|---|
| All 17 held-out kidneys (validation and test, 12 patients) | 0.904, interval 0.865 to 0.931; "about 0.90" is the figure to expect on unseen TRUSTED kidneys |
| Validation (9 kidneys), nnU-Net against DynUNet | 0.889 against 0.818 |
| Agreement between the two annotators (8 test kidneys) | 0.947 |
| A predictor that ignores the image (sweep placement alone) | 0.58 |
| The same model on the true source volumes of the test kidneys | 0.913 |
| TRUSTED paper's nnU-Net (5-fold, own pipeline) | 0.807; not comparable, gap not explained |

On all 59 kidneys (no trained model): threshold 0.256 ± 0.058, MedSAM2 0.666 ± 0.218
([59-kidney table](results_trusted.md#segmentation-and-reconstruction-all-59-kidneys-paired)).

### 2.2 The 3D nnU-Net on each reconstruction (8 test kidneys)

| Volume | nnU-Net Dice | DynUNet Dice | Difference |
|---|---|---|---|
| compounding | 0.920 ± 0.030 | 0.795 ± 0.065 | +0.124 [0.095, 0.154] |
| ImplicitVol | 0.917 ± 0.032 | 0.735 ± 0.085 | +0.182 [0.152, 0.231] |
| UltraGauss-100k, 1 h | 0.918 ± 0.030 | 0.772 ± 0.072 | +0.146 [0.114, 0.182] |
| UltraGauss-300k, 1 h | 0.921 ± 0.029 | 0.780 ± 0.079 | +0.141 [0.097, 0.177] |
| Ultra-NeRF | 0.879 ± 0.066 | 0.473 ± 0.159 | +0.407 [0.312, 0.505] |

**These rows do not rank the reconstruction methods.** Both segmenters were trained on compounded
volumes, so each row measures how a compounding-trained model transfers. A 3D nnU-Net trained on
source volumes only (one seed, development result) gives the same picture: ImplicitVol and both
UltraGauss volumes within 0.005 Dice of compounding on average, Ultra-NeRF lower on 8 of 8 kidneys
([nnunet.md](nnunet.md#source-only-segmenter-dataset509-2026-12-02)). That shows the near-tie does not
depend on training on compounded volumes; it does not make the rows a ranking. The table and its notes are
in [results_trusted.md](results_trusted.md#3d-nnu-net-on-these-volumes-8-kidneys-2026-11-30-and-2026-12-02); MedSAM2 on the same volumes is in
[the table above it](results_trusted.md#segmentation-on-the-reconstructed-volumes-8-kidneys-2026-11-27).

### 2.3 Reconstruction quality (locked protocol, 8 test kidneys, 10 % of in-sweep planes withheld)

| Method | Withheld PSNR (dB) | Withheld SSIM | 3D SSIM, common support | Fit time |
|---|---|---|---|---|
| compounding | 34.06 ± 0.78 | 0.873 ± 0.007 | 0.945 ± 0.003 | 53 s |
| ImplicitVol (adapted, 200k steps) | 33.76 ± 0.49 | 0.871 ± 0.020 | 0.913 ± 0.016 | 39 min |
| UltraGauss-100k, 1 h budget | 35.15 ± 0.67 | 0.901 ± 0.011 | 0.933 ± 0.009 | 60 min |
| UltraGauss-300k, 1 h budget | 35.44 ± 0.58 | 0.913 ± 0.009 | 0.929 ± 0.025 | 60 min |
| Ultra-NeRF (adapted, 100k steps) | 27.09 ± 1.35 | 0.584 ± 0.063 | 0.318 ± 0.087 | 19 min |

Table: [results_trusted.md](results_trusted.md#locked-protocol-test-split-8-kidneys-10-withheld-in-sweep-planes). The UltraGauss 3D values use an export chosen after looking at
one test kidney. Three more protocols change the picture and each has its own table:

| Protocol | What it tests | Table |
|---|---|---|
| Paper-style (3 kidneys) | the UltraGauss paper's geometry, on- and off-lattice planes | [paper-style](results_trusted.md#paper-style-protocol-ultragauss-dataset-a-geometry-3-kidneys-263l-443r-711l) |
| Cross-sweep | a whole sweep withheld; frames inside and beyond the fitted coverage | [cross-sweep](results_trusted.md#cross-sweep-protocol-fit-linear0-and-the-fan-withhold-all-of-linear1-8-kidneys-2026-11-28) |
| Coverage gap | a block of frames removed, with buffers | [coverage gap](results_trusted.md#coverage-gap-protocol-on-trusted-gap_trusted-8-kidneys-buffers-0--2--5--10-2026-11-28) |

The reading of all four is under ["What to take from this"](results_trusted.md#what-to-take-from-this).

### 2.4 UltraBones100k bone segmentation (9 test records, one specimen, threshold 0.5)

| Model | Dice | MSSD | HD95 | At its validation-tuned threshold |
|---|---|---|---|---|
| 3D nnU-Net | 0.795 ± 0.076 | 2.94 | 13.5 | 0.798 (threshold 0.20, a grid edge) |
| 3D DynUNet | 0.527 ± 0.111 | 6.87 | 35.2 | 0.564 (threshold 0.25) |

Validation (11 records of two specimens): 0.814 ± 0.071 against 0.594 ± 0.099. All 9 test records
are one specimen, so there is no interval and no claim about new specimens. Table and limits:
[nnunet.md](nnunet.md#result-one-run-2026-12-01); data and the first DynUNet result:
[datasets.md](datasets.md#ultrabones100k-real-tracked-freehand-sweeps-ct-bone-reference).

### 2.5 Resliced against real sweeps (compounding only)

The TRUSTED rows are the 8 test kidneys. The UltraBones100k rows are 33 records of specimens 1 to
4, not the 9 test records of section 2.4.

| Frames and poses | Withheld PSNR (dB) |
|---|---|
| TRUSTED resliced, simulated hand sweeps, exact poses | 35.45 ± 0.55 |
| TRUSTED resliced, simulated hand sweeps, tracking error | 31.60 ± 1.13 |
| UltraBones100k real frames, tracked poses | 22.61 ± 1.55 |
| UltraBones100k resliced twin of the same records, tracked poses | 29.96 ± 1.45 (+7.35 ± 0.68 over the real frames) |

Tables: [tier 1 results](realism.md#tier-1-results-compounding-on-the-test-split) and [the twin comparison](realism.md#same-anatomy-ultrabones-against-its-own-resliced-twin).

### 2.6 Validation-only ablations (9 validation kidneys, descriptive)

| Ablation | Result | Where |
|---|---|---|
| ResNet-34 U-Net frame model, three seeds | 0.836, 0.844, 0.839 | [frames route](results_trusted.md#frames-route-2d-segment-then-compound-locked-test-8-kidneys-2026-12-01), validation bullet |
| 2D nnU-Net, hard-mask instead of probability fusion | slightly worse, by 0.002 | same bullet |
| 2D nnU-Net, test-time mirroring off | lower by 0.005 on weak evidence; whether this may be claimed depends on a rule under review | same bullet |
| 3D nnU-Net, test-time mirroring off | 0.887 against 0.889 | [nnunet.md](nnunet.md#trusted-kidney-result-fixed-split-2026-11-30), limit 4 |

How the frame model was chosen (tie band, checkpoints, the SAM 2 gate):
[training.md](training.md#choosing-a-checkpoint-and-a-model).

### 2.7 Earlier benchmark (simulated liver and SegThy thyroid)

Tanish's coverage benchmark, reproduced through this pipeline: [results_bench.md](results_bench.md).
Its numbers are not kidney results and are not repeated here.

## 3. Metric definitions

| Metric (key in `metrics.json` or `rescored.json`) | What it is | Defined in |
|---|---|---|
| `whole_organ_dice` | Dice of the binary foreground (`label > 0`) after resampling the prediction onto the full reference lattice; missed anatomy outside the reconstruction counts against it | [evaluation.md](evaluation.md#whole-organ-and-tissue-semantics) |
| `mssd_mm` | mean of the two directed mean surface distances, in mm | [evaluation.md](evaluation.md#surface-convention-and-physical-coordinates) |
| `hd95_mm` | the larger of the two directed 95th-percentile surface distances, in mm | [evaluation.md](evaluation.md#surface-convention-and-physical-coordinates) |
| `withheld_psnr`, `withheld_ssim` | image similarity on frames withheld from fitting, over every pixel; PSNR uses a peak of 1.0 | [evaluation.md](evaluation.md#intensity-similarity-and-support) |
| `reference_common/ssim`, `reference_common/psnr` | 3D agreement with the source volume inside one fixed footprint, the voxels the compounding baseline observes from the fitting frames, the same for every method: the 3D score to compare methods on | [evaluation.md](evaluation.md#intensity-similarity-and-support) |
| `reference/ssim`, `reference_observed/ssim` | 3D agreement over the whole grid, and over the voxels this method observed (for compounding, the common support) | [results_trusted.md](results_trusted.md#segmentation-and-reconstruction-all-59-kidneys-paired), note under the table |
| `withheld_inside_*`, `withheld_beyond_*` | withheld frames inside and beyond the fitted coverage | [evaluation.md](evaluation.md#intensity-similarity-and-support) |
| `false_positive_volume_ml`, `false_negative_volume_ml`, `false_positive_beyond_10mm_fraction` | label errors by volume, and the share of false positives more than 10 mm from the organ | [evaluation.md](evaluation.md#frames-route-2d-segmentation-fused-into-3d) |
| `reconstruction_fit_seconds`, `segmentation_inference_seconds` | per-subject run times | [evaluation.md](evaluation.md#undefined-metrics-and-reporting) |

Scores added to a run after it finished are in `<subject>/rescored.json`, not `metrics.json`: the
common-support and inside/beyond scores of older runs, and the `tuned/*` scores at a
validation-tuned threshold. Undefined metrics are reported as undefined with a reason and are never replaced by zero
([evaluation.md](evaluation.md#undefined-metrics-and-reporting)). Paired differences, their intervals and the sign-flip
test come from `scripts/paired_bootstrap.py`. The one exception is the nnU-Net minus DynUNet
intervals, which are the audit erratum's exact enumeration of all patient resamples (the script
agrees within 0.002). The rule for claiming a difference is under review
([evaluation.md](evaluation.md#frames-route-2d-segmentation-fused-into-3d), the `scripts/paired_bootstrap.py` entry).

## 4. What each doc is for

| Doc | Read it for |
|---|---|
| [README.md](../README.md) | install, quick start, commands, status table |
| [report_outline.md](report_outline.md) | the report's sections and what each may conclude |
| [results_trusted.md](results_trusted.md) | every TRUSTED table: reconstruction, segmentation, frames route |
| [nnunet.md](nnunet.md) | the nnU-Net integration, its kidney and bone results, limits, provenance, pending runs |
| [evaluation.md](evaluation.md) | metric definitions, the fixed protocol, the frames-route rules, the statistics tools |
| [datasets.md](datasets.md) | each dataset, its licence and caveats, the on-disk format |
| [realism.md](realism.md) | how resliced sweeps differ from real ones, measured |
| [training.md](training.md) | DynUNet and frame-model training, and how the frame model was chosen |
| [reconstruction_training.md](reconstruction_training.md) | training of the adapted Ultra-NeRF (Studio) field; the other neural methods are in research_methods.md |
| [research_methods.md](research_methods.md) | what each method implementation is, its source and its deviations |
| [results_bench.md](results_bench.md) | the earlier coverage benchmark on liver and thyroid data |
| [onboarding_reconstruction.md](onboarding_reconstruction.md) | a long introduction to the reconstruction side; its numbers are frozen at 2026-11-29 |
| [implementation_plan.md](implementation_plan.md) | open work: runs in flight, decisions waiting, deferred studies |
| [architecture.md](architecture.md), [conventions.md](conventions.md), [assumptions.md](assumptions.md) | code structure, coordinate and tensor conventions, stated assumptions |
| [compute.md](compute.md), [aws_walkthrough.md](aws_walkthrough.md) | the GPU machines, the AWS instance, the bucket and `sonovision-sync` |
| [viewer.md](viewer.md) | the interactive viewer |
| [HANDOFF.md](../HANDOFF.md) | historical; stops at 2026-11-17 |

## 5. Where the evidence is

`outputs/` is not in Git. Every folder below is in the private bucket under
`s3://sonovision-capstone-216241083409/outputs/` with the same name. `sonovision-sync pull <run>`
fetches a run's records (metrics, configs, logs); add `--tier artefacts` for volumes or `--tier
checkpoints` for Lightning checkpoints such as `last.ckpt` ([compute.md](compute.md)). nnU-Net model
folders hold `.pth` files, which `sonovision-sync` never transfers: use the `aws s3 sync` command in
the [AWS section of nnunet.md](nnunet.md#aws). Each run folder holds one subfolder per kidney or
record with `metrics.json` (and `rescored.json` where scores were added later), plus `config.yaml`
and `environment.json` (the commit).

| Result | Run folders | Model |
|---|---|---|
| 3D nnU-Net, TRUSTED | `trusted-nnunet3d-v1-val`, `trusted-nnunet3d-v1-test-lcc`, `postseg-<method>-nnunet3d-lcc` | `nnunet/Dataset501_TrustedKidney3D` |
| DynUNet, TRUSTED | `trusted-dynunet-v1-val`, `trusted-dynunet-v1-test-lcc`, `postseg-<method>-dynunet-lcc` | `trusted-dynunet-v1/last.ckpt` |
| Frames route | `frames-compounding-nnunet2d-val-final`, `frames-compounding-nnunet2d-test` | `nnunet/Dataset511_TrustedKidneyFrames2D` |
| UltraBones100k | `ultrabones-nnunet3d-v1-{val,test}`, `ultrabones-dynunet-v1-{val,test}-prob` | `nnunet/Dataset502_UltraBonesBone3D`, `ultrabones-dynunet-v1/last.ckpt` |

| Record | Path under `outputs/` |
|---|---|
| Audit of the nnU-Net result, with its erratum | `audit-nnunet-report/report.md` |
| Study reports: locked 2D test, UltraBones, validation ablations | `validation-20261130/reports/` |
| Definitions for the locked 2D test, fixed before any score was read | `validation-20261130/locked-2d-test-record.md` |
| Paired statistics of the frames route | `frame-route-comparison/` (`paired_test_locked.json`, `selection.json`) |
| Who ran what, and when | `validation-20261130/ledger.json` |
| The fixed split and patient groups | `trusted-dynunet-v1/splits.json` |

A second audit by a teammate is in pull request #29 (`vv-audit/`), not yet on main.

## 6. No result yet

Do not quote anything about these. Details: [implementation_plan.md](implementation_plan.md) and
[the pending section of nnunet.md](nnunet.md#pending-as-of-2026-12-02-no-result-yet).

- Source-data ablation (Dataset503): does training on source volumes as well as reconstructions help?
  Scored, not yet checked.
- Five-fold cross-validation on TRUSTED: deferred.
- The rule for claiming a difference between two runs: under review.
