# Report outline: sections and what each may conclude

Written 2026-12-02 for teammates writing the report and the slides. It gives the shape of the report
and, for each section, the conclusion the docs support, the limits that must travel with it, and
where the numbers are. It adds no result. The few figures quoted here are copied from the linked
docs, which hold every number with its protocol and run folders. If this page and a results doc
disagree, the results doc is right.

Wording that is safe everywhere: "on resliced TRUSTED sweeps", "development result", "one training
run". Wording to avoid everywhere: "freehand" for any kidney number, "validated", "better than the
paper", and "significant" without the patient-level test beside it.

## 1. Question and setup

- **Say.** The project builds a labelled 3D volume from tracked 2D ultrasound frames: reconstruct the
  volume, then segment it. Two real datasets carry the results below (a third, SegThy thyroid,
  appears only in the earlier benchmark, [results_bench.md](results_bench.md)). TRUSTED gives kidney volumes with expert
  masks, from which sweeps are **resliced** with exact poses. UltraBones100k gives real tracked
  freehand sweeps of lower-leg bones with a CT bone model as reference.
- **Limits.** TRUSTED frames are cut from the labelled volume and placed around the expert mask, so
  they are not freehand acquisitions ([realism.md](realism.md) measures the difference). The TRUSTED
  split is fixed: 42 training, 9 validation and 8 test kidneys; the test kidneys come from 6
  patients.
- **Where.** [datasets.md](datasets.md), [evaluation.md](evaluation.md) (fixed protocol),
  [assumptions.md](assumptions.md).

## 2. Reconstruction methods

- **Say.** Compounding, ImplicitVol and UltraGauss were compared under four protocols, three on the
  8 test kidneys and one on 3 of them; the Ultra-NeRF adaptation under three (it has no
  coverage-gap row). No method wins on every metric. Compounding is 20 to 60 times cheaper to fit.
  On the locked and cross-sweep protocols it is also closest to the source volume in 3D; on the
  paper-style protocol (3 kidneys) UltraGauss is. UltraGauss scores highest on densely sampled
  withheld planes at a one-hour budget. Simple interpolation is best inside coverage gaps. The
  Ultra-NeRF adaptation scores lowest on in-sweep planes.
- **Do not say** that ImplicitVol reconstructs unseen regions best. It scores highest on frames
  beyond the fitted coverage, but the results doc reads those rows as extrapolation (most of those
  frames show no kidney).
- **Limits.** Resliced frames have exact poses and no view dependence, which favours compounding.
  UltraGauss was written from its paper (no official code) and its 3D export was chosen after
  looking at one test kidney. Ultra-NeRF and ImplicitVol are adaptations, not reproductions.
- **Where.** [results_trusted.md](results_trusted.md#reconstruction-methods-2026-11-27) and its
  "What to take from this" list; [research_methods.md](research_methods.md) for what each
  implementation is; [results_bench.md](results_bench.md) for the earlier benchmark.

## 3. Segmentation of the reconstructed volume

- **Say.** On the 8 test kidneys a 3D nnU-Net scores higher than the project's DynUNet on every
  patient and on every reconstruction, and its score barely changes between compounding, ImplicitVol
  and UltraGauss. About 0.90 Dice, not the test figure, is what to expect on unseen TRUSTED kidneys.
  A 3D nnU-Net trained on source volumes only, which saw no reconstruction, gives the same picture:
  no neural volume scores measurably above compounding, and Ultra-NeRF scores lower.
- **Do not say** that this ranks compounding, ImplicitVol and UltraGauss against each other (they
  are within 0.005 Dice on average under both models), or that training on reconstructions is shown
  to help (the two models also differ in training-set size, seed, GPU and scoring code, and the
  claim rule is open).
- **Limits.** Development result: the test kidneys had been looked at before this model was trained.
  One nnU-Net training run, 6 patients. The DynUNet row quoted beside it is the best of three seeds. It compares two training recipes, not two architectures. Both
  segmenters were trained on compounded volumes, so the per-reconstruction rows do not rank the
  reconstruction methods; the source-only model tests one form of that caveat, with one seed. A predictor that ignores the image scores 0.58 from sweep placement alone.
  It is not comparable with the TRUSTED paper's figure.
- **Where.** [nnunet.md](nnunet.md#trusted-kidney-result-fixed-split-2026-11-30) (result, six
  limits, provenance) and its [source-only section](nnunet.md#source-only-segmenter-dataset509-2026-12-02);
  the 3D nnU-Net section of [results_trusted.md](results_trusted.md).

## 4. Frames route (segment in 2D, then compound)

- **Say.** A 2D nnU-Net applied to the frames and fused into 3D scored lower than the 3D nnU-Net on
  the test kidneys, and showed no detectable difference from the DynUNet. The route was stopped.
- **Limits.** The two nnU-Nets did not have equal training effort. One fold and one run each. The
  model was chosen on validation and scored once on test; the order of events and one wording change
  after the test are recorded in the doc.
- **Where.** [results_trusted.md](results_trusted.md#frames-route-2d-segment-then-compound-locked-test-8-kidneys-2026-12-01);
  selection rules and their outcome in [training.md](training.md).

## 5. UltraBones100k (real freehand sweeps)

- **Say.** Trained and tested within UltraBones100k on compounded volumes, the nnU-Net scored higher
  than the DynUNet on all 9 test records. Compounding itself scores far lower on real sweeps than on
  resliced kidneys.
- **Limits.** All 9 test records are one specimen, so there is no claim about new specimens and no
  confidence interval. This is not kidney-to-bone transfer. No neural reconstruction method has been
  run on bone sweeps.
- **Where.** [nnunet.md](nnunet.md#result-one-run-2026-12-01), [datasets.md](datasets.md#ultrabones100k-real-tracked-freehand-sweeps-ct-bone-reference),
  [realism.md](realism.md).

## 6. What the audits found

- **Say.** A separate audit of the nnU-Net result reproduced the numbers and found no bug. It
  cleared the scoring and the leakage checks it could run (one part of the leakage check could not
  be verified) and set out the limits listed in section 3. Its report carries a dated erratum that
  corrects how some means and intervals were paired; the docs use the corrected figures.
- **Where.** `outputs/audit-nnunet-report/report.md` (private bucket; `outputs/` is not in Git).
  A teammate's second audit is in pull request #29 and not yet on main.

## 7. Limits that apply to every kidney number

- Resliced sweeps, not freehand ultrasound.
- Sweep placement comes from the expert mask.
- 8 test kidneys from 6 patients, inspected during development.
- One training run for each nnU-Net, and a DynUNet row that is the best of three seeds; no
  cross-validation.
- The reference is the consensus of two annotators, who agree with each other at a Dice given in
  [nnunet.md](nnunet.md#trusted-kidney-result-fixed-split-2026-11-30) (limit 3).

## 8. Pending and deferred

Nothing in this section may be written up as a result. The list, with what each item will answer and
where its result will land, is in [implementation_plan.md](implementation_plan.md).
