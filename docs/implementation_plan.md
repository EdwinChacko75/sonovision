# Implementation status and continuation order

Updated December 2, 2026. This page lists what is still open; smaller open items found on other pages are listed at the end. What exists and what was measured is in
[research_methods.md](research_methods.md) (each method's status), [results_trusted.md](results_trusted.md)
and [nnunet.md](nnunet.md) (results), and [report_outline.md](report_outline.md) (what each result
supports). [HANDOFF.md](../HANDOFF.md) is historical and stops at 2026-11-17.

## Pending on 2026-12-02 (no result yet)

| Item | What it will answer | Where the result will land |
|---|---|---|
| Source-data ablation (Dataset503) | Whether training the 3D nnU-Net on source volumes as well as reconstructions changes its score, with everything else equal (two arms, one seed) | [nnunet.md](nnunet.md), runs `outputs/study503-<arm>-*` |

Both arms are trained and their compounding rows scored; the scores wait for an independent check of
the scoring, and the neural-volume rows and the tuned secondary have not been run. The scoring was
fixed before any score was read; the description is in the
[pending section of nnunet.md](nnunet.md#pending-as-of-2026-12-02-no-result-yet). The ablation's code, which the source-only
segmenter also used, is on the branch `feat/nnunet-source-ablation` and needs its own pull request
once the result exists.

The source-only segmenter (Dataset509) has its result in
[nnunet.md](nnunet.md#source-only-segmenter-dataset509-2026-12-02). Its runs and model are not yet in
the bucket.

## Decisions waiting

- **Rule for claiming a difference between two runs.** The interval-only rule is under review (the
  `scripts/paired_bootstrap.py` entry of [evaluation.md](evaluation.md) states the rule and carries the
  review note). Once decided: state the
  rule there, revisit the sentences that depend on it (2D mirroring off, in the frames-route
  section of results_trusted.md; the source-only model against Dataset501, in the source-only
  section of nnunet.md and the 3D nnU-Net section of results_trusted.md), and make `scripts/paired_bootstrap.py` refuse or label a sign-flip
  test over kidneys.
- **Whether the audit report and the validation study reports move into Git.** They are under
  `outputs/audit-nnunet-report/` and `outputs/validation-20261130/reports/`, in the private bucket.
- **Second audit (pull request #29).** Its handover and README list items for the team: which numbers go on
  slides (Ultra-NeRF in particular), an audit of the UltraBones results, and data-use agreement
  signatures for every bucket user.

## Deferred (planned, not started)

1. **Five-fold cross-validation on TRUSTED.** A plan and a 5-epoch pilot of one fold exist under
   `outputs/validation-20261130/compute-followup/`. It needs a decision on the training recipe, which
   depends on the ablation above.
2. **More seeds of the source-data ablation**, to show whether its one paired result repeats.
3. **UltraBones100k with more than one held-out specimen.** All 9 test records are one specimen.
4. **Acquisition-sparsity validation of the frozen models** (fewer frames or sweeps at inference).
5. **Neural reconstruction methods on UltraBones100k sweeps.** None has been run there.
6. **Segmenters trained on neural reconstructions.** Apart from single development fits, the neural
   methods were fitted on the test kidneys only, so this needs fits of the training and validation
   kidneys first.
7. **Foundation models and further backbones.**

## Smaller open items carried by other pages

- Ultra-NeRF with the paper's 0.9 SSIM + 0.1 L2 loss, and its encoding ablation (14 to 16 bands): not
  started ([results_trusted.md](results_trusted.md), "Not yet in this table";
  [onboarding_reconstruction.md](onboarding_reconstruction.md), section 8).
- The inter-annotator ceiling for the segmentation table, run through the package
  ([results_trusted.md](results_trusted.md), "Not yet in this table").
- SegThy at full scale (all 32 expert scans and the 504 network-labelled scans) and reruns of the E7
  volumetry and E8 segmentation ports on the real release ([results_bench.md](results_bench.md)).
- Deleting `bench/`, `analysis/` and `experiments/` after the benchmark merge
  ([results_bench.md](results_bench.md)).
- Whether `recon=compounding_idwfill` becomes the default compounder
  ([onboarding_reconstruction.md](onboarding_reconstruction.md), section 8).

## Known gaps in the method set

- Faithful original Ultra-NeRF is not implemented; the Studio adaptation is what was measured.
- UltraGauss is written from its paper; no official code has been released to compare against.
- For the Ultra-NeRF simulated liver case the strict default (`data=ultra_nerf`) admits the `r2`
  sweep only. The sheared `l2` sweep is admitted only by the benchmark view
  (`data=ultra_nerf_bench`); its poses are not corrected.
- No kidney result has been measured on real freehand sweeps ([realism.md](realism.md), tier 2 is
  not started).

## Working rules

At every change run the focused tests, the relevant integration tests, the full CPU suite, Ruff lint
and format checks and mypy. Confirm artifact values and physical metadata by reload. Keep raw data,
weights and large outputs outside Git, and keep each external asset's terms separate from the project
code licence. A result is written into the docs with its protocol, run folders, commit and limits, and
pending work is marked as pending.
