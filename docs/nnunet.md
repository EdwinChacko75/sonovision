# nnU-Net v2 (official) in SonoVision

Educational research prototype only: not clinically validated, never for diagnosis.

The official nnU-Net v2 package plans, preprocesses, trains and predicts. SonoVision only writes the raw
dataset with subject-grouped splits, starts training, and loads the trained model folder into the
pipeline. Two routes share this code:

- **3D volume route** (`seg=nnunet`): segments a reconstructed volume. Dataset IDs 501–510.
- **2D frames route**: segments each fitting frame, then fuses the frames. It uses
  `NnUNetModel.predict_frame_stack` and the `nnUNetTrainer_250epochs_lateralMirror` trainer. Dataset
  IDs 511 and up.

Install with `pip install -e ".[nnunet]"`, which pins `nnunetv2==2.8.1`.

## Data and DUA

TRUSTED-derived raw and preprocessed data live under `${paths.data_root}/nnunet/{raw,preprocessed}`.
That is `data/`, which is gitignored, plus the private bucket under `s3://<bucket>/data/nnunet/`.
Trained models go to `${paths.output_root}/nnunet`, in the gitignored `outputs/`. None of it ever goes
into Git.

## 3D training data (Dataset501_TrustedKidney3D)

Each train or val kidney contributes two cases, both labelled with the expert mask:

| case | image | target |
|---|---|---|
| `{kidney}_rec` | Compounding reconstruction of all 240 frames, with masks stripped. Same reconstruction settings, cache and target as the DynUNet (`reconstructed_training_subject`) | Expert mask on the reconstruction grid; nnU-Net's ignore label where the reference has no support |
| `{kidney}_ref` | The source 3D ultrasound volume. Gaussian anti-aliasing filter, then trilinear resampling onto a 1 mm world-axis-aligned lattice over its world bounding box | Expert mask, nearest-neighbour resampled |

nnU-Net reads arrays and ignores the NIfTI direction. Every image is therefore world-axis-aligned, like every
reconstruction grid. TRUSTED sources have direction diag(-1, -1, 1), and keeping it would mirror x and y. The
export and `seg=nnunet` both refuse rotated grids.

Training on the source volumes was Edwin's decision (2026-11-29), and it applies to the nnU-Net model
only. The DynUNet data module still uses sweep reconstructions only. Every test-time input in the
pipeline is still a reconstruction made from the fitting frames.

Protocols (`nnunet.protocol`):

- **`fixed`** (default): the 42 train and 9 val kidneys of a `sonovision.split` file. Use
  `outputs/trusted-dynunet-v1/splits.json`, the DynUNet's 42/9/8 split. This gives one fold, and the
  test kidneys are never read.
- **`trusted_cv`**: all 59 kidneys, with the paper's five patient-level US folds read from the
  dataset's `README.txt`. Each fold's test kidneys serve as nnU-Net's validation set. The code
  supports this protocol, but no folds have been trained yet.

`splits_final.json` always comes from the export, grouped by kidney. `train` refuses to run without it,
because nnU-Net would otherwise draw a random case-level split that mixes a kidney's cases, or a
kidney's frames, across folds.

More safeguards:

- **Stale preprocessing.** `prepare` stamps the preprocessed dataset folder with a digest of the
  export, and each data folder it finishes (one per configuration, in a `sonovision/` subfolder). If the folder was prepared from
  another export, or has no stamp, `prepare` removes it and starts clean: fingerprint, plans, splits
  and arrays then all come from the current export. It always passes `--clean`, so nnU-Net never plans
  from an old fingerprint. `train` refuses a configuration whose data folder has no current stamp, so
  preparing `2d` does not make older `3d_fullres` arrays trainable.
- **Re-export.** A re-export validates its inputs first, writes into a staging folder, and replaces the
  old export only once it has finished.
- **One spacing.** With both image sources, the export raises if the reconstruction grid spacing
  differs from `nnunet.reference_spacing_mm`.
- **Training kidneys.** `train` writes each fold's train and val subjects to `sonovision_training.json`
  before the first epoch (`status: running`) and again at the end (`status: finished`), so a
  checkpoint from a crashed or still-running training is covered too. `sonovision-evaluate` checks
  every selected subject before the first case runs and refuses a subject a loaded model was trained
  on.
  - The subjects are `null` when the raw dataset has no `sonovision_export.json`, since case names
    are not subject ids. A loaded fold without recorded subjects logs a warning, and every result's
    provenance carries `training_subjects_known: false`: the check does not cover that fold.
- **Resuming.** `train --continue` refuses a checkpoint whose record names another export or split,
  and a checkpoint without a record. Train without `--continue` to start over: that replaces the
  fold's checkpoints and record and removes its earlier validation predictions, which nnU-Net would
  otherwise score again.

## Commands

```bash
# 1. Export, on a machine with the data (CPU; the reconstruction cache makes reruns fast)
sonovision-nnunet-export data=trusted recon=compounding nnunet.protocol=fixed \
    nnunet.splits_file=outputs/trusted-dynunet-v1/splits.json hydra.run.dir=outputs/nnunet-export-fixed

# 2. Plan and preprocess (ResEnc M preset), then install the grouped splits
sonovision-nnunet prepare --dataset 501 --planner nnUNetPlannerResEncM --configurations 3d_fullres

# 3. Train fold 0 (250 epochs). Add --continue to resume after an interruption.
sonovision-nnunet train --dataset 501 --configuration 3d_fullres --fold 0 \
    --trainer nnUNetTrainer_250epochs --plans nnUNetResEncUNetMPlans

# 4. Evaluate like any segmenter: same split, kidneys, threshold and largest-component step
sonovision-evaluate data=trusted recon=compounding seg=nnunet split=test \
    seg.model_dir=outputs/nnunet/Dataset501_TrustedKidney3D/nnUNetTrainer_250epochs__nnUNetResEncUNetMPlans__3d_fullres
```

- `prepare` and `train` take `--root` (default `$SONOVISION_DATA_ROOT/nnunet`) and `--results`
  (default `$SONOVISION_OUTPUT_ROOT/nnunet`).
- `prepare --processes N` limits both fingerprint extraction and preprocessing to N processes.
- `prepare --gpu-memory-target GB --plans-name NAME` plans for a smaller GPU. The name is required,
  so the planner's default plans are never overwritten; pass the same name to `train --plans`. The
  stock ResEnc M 3D plan measured 8.8 GB on the L4, so it does not fit an 8 GB card.
- `train` instantiates the trainer class directly, from SonoVision's variants or nnU-Net's own, so
  nothing is copied into site-packages.
- `NnUNetModel` builds the network and calls nnU-Net's `manual_initialization`, so inference needs
  no `nnUNet_*` environment variables.
- nnU-Net's predictor reloads the weights on every call. With one fold, `NnUNetModel` loads them once,
  which matters for frame-by-frame prediction. Results are unchanged.
- When several folds are loaded, nnU-Net 2.8 averages their logits, then applies the softmax.
- 2D frames:
  - Write each frame with `write_frame_case(dir, case, frame, spacing_rc, labels)`.
  - Predict with `NnUNetModel.predict_frame_stack(frames, spacing_rc)`. It predicts every frame as its
    own case, as trained: nnU-Net z-scores per case, so one case for the whole sweep would normalise
    each frame with the sweep's statistics.
  - Both take the pixel size as `(row_mm, col_mm)`, like `Sweep.spacing_rc`.

## Inference and post-processing

nnU-Net's predictor runs its own preprocessing, a sliding window with Gaussian blending, and the
inverse of its crop and resampling. Test-time mirroring uses exactly the axes stored in the
checkpoint. The segmenter then applies the shared post-processing:

- the optional `foreground_threshold`, a validation-tuned τ on the softmax foreground;
- the largest 26-connected component, as for every other segmenter.

nnU-Net's own post-processing is not used. `save_probability=true` writes
`foreground_probability.nii.gz` so a run can be rescored at other thresholds.

For 3D, augmentation keeps nnU-Net's defaults, including mirroring along all three axes; this is
standard nnU-Net. For 2D frames, `nnUNetTrainer_250epochs_lateralMirror`:

- mirrors only the lateral (column) axis in training and at inference;
- limits rotation to ±15°, because a 180° rotation would flip depth.

## TRUSTED kidney result (fixed split, 2026-11-30)

Status: measured once (one model, one seed) and audited on 2026-12-01. The audit found no error in
the numbers and six limits on what they mean; both are below. These are development results in the
sense of `docs/results_trusted.md` (rows marked † there): the test kidneys had been looked at before
this model was trained (limit 5).

What was run:

- **Model.** `nnUNetPlannerResEncM`, `3d_fullres`, `nnUNetTrainer_250epochs`, fold 0 of
  Dataset501_TrustedKidney3D: 84 training cases (the reconstruction and the source volume of each of
  the 42 training kidneys) and 18 validation cases. Plan: patch 128×112×160, batch 2, 1 mm spacing.
  Trained once, unseeded, in 9.8 hours on an AWS L4.
- **Split.** The fixed 42/9/8 split of `outputs/trusted-dynunet-v1/splits.json`, grouped by patient.
  The 8 test kidneys come from 6 patients. None of them has a lesion.
- **Scoring.** Final checkpoint, threshold 0.5 (argmax), largest component, test-time mirroring on.
  Each row was scored once, after validation.
- **Comparison.** The DynUNet of `docs/results_trusted.md`, through the same pipeline: same split,
  same 10 % withheld frames, same reconstruction settings, same threshold and largest-component step.
  For the three neural rows both segmenters read the volume rendered from the same saved
  reconstruction checkpoint.

Whole-organ Dice on the 8 test kidneys, mean ± SD over kidneys (the spread over the 8 kidneys, not
an uncertainty of the mean):

| Volume | nnU-Net | DynUNet † | Difference [95 % interval] ‡ | nnU-Net MSSD / HD95 mm | DynUNet MSSD / HD95 mm |
|---|---|---|---|---|---|
| compounding | 0.920 ± 0.030 | 0.795 ± 0.065 | +0.124 [0.095, 0.154] | 1.4 / 4.3 | 4.6 / 23.7 |
| ImplicitVol | 0.917 ± 0.032 | 0.735 ± 0.085 | +0.182 [0.152, 0.231] | 1.5 / 4.5 | 6.6 / 35.4 |
| UltraGauss-100k, 1 h | 0.918 ± 0.030 | 0.772 ± 0.072 | +0.146 [0.114, 0.182] | 1.5 / 4.4 | 5.5 / 29.0 |
| Ultra-NeRF | 0.879 ± 0.066 | 0.473 ± 0.159 | +0.407 [0.312, 0.505] | 2.2 / 7.0 | 9.4 / 35.0 |

- † The DynUNet row is seed 0, the best of its three seeds on these kidneys (0.795, 0.743, 0.783 on
  compounding; mean 0.774). Against seeds 1 and 2 the difference on compounding is +0.195 and
  +0.145 per patient (+0.177 and +0.136 per kidney), 6 of 6 patients.
- ‡ The difference is the mean over the 8 kidneys. Its interval is a paired bootstrap that
  resamples the 6 patients, as given in the erratum of the audit report. The project's own function
  (`sonovision.eval.paired.paired_bootstrap` with `groups`, see [evaluation.md](evaluation.md);
  10,000 resamples, seed 0) gives the same bounds within 0.002.
- Weighted by patient instead (the kidneys of one patient averaged first), the audit gives +0.133
  [0.096, 0.170], +0.197 [0.146, 0.248], +0.157 [0.114, 0.199] and +0.406 [0.242, 0.571] in the
  table's order: the 95 % t-interval on the 6 patient means.
- The nnU-Net is higher for 6 of 6 patients (8 of 8 kidneys) in every row. The exact sign-flip test
  on patients gives p = 0.031, the smallest value 6 patients allow.
- Validation (9 kidneys, compounding, same scoring): 0.889 against 0.818.
- A threshold tuned on the validation kidneys (0.20, at the edge of the grid, on a flat curve) gives
  0.923 / 0.919 / 0.921 / 0.890 on test in the table's order. It is a secondary result; the table
  uses 0.5.

What the result supports:

- On resliced TRUSTED sweeps with this split, the nnU-Net pipeline segments the 8 test kidneys
  clearly better than the DynUNet pipeline, for every patient and in every reconstruction.
- **About 0.90 is the figure to expect on unseen TRUSTED kidneys**, not 0.92. Over all 17 held-out
  kidneys (validation and test) the audit measures 0.907 [0.875, 0.939] per patient (12 patients,
  95 % t-interval; 0.904 as the mean over the 17 kidneys). Kidneys with lesions score lower: the two
  in validation reach 0.73 and 0.81, and the test set has none.

Limits:

1. **Sweep placement comes from the expert mask.** The sweeps are resliced around the mask's
   bounding box, so the whole kidney always lies inside the swept volume. The result does not depend
   on the kidney being centred: with the box shifted, loosened, or centred from the scan volume
   instead of the mask, the audit measures 0.902, 0.909 and 0.897. The position alone carries
   information: a predictor that ignores the image and pastes the mean training mask at that anchor
   scores 0.58. The result does depend on the kidney being complete: a kidney with more than 3 % of
   its volume outside the swept volume loses 2.6 to 10.1 points (7 cases), and one with 0.5 to 3 %
   outside loses 0.5 to 1.2 (5 cases).
2. **Resliced sweeps, not freehand ultrasound.** Every frame is cut from the volume the experts
   labelled, with exact poses. With simulated hand trajectories and tracking error the audit
   measures 0.904 (that is still resliced texture). No number here was measured on real freehand
   data, and none should be assumed to carry over.
3. **Ground truth.** Training, scoring and placement all use the STAPLE consensus of the two
   annotators. Against annotator 1 and annotator 2 alone the test Dice is 0.910 and 0.914; the two
   annotators agree with each other at 0.947.
4. **Two training recipes, not two architectures.** Besides the network (six-stage ResEnc with 32
   to 320 features against three levels with 32 to 128), the nnU-Net had twice the training cases
   (it also trained on the source volumes), a larger patch (128×112×160 against 64³), about six
   times the training steps, nnU-Net's full augmentation against flips, test-time mirroring, and a
   larger GPU. The table cannot say which of these matters.
5. **Small sample, one seed.** 6 patients, and no seed variance for the nnU-Net. The test kidneys
   were also looked at during the DynUNet false-positive diagnosis of 2026-11-29, which led to the
   largest-component step and to this retraining, so the test set is not untouched.
6. **Not comparable with the TRUSTED paper.** The paper reports 0.807 for nnU-Net on the source
   volumes, from 5-fold cross-validation over all 59 kidneys with its own pipeline; this is one fixed
   split. The gap is not explained. Input resolution at inference is not the reason: on the true
   volumes of the test kidneys the model scores 0.913, and 0.914 when they are squashed to 128³ and
   back. Training at 128³, as the paper does, was not tested. The absence of lesion kidneys in test
   explains 1 to 2 points, not 11. The paper's 5-fold
   protocol (`nnunet.protocol=trusted_cv`) has not been run, so this result must not be described as
   better than the paper's.

A controlled ablation of limit 4's training-data difference (reconstructions only against
reconstructions plus source volumes, same seed and initial weights) is running as of 2026-12-01. It
has no result yet.

Records: runs `outputs/trusted-nnunet3d-v1-val`, `outputs/trusted-nnunet3d-v1-test-lcc` and
`outputs/postseg-<method>-nnunet3d-lcc`; model `outputs/nnunet/Dataset501_TrustedKidney3D`; audit
`outputs/audit-nnunet-report/report.md`. `outputs/` is not in Git; the runs and the model are in
the private bucket.

## AWS

Train on the L4 instance (see `docs/compute.md`).

- **Data in:** upload the exported raw dataset with
  `aws s3 sync data/nnunet/raw s3://<bucket>/data/nnunet/raw`, then pull it on the instance.
- **Models out:** `sonovision-sync` never uploads `*.pth`, because it keeps foundation-model weights
  out of the bucket. Push trained nnU-Net folders explicitly instead:
  `aws s3 sync outputs/nnunet s3://<bucket>/outputs/nnunet`. These are TRUSTED-trained models, which
  are allowed in the private bucket like DynUNet checkpoints; MedSAM2 weights never are.
- **Stop the instance** when training ends.
