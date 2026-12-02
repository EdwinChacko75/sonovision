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
  supports this protocol, but no folds have been trained yet. As in standard nnU-Net
  cross-validation, the fingerprint and plan are computed once over all 59 kidneys, so each fold's
  held-out kidneys contribute to planning; the deferred cross-validation plan (limit 6 of the result
  below) uses one export per fold to avoid that.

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

## UltraBones100k bone model (Dataset502_UltraBonesBone3D)

`+experiment=ultrabones_nnunet` trains the same nnU-Net recipe on the data of `ultrabones_train`, the
DynUNet bone experiment: the same 11 specimens, fibula and tibia records, 1 mm compounding and
specimen-grouped split (55 train, 11 val and 9 test records; the test records are specimen 02).

- Each train or val record contributes one case, `{record}_rec`: the compounding reconstruction of
  every 4th frame of the record (`data.frame_stride: 4`), with none withheld, labelled with the
  voxelised CT bone model. UltraBones100k has no source ultrasound volume, so there is no `_ref` case
  (`nnunet.sources=[reconstruction]`).
- Label 1 is named `bone` (`nnunet.organ_name`). The export refuses an empty or null name and the
  reserved names `background` and `ignore` before it writes any case. `seg=nnunet_bone` names the
  class the same way and switches the largest-component step off, like `seg=dynunet_bone`: the
  reference holds several bones.
- UltraBones100k is CC BY 4.0, not DUA-bound. Its exports and models still live only under `data/`,
  `outputs/` and the private bucket. `nnunet.data_terms` (a string, or null for no note) ends the
  description in `dataset.json`, which nnU-Net copies into every model folder: `DUA-bound data` by
  default, `CC BY 4.0 data (UltraBones100k)` in this experiment.
- Both settings follow the config, not `data=...`, so the export compares them with the dataset's own
  description before it writes any case. It refuses terms without "DUA" for a dataset whose licence
  names a DUA (for example `data=trusted nnunet.data_terms="CC BY 4.0 data"`). It logs a warning for the
  other mismatches (for example `data=ultrabones` without this experiment, which would write the label
  `kidney` and "DUA-bound data").

```bash
sonovision-nnunet-export +experiment=ultrabones_nnunet \
    nnunet.splits_file=outputs/ultrabones-dynunet-v1/splits.json hydra.run.dir=outputs/nnunet-export-ultrabones
sonovision-nnunet prepare --dataset 502
sonovision-nnunet train --dataset 502

# Evaluation at threshold 0.5. seg.save_probability=true keeps foreground_probability.nii.gz, which
# the threshold tools read. Run split=val first; score split=test once.
MODEL=outputs/nnunet/Dataset502_UltraBonesBone3D/nnUNetTrainer_250epochs__nnUNetResEncUNetMPlans__3d_fullres
for SPLIT in val test; do
    sonovision-evaluate +experiment=ultrabones_nnunet split=$SPLIT seg.model_dir=$MODEL \
        seg.save_probability=true hydra.run.dir=outputs/ultrabones-nnunet3d-v1-$SPLIT
done

# Threshold tuned on the validation run only; writes <run>/threshold.json. An nnU-Net model folder has
# no splits.json beside its checkpoint, so the model's split file is named with --model-splits.
python scripts/tune_foreground_threshold.py outputs/ultrabones-nnunet3d-v1-val --lcc off \
    --model-splits outputs/ultrabones-dynunet-v1/splits.json

# Test scores at the tuned threshold: adds tuned/* rows to each record's rescored.json.
python scripts/score_threshold_variants.py outputs/ultrabones-nnunet3d-v1-test \
    --tau-from outputs/ultrabones-nnunet3d-v1-val/threshold.json
```

The DynUNet rows of the result come from the same three steps with
`+experiment=ultrabones_train seg.checkpoint_path=outputs/ultrabones-dynunet-v1/last.ckpt`, the run
folders `outputs/ultrabones-dynunet-v1-{val,test}-prob`, and no `--model-splits` (its `splits.json`
sits beside the checkpoint). Rescore each model's test run with its own `threshold.json`.

Two limits of these tools for nnU-Net models (`src/sonovision/eval/thresholds.py`, not changed by PR #30):

- The tuner checks the validation run against the file given to `--model-splits`, not against the
  model's own training record (`fold_0/sonovision_training.json`). Give it the split file the export
  used. For the result below, the run's `splits.json` is byte-identical to that file, and the model's
  training record lists the same 55 train and 11 val records.
- The model check of `score_threshold_variants.py` includes the checkpoint's absolute path. Keep the
  model folder at the same path for the validation and test runs, or it refuses a run labelled by
  the same checkpoint.

### Result (one run, 2026-12-01)

Status: measured once. One training run (fold 0, one seed), trained on an AWS L4 in 9.1 hours with
the stock recipe above (`nnUNetPlannerResEncM`, `3d_fullres`, `nnUNetTrainer_250epochs`; plan: patch
256×128×64, batch 2, 1 mm spacing). The comparison row is the existing DynUNet bone model
(`outputs/ultrabones-dynunet-v1`, `seg=dynunet_bone`), evaluated through the same pipeline on the same
cached reconstructions. The largest-component step is off for both.

Test: the 9 records of specimen 02 (4 fibula, 5 tibia), scored once.

| Row | Records | Dice (mean ± sd) | MSSD mm | HD95 mm | FP ml | FN ml |
|---|---|---|---|---|---|---|
| nnU-Net, threshold 0.5 | 9 | 0.795 ± 0.076 | 2.94 | 13.5 | 86 | 138 |
| nnU-Net, threshold 0.5, fibula | 4 | 0.728 ± 0.067 | 3.34 | 13.3 | 84 | 192 |
| nnU-Net, threshold 0.5, tibia | 5 | 0.849 ± 0.007 | 2.63 | 13.7 | 88 | 94 |
| nnU-Net, tuned threshold 0.20 (grid edge) | 9 | 0.798 ± 0.068 | 2.97 | 12.9 | 110 | 119 |
| DynUNet, threshold 0.5 | 9 | 0.527 ± 0.111 | 6.87 | 35.2 | 70 | 349 |
| DynUNet, threshold 0.5, fibula | 4 | 0.410 ± 0.020 | 7.57 | 37.6 | 74 | 404 |
| DynUNet, threshold 0.5, tibia | 5 | 0.620 ± 0.010 | 6.31 | 33.3 | 67 | 304 |
| DynUNet, tuned threshold 0.25 | 9 | 0.564 ± 0.105 | 6.36 | 30.5 | 115 | 307 |

Validation: the 11 records of specimens 09 and 12, threshold 0.5.

| Row | Records | Dice (mean ± sd) | MSSD mm | HD95 mm | FP ml | FN ml |
|---|---|---|---|---|---|---|
| nnU-Net | 11 | 0.814 ± 0.071 | 2.62 | 11.8 | 56 | 111 |
| DynUNet | 11 | 0.594 ± 0.099 | 6.38 | 30.1 | 120 | 226 |

- The nnU-Net scored higher than the DynUNet on all 9 test records, by 0.215 to 0.370 Dice at 0.5.
- Model inference on an RTX 2070 (8 GB): 18.3 s per test record for the nnU-Net, 6.8 s for the DynUNet.
- Thresholds were tuned on the validation records only, on the grid 0.20 to 0.80 in steps of 0.05, with
  `scripts/tune_foreground_threshold.py --lcc off`. The nnU-Net's 0.20 is the lower edge of that grid,
  and its validation Dice falls steadily from 0.20 to 0.80; the grid was not widened. The tuned
  threshold changes the nnU-Net's test Dice by 0.003.

Limits of this result:

- **One test specimen.** The 9 test records are sweeps of one specimen. They are not independent, so
  the ± values are the spread across records, not confidence intervals, and there is no claim about
  new specimens.
- **Within UltraBones100k only.** Both models were trained and tested on UltraBones100k records. This
  is not kidney-to-bone transfer.
- **Two trained models, not two architectures.** The nnU-Net recipe differs from the DynUNet's in
  network size, patch size (256×128×64 against 64×64×64), schedule (250 epochs against 60),
  augmentation, test-time mirroring and training hardware.
- **One training run each.** No cross-validation and no repeat run.
- **Validation is a tuning set.** The thresholds were tuned on it, and nnU-Net tracked it during
  training (the final checkpoint is used, not the best one).

Runs: `outputs/ultrabones-nnunet3d-v1-val`, `outputs/ultrabones-nnunet3d-v1-test`,
`outputs/ultrabones-dynunet-v1-val-prob` and `outputs/ultrabones-dynunet-v1-test-prob`, each also under
`outputs/` in the private bucket, with the model at `outputs/nnunet/Dataset502_UltraBonesBone3D`
(`checkpoint_final.pth` sha256 `33ff800d…41d6ec`).

Provenance of this result:

- **Training export.** Dataset502 was exported from commit 351afef with uncommitted changes
  (`git_dirty: true` in the model's `fold_0/sonovision_training.json`). 351afef has no
  `nnunet.organ_name`. The uncommitted change is saved beside the export run as
  `outputs/nnunet-export-ultrabones/git_diff.patch` (sha256 `3540aede…5e9e`); its changed lines equal
  those of commit d1812f5 of `feat/nnunet-ultrabones` (PR #30) in the four files it touches (the `organ_name` line and the
  two new configs). The export was not repeated from a clean commit.
- **Evaluations.** Each run records a clean commit in its `environment.json`.
  `ultrabones-nnunet3d-v1-val`, `ultrabones-nnunet3d-v1-test` and `ultrabones-dynunet-v1-test-prob`
  record 8f9c821, `feat/nnunet-ultrabones` before it was rebased onto main; the rebase changed none of
  the branch's files. `ultrabones-dynunet-v1-val-prob`, the run behind the DynUNet validation row and its tuned
  0.25, records 45f50be, an earlier version of that branch. Between 45f50be and 8f9c821 one file on
  the DynUNet evaluation path differs, `src/sonovision/cli/common.py`: the check that refuses a
  model's training subjects moved in front of the per-case loop. The DynUNet segmenter, the pipeline,
  the reconstruction, scoring and data code and the `ultrabones_train` configs are identical in the
  two commits (`git diff 45f50be 8f9c821` lists 8 files; the others are nnU-Net code, its config,
  tests and this page). That run was not repeated at 8f9c821.
- **Model folder's `dataset.json`.** It still ends "DUA-bound data": the export predates
  `nnunet.data_terms`, and the trained model's file was left as it is. UltraBones100k is CC BY 4.0. A
  new export of Dataset502 writes the CC BY note, changes the export digest and needs `prepare` again.
- **Threshold files.** The tuner's output is `<run>/threshold.json`. The two used here were written by
  the tuner at eb5560f, which did not yet record the model's hash, so
  `scripts/score_threshold_variants.py` warns that it cannot check the model for them. Each validation
  run therefore also holds a `threshold_record.json`: the checkpoint hash, the hash of every
  probability volume the threshold was tuned on and the hash of `threshold.json`. It was written once
  by a script that is not in the repository
  (`outputs/validation-20261130/nnunet-ultrabones/threshold_record.py`), so rerunning the tuner does
  not recreate it. The tuner on main (since PR #25) writes the model's hash into `threshold.json` itself.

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

# 4. Evaluate like any segmenter: same split, kidneys, threshold and largest-component step.
#    Validation first, then the test kidneys once. seg.save_probability=true keeps the probabilities
#    that the threshold tools read.
MODEL=outputs/nnunet/Dataset501_TrustedKidney3D/nnUNetTrainer_250epochs__nnUNetResEncUNetMPlans__3d_fullres
sonovision-evaluate data=trusted recon=compounding seg=nnunet split=val seg.model_dir=$MODEL \
    seg.save_probability=true hydra.run.dir=outputs/trusted-nnunet3d-v1-val
sonovision-evaluate data=trusted recon=compounding seg=nnunet split=test seg.model_dir=$MODEL \
    seg.save_probability=true hydra.run.dir=outputs/trusted-nnunet3d-v1-test-lcc

# 5. Neural-volume rows: one test kidney at a time, rendered from its saved reconstruction
#    checkpoint (no refit). Experiments: trusted_implicitvol, trusted_ultranerf, trusted_ultragauss
#    and trusted_ultragauss_300k (the UltraGauss ones with recon.snapshot_minutes=[]).
sonovision-evaluate +experiment=trusted_implicitvol "subjects=[263L]" \
    recon.checkpoint_path=outputs/trusted-implicitvol-test/reconstruction_training/263L/last.ckpt \
    seg=nnunet seg.model_dir=$MODEL seg.save_probability=true \
    hydra.run.dir=outputs/postseg-implicitvol-nnunet3d-lcc
```

The scripts that ran the rows of the result below loop these commands over the 8 test kidneys
(`outputs/validation-20261130/trusted-implementation/eval_nnunet3d.sh` and
`outputs/validation-20261130/coordinator/eval_ultragauss300k_nnunet.sh`; `outputs/` is not in Git).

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
- the largest 26-connected component, as for the other learned segmenters (the threshold baseline
  keeps a 6-connected one).

nnU-Net's own post-processing is not used. `save_probability=true` writes
`foreground_probability.nii.gz` so a run can be rescored at other thresholds.

For 3D, augmentation keeps nnU-Net's defaults, including mirroring along all three axes; this is
standard nnU-Net. For 2D frames, `nnUNetTrainer_250epochs_lateralMirror`:

- mirrors only the lateral (column) axis in training and at inference;
- limits rotation to ±15°, because a 180° rotation would flip depth.

## TRUSTED kidney result (fixed split, 2026-11-30)

Status: measured once (one model, one unseeded training run) and audited on 2026-12-01. The audit found no error in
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
  Each row was scored once. The compounding, UltraGauss-100k and Ultra-NeRF rows started after the
  validation run had finished; the Ultra-NeRF row was finished on 2026-12-01 (five of its kidneys,
  00:00 to 00:07 UTC). The ImplicitVol row ran at the same time as validation (both 13:42 to 13:53
  UTC on 2026-11-30). Nothing at threshold 0.5 was chosen from validation, so the order
  does not change the table. The UltraGauss-300k row was added on 2026-12-02.
- **Comparison.** The DynUNet of `docs/results_trusted.md`, through the same pipeline: same split,
  same 10 % withheld frames, same reconstruction settings, same threshold and largest-component step.
  For the four neural rows both segmenters read the volume rendered from the same saved
  reconstruction checkpoint.

Whole-organ Dice on the 8 test kidneys, mean ± SD over kidneys (the spread over the 8 kidneys, not
an uncertainty of the mean):

| Volume | nnU-Net | DynUNet † | Difference [95 % interval] ‡ | nnU-Net MSSD / HD95 mm | DynUNet MSSD / HD95 mm |
|---|---|---|---|---|---|
| compounding | 0.920 ± 0.030 | 0.795 ± 0.065 | +0.124 [0.095, 0.154] | 1.4 / 4.3 | 4.6 / 23.7 |
| ImplicitVol | 0.917 ± 0.032 | 0.735 ± 0.085 | +0.182 [0.152, 0.231] | 1.5 / 4.5 | 6.6 / 35.4 |
| UltraGauss-100k, 1 h | 0.918 ± 0.030 | 0.772 ± 0.072 | +0.146 [0.114, 0.182] | 1.5 / 4.4 | 5.5 / 29.0 |
| UltraGauss-300k, 1 h | 0.921 ± 0.029 | 0.780 ± 0.079 | +0.141 [0.097, 0.177] | 1.4 / 4.4 | 5.2 / 27.7 |
| Ultra-NeRF | 0.879 ± 0.066 | 0.473 ± 0.159 | +0.407 [0.312, 0.505] | 2.2 / 7.0 | 9.4 / 35.0 |

- † The DynUNet row is seed 0, the best of its three seeds on these kidneys (0.795, 0.743, 0.783 on
  compounding; mean 0.774). Against seeds 1 and 2 the difference on compounding is +0.195 and
  +0.145 per patient (+0.177 and +0.136 per kidney), 6 of 6 patients.
- ‡ The difference is the mean over the 8 kidneys. Its interval is a paired bootstrap that
  resamples the 6 patients, as given in the erratum of the audit report (all 6^6 resamples; the
  UltraGauss-300k row, added later, was computed the same way). The project's own function
  (`sonovision.eval.paired.paired_bootstrap` with `groups`, see [evaluation.md](evaluation.md);
  10,000 resamples, seed 0) gives the same bounds within 0.002.
- Weighted by patient instead (the kidneys of one patient averaged first), the audit gives +0.133
  [0.096, 0.170] on compounding, +0.197 [0.146, 0.248] on ImplicitVol, +0.157 [0.114, 0.199] on
  UltraGauss-100k and +0.406 [0.242, 0.571] on Ultra-NeRF: the 95 % t-interval on the 6 patient
  means. The same calculation gives +0.152 [0.102, 0.202] on UltraGauss-300k.
- The nnU-Net is higher for 6 of 6 patients (8 of 8 kidneys) in every row. The exact sign-flip test
  on patients gives p = 0.031, the smallest value 6 patients allow.
- Validation (9 kidneys, compounding, same scoring): 0.889 against 0.818.
- A threshold tuned on the validation kidneys (0.20, at the edge of the grid, on a flat curve) gives
  0.923 on compounding, 0.919 on ImplicitVol, 0.921 on UltraGauss-100k and 0.890 on Ultra-NeRF. It
  is a secondary result; the table uses 0.5. The threshold was tuned on 2026-12-01 00:18 UTC, after
  the test scores at 0.5 had been read. The UltraGauss-300k row has no tuned value.

What the result supports:

- On resliced TRUSTED sweeps with this split, the nnU-Net pipeline segments the 8 test kidneys
  clearly better than the DynUNet pipeline, for every patient and in every reconstruction.
- **About 0.90 is the figure to expect on unseen TRUSTED kidneys**, not 0.92. Over all 17 held-out
  kidneys (validation and test, 12 patients) the mean is 0.904, with a 95 % patient-clustered
  bootstrap interval of 0.865 to 0.931 (the audit's erratum; weighted by patient it is 0.907, with
  a t-interval of 0.875 to 0.939). The 9 validation kidneys in this figure were nnU-Net's own
  validation set during training and the set the secondary threshold was tuned on; the final
  checkpoint and threshold 0.5 were used, so nothing was selected on them. Kidneys with lesions
  score lower: the two in validation reach 0.73 and 0.81, and the test set has none.

Limits:

1. **Sweep placement comes from the expert mask.** The sweeps are resliced around the mask's
   bounding box, so the whole kidney always lies inside the swept volume. The result does not depend
   on the kidney being centred: with the box shifted, loosened, or centred from the scan volume
   instead of the mask, the audit measures 0.902, 0.909 and 0.897. The position alone carries
   information: a predictor that ignores the image and pastes the mean training mask at that anchor
   scores 0.58. The result does depend on the kidney being complete: a kidney with more than 3 % of
   its volume outside the swept volume loses 2.6 to 10.1 points (7 cases), and one with 0.5 to 3 %
   outside loses 0.5 to 1.2 (5 cases). With under 0.5 % outside the loss is 0.3 to 0.6 (4 cases).
   For kidneys fully inside, the loss ranges from -0.2 (a small gain) to 1.4 points (8 cases; 721L
   loses 1.4 in the loosened variant). Each variant is one draw per kidney.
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
   larger GPU. The table cannot say which of these matters. One has been measured on the 9
   validation kidneys: with test-time mirroring off the nnU-Net scores 0.887 against 0.889, a
   difference of -0.0025 (patient-clustered interval -0.0051 to +0.0019, sign-flip p = 0.53 over 6
   patients; `outputs/trusted-nnunet3d-v1-val-nomirror`,
   `outputs/validation-20261130/paired_val_3d_mirroring.json`). The model's prediction step alone
   takes 0.38 s instead of 1.83 s per kidney on an RTX 2070
   (`outputs/trusted-nnunet3d-v1-val-nomirror.timing.json`). The training-data difference is the
   subject of the pending ablation below.
5. **Small sample, one run.** 6 patients, and no seed variance for the nnU-Net. The test kidneys
   were also looked at during the DynUNet false-positive diagnosis of 2026-11-29, which led to the
   largest-component step and to this retraining, so the test set is not untouched.
6. **Not comparable with the TRUSTED paper.** The paper reports 0.807 for nnU-Net on the source
   volumes, from 5-fold cross-validation over all 59 kidneys with its own pipeline; this is one fixed
   split. The gap is not explained. Input resolution at inference is not the reason: on the true
   volumes of the test kidneys the model scores 0.913, and 0.914 when they are squashed to 128³ and
   back. Training at 128³, as the paper does, was not tested. The absence of lesion kidneys in test
   explains 1 to 2 points, not 11. The paper's 5-fold
   protocol (`nnunet.protocol=trusted_cv`) has not been run, so this result must not be described as
   better than the paper's. Cross-validation is deferred: a plan and a 5-epoch pilot of one fold
   exist under `outputs/validation-20261130/compute-followup/`, and no fold has been trained.

Records: runs `outputs/trusted-nnunet3d-v1-val`, `outputs/trusted-nnunet3d-v1-test-lcc` and
`outputs/postseg-<method>-nnunet3d-lcc`; model `outputs/nnunet/Dataset501_TrustedKidney3D`; audit
`outputs/audit-nnunet-report/report.md`, with a dated erratum and two additions at its end.
`outputs/` is not in Git; the runs and the model are in the private bucket.

Provenance of this result:

- **Export.** Dataset501 was exported at commit 1a9c251, clean (`outputs/nnunet-export-fixed`).
- **Model.** `checkpoint_final.pth` sha256 `77f6df07…838a0e`. Its training record
  (`fold_0/sonovision_training.json`) predates the `status` field described under "More
  safeguards" and records no seed (the model was trained unseeded); it does list the train and
  validation subjects.
- **Runs.** The validation run records commit 2b8fe65, clean. The folders of the compounding test
  run and of the ImplicitVol, UltraGauss-100k and Ultra-NeRF rows record 2b8fe65 with uncommitted
  changes to `src/sonovision/cli/nnunet.py` and `tests/integration/test_nnunet.py`, saved as
  `git_diff.patch`. Each neural-volume row was scored one kidney per invocation into one folder, so
  its record is that of the last kidney only. The UltraGauss-300k run records 9d00399, clean.

### Source-only segmenter (Dataset509, 2026-12-02)

Status: measured once (one model, one seed). It is a development result like the table above: the
test kidneys had been looked at before it was trained. Limits 1, 2 and 5 apply to it as well
(sweep placement, resliced sweeps, small sample); the numbers inside limits 3 and 6 were measured on
the Dataset501 model only, and limit 4 concerns the DynUNet comparison, which this section does not
make.

Why it was run: both segmenters of the table above saw compounded volumes in training and no neural
volume, so their rows measure how a compounding-trained model transfers to each reconstruction and
favour compounding by an unknown amount. This model saw no reconstruction of any method.

What was run:

- **Model.** Dataset509_TrustedKidneySourceOnly, derived unchanged from Dataset501 (same case pool,
  fingerprint and plan). Arm `src_only` trains on the source volumes of the 42 training kidneys only
  and uses the source volumes of the 9 validation kidneys as nnU-Net's validation set. Same plan and
  trainer as the model above (`nnUNetPlannerResEncM`, `3d_fullres`, `nnUNetTrainer_250epochs`,
  patch 128×112×160, batch 2). Seed 1729 fixes the initial weights, which are the same as those of
  the ablation arms below. Trained on a local RTX 3080; the Dataset501 model was trained unseeded on
  an L4. Training ended on 2026-12-02 at 10:55 UTC.
- **Scoring.** Fixed before training
  (`outputs/validation-20261130/coordinator/source-only-record.md`): final checkpoint, threshold 0.5
  (argmax), largest component, test-time mirroring on, no threshold tuning. Validation (9 kidneys,
  compounding) first, then the 8 test kidneys once on compounding, on the saved ImplicitVol,
  UltraGauss-100k, UltraGauss-300k and Ultra-NeRF volumes (nothing refitted), and on the source
  volumes.
- **Comparison.** Planned before training: each row against the Dataset501 row of the table above,
  and the compounding row against the two ablation arms below (not yet done; the ablation's scores
  are not checked). Added after scoring had finished: each reconstruction and the source volumes
  against compounding under the same model. Paired bootstrap that resamples the 6 patients (10,000
  resamples, seed 0) on the per-kidney differences, and the exact sign-flip test on the 6 patient
  means (smallest attainable p = 0.031). Which of the two decides a claim is under review
  ([evaluation.md](evaluation.md)); both are given.

Whole-organ Dice on the 8 test kidneys, mean ± SD over kidneys:

| Volume | Source-only | Dataset501 (table above) | Source-only minus Dataset501 [95 % interval], p | Minus compounding, source-only model [95 % interval], p | Source-only MSSD / HD95 mm |
|---|---|---|---|---|---|
| compounding | 0.899 ± 0.055 | 0.920 ± 0.030 | -0.021 [-0.046, -0.005], p = 0.062 | (reference) | 1.8 / 5.5 |
| ImplicitVol | 0.895 ± 0.065 | 0.917 ± 0.032 | -0.022 [-0.055, -0.003], p = 0.094 | -0.004 [-0.014, +0.003], p = 0.50 | 1.9 / 5.8 |
| UltraGauss-100k, 1 h | 0.899 ± 0.056 | 0.918 ± 0.030 | -0.020 [-0.046, -0.004], p = 0.062 | 0.000 [-0.002, +0.003], p = 1.0 | 1.8 / 5.4 |
| UltraGauss-300k, 1 h | 0.900 ± 0.055 | 0.921 ± 0.029 | -0.021 [-0.047, -0.006], p = 0.062 | +0.001 [-0.005, +0.006], p = 1.0 | 1.8 / 5.6 |
| Ultra-NeRF | 0.825 ± 0.074 | 0.879 ± 0.066 | -0.055 [-0.069, -0.040], p = 0.031 | -0.074 [-0.115, -0.030], p = 0.031 | 3.2 / 11.9 |
| source volumes | 0.908 ± 0.043 | 0.913 ± 0.041 | -0.005 [-0.021, +0.005], p = 0.72 | +0.009 [-0.002, +0.027], p = 0.28 | not measured |

- The source-volume row uses part (a) of the audit's `truevol.py` line for line, with only the model
  folder changed: the whole source volume at 1 mm, threshold 0.5, largest component, Dice on the raw
  lattice. It computes Dice only. Its Dataset501 value, 0.913, is the audit's (limit 6).
- Validation (9 kidneys, compounding): 0.865 ± 0.078 against 0.889 ± 0.073 for Dataset501, -0.025
  [-0.036, -0.015], p = 0.031, lower on 8 of 9 kidneys.
- MSSD and HD95 are higher (worse) for the source-only model than for Dataset501 in every
  reconstruction row and in validation.
- In the four reconstruction rows the source-only model is lower than Dataset501 on 6 or 7 of 8
  kidneys (Ultra-NeRF: 8 of 8).

What the result supports:

- **Without compounded volumes in training, no neural volume scores measurably above compounding
  either.** On average ImplicitVol is 0.004 below compounding, UltraGauss-100k level with it and
  UltraGauss-300k 0.001 above it, and every interval of those differences includes zero (per kidney
  the differences range from -0.030 to +0.013). Ultra-NeRF is lower than compounding on 8 of 8
  kidneys. This is the same picture as the table above, so the near-tie there does not depend on
  training on compounded volumes. It does not remove the training-domain caveat: a model trained on
  source volumes is not neutral either, because compounding is the reconstruction closest to the
  source volume (3D SSIM 0.945 on the common support, against 0.913 to 0.933), and this is one seed.
  It does not rank compounding, ImplicitVol and UltraGauss against each other.
- The Dataset501 model scores about 2 points higher on every reconstruction, and about 5 on
  Ultra-NeRF; on the source volumes the two are within 0.005. Whether the 2-point differences count
  as shown depends on the claim rule: their intervals exclude zero, while their patient-level p is
  0.062 to 0.094 (Ultra-NeRF 0.031). The cause is not isolated. Besides adding the reconstructions,
  the two models differ in training-set size (84 cases against 42), seed, GPU and the code version
  the rows were scored with. The closest controlled comparison is this model against the ablation's
  `mixed` arm (same seed and initial weights, same training cases plus the reconstructions; it still
  differs in GPU and set size), which is planned and not yet done.

Records (under `outputs/`, not yet in the bucket; `V/` = `outputs/validation-20261130/`):

- Runs `study509-src_only-val`, `study509-src_only-test-lcc`,
  `study509-src_only-postseg-<method>-lcc` and `study509-src_only-truevol/truevol.json`; model
  `nnunet/Dataset509_TrustedKidneySourceOnly`.
- Scripts `V/coordinator/score_source_only.sh` (validation, test and neural rows; log
  `study509/score.log`) and `V/coordinator/truevol_src_only.py` (source-volume row).
- Paired statistics `V/coordinator/source-only/*.json`. The two source-volume files
  (`test_source_volume.json`, `within_source_volume.json`) were computed from per-kidney files that
  are kept in `V/coordinator/source-only/truevol-inputs/`; the paths written inside them point to a
  temporary copy of the same files.

Provenance:

- **Code.** 2da3708 on the branch `feat/nnunet-source-ablation`, not on main (it adds
  `sonovision-nnunet derive`, `--arm` and `--seed`). The validation and compounding test folders
  record 2da3708, clean. Each neural-volume folder's record is that of its last kidney only (as for
  Dataset501); `score_source_only.sh` refuses to start unless the code is at 2da3708 and clean, and
  `study509/score.log` records that commit. The source-volume row has no run record: it was run with
  `truevol_src_only.py` on the same checkpoint.
- **Model.** `checkpoint_final.pth` sha256 `4b28b093…39ff8d`.

### Pending as of 2026-12-02 (no result yet)

One study has finished but is not yet checked, and one is deferred. Nothing in this section is a
result.

- **Source-data ablation (Dataset503_TrustedKidneySourceAblation).** It tests limit 4's
  training-data difference. Two new trainings start from the same seed (1729) and identical initial
  weights, with the plan of the model above: arm `rec_only` trains on the 42 reconstructions, arm
  `mixed` on those plus the 42 source volumes (84 cases). Both use the same 9 reconstruction cases
  as nnU-Net's validation set. Neither arm is the model of the table, which was trained unseeded.
  Both trained on the AWS L4 and finished on 2026-12-02, and their compounding rows were scored the
  same day. Those scores are not quoted until an independent check of the scoring is done; the
  neural-volume rows and the tuned secondary have not been run. The
  scoring was fixed before any arm was scored (the rows in the study plan before training, the
  threshold grid on 2026-12-02): final checkpoint, threshold 0.5 with the largest component,
  mirroring on, validation before test, the 8 test kidneys once on compounding and on the saved
  ImplicitVol, UltraGauss-100k and Ultra-NeRF volumes, with a validation-tuned threshold (grid 0.20
  to 0.80) as a secondary. It is one paired initialisation and will not show seed robustness. The
  code is on the branch `feat/nnunet-source-ablation`, not on main (it adds `sonovision-nnunet
  derive`, `--arm` and `--seed`). Runs are `outputs/study503-<arm>-*`, the models
  `outputs/nnunet/Dataset503_TrustedKidneySourceAblation`.
- **Five-fold cross-validation.** Deferred (limit 6).

## AWS

Train on the L4 instance (see `docs/compute.md`).

- **Data in:** upload the exported raw dataset with
  `aws s3 sync data/nnunet/raw s3://<bucket>/data/nnunet/raw`, then pull it on the instance.
- **Models out:** `sonovision-sync` never uploads `*.pth`, because it keeps foundation-model weights
  out of the bucket. Push trained nnU-Net folders explicitly instead:
  `aws s3 sync outputs/nnunet s3://<bucket>/outputs/nnunet`. These are TRUSTED-trained models, which
  are allowed in the private bucket like DynUNet checkpoints; MedSAM2 weights never are.
- **Stop the instance** when training ends.
