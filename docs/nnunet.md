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
  names a DUA (for example `+experiment=ultrabones_nnunet data=trusted`). It logs a warning for the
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

Two limits of these tools for nnU-Net models (`src/sonovision/eval/thresholds.py`, not changed here):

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
  those of commit d1812f5 of this branch in the four files it touches (the `organ_name` line and the
  two new configs). The export was not repeated from a clean commit.
- **Evaluations.** Each run records a clean commit in its `environment.json`.
  `ultrabones-nnunet3d-v1-val`, `ultrabones-nnunet3d-v1-test` and `ultrabones-dynunet-v1-test-prob`
  record 8f9c821, this branch before it was rebased onto main; the rebase changed none of the branch's
  files. `ultrabones-dynunet-v1-val-prob`, the run behind the DynUNet validation row and its tuned
  0.25, records 45f50be, an earlier version of this branch. Between 45f50be and 8f9c821 one file on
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
  not recreate it. The tuner at this branch's head writes the model's hash into `threshold.json` itself.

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

## AWS

Train on the L4 instance (see `docs/compute.md`).

- **Data in:** upload the exported raw dataset with
  `aws s3 sync data/nnunet/raw s3://<bucket>/data/nnunet/raw`, then pull it on the instance.
- **Models out:** `sonovision-sync` never uploads `*.pth`, because it keeps foundation-model weights
  out of the bucket. Push trained nnU-Net folders explicitly instead:
  `aws s3 sync outputs/nnunet s3://<bucket>/outputs/nnunet`. These are TRUSTED-trained models, which
  are allowed in the private bucket like DynUNet checkpoints; MedSAM2 weights never are.
- **Stop the instance** when training ends.
