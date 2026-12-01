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

- Each train or val record contributes one case, `{record}_rec`: the compounding reconstruction of all
  its frames, labelled with the voxelised CT bone model. UltraBones100k has no source ultrasound
  volume, so there is no `_ref` case (`nnunet.sources=[reconstruction]`).
- Label 1 is named `bone` (`nnunet.organ_name`). `seg=nnunet_bone` names the class the same way and
  switches the largest-component step off, like `seg=dynunet_bone`: the reference holds several bones.
- UltraBones100k is CC BY 4.0, not DUA-bound. Its exports and models still live only under `data/`,
  `outputs/` and the private bucket.

```bash
sonovision-nnunet-export +experiment=ultrabones_nnunet \
    nnunet.splits_file=outputs/ultrabones-dynunet-v1/splits.json hydra.run.dir=outputs/nnunet-export-ultrabones
sonovision-nnunet prepare --dataset 502
sonovision-nnunet train --dataset 502
sonovision-evaluate +experiment=ultrabones_nnunet split=test \
    seg.model_dir=outputs/nnunet/Dataset502_UltraBonesBone3D/nnUNetTrainer_250epochs__nnUNetResEncUNetMPlans__3d_fullres
```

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
