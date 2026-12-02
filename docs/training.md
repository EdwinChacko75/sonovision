# Adapted DynUNet segmentation baseline

This educational baseline uses MONAI's three-level 3D DynUNet in a PyTorch Lightning module.
It is an **adapted reimplementation**, not official nnU-Net. It has no dataset fingerprinting,
automatic planning or spacing normalization, cross-validation ensemble, or nnU-Net training
schedule. Training smoke tests establish software execution, not anatomical performance.
MONAI is an optional `sonovision[monai]` dependency; no pretrained weights are downloaded.

## Data and label protocol

`SegmentationDataModule` splits **subjects** before loading training data. `setup("fit")`
prepares only train and validation subjects; test subjects are excluded. Every image is
reconstructed from that subject's 2D frames and calibrated poses using the supplied reconstructor.
The reconstruction grid is derived from the sweep. Frame masks and synthetic phantom parameters
are stripped before reconstruction, and reference intensity volumes are never used.

This data module accepts **synthetic datasets**, and real datasets whose adapter declares
`reference_labels_trainable = True` (TRUSTED, SegThy and UltraBones100k, each released for supervised
segmentation research). The manifest (`training_data.json`) records which kind supervised the run.
Simulated labels are software-fixture targets, recorded as `target_source: simulated_training_labels`
with `synthetic_supervision: true`; a real dataset's reference labels are recorded as
`target_source: dataset_reference_labels` with `synthetic_supervision: false`. Validation labels
monitor held-out subjects; test labels are reserved for final evaluation. The reference volumes of
any other real `SweepCase` remain evaluation-only and are refused as supervision by this adapter.
Labels never select a reconstruction grid or tune/reconstruct an individual subject.
Nearest-neighbour physical resampling places simulated labels on the already reconstructed
grid. Missing reference support and patch padding receive ignore value `-1`.

The default two classes are background and `whole_organ`: all positive tissue IDs merge into 1.
For the generic synthetic phantom this includes organ parenchyma, vessels and cysts. This
baseline makes no individual vessel/cyst label claim. Multiclass mode preserves original IDs;
set `whole_organ=False`, `num_classes=4`, and explicit names `{1: organ, 2: vessel, 3: cyst}`
for this phantom. IDs must be contiguous within `0..num_classes-1`. The synthetic phantom is
neither a validated acoustic simulator nor an anatomical liver model.

Reconstructions are reused from the reconstruction cache (`configs/cache/default.yaml`,
[architecture](architecture.md#persistence-and-reproducibility)) when an entry with the same
method, parameters and exact frames exists; otherwise they are computed and stored. The manifest
records the cache mode and, per subject, whether the volume was a hit and which run produced it
(`training_data.json`). A cache hit yields the same tensors as a fresh reconstruction.

Training uses seeded spatial crops and joint image/target flips. Seed, epoch and patch index
fully determine each crop/augmentation. Validation uses whole volumes through sliding-window
inference. Subjects with no overlapping label reference support fail explicitly. There is no
reference-intensity/oracle training mode. The data module retains subject splits, grids,
reconstruction provenance and target support counts in its JSON-compatible `manifest`.

## Model and inference

`SegmentationModule` accepts channel filters, patch size, class count/names, `dice_ce`, `dice`
or `ce` loss, `adamw`, `adam` or `sgd` optimizer, learning rate, decay and loss weights.
All losses exclude ignore voxels. Soft Dice excludes background and averages foreground
classes; smoothing is `1e-5`. An entirely unlabelled patch gives a differentiable zero loss.
Validation hard Dice omits both-empty foreground classes from the logging monitor; the
separate evaluation package reports undefined metrics explicitly.

The network downsamples twice by two. Each patch dimension must be at least 8 and divisible
by 4. Intensity scale is the existing `[0,1]` convention; no data-dependent normalization is
learned from validation/test subjects. Inference uses Gaussian-blended MONAI sliding windows,
padding arbitrary shapes then cropping logits back to the exact source array shape.
`DynUNetSegmenter` returns labels on the original grid, including origin, orientation and
spacing. It requires a checkpoint and rejects incompatible configured model hyperparameters.
Lightning checkpoints contain plain hyperparameters and load with `weights_only=True`.
The inference adapter records the checkpoint SHA-256 alongside its path in result provenance.

## Run the CPU software smoke

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/sonovision-train +experiment=synthetic_train_smoke device=cpu
```

The configured tiny model performs two actual optimizer steps and validation. This is too
little training to claim useful segmentation accuracy. The CLI saves a checkpoint and run
metadata; use its reported checkpoint path for inference:

```bash
.venv/bin/sonovision-segment +experiment=synthetic_smoke seg=dynunet_tiny \
  seg.checkpoint_path=/absolute/path/to/trained.ckpt device=cpu
```

Python integration is also explicit:

```python
from lightning.pytorch import Trainer
from sonovision.data.datasets.synthetic import SyntheticSweepDataset
from sonovision.recon.compounding import CompoundingReconstructor
from sonovision.training.seg_data import SegmentationDataModule
from sonovision.training.seg_module import SegmentationModule

model = SegmentationModule(filters=(4, 8, 16), patch_size_zyx=(16, 16, 16))
data = SegmentationDataModule(
    SyntheticSweepDataset(n_subjects=3), CompoundingReconstructor(), seed=0,
    patch_size_zyx=model.patch_size_zyx,
)
trainer = Trainer(accelerator="cpu", devices=1, max_steps=2, max_epochs=1)
trainer.fit(model, datamodule=data)
trainer.save_checkpoint("trained.ckpt")
restored = SegmentationModule.load_from_checkpoint("trained.ckpt", weights_only=True)
```

The unit suite runs real CPU optimizer steps, finite train/validation metrics, checkpoint
reload and bit-identical sliding-window predictions, plus rotated anisotropic grid preservation.
A separately marked GPU smoke runs only with CUDA. Real-data supervision is admitted per dataset (see the top of this page), and DynUNet models
have been trained on TRUSTED and UltraBones100k (`docs/results_trusted.md`, `docs/datasets.md`). Validation on
freehand kidney ultrasound remains future work. Official nnU-Net v2 is integrated separately ([nnunet.md](nnunet.md)).

## Visual error monitoring

Enable `diagnostics.enabled=true` with the visualization extra installed; the training smoke
preset enables it automatically. `ValidationDiagnostics` observes the predictions already
computed by `validation_step`, without another network pass, target-dependent fitting or
access to test subjects. Training loss/validation loss/Dice definitions remain unchanged.

Artifacts under `<run>/diagnostics/`:

```text
selection.json                 # fixed validation IDs and selection rule
history.json                   # per-epoch scalar monitors, null if validation did not run
curves.png                     # losses and validation Dice
index.html                     # local HTML gallery, no server required
epoch_0000/case_00.png          # three orthogonal input/target/prediction/error rows
epoch_0000/case_00.json         # subject, epoch, grid, classes, slice indices, full-volume counts
```

The first `diagnostics.max_cases` validation IDs in persisted split order are selected; default
two. Slice positions are the centre of the target foreground bounding box (grid centre if empty),
so they stay fixed across epochs and do not track the model's predictions. These are voxel-index
views, not inferred anatomical axial/sagittal/coronal orientations. JSON retains physical geometry.
Red errors are foreground false positives, blue false negatives, magenta wrong tissue IDs where
both sides are foreground, and grey ignored support/padding (`-1`). Background remains visible
under label overlays; error counts describe the entire volume, not just displayed slices.

`diagnostics.every_n_epochs=5` limits image exports to every fifth epoch; curves/history update
each completed training epoch. Sanity-validation images are omitted. Skipped validation epochs
have null validation monitors, never stale repeated scores. A validation pass with only both-empty
foreground cases also leaves its Dice monitor null rather than repeating a prior value. TensorBoard receives image tags
`validation/case_00`, etc., with epoch as the image step; scalar loss logging keeps optimizer steps.
Reports are written only on rank zero. A validation batch limit or distributed sharding can mean
that some selected IDs are not visited on that rank; only actually observed cases are exported.

Use a new run directory each time. Checkpoint continuation/history merging is not implemented
by this callback. This is bounded case sampling, not exhaustive visual inspection of every voxel
or subject. Full testing remains a separate checkpoint-inference/evaluation job; inspect validation
throughout development and reserve test subjects for final assessment.

The two-epoch README example executes four optimizer steps on generated phantoms, providing
real changing predictions and curves without claiming useful anatomical training.

## Sources and license

MONAI is an Apache-2.0 dependency, used through its installed Python API; no research repository
or model weights are vendored. The baseline architecture comes from the
[MONAI DynUNet source](https://github.com/Project-MONAI/MONAI/blob/dev/monai/networks/nets/dynunet.py).
See the [MONAI sliding-window source](https://github.com/Project-MONAI/MONAI/blob/dev/monai/inferers/utils.py)
and [Lightning checkpoint documentation](https://lightning.ai/docs/pytorch/stable/common/checkpointing_basic.html)
for the library behavior used here. These links are upstream references; environment versions
are recorded with experiment outputs. All SonoVision outputs remain educational only, never
for diagnosis or commercial use.

## 2D frame models (frames route)

The frames route (`docs/evaluation.md`, "Frames route") needs a model that labels single frames. Four
are implemented. None is prompted, and all see only the mask-free fitting frames at inference.

| Config (`seg=`) | Model | Weights it starts from | Trained with |
|---|---|---|---|
| `frames_dynunet` | 2D MONAI DynUNet: the 3D baseline's family, loss and optimiser in 2D. The **parity control** | none | `sonovision-train-frames` |
| `frames_nnunet2d` | Official nnU-Net v2 `2d` (ResEnc M plans) | none | `sonovision-nnunet` |
| `frames_resnet34unet` | U-Net on a ResNet-34 encoder (segmentation-models-pytorch) | ImageNet (torchvision, BSD-3) | `sonovision-train-frames` |
| `frames_sam2unet` | SAM 2.1 Hiera-Tiny encoder with a U-Net decoder, prompt-free | SAM 2.1 (Apache-2.0), or MedSAM2 (research use only) | `sonovision-train-frames` |

Only `frames_nnunet2d` is official nnU-Net. The other three are adapted models in one Lightning module
(`training/frame_seg_module.py`, `model.backbone: dynunet2d | smp_unet | sam2_unet`).

### What every frame model shares

- **Data.** Every frame and frame mask of the train subjects; the validation subjects' frames for
  monitoring and selection. Test subjects are never loaded (`setup("test")` raises, and the nnU-Net
  export never reads them). `training.splits_file` pins the split to an earlier run's `splits.json`;
  the TRUSTED experiments pin the 3D DynUNet's, so every model sees the same 42 train kidneys. A
  mismatch is an error.
- **Frames.** The native lattice (TRUSTED: 160 × 128 px at 0.6 mm). The checkpoint records the
  lattice, and inference refuses any other. Probabilities always come back on that lattice:
  `input_policy: native` zero-pads to the network's stride multiple and crops back;
  `pad_square_resize` pads to a square, resizes to `input_size`, and resizes and crops the logits back.
- **Depth is never flipped.** Attenuation and shadowing are ordered along depth. Flips are lateral
  only, rotations are bounded (15° in the recipes, below 90° by validation), and the nnU-Net trainer
  mirrors the lateral axis only, in training and at test time.
- **Frame cache.** `training.frames_cache_dir` keeps each subject's frames, masks and sweep ids, so
  seeds, models and the nnU-Net export reslice each kidney once (about a minute each on TRUSTED).
- **Training subjects are refused at evaluation.** A frames-route run on a subject the frame model
  trained on stops with an error. The subjects travel inside the checkpoint (older checkpoints: the
  `training_data.json` of their training run, so keep such a checkpoint in its run folder). A model
  that names no training subjects is scored with a logged warning, and its runs record
  `frame_segmentation.frame_segmenter.training_subjects_known: false`.

### Lightning models (`sonovision-train-frames`)

- **Augmentation** (`training.aug`). The default is the parity recipe: a lateral flip with
  probability 0.5. The pretrained models add gain, gamma, a depth gain ramp, blur, speckle, and one
  rotation, scale and translation, matched to nnU-Net's intensity family so the models differ by
  model, not augmentation. Zero-fill stays zero, and targets are resampled nearest-neighbour.
  `training.aug=null` turns augmentation off.
- **Pretrained weights** (`model.pretrained_weights`). Read from a local file under
  `paths.weights_dir` and **never downloaded**: a missing file is an error that names the file and its
  source. Fetch the file by hand; `weights/` is gitignored and weights are never committed or pushed.
  The record (name, source URL, SHA-256, licence, `research_only`) is kept in the checkpoint and in
  every run's metadata (`frame_segmentation.frame_segmenter.pretrained_weights`). MedSAM2 weights are
  research-only and carry `research_only: true`. Loading a checkpoint never needs the weight file.
- **Checkpoints.** Both keys default to `null` (only `last.ckpt`). The parity recipe sets
  `training.checkpoint_every_n_epochs: 5`. The ResNet-34 and SAM 2 recipes set
  `training.checkpoint_every_epoch_until: 30` and `checkpoint_every_n_epochs: 5`, which keep
  `checkpoints/epochNNN.ckpt` (weights only; `NNN` is the zero-based epoch) every epoch to 30 and every
  5 after, beside `last.ckpt`. `training_curve.json` has every epoch's `val/dice2d_pooled` (foreground
  Dice pooled over every validation pixel), `val/empty_frame_fp_rate` (foreground on frames whose
  mask is empty, past the kidney poles), `train/dice2d_pooled` and the losses.
- **2.5D** (`model.in_channels: 3`). Each frame gets its previous and next frame of the same
  acquisition sweep as channels; the ends of a sweep replicate themselves. Inference stacks the
  fitting frames it is given, so withheld frames leave gaps; training skips each neighbour with
  probability `training.neighbour_drop` (0.1) to match. The direct 2D score on withheld frames
  (`frame_segmentation/withheld_dice`) is not meaningful for a 2.5D model: withheld frames are not
  neighbours of each other.

```bash
# CPU smoke (two steps), then the frames route with that checkpoint
CUDA_VISIBLE_DEVICES='' sonovision-train-frames +experiment=synthetic_frames_smoke hydra.run.dir=outputs/frames-demo
CUDA_VISIBLE_DEVICES='' sonovision-evaluate +experiment=synthetic_smoke seg=frames_dynunet_tiny \
  seg.frame_segmenter.checkpoint_path=outputs/frames-demo/last.ckpt hydra.run.dir=outputs/frames-demo-eval
# TRUSTED parity control (flip only, 50 epochs, last.ckpt)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 sonovision-train-frames +experiment=trusted_frames_dynunet \
  seed=0 hydra.run.dir=outputs/trusted-frames-dynunet-v1
# ResNet-34 U-Net (needs weights/resnet34-b627a593.pth; about 25 s per epoch on an RTX 2070)
pip install -e ".[frames-pretrained]"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 sonovision-train-frames +experiment=trusted_frames_resnet34unet \
  seed=0 hydra.run.dir=outputs/trusted-frames-resnet34unet
# SAM 2 U-Net (needs weights/sam2.1_hiera_tiny.pt and about 16 GB of GPU memory at 512 px)
sonovision-train-frames +experiment=trusted_frames_sam2unet seed=0 hydra.run.dir=outputs/trusted-frames-sam2unet
```

### nnU-Net 2D (`sonovision-nnunet`)

The shared nnU-Net commands are in `docs/nnunet.md`. For frames:

```bash
# 1. Every frame of the train/val kidneys as one case, splits grouped by kidney (test kidneys never read)
sonovision-nnunet-export-frames data=trusted nnunet=frames2d nnunet.workers=6 \
  nnunet.splits_file=outputs/trusted-dynunet-v1/splits.json 'training.frames_cache_dir=${paths.cache_dir}/frames'
# 2. Plan and preprocess. The stock ResEnc M plan (batch 161) does not fit an 8 GB GPU: lower the target
#    under its own plans name (batch 101; patch and network unchanged)
sonovision-nnunet prepare --dataset 511 --configurations 2d --gpu-memory-target 5 --plans-name nnUNetResEncUNetMPlans_5G
# 3. Train fold 0 with lateral-only mirroring and rotation within 15 degrees
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=5 sonovision-nnunet train --dataset 511 --configuration 2d \
  --trainer nnUNetTrainer_250epochs_lateralMirror --plans nnUNetResEncUNetMPlans_5G
# 4. Frames route with the trained model
sonovision-evaluate data=trusted recon=compounding seg=frames_nnunet2d split=val \
  seg.frame_segmenter.model_dir=outputs/nnunet/Dataset511_TrustedKidneyFrames2D/nnUNetTrainer_250epochs_lateralMirror__nnUNetResEncUNetMPlans_5G__2d
```

- **Cases and splits.** A case is one frame, `<kidney>_<sweep>_<index>`, at its native pixel size.
  nnU-Net's default five-fold split would treat frames as cases and put one kidney's frames on both
  sides, so the export always writes `splits_final.json` grouped by kidney, and training refuses to
  start without it.
- **Inference.** Every frame is predicted as its own case, as trained: nnU-Net z-scores per case, so
  a whole sweep as one case would be normalised with the sweep's statistics.
  `seg.frame_segmenter.checkpoint` picks `checkpoint_final.pth` or `checkpoint_best.pth`.
- **Not official in two respects**, both to keep depth order: the trainer's mirroring and rotation
  limits. Planning, preprocessing, the network, the loss and the rest of the augmentation are
  nnU-Net's own.

### Choosing a checkpoint and a model

The parity recipe overfits within a few epochs (training 2D Dice 0.98 while validation 3D Dice falls),
so a model is never taken at its last epoch by default. Everything here uses the 9 validation kidneys;
the test kidneys are scored once, after the choice is written down.

1. **Tie band.** `B = max(2 × SD, 0.025)`, where SD is the seed-to-seed standard deviation of the
   parity control's validation 3D Dice (function `tie_band` in `src/sonovision/eval/selection.py`).
   Differences within `B` are ties.
2. **Checkpoint.** Score kept checkpoints through the frames route on the validation kidneys
   (threshold 0.5, largest component kept): for a Lightning model the three with the best
   `val/dice2d_pooled` plus the last, for nnU-Net `checkpoint_final` and `checkpoint_best`.
   `scripts/select_frame_checkpoint.py` picks the latest one within `B` of the best and reports the
   rank correlation between the 2D proxy and the 3D score across checkpoints.
3. **Model.** The highest validation 3D Dice wins; models within `B` of it tie, and the simplest wins
   the tie (nnU-Net 2D, then the ResNet-34 U-Net, then the SAM 2 U-Net).
4. **Threshold.** Tuned afterwards on the chosen validation run (`scripts/tune_foreground_threshold.py`).
5. **SAM 2 gate.** The SAM 2 U-Net is trained only if the ResNet-34 U-Net beats nnU-Net 2D on
   validation by at least `B`.

Outcome on TRUSTED (records: `outputs/frame-route-comparison/selection.json` and `val_gate.json`):

- **Tie band.** The parity control (2D DynUNet, `last.ckpt`, three seeds) scored 0.690, 0.750 and
  0.699 on validation (SD 0.032), so `B` = 0.065. It was below the volume DynUNet (0.818), failed its
  gate and was not taken to test.
- **Checkpoints.** `B` is wider than the spread between checkpoints of one model (ResNet-34: 0.832
  to 0.851), so the tie rule, not the scores, picked the latest checkpoint in both cases: ResNet-34
  `last` (0.836; its best was epoch 4 with 0.851) and nnU-Net `checkpoint_final` (0.822;
  `checkpoint_best` 0.830). The ResNet-34 U-Net was scored at seven checkpoints (epochs 0, 4, 6,
  12, 19, 29 and the last), not at the top three plus the last, to give the proxy correlation more
  points.
- **Model.** The two models tie within `B`, so nnU-Net 2D was chosen as the simpler one. The SAM 2
  U-Net was not trained: the gap was 0.013, below `B`.
- **What was trained.** 2D DynUNet parity control with three seeds; ResNet-34 U-Net with three
  seeds (seeds 1 and 2 after the choice was locked, not used for selection); nnU-Net 2D once.

nnU-Net 2D was locked by these rules and scored once on the test kidneys. There the frames route
scored lower than the 3D nnU-Net and showed no detectable difference from the 3D DynUNet. The two
models differ in training effort as well as route, so this is a comparison with the existing baseline,
not a test of the route. The result
and its limits are in `docs/results_trusted.md` ("Frames route (2D segment, then compound): locked
test").
