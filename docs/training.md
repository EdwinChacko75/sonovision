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
A separately marked GPU smoke runs only with CUDA. Full-scale training, an authorized real-data supervision protocol, independent anatomical
validation and official nnU-Net integration remain future work.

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

## 2D frame model (frames route)

`sonovision-train-frames` trains the frame model of the frames route (`docs/evaluation.md`,
"Frames route"): a 2D MONAI DynUNet, the same family, loss and optimiser as the 3D baseline, so the
two routes differ in 2D against 3D rather than in architecture. It is an adapted baseline, not
official nnU-Net.

- **Data.** Every frame and frame mask of the train subjects; the validation subjects' frames for
  monitoring. Test subjects are never loaded (`setup("test")` raises). `training.splits_file` pins
  the split to an earlier run's `splits.json`; the TRUSTED experiment pins the 3D DynUNet's, so both
  models see the same 42 train kidneys. A mismatch is an error.
- **Frames.** The native lattice (TRUSTED: 160 × 128 px at 0.6 mm), no resampling. The checkpoint
  records the lattice, and inference refuses any other. `normalisation: none` keeps the [0, 1]
  frames the compounder sees; `zscore` standardises each frame's scanned pixels.
- **Augmentation.** Seeded lateral flips only. Depth order carries attenuation and shadowing, so
  depth is never flipped.
- **Monitoring.** Each epoch logs `val/dice2d_pooled` (foreground Dice pooled over every validation
  pixel), `val/empty_frame_fp_rate` (foreground on frames whose mask is empty, past the kidney
  poles), `train/dice2d_pooled` and the losses. `training.checkpoint_every_n_epochs` keeps
  `checkpoints/epochNNN.ckpt` next to `last.ckpt`. `NNN` is Lightning's zero-based epoch: `epoch004.ckpt`
  is the model after 5 epochs of training.

```bash
# CPU smoke (two steps), then the frames route with that checkpoint
CUDA_VISIBLE_DEVICES='' sonovision-train-frames +experiment=synthetic_frames_smoke hydra.run.dir=outputs/frames-demo
CUDA_VISIBLE_DEVICES='' sonovision-evaluate +experiment=synthetic_smoke seg=frames_dynunet_tiny \
  seg.frame_segmenter.checkpoint_path=outputs/frames-demo/last.ckpt hydra.run.dir=outputs/frames-demo-eval
# TRUSTED parity run (one RTX 2070: about 10 min loading, then the 50 epochs)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 sonovision-train-frames +experiment=trusted_frames_dynunet \
  seed=0 hydra.run.dir=outputs/trusted-frames-dynunet-v1
```

