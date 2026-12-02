# Adapted UltraNeRF-Studio reconstruction training

SonoVision can now optimize an ultrasound neural field **per case** using Lightning. This is
an `adapted_reimplementation` of selected components from
[UltraNeRF-Studio](https://github.com/mfazampour/UltraNeRF-Studio), pinned to
`ec78eac60a2c84e6d86ed05b5aa05b732ab09c3a`. It is **not a faithful implementation of the original
Ultra-NeRF paper**, UltraGauss or ImplicitVol. It is educational only, never diagnostic.

## What r2 means

`r2` is the original source folder/sweep identifier, not an anatomical label. It contains
200 simulated liver frames `[512,256]` with corresponding probe poses. It is one simulated
anatomy, not 200 subjects. The prepared adapter admits this rigid-compatible sweep and
quarantines `l2`, whose source poses contain shear. See [datasets](datasets.md).

## Run a first experiment

Use the existing environment with the visualization extra for diagnostic PNGs. The integrated
model only needs the project's existing PyTorch/Lightning stack; it does not require installing
the upstream repository's entire environment, TensorFlow, Nerfstudio, wavelet libraries or weights.

```bash
# CPU smoke: eight optimizer steps, original-resolution frames, tiny 4.2k-parameter field.
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/sonovision-reconstruct +experiment=ultranerf_studio_smoke \
  data.root=/absolute/path/to/prepared-dataset hydra.run.dir=outputs/studio-demo
# GPU: select the intended GPU in CUDA_VISIBLE_DEVICES, then use these Hydra overrides:
# trainer=gpu trainer.max_epochs=1 device=cuda
```

`sonovision-reconstruct` optimizes per case when this reconstructor is selected.
`sonovision-train` continues to mean supervised **segmentation** training. No masks/CT are needed
by this reconstruction model. The liver example has no verified labels and cannot validate anatomy.

With the full admitted r2 sweep, the preset reserves 40 final evaluation frames before fitting,
then reserves 20 validation frames from the remaining 160, leaving 140 available training frames.
The output grid uses the 140 training poses only. Frame IDs, seeds, input fingerprint and source
revision are persisted; neither validation nor final evaluation images enter optimization.

Each epoch means `recon.steps_per_epoch` full-frame draws **with replacement**, not a complete
pass over every frame. The smoke's eight draws do not train on all 140 available frames.
Actual sampled IDs are saved. Validation visits every reserved validation frame unless a Trainer
batch limit is configured. Frame withholding within one anatomy is not subject generalization.
Choose a protocol before tuning; neighbouring held-out frames can make interpolation easier.

## Outputs, inference and resume

```text
<run>/
├── <subject>/                         # existing physical outputs, metrics, final-error gallery
└── reconstruction_training/<subject>/
    ├── membership.json               # available fit/val IDs, input hash, source and deviations
    ├── training.json                 # steps, sampled IDs, metrics, GPU peak allocation
    ├── last.ckpt                     # field, optimizer and Lightning loop state
    ├── epoch=...-step=....ckpt        # latest epoch checkpoint, not best-validation selection
    ├── tb/                           # step/epoch MSE, validation PSNR and fixed-frame Images
    └── diagnostics/                  # curves, per-epoch residual panels and local HTML gallery
```

Reuse the same experiment/data/withholding settings, pointing at the saved checkpoint:

```bash
.venv/bin/sonovision-reconstruct +experiment=ultranerf_studio_smoke \
  data.root=/absolute/path/to/prepared-dataset \
  recon.checkpoint_path=/absolute/path/to/last.ckpt hydra.run.dir=outputs/studio-inference
# Continue optimizer/epoch state into a new run directory:
.venv/bin/sonovision-reconstruct +experiment=ultranerf_studio_smoke \
  data.root=/absolute/path/to/prepared-dataset recon.resume_from=/absolute/path/to/last.ckpt \
  trainer.max_epochs=2 hydra.run.dir=outputs/studio-resumed
```

Inference/resume rejects changed input arrays, poses, spacing, IDs, configured model parameters
or fit/validation membership. This conservative guard prevents accidentally evaluating frames
used to fit a checkpoint. Use the returned model renderer to query novel poses without refitting.
Resume uses **epoch-bounded runs (`trainer.max_steps=-1`)**; step-bounded resumes are explicitly
rejected because the inspected Lightning runtime skipped work in that mode. Epoch checkpoint
resume is tested for additional actual optimizer steps; bit-exact interrupted-run replay and
diagnostic-history merging across run directories are not claimed. Runs use one device; multi-GPU
training is not a verified workflow. Keep model/data/protocol settings fixed when resuming.

## What the model and volume mean

The adapted encoder/skip MLP predicts five channels. The pinned active `render_method_3` uses
three: nonnegative attenuation, sigmoid reflection and sigmoid scatter amplitude. Scatter density
is sampled from a RelaxedBernoulli with fixed probability 0.75; two output channels are unused.
It applies exclusive depth accumulation, reflection/transmission, a Gaussian scatter PSF and
unnormalized log amplification. Training uses full-frame MSE and configured constant-rate Adam.
Point-network batching preserves the complete acoustic plane for convolution and depth integration.

Important preserved upstream limitations:

- Its attenuation interval is normalized and depends on lateral image width, **not physical mm**.
  The components are not calibrated physical tissue measurements. This is preserved for source
  parity rather than silently corrected into a different method.
- Amplification can produce intensities above 1. Training, validation and model-rendered evaluation
  use raw predictions; they are not clipped to improve scores. Display panels saturate at their
  documented range, and fixed-seed inference repeats one speckle realization, not its expectation.
- Canonical world mm are converted once to metres at the field boundary. Source-centred probe
  rays and inclusive depth endpoints match canonical pixels. No reference-derived normalization,
  poses, bounds, occupancy supervision or CT initialization is used.
- This field is view-dependent image formation, not a unique B-mode intensity volume. The saved
  `reconstruction.nii.gz` is an explicitly labelled **display surrogate**: nearest compounding of
  model-rendered *training* planes, clipped to `[0,1]` for display. Clip counts and provenance are
  recorded. Coverage describes those plane samples, not learned-field confidence. The existing
  viewer reslices this surrogate; held-out metric/diagnostic planes use the **native model renderer**.
  Surrogate segmentation is not a verified anatomical prediction.

## Provenance and verification

`recon/studio_core.py` adapts the small MLP, positional encoder and active renderer; full upstream
MIT notices/acknowledgments are included under `recon/licenses/` and packaged with the code.
Source hashes are recorded. Unrelated experimental occupancy/BARF/convex branches are not included.

The pinned upstream CLI completed eight GPU steps on original r2 files in an isolated local
checkout. Only configargparse, ptwt and PyWavelets were installed into a separate dependency
directory for that upstream smoke; SonoVision's environment was unchanged. The integrated path
also ran actual Lightning optimization, validation, checkpoint reload and held-out evaluation.
Optional external tests compare encoding, network outputs, every acoustic map and raw gradients
against the exact pinned source on small CPU and GPU fixtures. This is component parity with
Studio, not full paper reproduction or evidence of anatomical accuracy.

Small analytic/unit tests additionally verify physical coordinates, exclusive transmission,
stochastic-policy reproducibility, unused-channel gradients, decreasing fixture loss, physical
exports, checkpoint matching and epoch resume. See the dated [handoff](../HANDOFF.md) for actual
commands, artifacts and measurements. Longer runs on real data (Ultra-NeRF at 100k steps and
ImplicitVol at 200k steps on TRUSTED) are reported in
[results_trusted.md](results_trusted.md#reconstruction-methods-2026-11-27).
