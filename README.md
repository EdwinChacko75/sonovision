# SonoVision

Research framework for reconstructing **labelled 3D anatomical visualizations from several 2D
ultrasound images**, built for the Deaf AI / SonoVision capstone (University of Toronto,
Division of Engineering Science).

> **Educational prototype.** Outputs are AI/algorithm-generated visualizations for learning and
> communication. They are **not clinically validated** and must never be used for diagnosis.

The executable baseline compounds calibrated 2D sweeps into a physical 3D volume, segments it,
evaluates withheld planes and independent references, and exports an interactive PyVista scene.
It also includes a MONAI DynUNet model trained through PyTorch Lightning. Synthetic results
validate software; they do not establish anatomical accuracy. UltraGauss, ImplicitVol,
Ultra-NeRF, MedSAM2 and official nnU-Net remain unimplemented.

## Run the CPU baseline

Use the existing environment in this source checkout:

```bash
cd /home/edwin/capstone/sonovision
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/sonovision-evaluate +experiment=synthetic_smoke hydra.run.dir=outputs/demo
```

This selects a held-out synthetic subject, withholds frames **before** fitting, reconstructs
from known simulated poses, segments with binary Otsu thresholding and saves computed metrics.
Reconstruction bounds use fitting frames only. Reference masks and phantom metadata do not
enter reconstruction or inference. The threshold method predicts the union of all foreground
tissues; individual tissue-class Dice is undefined. It is a weak software baseline.

The run directory contains resolved configuration, environment/package/Git metadata, persisted
subject splits and aggregate metrics. Each subject directory contains reconstruction,
segmentation, weights and separate observed/filled coverage NIfTIs with mandatory JSON physical
metadata; fitting/withheld NPZs and sidecars; `metrics.json` and `metadata.json`.
Compounding accepts `recon.method=nearest`, `distance_weighted` or `gaussian`. Disable filling
with `recon.hole_fill_passes=0`. See [evaluation conventions](docs/evaluation.md).

## View and export

```bash
.venv/bin/sonovision-viewer +input_dir=outputs/demo/synthetic_001001
# Headless rendering/export:
.venv/bin/sonovision-viewer +input_dir=outputs/demo/synthetic_001001 viz.off_screen=true
```

The viewer supports rotation/zoom, three physical slice sliders, label controls and an
original-versus-reconstructed frame slider. VTI, unsmoothed STL, PNG and a physical-coordinate
manifest go into `visualization/`. Select formats with `viz.export.formats=[vti,png]`.
The educational disclaimer stays visible. Omitting `input_dir` generates a new configured run.

## Train and infer

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/sonovision-train +experiment=synthetic_train_smoke hydra.run.dir=outputs/training-demo
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/sonovision-segment +experiment=synthetic_smoke seg=dynunet_tiny \
  seg.checkpoint_path=outputs/training-demo/last.ckpt hydra.run.dir=outputs/trained-demo
```

Training performs two CPU optimizer steps on reconstructed synthetic training subjects,
validates separate subjects, and saves a checkpoint, TensorBoard logs and a training manifest.
Inference loads the checkpoint and uses sliding windows on the exact physical grid. This is
an **adapted MONAI baseline**, not official nnU-Net. Two steps establish execution, not useful
segmentation performance. The training adapter accepts synthetic simulated-label supervision
only; real evaluation references cannot become training targets. See [training](docs/training.md).

## Other commands

```bash
# Portable cases and an explicit dataset/manifest.json:
.venv/bin/sonovision-synth data=synthetic_tiny
# Reconstruction without segmentation:
.venv/bin/sonovision-reconstruct +experiment=synthetic_smoke
# Identical protocol with two fixed withholding seeds:
.venv/bin/sonovision-benchmark -m +experiment=synthetic_baseline seed=0,1
# Persisted calibrated cases:
.venv/bin/sonovision-evaluate +experiment=synthetic_smoke data=manifest \
  data.manifest_path=/absolute/path/to/dataset/manifest.json
```

All seven commands accept `--help`. `subjects=[id,...]` selects explicit subjects; otherwise
the configured subject split is used, including for generation. Select every ID explicitly
when persisting a training dataset. There are no real dataset adapters yet. Missing poses,
spacing, corrupt images and inconsistent physical metadata fail explicitly.

## Verification and setup

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/python -m pytest -m 'not gpu and not slow and not external' -q
.venv/bin/ruff check src tests
.venv/bin/ruff format --check src tests
.venv/bin/mypy
.venv/bin/python -m pip check
# Optional CUDA inference smoke:
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python -m pytest -m gpu -q
```

Python 3.11–3.12 is supported. The existing `.venv` contains the dependencies; do not recreate
it to resume. For a fresh source checkout, create a separate environment, install CPU PyTorch
from its official CPU index, then `pip install -e '.[dev,viz,monai]'`. No pretrained weights or
restricted datasets are downloaded by these workflows. Commands use the checkout's `configs/`;
`SONOVISION_CONFIG_DIR` selects an external directory. Each run records package versions;
a pinned distribution/lock remains future work.

Read [conventions](docs/conventions.md), [architecture](docs/architecture.md),
[dataset formats](docs/datasets.md), [assumptions](docs/assumptions.md),
[method provenance](docs/research_methods.md) and [continuation priorities](docs/implementation_plan.md).
[HANDOFF.md](HANDOFF.md) preserves the audit and adds dated implementation evidence.
