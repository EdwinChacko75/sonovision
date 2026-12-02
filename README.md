# SonoVision

A University of Toronto Engineering Science capstone framework for turning calibrated
**2D ultrasound sweeps → 3D reconstruction → segmentation → quantitative evaluation →
interactive visualization**. Built with PyTorch, PyTorch Lightning, Hydra, NumPy/SciPy,
medical imaging libraries and PyVista/VTK.

**New to the project? Start at [docs/index.md](docs/index.md):** where each result is, its headline
number, how each metric is defined, what every doc is for and where the evidence is stored.

> **Reconstruction benchmark (Tanish Sharma):** his coverage and cross-sweep evaluation now runs
> through this pipeline: `data=ultra_nerf_bench` / `data=segthy`, `withheld_block=...`,
> `recon=nearest|idw|fourier_mlp|hashgrid|gaussian_field|compounding_gaussian|compounding_idw`
> and `eval.reconstruction.gap_diagnostics=true` reproduce his `results/*/results.jsonl` rows
> (see [docs/results_bench.md](docs/results_bench.md)). `recon=compounding_idwfill` is our hybrid of
> compounding and his IDW (compounding where frames were observed, IDW elsewhere); it has no row in
> his results, so `scripts/compare_bench_results.py` does not accept it. The original harness in `bench/`,
> `analysis/` and `experiments/` and its [`bench/README.md`](bench/README.md) are kept as the
> record of those runs.

> **Educational research prototype only. Not clinically validated. Never for diagnosis or
> commercial use.** Synthetic examples demonstrate software behavior, not patient anatomy.

## Project status

| Status | What is available / what remains |
| --- | --- |
| **Implemented and software-verified** | Known-pose compounding; adapted UltraNeRF-Studio neural-field training/inference; coverage; generated phantoms and pinned simulated liver adapter; physical I/O; threshold segmentation; metrics; Lightning DynUNet training; viewer, error galleries and exports. |
| **Implemented, scientifically unvalidated** | Reconstruction/segmentation accuracy and viewer anatomy. Execution is tested on generated phantoms and one external simulated liver case; real anatomical validity has not been established. Learned kidney segmentation has been measured only on resliced TRUSTED sweeps ([docs/results_trusted.md](docs/results_trusted.md), [docs/nnunet.md](docs/nnunet.md)), not on freehand ultrasound. The only freehand measurements of learned segmentation are two bone-surface models scored on one UltraBones100k test specimen: an adapted DynUNet ([docs/datasets.md](docs/datasets.md#ultrabones100k-real-tracked-freehand-sweeps-ct-bone-reference)) and an official nnU-Net ([docs/nnunet.md](docs/nnunet.md#result-one-run-2026-12-01)). Neither is a benchmark. |
| **Integrated research methods** | The Studio (Ultra-NeRF) and ImplicitVol adaptations, UltraGauss written from its paper, the faithful MedSAM2 integration and the official nnU-Net v2 integration ([docs/nnunet.md](docs/nnunet.md)) are separate supported methods. |
| **Unimplemented research methods** | Faithful original Ultra-NeRF. |
| **Real-data integrations** | Source-specific adapters need permitted, complete data and verified poses, spacing/calibration, subject identities and reference registration. Real-data training is admitted per dataset: its adapter must declare the reference labels trainable, as TRUSTED, SegThy and UltraBones100k do ([training](docs/training.md)). |

Compounding is a conventional fixed-kernel splatting baseline: choosing Gaussian weights does
**not** implement UltraGauss. The MONAI DynUNet baseline is an adapted Lightning implementation;
it does **not** implement official nnU-Net's planning, preprocessing and full training workflow.
See [method provenance](docs/research_methods.md).

## Install from a fresh clone

Requires **Python 3.11 or 3.12** and access to this private repository. Bash/Linux commands are
shown; substitute `python3.11` if needed. Keep the source checkout: Hydra configs are not bundled
in a standalone wheel. If this checkout already has a working `.venv`, activate it and skip installation.

```bash
git clone https://github.com/EdwinChacko75/sonovision.git
cd sonovision
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

**CPU-only setup** follows the dependency installation used by [CI](.github/workflows/ci.yml):

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,viz,web,monai]"
python -m pip check
```

The extras provide developer tools, visualization and MONAI. No pretrained weights or external
datasets are downloaded by the example workflows. Dependencies use ranges in
[pyproject.toml](pyproject.toml), not a pinned environment lock; each run records installed versions.

**Optional NVIDIA GPU setup:** install the PyTorch build selected for your platform/driver by the
[official PyTorch installer](https://pytorch.org/get-started/locally/) instead of the CPU wheel command,
then run the editable install and dependency check above. No universal CUDA installation command
is assumed. Check availability with:

```bash
python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

Compounding remains CPU-based. Lightning training selects its backend with `trainer=cpu|gpu`;
DynUNet checkpoint inference uses `device=cpu|cuda`.

## Quick start: synthetic CPU pipeline

Run from the repository root with the environment activated:

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
CUDA_VISIBLE_DEVICES='' sonovision-evaluate +experiment=synthetic_smoke seed=0 \
  hydra.run.dir=outputs/demo
```

This configuration defines three synthetic subjects and generates/processes the default test subject,
`synthetic_001001`: 20 frames fit the reconstruction and four are withheld for evaluation.
Withholding happens **before grid selection and fitting**. Reference volumes and masks are
excluded from reconstruction inputs. Segmentation uses a binary Otsu baseline; its foreground
is the union of synthetic organ tissue, vessels and cysts, not individual tissue predictions.

A shortened output tree follows. Every NPZ/NIfTI also has a required `<filename>.json` sidecar.
Use a new run directory for each experiment.

```text
outputs/demo/
├── config.yaml                 # resolved experiment
├── environment.json            # package versions and Git revision
├── dataset.json                # dataset inventory and available source provenance
├── splits.json
├── summary.json
└── synthetic_001001/
    ├── reconstruction.nii.gz
    ├── segmentation.nii.gz
    ├── weights.nii.gz
    ├── coverage_mask.nii.gz     # originally observed voxels
    ├── filled_mask.nii.gz       # imputed voxels only
    ├── filled_coverage_mask.nii.gz
    ├── fitting.npz
    ├── withheld.npz
    ├── metrics.json
    ├── metadata.json
    ├── diagnostics/            # error gallery and plots (smoke presets)
    └── visualization/          # added by the viewer below
```

### View and export

```bash
sonovision-viewer +input_dir=outputs/demo/synthetic_001001
# Without an interactive window:
sonovision-viewer +input_dir=outputs/demo/synthetic_001001 viz.off_screen=true
```

Rotate/zoom the reconstruction, move three slice sliders, toggle labels, and compare an acquired
frame with its reconstructed plane. Exports include VTI volumes, unsmoothed label STL meshes,
`viewer.png` and a manifest under `visualization/`.

![Actual synthetic SonoVision viewer: reconstruction, threshold overlay and slices at left; simulated ultrasound at centre; reconstructed plane at right.](docs/assets/synthetic-viewer.png)

*Actual software screenshot from revision `8734fe7`, `synthetic_smoke`, seed 0, subject
`synthetic_001001`. Red shows threshold foreground, not validated organ anatomy. The screenshot
was reused from an existing run and compressed losslessly; all imagery comes from the synthetic pipeline.*

### Browser viewer: review and learn

`sonovision-web` serves finished runs to a browser tab, also on a headless GPU machine reached
through VS Code: **review** compares methods against the reference (prediction vs expert surfaces,
false positives and negatives, the withheld frames that were scored, stored scores, the cohort), and
**learn** shows one reconstruction with its labelled structures and the 2D frames placed in 3D.

```bash
pip install -e ".[web]"
sonovision-web review --subject 263L compounding=outputs/run-a implicitvol=outputs/run-b
sonovision-web learn outputs/run-a --subject 263L
```

Open the printed URL with VS Code's **Simple Browser: Show**. See [docs/viewer.md](docs/viewer.md).

### Browser viewer: Gaussian splat presentation (`web/`)

A separate static page under [`web/`](web/) renders an **anisotropic Gaussian reconstruction** in the
browser (orbit, clip plane, splats or ellipsoids). It is for slides and demos, does not replace
`sonovision-web`, and does not need the Python `[web]` extra—only Node.js for local dev or Vercel
with **Root Directory** set to `web/`.

The default load is a **synthetic kidney-shaped phantom**, not a trained checkpoint. Export a
real UltraGauss run to JSON and load it on the page:

```bash
cd web && npm install && npm run dev
python web/scripts/export_ultragauss.py path/to/last.ckpt -o gaussians.json
```

Controls, JSON schema, deployment, and export options: [web/README.md](web/README.md).

### Example quantitative output

The same configuration was rerun for this README at revision `8734fe7`. One **synthetic** subject
produced these rounded values; the quick-start run writes its report to
`outputs/demo/synthetic_001001/metrics.json`:

| Metric | Example value |
| --- | ---: |
| Whole-organ foreground Dice | 0.2354 |
| HD95 | 30.94 mm |
| Mean withheld-frame SSIM | 0.6484 |
| Originally observed grid coverage | 69.49% |

This weak segmentation result is an execution example, **not anatomical validation or a research
benchmark**. Hole-filled voxels do not count as original coverage. Tissue-class Dice is undefined
for this binary method. Definitions, reference support and undefined-value rules are in
[evaluation](docs/evaluation.md); numerical results can vary with dependency versions.

## External simulated liver case

The pinned Ultra-NeRF repository examples are now usable through a validated dataset adapter.
All 400 source images passed PNG/array integrity checks; **200 `r2` frames are admitted**.
The other sweep, `l2`, is explicitly quarantined because its poses contain shear. No poses are
repaired. Geometry matches the pinned official renderer; independent simulator calibration
has not been established. This adapter does **not** implement the Ultra-NeRF model.

Prepare the local source checkout using the commands in [datasets](docs/datasets.md#ultra-nerf-simulated-liver-examples),
then run:

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  sonovision-evaluate +experiment=ultra_nerf_liver_smoke \
  data.root=/absolute/path/to/prepared-dataset hydra.run.dir=outputs/liver-demo
# Process all 200 admitted frames instead of the 20-frame integration preset:
# add data.frame_stride=1 and select a new output directory.
```

This is **one simulated anatomy with no verified masks or reference CT**, suitable for
reconstruction development and withheld-image checks. It cannot provide supervised liver
segmentation training or patient-level generalization evidence. LiverUSRecon never became
available; the real-anatomy track below replaces it.

## Real kidney anatomy: TRUSTED (resliced 3D ultrasound)

`data=trusted` loads the TRUSTED dataset: 59 real 3D kidney ultrasound volumes from 39 patients
with expert whole-kidney masks and paired CT. Each volume is resliced into posed 2D sweeps with
per-frame masks, so one dataset supports reconstruction, supervised segmentation and 3D
evaluation with patient-grouped splits. The frames carry real texture but an idealised
acquisition (artefacts frozen to the original probe direction), so reconstruction results on
it are reported as "resliced", never as freehand-sweep results. Sign the archive's data use
agreement first; see [datasets](docs/datasets.md#trusted-kidney-ultrasound-real-anatomy-resliced-acquisition).
`data=trusted_freehand` sweeps the same volumes with a hand-held trajectory and tracking error
fitted to real tracked sweeps; [sweep realism](docs/realism.md) measures both against UltraBones100k.

```bash
sonovision-reconstruct +experiment=trusted_smoke data.subjects=[206L] \
  paths.data_root=/absolute/path/to/data hydra.run.dir=outputs/trusted-smoke
```

Promptable segmentation with the official MedSAM2 fork and weights (research use only):

```bash
SAM2_BUILD_CUDA=0 pip install -e ".[medsam2]"
curl -L -o weights/MedSAM2_latest.pt https://huggingface.co/wanglab/MedSAM2/resolve/main/MedSAM2_latest.pt
sonovision-evaluate data=trusted seg=medsam2 device=cuda subjects=[206L] \
  eval.segmentation.prompts.source=reference_oracle paths.weights_dir=$PWD/weights
```

Compare runs on their common subjects (mean ± sample std, undefined metrics counted, never imputed):

```bash
sonovision-results threshold=outputs/run-a medsam2=outputs/run-b \
  --split outputs/run-a/splits.json:test --out outputs/tables/seg
```

Larger runs use one shared GPU instance on AWS, started and stopped per session:
see [compute](docs/compute.md) for the reference card and the
[AWS walkthrough](docs/aws_walkthrough.md) for a from-zero setup guide.

## Training smoke and checkpoint inference

**Reconstruction:** an adapted UltraNeRF-Studio field now runs per-case optimization through
`sonovision-reconstruct +experiment=ultranerf_studio_smoke`. It uses images/poses, not organ masks.
The smoke performs eight full-frame draws; model-rendered evaluation and a labelled display
surrogate are exported separately. See [reconstruction training](docs/reconstruction_training.md)
for CPU/GPU commands, resume, source parity and important renderer limitations. The adapted
ImplicitVol implicit volume (known poses, optional delta pose refinement) runs the same way with
`sonovision-evaluate +experiment=implicitvol_smoke split=test`; on TRUSTED use
`+experiment=trusted_implicitvol` (published model, locked protocol). UltraGauss, written from its
paper because no code is released, runs with `+experiment=ultragauss_smoke split=test` (CPU) and
`+experiment=trusted_ultragauss` (N = 100k, snapshots at 5 and 20 minutes, 1 h budget; `_300k`
variant, whose 8 test fits ran on an 8 GB GPU at 1.7 GB peak). All three neural reconstructors fit one model per subject, so their fit
time is the method's inference cost.

**Segmentation:** `sonovision-train` trains the adapted DynUNet on labelled generated phantoms:

```bash
CUDA_VISIBLE_DEVICES='' sonovision-train +experiment=synthetic_train_smoke \
  hydra.run.dir=outputs/training-demo
CUDA_VISIBLE_DEVICES='' sonovision-segment +experiment=synthetic_smoke seg=dynunet_tiny \
  seg.checkpoint_path=outputs/training-demo/last.ckpt hydra.run.dir=outputs/trained-demo
```

The frames route's 2D model trains the same way with `sonovision-train-frames
+experiment=synthetic_frames_smoke` and evaluates with `seg=frames_dynunet_tiny`. The other frame
models (official nnU-Net `2d`, a U-Net on a pretrained ResNet-34 encoder, a SAM 2 encoder with a U-Net
decoder) and how one is chosen on the validation subjects are in `docs/training.md`, "2D frame models".

The smoke performs **two optimizer steps**, with one synthetic subject in each of train,
validation and test. It verifies training and checkpoint execution; it does not train a useful
model. Meaningful experiments need more independent subjects, longer training, validation-based
selection and an untouched test cohort. The data module accepts **synthetic datasets**, and real
datasets whose adapter declares `reference_labels_trainable = True` (TRUSTED, SegThy and
UltraBones100k). See [training](docs/training.md) for losses, optimizers, sliding windows,
checkpoint provenance and the real-data supervision boundary.

## Inspect training and evaluation errors

The `synthetic_smoke`, `synthetic_train_smoke` and `ultra_nerf_liver_smoke` presets enable
Matplotlib diagnostics (requires `[viz]`). Other configurations can use `diagnostics.enabled=true`.

- Training writes `diagnostics/index.html`, `curves.png`, `history.json` and
  `epoch_0000/case_00.png` with input, target/prediction overlays and error maps on three fixed
  orthogonal slices. The same validation subjects/slices are followed across epochs, also in
  TensorBoard Images. Test subjects are excluded from training diagnostics.
- Evaluation writes `<subject>/diagnostics/index.html`, per-frame PSNR/SSIM/MAE plots,
  residual images for representative/worst-MAE withheld frames, and label error panels when
  references exist. Simulated liver cases have no label error panel because labels are absent.

```bash
# Two short training epochs to inspect monitoring (still only a software smoke):
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  sonovision-train +experiment=synthetic_train_smoke trainer=cpu trainer.max_epochs=2 \
  hydra.run.dir=outputs/diagnostics-training
tensorboard --logdir outputs/diagnostics-training/tb
```

Open the generated HTML locally, or view its PNGs directly. Red marks foreground false
positives, blue false negatives, magenta wrong tissue IDs and grey ignored target support.
Final test reports require a separate evaluation/checkpoint-inference run; they are not generated
every epoch. See [training diagnostics](docs/training.md#visual-error-monitoring) and
[evaluation diagnostics](docs/evaluation.md#visual-error-reports) for selection and scaling conventions.

## Configure experiments with Hydra

Configs live in [configs/](configs/). `+experiment=...` adds an experiment; `data=...` and `seg=...`
replace existing groups; `recon.method=...` changes a value. `+input_dir=...` adds a viewer-only key.
Inspect the job configuration with `sonovision-evaluate +experiment=synthetic_smoke --cfg job --resolve`.
Runtime paths, such as the logging directory, are populated when a run starts. Compounded volumes
are reused from `data/cache/reconstructions/` when the inputs and parameters match exactly
(`cache.reconstructions=off` disables it; see [architecture](docs/architecture.md#persistence-and-reproducibility)).

```bash
# Change reconstruction settings without changing the evaluation protocol:
CUDA_VISIBLE_DEVICES='' sonovision-evaluate +experiment=synthetic_smoke \
  recon.method=gaussian recon.hole_fill_passes=0 hydra.run.dir=outputs/gaussian-demo
# Two fixed withholding seeds; each job gets its own output directory:
CUDA_VISIBLE_DEVICES='' sonovision-benchmark -m +experiment=synthetic_baseline seed=0,1 \
  hydra.sweep.dir=outputs/seed-comparison
```

For longer training, increase `data.n_subjects` and replace `trainer=smoke` with `trainer=cpu`
(or `trainer=gpu`), then set `trainer.max_epochs` and other training parameters deliberately.
Replacing the trainer removes smoke limits; the GPU preset defaults to **50 epochs**, not two steps.
These are configuration controls, not a validated training recipe.

Other entry points: `sonovision-reconstruct +experiment=synthetic_smoke` skips segmentation;
`sonovision-synth data=synthetic_tiny` writes portable cases and a dataset manifest. Generation
also defaults to the selected **test split**, not all subjects. `subjects=[id,...]` selects subjects
for generation/evaluation, while training always uses dataset subject splits. Persisted manifests
and real-data requirements are described in [datasets](docs/datasets.md). Every `sonovision-*` CLI
accepts `--help`.

## Troubleshooting

| Symptom | Check / action |
| --- | --- |
| CLI missing, `.venv/bin/...` not found, or relative input path fails | Activate the checkout's environment, run the editable install, and run these examples from the repository root. Hydra leaves the working directory unchanged. |
| Missing Hydra config | Restore the checkout's `configs/`, or set `SONOVISION_CONFIG_DIR` to its absolute path. Config discovery occurs before CLI flag parsing; standalone wheels do not include configs. |
| Viewer fails on a headless machine | Use `viz.off_screen=true`. A working EGL, OSMesa or Xvfb/OpenGL context and system graphics libraries are still required. See the Linux setup in [CI](.github/workflows/ci.yml). Offscreen mode alone does not install a renderer. |
| Missing DynUNet checkpoint | Run the training smoke first, then set `seg.checkpoint_path` to its saved `last.ckpt`. Inference requires a real checkpoint; random weights are not substituted. |
| Missing poses, spacing, images or metadata | Keep NPZ/NIfTI JSON sidecars with their arrays and validate the manifest. Missing real acquisition geometry is an input-data blocker; do not fabricate it. See [formats](docs/datasets.md). |
| GPU unused or CUDA unavailable | Confirm the installed PyTorch build and driver with the availability check above, and ensure `CUDA_VISIBLE_DEVICES` is not empty. Use `trainer=gpu` for training and `device=cuda` for DynUNet inference; `device=cuda` does not accelerate compounding. |

## Developer checks and documentation

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest -m 'not gpu and not slow and not external' -q
ruff check src tests
ruff format --check src tests
mypy
```

[CI](.github/workflows/ci.yml) runs the same CPU test selection; tests marked `gpu`, `slow` or
`external` (upstream code, weights or data) are opt-in.
These checks establish software contracts, not scientific validity. See [architecture](docs/architecture.md),
[coordinate/tensor conventions](docs/conventions.md), [datasets](docs/datasets.md),
[evaluation](docs/evaluation.md), [sweep realism](docs/realism.md), [training](docs/training.md), [assumptions](docs/assumptions.md),
[method provenance](docs/research_methods.md), the [report outline](docs/report_outline.md) (what each result supports),
[open work and continuation priorities](docs/implementation_plan.md)
and the [reconstruction onboarding briefing](docs/onboarding_reconstruction.md) for new team members.
[HANDOFF.md](HANDOFF.md) contains dated implementation evidence and historical context.
