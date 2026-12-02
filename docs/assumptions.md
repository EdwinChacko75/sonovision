# Scientific assumptions and metric policy

Updated 2026-12-02. All outputs are educational software artifacts, without clinical validation.
Synthetic tests establish software behavior, not patient-level anatomical accuracy.

## Acquisition and reconstruction

- Input images occupy a Cartesian frame plane with calibrated row/column spacing. Pixel `(0,0)`
  is a centre, depth increases along frame `+y`, and poses map frame millimetres to world millimetres.
- A static, rigid subject is assumed during an acquisition. Respiratory motion, probe deformation,
  pose uncertainty and convex-probe calibration are not corrected by the baseline.
- Every frame requires a valid pose. No identity poses, spacing defaults or missing labels are
  fabricated to admit real data. A sector mask does not supply a calibrated curvilinear ray model.
- The reconstruction grid uses fitting-frame geometry. Withheld images are removed first. Reference
  CT, reference labels and phantom bounds cannot select the grid, fit the reconstruction, tune its
  parameters or provide inference prompts, with the recorded exceptions below (the `reference_oracle` box for
  promptable segmenters, and TRUSTED sweep placement from the expert mask).
- Nearest compounding accumulates one rounded voxel per pixel. Distance-weighted and truncated
  Gaussian compounding use Euclidean distances in millimetres. Coverage means positive accumulated
  kernel weight, not uniformly sampled tissue or a confidence probability.
- Optional hole filling averages supported neighbours in a spherical voxel-index neighbourhood.
  Its physical footprint varies with anisotropic spacing and it can extend the observed boundary.
  Original weights remain zero in filled voxels. Disable filling for an observed-support experiment.

## Anatomical label semantics

The synthetic phantom has `0=background`, `1=organ parenchyma`, `2=vessel`, `3=cyst`. It is a generic
organ fixture, not a validated liver model. Whole-organ foreground is the union `labels > 0`,
including synthetic vessels and cysts. Individual tissue scores compare the exact numeric labels.

The threshold baseline predicts only binary foreground label `1`. Its threshold, smoothing and
component operations do not establish organ identity. The pipeline reports whole-organ Dice against
the foreground union; individual tissue-label Dice is explicitly undefined for this binary method.
It does not interpret its foreground as tissue class `1` to generate misleading multiclass scores.

### Resliced real volumes (TRUSTED)

- Frames resliced from a real 3D ultrasound volume are **real anatomy under an idealised
  acquisition**: poses are exact by construction and artefacts do not vary with the slicing
  angle. Results on such data are reported as "resliced" and never as freehand-sweep results.
- Reference volumes of datasets that were released for supervised segmentation research
  (TRUSTED under its DUA; also SegThy and UltraBones100k, both CC BY) may train segmenters: each
  adapter sets `reference_labels_trainable=True`. All other real references remain evaluation-only.
- Both kidneys of one patient are never split across train/val/test (`dataset.groups`).
- TRUSTED's two annotators and STAPLE estimate are selectable (`annotator=`); the default is
  the estimated ground truth. Inter-observer agreement is a bound on achievable Dice, not noise.

### Determinism

- CPU runs are deterministic. On CUDA, Lightning runs with `deterministic="warn"`: deterministic
  kernels where PyTorch provides them, a logged warning where it does not (cross-entropy
  backward is the known case). GPU training is therefore seed-fixed but best-effort
  reproducible; report seeds and repeat runs rather than claiming bit-exact replay.

### Prompted segmentation

- Promptable segmenters (MedSAM2) receive box prompts only through `eval.segmentation.prompts`.
  `reference_oracle` derives one box per class from the reference label on the reconstruction
  grid and is the only sanctioned use of a reference as a model input (separately, the TRUSTED adapter
  places its resliced sweeps from the expert mask, see [nnunet.md](nnunet.md), limit 1); every report records
  the boxes and the note that they stand in for a user interaction. Automatic segmenters never
  see prompts or references.

## Evaluation definitions

| Quantity | Convention |
| --- | --- |
| Dice | `2*intersection/(prediction_count+reference_count)`; both empty is undefined; one empty is zero |
| Surface | Six-connected boundary voxel centres; image exterior is background |
| MSSD | Arithmetic mean of the two directed mean nearest-surface distances, in mm |
| HD95 | Maximum of the two directed 95th percentiles, using NumPy linear interpolation; not a pooled percentile |
| Empty surfaces | MSSD and HD95 undefined if either mask is empty |
| PSNR | Declared intensity range `1`; requested support only; exact match is undefined with an infinity explanation |
| SSIM | Uniform windows, range `1`; only completely supported windows without padded boundaries; shrink to fitting odd window; dimensions below three are undefined |
| Coverage | Observed, newly filled and their union, divided by the complete reconstruction grid |

Reference intensity is resampled trilinearly with a separate valid-centre support mask. The pipeline
scores intensity only against the synthetic echogenicity volume or, for a resliced dataset, the
source ultrasound volume (the `reference/*` scores of TRUSTED runs in
[results_trusted.md](results_trusted.md)). CT-to-ultrasound intensity SSIM/PSNR is not assumed
meaningful. Synthetic acquired images include attenuation, blur, noise and view effects, so exact
agreement with view-independent reference echogenicity is not expected. Both reference-supported
and reference-supported/originally-observed intensity metrics are available.

Segmentation geometry is evaluated on the full reference-label lattice. Prediction outside its
reconstructed domain is background, so absent reconstruction coverage is penalized. Labels resample
with nearest-neighbour interpolation. Frame consistency uses all withheld foreground labels and
scores complete withheld images, including reconstruction holes as zeros. Fraction withholding retains at
least one fitting frame in each acquisition sweep; `withheld_sweep_ids` and `withheld_block` may leave a
sweep with none. Single-frame acquisitions cannot contribute a
withheld frame. Nearby frames from one subject remain correlated; frame withholding is not a
replacement for independent subject evaluation.

JSON reports retain undefined values as `null` with reasons. Subject aggregates use only defined
values and retain defined, undefined and missing counts. Individual frame scores remain in subject
reports; benchmark summaries aggregate subject-level scores rather than pooling frames across
subjects.

## Scope requiring a separate decision

Real-data use requires documented consent/access, healthy-subject criteria, calibration, registration
and compatible label semantics. Real 3D reference labels supervise segmentation training only for
datasets whose adapter declares `reference_labels_trainable=True` (see "Resliced real volumes
(TRUSTED)" above and [training.md](training.md#data-and-label-protocol)). For any other real dataset
this needs an explicit scientific protocol under proposal constraint C3. Synthetic software-training
fixtures do not authorize CT-derived priors or real reference supervision. No threshold tuning,
pose refinement or prompt selection may use withheld/evaluation references without declaring a
separate oracle experiment.
