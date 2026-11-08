# Evaluation protocol

SonoVision is an educational research prototype. These metrics validate software and describe
synthetic experiments; they do not establish clinical validity or real anatomical accuracy.

## Separation of fitting and evaluation

`split_withheld` removes held images, masks and poses before reconstruction. The pipeline uses
only retained images and poses to select its reconstruction lattice. Metadata passed to the
model excludes phantom configuration and references. Automatic selection is deterministic,
stratified by acquisition sweep, and retains at least one fitting frame per sweep. Explicit
indices that remove an entire acquisition sweep are rejected. A one-frame sweep cannot supply
a held frame. Selection uses a fixed seed and fraction, never reference-dependent tuning.

`evaluate_withheld` renders each excluded pose after fitting. Volume methods use trilinear
resampling; model renderers use their declared renderer. The report records `render_mode`.
Withheld image PSNR/SSIM score the entire frame, including missing reconstruction support as
zero. Whole-organ outline Dice uses nearest-neighbour label-plane resampling. These choices
penalize holes rather than silently removing them from the withheld evaluation denominator.

## Whole-organ and tissue semantics

Binary foreground uses `label > 0`. In the synthetic fixture this is the union of organ
parenchyma, vessels and cysts. The threshold baseline predicts only that union. Its label 1
must not be scored as parenchyma class 1 against a multiclass reference: it does not predict
tissue subclasses. The pipeline reports tissue Dice undefined for a binary method.

`per_class_dice` compares exact IDs supplied explicitly by the caller. It excludes background
unless requested. Individual label identities must match between predictions and references;
this utility does not infer a mapping or merge classes automatically.

For segmentation accuracy, predictions are resampled with nearest-neighbour interpolation
onto the **full reference lattice** after inference. Outside the reconstruction domain,
predicted labels are zero, so missed reference anatomy is penalized. The reference never
defines the reconstruction lattice or inference inputs.

## Surface convention and physical coordinates

Surfaces consist of foreground voxel centres removed by six-connected binary erosion, with
the image exterior treated as background. This is a discrete voxel-boundary convention,
not a subvoxel mesh distance. Both masks must lie on the same orthonormal physical lattice.
Euclidean distance transforms use `(sz, sy, sx)` millimetre sampling; rotation of the common
grid does not change distances.

- MSSD is `(mean(A to B) + mean(B to A)) / 2`, giving equal weight to each direction.
- HD95 is `max(percentile95(A to B), percentile95(B to A))`, using NumPy linear percentile
  interpolation. It is **not** the 95th percentile of pooled distances.

Direct metric users must avoid creating artificial surfaces by cropping to an incomplete
reference field of view. The synthetic pipeline scores segmentation on the full reference
lattice. This convention is explicit; no unverified equivalence to another library is claimed.

## Intensity similarity and support

PSNR uses a fixed intensity range of 1 for normalized ultrasound. SSIM uses scikit-image's
uniform window and sample covariance defaults. A requested odd window is reduced to the
largest odd size that fits every image dimension; at least three samples per axis are
required. Masked SSIM includes only windows fully contained within the support, excluding
boundary padding.

Physical reference resampling returns a separate support mask. Reference intensities are
trilinear and labels are nearest-neighbour. Values outside the reference centre domain are
zero for storage but excluded from reference intensity metrics by that mask. Synthetic
reference intensity is view-independent echogenicity, whereas simulated frames include
image degradations; their discrepancy is not a reconstruction-only error. CT intensity is
not treated as an ultrasound intensity ground truth.

## Undefined metrics and reporting

- Dice is undefined when both masks have no foreground. If only one is empty, Dice is zero.
- Surface distances are undefined if either foreground is empty.
- Exact-match PSNR has an infinite mathematical value; finite JSON reporting represents it
  as undefined with the reason `zero MSE: exact-match PSNR is positive infinity`.
- SSIM is undefined for dimensions smaller than three or without a fully supported window.
- Missing masks/references and absent held frames are reported explicitly.
- Nonfinite arrays or mismatched shapes are errors, not scores.

`MetricValue` accepts finite defined values or an undefined null with a reason. JSON reports
reject NaN and infinity. Aggregate means/std use only defined subjects and retain separate
defined, undefined and missing counts. Undefined scores are never replaced by zeros.

Original observation coverage and hole-filled coverage are separate masks. Filled voxels do
not count as originally observed. Per-subject reconstruction fit and segmentation inference
seconds are recorded separately; overall processing time also includes evaluation and excludes
artifact serialization. These times are wall-clock measurements on the executing hardware,
not benchmark claims about another machine or dataset.

The Hydra evaluation switches control image similarity, geometry, tissue Dice, surface distances
and slice consistency. Disabled families are omitted. The implemented surface percentile is fixed
to the documented HD95 convention; requesting another percentile fails before model fitting.
