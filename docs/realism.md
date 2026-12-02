# Freehand realism: what resliced sweeps lack, and the first tier that adds it

Resliced TRUSTED sweeps are real kidney tissue under an idealised acquisition (see
[datasets.md](datasets.md#trusted-kidney-ultrasound-real-anatomy-resliced-acquisition)). This page
measures how far they are from real tracked freehand sweeps, using UltraBones100k as the reference.
UltraBones is the only public set with real tracked 2D sweeps and a 3D label. It then describes
`data=trusted_freehand`, which adds the acquisition side of that gap (trajectory, frame drops,
tracking error, probe side). A same-anatomy twin, UltraBones resliced from its own volume, then
measures what remains for the image-formation tier without the kidney-to-bone difference.

Everything here is measured with one tool, so real and resliced sweeps get the same numbers:

```bash
# Real reference (12 specimens' tibia/fibula records; poses only, seconds)
python scripts/measure_sweep_realism.py --data ultrabones --trajectory-only --out outputs/realism/ub_traj_tracked.json \
  --override "data.specimens=[specimen01,specimen02,specimen03,specimen04,specimen05,specimen06,specimen07,specimen08,specimen09,specimen12,specimen13,specimen14]" \
  "data.anatomies=[fibula,tibia]" data.downsample=11
# Real frames at TRUSTED's 0.6 mm pixel (downsample 11 = 0.593 mm), soft tissue above the bone
python scripts/measure_sweep_realism.py --data ultrabones --depth-window 5 22 --out outputs/realism/ub_ds11_tracked.json \
  --override "data.specimens=[specimen01,specimen02,specimen03,specimen04]" "data.anatomies=[fibula,tibia]" data.downsample=11
# TRUSTED as benchmarked, and the freehand variant (test split)
python scripts/measure_sweep_realism.py --data trusted --subjects 263L 263R 443R 711L 738R 466L 466R 721L --out outputs/realism/trusted_legacy.json
python scripts/measure_sweep_realism.py --data trusted_freehand --subjects 263L 263R 443R 711L 738R 466L 466R 721L --out outputs/realism/fh_tracked.json
```

The scorecard (`sonovision.eval.realism`) has three families. **Trajectory** statistics come from
the poses: frame spacing, rotation, wobble, reversals and gaps. **Consistency** is the normalised
cross-correlation (NCC) between frames whose planes nearly coincide (out-of-plane offset under
0.5 mm, angle under 3 degrees, in-plane offset under 15 mm). The second frame is warped onto the
first frame's pixels before scoring. "Same" pairs come from one pass, within 3 s. "Revisit" pairs
come from different passes more than 3 s apart. Frames either side of a turnaround are in different
passes but only moments apart, so they count as neither. **Pose error** is the observed-vs-true distance, for synthetic sweeps only.

## Finding 1: the legacy reslices look from the wrong side

Every TRUSTED volume has the same orientation (direction `diag(-1, -1, 1)`, world y = -0.3 mm x the
y index). Its imaged footprint grows from almost nothing at y index 0 (2 % of voxels non-zero in the
first tenth) to a maximum near index 266, which is the fan of the original 3D probe. The probe
therefore sat at the **low y-index, high world-y** side, and sound travelled toward world -y. Kidneys
lie 44 to 105 mm below the first imaged row (median 70 mm).

The reslicer's convention puts the virtual probe 5 mm outside the kidney box along world -y and
looks down +y. That places the probe on the **deep** side of the kidney, looking back toward the
real transducer. On 206L, the top row of a legacy frame sits at y index 271 and the bottom row at
112. Half of the bottom rows fall outside the source fan, because they approach its apex. Every
artefact baked into the volume therefore runs up the frame: shadows sit above the structures that
cast them, and attenuation brightens with frame depth.

Compounding and the point methods do not care. Beam-axis models do. Ultra-NeRF attenuation and the
UltraGauss shadow integrate down the rows, which here is against the true propagation. The UltraGauss
volume export inherits the same direction (`volume_shadow: auto` uses the fitting frames' mean beam
axis).

`beam_world: [0, -1, 0]` (on `data=trusted` via `+data.beam_world=[0,-1,0]`, and the default of
`data=trusted_freehand`) rotates every sweep 180 degrees about world x through the kidney-box centre.
The probe then sits on the original probe's side. The legacy default is unchanged bit for bit, so
every locked-protocol number still reproduces.

## Finding 2: what real sweeps look like (UltraBones tibia and fibula, tracked poses)

81 tracked tibia and fibula records from 12 specimens (median, with p10 to p90 in brackets), against
the 24 legacy TRUSTED test sweeps (8 kidneys, three sweeps each):

| statistic | UltraBones, tracked | TRUSTED legacy |
|---|---|---|
| passes over the anatomy (reversals + 1) | 4 [3, 5] | 1 |
| frame step (mm) | 0.87 [0.69, 1.13] | 1.37 (linear sweeps), 1.06 (fan), constant within a sweep |
| out-of-plane step p95 (mm) | 3.5 [2.2, 5.1] | 1.37 |
| out-of-plane step CV | 2.8 [1.6, 4.9] | 0 |
| in-plane step (mm) | 0.20 [0.15, 0.27] | 0 |
| rotation per frame (degrees) | 0.14 [0.11, 0.19] | 0 (linear), 1.28 (fan) |
| plane-normal spread p95 (degrees) | 12.4 [9.0, 16.6] | 0 (linear), 28.7 (fan) |
| beam-axis spread p95 (degrees) | 26.3 [17, 35] | 0 (linear), 28.7 (fan) |
| gaps of 200 ms or more, per second | 0.43 [0.25, 0.60] | none |
| hand speed (mm/s) | 15.1 [11.3, 20.1] | no timing |

Real sweeps go back and forth about four times. The hand moves irregularly: the p95 step is four
times the median. The probe rocks steadily: 0.14 degrees per frame, adding up to a 26 degree spread
of the beam axis over a record. A legacy sweep is one uniform pass, either a pure translation or a
pure fan. It has no revisits, so the scorecard finds no near-coplanar frame pairs in it at all.

## Finding 3: real frames disagree between passes; resliced ones do not

Pairs of frames whose planes nearly coincide. Real frames come from 4 specimens (33 records)
downsampled 11 times to 0.593 mm, which is TRUSTED's pixel, and are scored 5 to 22 mm deep: soft
tissue above the bone, before the bone shadow. TRUSTED frames are scored over the whole frame.

| sweeps | same-pass NCC | revisit NCC | revisit / same | patch SNR |
|---|---|---|---|---|
| UltraBones, tracked poses | 0.967 | 0.519 [0.23, 0.72] | 0.53 [0.24, 0.74] | 3.0 |
| UltraBones, refined poses | 0.944 | 0.565 [0.20, 0.75] | 0.60 [0.21, 0.77] | 3.0 |
| TRUSTED legacy | no pairs | no pairs | — | 11.3 |
| `trusted_freehand`, exact poses | 0.993 | 0.981 | 0.99 | 12.0 |
| `trusted_freehand`, tracking error | 0.987 | 0.906 | 0.92 | 12.0 |

28 of the 33 records have revisits that pass the test. Within one pass, real neighbouring frames agree (0.97). When the probe comes back to the same plane on
a later pass, the image agreement falls to 0.52. The authors' refined poses barely help (0.57):
almost all of that disagreement is not pose error. It is the image itself changing between visits.
Speckle is re-drawn whenever the probe angle, pressure or contact changes, and so are shadows and
gain. Real frames also have a lower patch SNR (3.0 vs 11 to 12, the mean over the standard deviation
of 7 mm square patches, 12 x 12 px here). The same-anatomy twin below shows that this difference comes from the tissue and the
depth window, not from the view.

A resliced frame is a cut through one fixed volume. Revisits therefore agree almost exactly (0.99 of the
same-pass agreement). With realistic tracking error added, they still reach 0.92 of it. Decorrelation with distance along the
elevation axis is similar in both: within a pass, NCC falls from 0.97 to 0.85 over 3 mm in real
frames and from 0.99 to 0.88 in `trusted_freehand`. Sample spacing is not the gap; image formation is.

**Comparing across anatomies.** The absolute values above (NCC, SNR, and any reconstruction PSNR)
depend on the tissue, its contrast, the pixel size and the field of view. A bone-and-soft-tissue
number is not on the same scale as a kidney number. The revisit-to-same ratio normalises each record
by its own same-pass agreement, which removes most of that, but not all: tissue that is more
self-similar decorrelates less. The [same-anatomy twin](#same-anatomy-ultrabones-against-its-own-resliced-twin)
below removes the anatomy altogether. On the same records and the same frame pairs, resliced frames
revisit at 0.93 of same-pass agreement, against 0.53 for the real frames. That 0.93 matches the
kidneys' 0.92.

## Tier 1: `data=trusted_freehand`

`TrustedFreehandDataset` keeps `data=trusted`'s volumes, masks, frame lattice (160 x 128 at 0.6 mm),
placement (5 mm outside the kidney box) and patient-grouped splits. It changes the acquisition
([`freehand.py`](../src/sonovision/data/freehand.py)):

- **Hand-held trajectories.** Each sweep makes four passes back and forth over 130 mm, at a smooth
  log-normal hand speed (17 mm/s mean, CV 0.5) and 20 Hz. The two default sweeps are sagittal
  (azimuth 0) and transverse (azimuth 90). Orientation has two smooth parts. One follows the skin: it
  is a function of position with a 40 mm correlation length, so a revisit sees nearly the same angle.
  The other is a slow hand rock with a 5 s time scale. Both rotate the probe about its contact point.
  The probe also drifts laterally and presses along the beam.
- **Frame drops.** Gaps arrive at 2.4 per second with log-normal lengths (median 1.3 frames, log-SD
  1.7, at most 3 s). Like the real records, this keeps about half of the 20 Hz slots.
- **Tracking error.** The sweep carries the observed poses
  `P_obs = P_true @ E_calibration @ E_tracking(t)`, with errors about the image centre: a constant
  calibration offset (0.4 mm and 0.15 degrees per axis), a smooth drift (0.9 / 0.35 / 1.1 mm
  lateral / axial / elevation and 0.4 degrees, 1 s time scale) and tracker-level jitter (0.1 mm,
  0.03 degrees). Images and masks are sampled at the **true** poses. The true poses travel in
  `metadata["frames"]` for diagnostics only: the pipeline strips metadata before reconstruction.
  Withheld frames are scored at the observed pose, exactly as on real data.
- **Probe side.** `beam_world: [0, -1, 0]` (Finding 1).

The defaults were fitted to the UltraBones tracked-pose statistics. Orientation spread was fitted
inside 130 mm windows of the real records, because kidney sweeps are 130 mm long and limb records
about 400 mm. Every value is deterministic per `(seed, subject)`. `pose_error: null` gives exact poses
(an ablation), and every `FreehandSpec` field can be overridden per sweep.

Defaults against the real tracked records (40 synthetic seeds; medians, p10 to p90 in brackets). The
orientation spreads are compared over 130 mm spatial windows of the real records (205 windows, every
pass inside each), because spread grows with sweep length.

| statistic | synthetic | UltraBones, tracked |
|---|---|---|
| reversals | 3 [3, 3] | 3 [2, 4] |
| frame step (mm) | 0.78 [0.66, 1.08] | 0.87 [0.69, 1.13] |
| out-of-plane step, median / p95 (mm) | 0.74 / 2.7 | 0.82 / 3.5 |
| in-plane step (mm) | 0.23 [0.21, 0.31] | 0.20 [0.15, 0.27] |
| rotation per frame, median / p95 (degrees) | 0.18 / 0.57 | 0.14 / 0.80 |
| plane-normal spread p95, 130 mm (degrees) | 6.9 [4.3, 9.8] | 8.1 [5.4, 12.3] |
| beam-axis spread p95, 130 mm (degrees) | 20 [12, 29] | 24 [13, 34] |
| gaps of 200 ms or more, per second | 0.51 [0.40, 0.62] | 0.43 [0.25, 0.60] |
| hand speed (mm/s) | 13.6 [11.1, 19.1] | 15.1 [11.3, 20.1] |
| pose error, median / p95 (mm) | 1.43 / 2.52 | 1.48 [1.12, 1.89] / 2.36 [2.03, 2.92] |
| pose error, median (degrees) | 0.64 [0.52, 0.77] | 0.55 [0.42, 0.67] |

The real pose error is the tracked-vs-refined difference: the refined poses are the authors'
image-based correction, so this is a proxy for the tracker's true error. Every synthetic median falls
inside the real p10 to p90 range. A synthetic sweep has about 360
frames, against about 950 in a real record, only because it covers 130 mm instead of 400 mm.

## Tier 1 results: compounding on the test split

Compounding reconstruction, threshold segmenter, 10 % of frames withheld, the 8 test kidneys. Mean ±
sample standard deviation over kidneys. These runs predate a fix to the noise normalisation in
`smooth_noise`, which moves the default trajectories by at most 0.015 mm, so they were not re-run.

```bash
python -m sonovision.cli.evaluate data=trusted recon=compounding seg=threshold split=test          # legacy
python -m sonovision.cli.evaluate data=trusted recon=compounding seg=threshold split=test +data.beam_world=[0,-1,0]
python -m sonovision.cli.evaluate +experiment=trusted_freehand data.pose_error=null                # exact poses
python -m sonovision.cli.evaluate +experiment=trusted_freehand                                     # tracking error
```

| sweeps | frames | withheld PSNR (dB) | withheld SSIM | 3D SSIM, whole grid | grid observed | 3D SSIM, observed | 3D PSNR, observed (dB) |
|---|---|---|---|---|---|---|---|
| legacy (`data=trusted`) | 240 | 34.06 ± 0.78 | 0.873 | 0.842 | 0.78 | 0.945 | 35.4 |
| legacy, probe on the true side | 240 | 34.52 ± 0.49 | 0.876 | 0.824 | 0.78 | 0.942 | 35.3 |
| freehand, exact poses | 693 | 35.45 ± 0.55 | 0.895 | 0.745 | 0.51 | 0.946 | 35.5 |
| freehand, tracking error | 693 | 31.60 ± 1.13 | 0.803 | 0.684 | 0.51 | 0.842 | 30.6 |

- **The legacy row reproduces the locked protocol** (34.063 ± 0.783, 3D SSIM 0.842).
- **The probe side barely matters to compounding**, which ignores beam direction. The small shifts come
  from the 96 mm frame depth now starting from the other side of the kidney box.
- **Freehand with exact poses is easier on withheld frames** (+1.4 dB). Four overlapping passes at a
  0.8 mm step leave every withheld frame between close neighbours.
- **The whole-grid 3D SSIM drop is the grid, not the reconstruction.** The grid is the bounding box of
  the fitting frames. Rocking the probe 20 degrees about a contact line 96 mm above the frame bottom
  widens that box from 1.86 L to 3.1 L. Freehand sweeps actually observe more tissue than the legacy
  set (1.58 L vs 1.45 L), and both cover 99.9 % of the kidney mask. Inside the observed region the
  SSIM is unchanged (0.946 vs 0.945). Whole-grid scores are therefore not comparable across sweep
  sets; use the `reference_observed/` metrics or a fixed region.
- **Tracking error is the real cost.** At the UltraBones level of error, withheld PSNR falls 3.9 dB
  and observed-region SSIM falls from 0.946 to 0.842. Compounding has no pose correction, so this
  is the headroom a pose-refining method can show on this data and cannot show on legacy sweeps.
- Dice (0.22 to 0.25) comes from the threshold segmenter and does not separate the variants.

## Same anatomy: UltraBones against its own resliced twin

Kidney and bone numbers are not on the same scale, so `data=ultrabones_twin`
([`ultrabones_twin.py`](../src/sonovision/data/datasets/ultrabones_twin.py)) removes the anatomy from
the comparison. It builds each twin in two steps:

1. Every frame of a record is compounded at the authors' refined poses into one volume (0.6 mm
   voxels, distance-weighted, 0.9 mm kernel).
2. Every frame is then cut back out of that volume at the same refined pose.

Anatomy, field of view, pixel size, frame timing, frame drops and labels all stay the real record's.
What is lost is exactly what a resliced dataset lacks: an image that depends on the view. This is
TRUSTED's construction applied to UltraBones.

The sweep carries either the tracked poses, which keep the real tracker error relative to the refined
poses, or the refined poses, which are then exact. Real and twin frames share the same frame pairs and
the same withheld frames, so every number below compares the two record by record.

```bash
python -m sonovision.cli.evaluate data=ultrabones      +experiment=ultrabones_realism                      # real, tracked
python -m sonovision.cli.evaluate data=ultrabones      +experiment=ultrabones_realism data.poses=optimized  # real, refined
python -m sonovision.cli.evaluate data=ultrabones_twin +experiment=ultrabones_realism                      # twin, tracked
python -m sonovision.cli.evaluate data=ultrabones_twin +experiment=ultrabones_realism data.poses=optimized  # twin, exact
python scripts/measure_sweep_realism.py --data ultrabones_twin --depth-window 5 22 --out outputs/realism/ub_twin_tracked.json \
  --override "data.specimens=[specimen01,specimen02,specimen03,specimen04]" "data.anatomies=[fibula,tibia]" data.downsample=11
```

The reconstruction uses the tier-1 protocol on the 33 records of Finding 3 (specimens 1 to 4, 0.593 mm
pixels): compounding on its default 1 mm grid, threshold segmenter, 10 % of frames withheld. The
scorecard uses the same 5 to 22 mm depth window as Finding 3. The `trusted_freehand` rows are the
kidney numbers from above.

| frames, poses | same-pass NCC | revisit NCC | revisit / same | same-pass NCC, 2 to 3 mm apart | patch SNR |
|---|---|---|---|---|---|
| UltraBones real, tracked | 0.967 | 0.519 | 0.53 [0.24, 0.74] | 0.85 | 3.0 |
| UltraBones twin, tracked | 0.986 | 0.914 | 0.93 [0.85, 0.98] | 0.91 | 3.6 |
| UltraBones real, refined | 0.944 | 0.565 | 0.60 [0.21, 0.77] | 0.85 | 3.0 |
| UltraBones twin, exact | 0.997 | 0.987 | 0.99 [0.96, 1.00] | 0.91 | 3.6 |
| `trusted_freehand`, tracking error | 0.987 | 0.906 | 0.92 | 0.88 | 12.0 |
| `trusted_freehand`, exact poses | 0.993 | 0.981 | 0.99 | 0.88 | 12.0 |

Reconstruction, as mean ± sample standard deviation over records. The "twin − real" column is the paired
difference per record from the real frames at the same poses.

| frames, poses | withheld PSNR (dB) | twin − real (dB) | withheld SSIM | 3D SSIM, observed | 3D PSNR, observed (dB) |
|---|---|---|---|---|---|
| UltraBones real, tracked | 22.61 ± 1.55 | | 0.636 | no 3D truth | no 3D truth |
| UltraBones real, refined | 22.83 ± 1.42 | | 0.645 | no 3D truth | no 3D truth |
| UltraBones twin, tracked | 29.96 ± 1.45 | +7.35 ± 0.68 | 0.871 | 0.855 | 26.4 |
| UltraBones twin, exact | 32.05 ± 0.99 | +9.22 ± 0.82 | 0.912 | 0.945 | 32.3 |
| `trusted_freehand`, tracking error | 31.60 ± 1.13 | | 0.803 | 0.842 | 30.6 |
| `trusted_freehand`, exact poses | 35.45 ± 0.55 | | 0.895 | 0.946 | 35.5 |

- **Image formation is most of the gap, on the same tissue.** With the same records, poses and
  withheld frames, resliced frames score 7.4 ± 0.7 dB higher on withheld frames with tracked poses,
  and 9.2 ± 0.8 dB higher with refined poses. That holds on every one of the 33 records, and the
  per-record PSNRs of real and twin correlate at 0.9.
- **The revisit ratio does not depend on the anatomy.** The bone twin revisits at 0.93 (tracked) and
  0.99 (exact), the kidney freehand sweeps at 0.92 and 0.99. The real 0.53 is therefore a valid target
  for kidneys.
- **The anatomy explains the rest of the kidney-to-bone difference, and it is the smaller part.**
  - With tracking error, real bone scores 22.6 dB on withheld frames and kidney freehand 31.6 dB. The
    bone twin, at the same tracking error, scores 30.0 dB. So about 7.4 of the 9.0 dB come from image
    formation, and about 1.6 dB from the anatomy and everything else that differs between the sets
    (field of view, contrast, sweep length).
  - With exact poses the split is 9.2 dB and 3.4 dB.
  - Inside the observed region, the 3D SSIM against the volume is the same for both anatomies (0.945 and 0.946
    with exact poses, 0.855 vs 0.842 with tracking error). The 3D PSNR is 3 to 4 dB lower on bone.
- **On real frames, pose error is hidden.** On real frames, refined poses add 0.22 ± 0.23 dB of
  withheld PSNR over tracked poses, and do better on 27 of the 33 records. The same pose difference
  (1.25 mm median) costs the twin 2.1 ± 0.7 dB, and tracking error costs the kidney sweeps 3.9 dB.
  Real frames disagree between passes so much that withheld frames barely register the pose. A
  pose-refining method therefore cannot show its gain on real data through withheld frames: it needs
  a 3D truth, and only resliced data has one. That is the case for making resliced data look real
  rather than replacing it with real sweeps.
- **Patch SNR comes from the tissue, not the formation.** The twin keeps a patch SNR of 3.6, against
  3.0 for the real frames, so a fixed volume barely smooths the image. Within a pass, neighbouring
  frames share their speckle (NCC 0.97), and revisits are sparse (66 near-coplanar revisit pairs per
  record at the median, out of about 1000 frames). The compounded volume therefore keeps most of each
  region's real speckle, as TRUSTED's volumes keep the speckle of the 3D probe. TRUSTED's 12 against
  UltraBones' 3 reflects the organ, the scanner and the depth window, not view dependence.
- **Within a pass, elevation decorrelation is a small part of the gap.** Real frames decorrelate a
  little faster along the elevation axis (0.85 at 2 to 3 mm apart, against 0.91 for the twin).

The twin has three limits:

- **The volume averages every frame, including the withheld ones.** TRUSTED's volume relates to its
  frames in the same way, but the twin is smoother wherever passes overlap.
- **The twin is built by compounding and reconstructed by compounding,** which favours this method.
  Another reconstructor would show a gap of its own size. Only the real-to-twin difference under one
  method is meaningful.
- **The refined poses stand in for the truth.** Residual error in them looks like image formation
  here, because the twin stays consistent at those poses while the real frames do not. That share
  cannot be large: a pose difference of the full tracked-to-refined size costs the twin only 2.1 dB.

## What tier 1 does not do, and tier 2

Tier 1 makes the acquisition realistic, and the scorecard shows that the acquisition was the smaller
part of the gap. With trajectory, frame drops and tracking error all matched to UltraBones, revisits
still agree at 0.92 of same-pass agreement, against 0.53 in real data. The same-anatomy twin confirms
this on bone: resliced from its own volume, a real record revisits at 0.93 and gains 7.4 dB on
withheld frames. Everything left is in how each image is formed, and a fixed volume cannot supply it:

- **Speckle that depends on the view.** Real speckle is an interference pattern of the resolution
  cell. It is redrawn when the probe angle, position or contact pressure changes. Within one pass it
  barely changes between neighbouring frames; across passes it is new.
- **Shadows and attenuation along the frame's own beam.** TRUSTED volumes carry the shadows and
  attenuation of the original 3D probe's beam. A hand-held frame at a 20 degree rock should shadow
  along its own rays. Since `beam_world` the beam at least points the right way, but at a rock angle
  the baked shadows still lie along the wrong rays.
- **Per-pass settings and contact.** Gain and time-gain compensation shift between passes, coupling
  gel and contact pressure change the brightness near the skin, and pressure compresses tissue
  along the beam (the trajectory already has a pressure term that could drive this).

A tier 2 would add these as a view-dependent image model applied to each resliced frame:

1. A multiplicative speckle field sampled at the resolution-cell scale (about 0.4 mm axial and 1 mm
   lateral). It is seeded by the probe pose, so it decorrelates with elevation, angle and pass the
   way real speckle does.
2. Shadowing and attenuation integrated along each frame's own beam rays, through the intensity and
   label volumes.
3. A smooth random depth-gain curve per pass, and the tissue compression driven by the trajectory's
   pressure term.

The calibration targets come from the scorecard and the twin:

- **Revisit-to-same ratio.** Real frames reach 0.53. Resliced frames reach 0.92 to 0.99 whatever the
  tissue, so this target carries over to kidneys.
- **Within-pass elevation curve.** NCC falls to 0.85 at 2 to 3 mm in real frames.
- **Reconstruction.** On the same records, real frames score 7.4 dB below their twin at tracked poses.
  Refining the poses gains real frames 0.2 dB, against 2.1 dB for the twin. A calibrated tier 2
  should take a step of that order down from tier 1's 31.6 dB, and should hide the pose error in the
  same way.

Patch SNR is not a target, because the twin shows it belongs to the tissue. The success test is the
same as for tier 1: rerun the scorecard, check that the real ranges are met, then rerun the
reconstruction table.

## Data notes found on the way

- **Two `tracking.csv` schemas.** UltraBones specimen 1 has `width,height`. Specimens 2 to 14 (123 of
  the 135 records) have `file_path,sweep_index,...,error` and no size columns. Until PR #16 the adapter
  required `height`, so it loaded specimen 1 only. The fix (size columns optional) was commit 41f968b
  in PR #16, which is merged; this work was built on it.
- **Specimens 10 and 11** were recorded at a deeper setting: 884 x 829 px at 0.057947 mm/px, the
  same 51.2 mm width. The adapter still rejects them, because it assumes 0.05392 mm/px. Supporting
  them needs a per-record pixel size, plus a check of the calibration against the mesh as done for
  specimen 1. They are excluded from the reference above.
- **Real records average about 10 frames per second.** The median interval is 50 ms, but 11.8 % of
  intervals are at least 100 ms, 4.8 % at least 200 ms and 1 % at least a second.
- **Tracked poses are smooth.** Frame to frame they rotate 0.14 degrees and shift 0.2 mm in-plane
  (median). The authors' refined poses are noisier: 0.46 degrees and 0.27 mm. The per-frame jitter in
  the tracked-vs-refined difference therefore comes from the refinement, and tier 1 models tracking
  error as mostly smooth.
