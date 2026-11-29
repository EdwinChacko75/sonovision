# Freehand realism: what resliced sweeps lack, and the first tier that adds it

Resliced TRUSTED sweeps are real kidney tissue under an idealised acquisition (see
[datasets.md](datasets.md#trusted-kidney-ultrasound-real-anatomy-resliced-acquisition)). This page
measures how far they are from real tracked freehand sweeps, using UltraBones100k as the reference.
UltraBones is the only public set with real tracked 2D sweeps and a 3D label. It then describes
`data=trusted_freehand`, which adds the acquisition side of that gap (trajectory, frame drops,
tracking error, probe side), and what remains for the image-formation tier.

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
first frame's pixels before scoring. "Same" pairs come from one pass and "revisit" pairs from
different passes. **Pose error** is the observed-vs-true distance, for synthetic sweeps only.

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
| frame step (mm) | 0.87 [0.69, 1.13] | 1.37, constant |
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
| UltraBones, tracked poses | 0.967 | 0.592 [0.32, 0.81] | 0.61 [0.33, 0.85] | 3.0 |
| UltraBones, refined poses | 0.944 | 0.611 [0.36, 0.79] | 0.65 [0.38, 0.83] | 3.0 |
| TRUSTED legacy | no pairs | no pairs | — | 11.3 |
| `trusted_freehand`, exact poses | 0.993 | 0.985 | 0.99 | 12.0 |
| `trusted_freehand`, tracking error | 0.987 | 0.921 | 0.93 | 12.0 |

Within one pass, real neighbouring frames agree (0.97). When the probe comes back to the same plane on
a later pass, the image agreement falls to 0.59. The authors' refined poses barely help (0.61):
almost all of that disagreement is not pose error. It is the image itself changing between visits.
Speckle is re-drawn whenever the probe angle, pressure or contact changes, and so are shadows and
gain. Real frames are also four times grainier (patch SNR 3.0 vs 11 to 12, the mean over the standard
deviation of 8 x 8 patches).

A resliced frame is a cut through one fixed volume. Revisits therefore agree almost exactly (0.99).
Even with realistic tracking error added, they reach only 0.93. Decorrelation with distance along the
elevation axis is similar in both: within a pass, NCC falls from 0.97 to 0.85 over 3 mm in real
frames and from 0.99 to 0.88 in `trusted_freehand`. Sample spacing is not the gap; image formation is.

**Comparing across anatomies.** The absolute values above (NCC, SNR, and any reconstruction PSNR)
depend on the tissue, its contrast, the pixel size and the field of view. A bone-and-soft-tissue
number is not on the same scale as a kidney number. The revisit-to-same ratio normalises each record
by its own same-pass agreement, which removes most of that, but not all: tissue that is more
self-similar decorrelates less. The clean test is a same-anatomy twin, which reslices UltraBones' own
compounded volume at its tracked poses and scores it against the real frames. This has not been run
yet.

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
standard deviation over kidneys.

```bash
python -m sonovision.cli.evaluate data=trusted recon=compounding seg=threshold split=test          # legacy
python -m sonovision.cli.evaluate data=trusted recon=compounding seg=threshold split=test +data.beam_world=[0,-1,0]
python -m sonovision.cli.evaluate +experiment=trusted_freehand data.pose_error=null                # exact poses
python -m sonovision.cli.evaluate +experiment=trusted_freehand                                     # tracking error
```

| sweeps | frames | withheld PSNR (dB) | withheld SSIM | 3D SSIM, whole grid | grid observed | 3D SSIM, observed | 3D PSNR, observed (dB) |
|---|---|---|---|---|---|---|---|
| legacy (`data=trusted`) | 240 | 34.06 ± 0.73 | 0.873 | 0.842 | 0.78 | 0.945 | 35.4 |
| legacy, probe on the true side | 240 | 34.52 ± 0.46 | 0.876 | 0.824 | 0.78 | 0.942 | 35.3 |
| freehand, exact poses | 693 | 35.45 ± 0.52 | 0.895 | 0.745 | 0.51 | 0.946 | 35.5 |
| freehand, tracking error | 693 | 31.60 ± 1.05 | 0.803 | 0.684 | 0.51 | 0.842 | 30.6 |

- **The legacy row reproduces the locked protocol** (34.063 ± 0.732, 3D SSIM 0.842).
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

## What tier 1 does not do, and tier 2

Tier 1 makes the acquisition realistic, and the scorecard shows that the acquisition was the smaller
part of the gap. With trajectory, frame drops and tracking error all matched to UltraBones, revisits
still agree at 0.93 of same-pass agreement, against 0.61 in real data. Frames are still three to
four times smoother (patch SNR 12 vs 3). Everything left is in how each image is formed, and a fixed
volume cannot supply it:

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

The calibration targets are the scorecard numbers: the revisit-to-same ratio (0.61), patch SNR (3)
and the elevation decorrelation curve. Because these are measured on bone and soft tissue, tier 2
should first run the same-anatomy twin (Finding 3). That splits UltraBones' own real-vs-resliced gap
into what a fixed volume removes, and gives a target that does not depend on the organ. The success
test is the same as here: rerun the scorecard, check that the real ranges are met, then rerun the
reconstruction table.

## Data notes found on the way

- **Two `tracking.csv` schemas.** UltraBones specimen 1 has `width,height`. Specimens 2 to 14 (123 of
  the 135 records) have `file_path,sweep_index,...,error` and no size columns. The adapter on main
  required `height`, so it loaded specimen 1 only. The fix (size columns optional) is commit 41f968b on
  `feat/ultrabones-bone-segmenter`, and this branch carries the identical hunk.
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
