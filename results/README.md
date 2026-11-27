# Results guide

A guided tour of the benchmark results: what to open, how to read each chart, and what it means.
For the code and how to rerun everything, see [`bench/README.md`](../bench/README.md).

## The one-minute version

1. **Filling gaps between frames:** simple inverse-distance weighting (IDW) beats every learned
   method and the team's compounding once frames are more than about 2 mm apart. This holds on
   simulated data and on real thyroid scans, and on 504 scans as well as 32.
2. **Labels need dense frames:** anatomy labels copied across a gap degrade much faster than the
   image does. Frames should be within a few millimetres of each other.
3. **Thyroid volume is forgiving:** even keeping one frame every 12 mm, the volume error (median 10%)
   stays below how much two physicians disagree (12%).
4. **Labels can be predicted from the images:** a small U-Net reaches a Dice of 0.86 against
   expert labels on people it never saw, in 0.05 s per scan. A plain threshold gets 0.21.
5. **Open problem:** a model fitted on one sweep loses about 5 dB on a sweep taken at a different
   angle, and brightness correction explains only 1 dB of that. Ultrasound looks different from
   different directions. This is the motivation for ultrasound-specific methods (Ultra-NeRF, E2).

## Words used below

| Term | Meaning |
|---|---|
| **Withheld frames** | Frames hidden from a method. It must predict them from the frames it was given. |
| **Gap / buffer** | How far the hidden frames are from the nearest given frame. A larger buffer means a bigger gap. The charts show it in mm. |
| **PSNR (dB)** | Pixel accuracy of a predicted image. Higher is better. +3 dB is roughly half the error. |
| **SSIM** | Structural similarity (edges, texture), from 0 to 1. Higher is better. |
| **Dice** | Overlap between two label masks, from 0 (none) to 1 (identical). |
| **IDW** | Inverse-distance weighting: each missing pixel is a weighted average of the 4 nearest known pixels in 3D. No training. |
| **Team compounding** | Edwin's reconstruction in `src/sonovision/recon/compounding.py`: spread pixels onto a 1 mm voxel grid with a 1.5 mm kernel. |
| **Fourier MLP, hash-grid, Gaussian field** | Learned "neural field" methods that fit a function from 3D position to brightness. |

## Charts, in the order to read them

All charts are in [`figures/`](figures/). The `.svg` files open in any browser; hover over a point to
see its value.

### 1. Simulated sweep: which method fills gaps best? (E1)

![chart1](figures/chart1_simulated_psnr_vs_gap.svg)

- **Data:** the UltraNeRF-Studio simulated sweep. 20 frames are hidden; the x-axis is how far they are
  from the nearest given frame.
- **How to read it:** each line is a method; higher is better.
- **What it shows:**
  - At about 2 mm every method is similar, and the team's compounding is narrowly best (31.8 dB).
  - Past 3 mm compounding falls off a cliff to 14 dB. Its 1.5 mm kernel leaves the gap empty
    (black), so this is a design limit, not a bug.
  - IDW degrades the most gracefully. The learned methods sit between the two.
- **For the team:** compounding is great when frames are dense. It needs hole filling, or an IDW
  fallback, when the sweep has gaps.
- Table with 95% confidence intervals: [`SUMMARY.md`](SUMMARY.md).

### 2. Real thyroid: does that ranking hold? (E1 on SegThy)

![chart2](figures/chart2_segthy_psnr_vs_gap.svg)

- **Data:** 32 real thyroid scans with expert labels.
- **The y-axis** is PSNR inside the scanned area only, so the black background doesn't inflate the score.
- **What it shows:** the same pattern. IDW is on top at every gap, compounding drops at 4 mm, and the
  learned methods are in between.
- **Scale check (E6):** IDW and nearest were rerun on all 504 scans. The numbers match within about
  0.4 dB, with much tighter confidence intervals: [`E6_SCALE_SUMMARY.md`](E6_SCALE_SUMMARY.md).
- **Caveat:** SegThy provides 3D volumes, not raw 2D frames, so our "frames" are slices of a volume.
  They are cleaner than real probe frames, so absolute scores are optimistic. The comparison between
  methods is still fair.
- Full table: [`SEGTHY_ALL_SUMMARY.md`](SEGTHY_ALL_SUMMARY.md).

### 3. Real thyroid: do anatomy labels survive a gap?

![chart3](figures/chart3_label_dice_vs_gap.svg)

- **What it measures:** expert labels on the given frames are copied to the hidden frames from the
  nearest frame. Dice is then averaged over the thyroid, carotid artery and jugular vein.
- **What it shows:** Dice drops from 0.59 at 2.4 mm to 0.04 at 11.6 mm. Thin structures such as
  vessels shift position quickly between slices.
- **Why it matters:** for a labelled 3D view (the project's goal), frames must be close together,
  stricter than for the image alone (chart 2).

### 4. Thyroid volume: how sparse can a sweep be? (E7)

![chart4](figures/chart4_volume_error_vs_gap.svg)

- **What it measures:** keep one frame every *k* mm, rebuild the 3D thyroid from those frames, and
  compare its volume with the full scan.
- **The dashed line** is how much the volume of the same thyroid lobe varies between different
  physicians and repeat scans (median 12%, from 56 lobes). An error below it is clinically
  unnoticeable.
- **What it shows:**
  - Nearest-frame filling stays below the line even at 12 mm spacing.
  - "Shape blending" looks smoother but crosses the line at about 6 mm.
- **Why this isn't a contradiction with chart 3:**
  - Chart 3 hides a whole block of frames and scores small vessels at the block's centre.
  - Chart 4 keeps frames evenly spaced, so any point is at most half the spacing from a frame. It
    also measures total volume, where over- and under-estimates partly cancel.
  - Different questions, so different tolerances.
- Tables: [`e7_volumetry_network/VOLUMETRY.md`](e7_volumetry_network/VOLUMETRY.md) (501 scans) and
  [`e7_volumetry_expert/VOLUMETRY.md`](e7_volumetry_expert/VOLUMETRY.md) (32 expert scans).

### 5. Can the system label the thyroid itself? (E8)

![chart5](figures/chart5_segmentation_dice.svg)

- **Setup:**
  - A small 2D U-Net is trained on 234 scans labelled by the SegThy authors' network.
  - It is tested on the 32 expert-labelled scans, which come from 16 different volunteers, so no
    person is in both sets.
  - Each dot is one test scan.
- **What it shows:** the U-Net reaches a median Dice of 0.86 (range about 0.75–0.92). A plain Otsu
  brightness threshold gets 0.21: thresholding alone cannot find the thyroid.
- **In 3D:** with U-Net masks and one frame every 4 mm, the median volume error is 8.5%, versus 1.3%
  with expert masks. Segmentation, not frame spacing, is now the larger error, but it still stays
  under the 12% physician variation. The errors go both ways (17 of 32 scans are under-estimates),
  so there is no systematic bias.
- **Example outlines** (expert in green, U-Net in red):
  - [`001_P1_1_left`](figures/e8_segmentation_001_P1_1_left.png)
  - [`001_P1_1_right`](figures/e8_segmentation_001_P1_1_right.png)
  - [`002_P2_2_left`](figures/e8_segmentation_002_P2_2_left.png)
  - [`002_P2_2_right`](figures/e8_segmentation_002_P2_2_right.png)
- Table: [`e8_segmentation/SEGMENTATION.md`](e8_segmentation/SEGMENTATION.md).

### 6. Why a new sweep angle is hard (E3)

![e3](figures/e3_cross_sweep_idw.png)

- **Setup:** fit on simulated sweep `l2`, then predict a frame of sweep `r2`. The two sweeps cover
  the same region, with the beam tilted 13° differently.
- **How to read it:** the panels are the real `r2` frame, the IDW prediction, and the absolute error
  (bright = wrong).
- **What it shows:**
  - The prediction carries a dark vertical shadow band that is not in the real frame. Shadows
    follow the beam, so they move when the probe angle changes. That band is the bright stripe
    in the error panel.
  - Every method scores about 23–26 dB here, compared with about 31 dB on its own sweep, even
    though the nearest known pixel is only about 1 mm away.
  - Matching overall brightness ("oracle gain") recovers only about 1 dB.
- Same view for every method: [`figures/e3_cross_sweep_*.png`](figures/). Table: [`SUMMARY.md`](SUMMARY.md) (E3 section).

## Other files here

| File | What it is |
|---|---|
| [`E0_SUMMARY.md`](E0_SUMMARY.md) | Proof that the refactored code reproduces the Nov 5 progress-update numbers exactly |
| [`screening/SCREENING.md`](screening/SCREENING.md) | Which public datasets were considered, and why SegThy was chosen |
| `*/results.jsonl` | One row per run, with every number behind the tables |
| `*/run_config.json` | Exact command, software versions, code commit and input file hashes for each experiment |
| `QUEUE_STATUS.md`, `FAILURES.md` | DGX job history. E6 and E8 failed once on misnamed files, then were fixed and rerun OK |
| `figures/*.csv` | The numbers behind each chart, ready for Excel or Google Sheets |

The charts are regenerated with `python -m analysis.charts` (standard library only).
