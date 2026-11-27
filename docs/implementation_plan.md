# Implementation status and continuation order

Updated November 17, 2026. The foundation, executable synthetic baseline and a pinned external
simulated liver adapter have been implemented.
Read the dated progress section of [HANDOFF.md](../HANDOFF.md) for executed checks and commit evidence;
its original audit sections intentionally preserve the earlier repository state.

## Available baseline

- Physical grid result validation and full-source lint coverage.
- Known-pose nearest, distance-weighted and Gaussian compounding, with observed/filled coverage.
- Deterministic synthetic subjects, sweep/case/volume serialization, manifests and persisted subject splits.
- Pinned Ultra-NeRF simulated liver import: all 400 source frames checked, 200 rigid-compatible
  `r2` frames admitted, sheared `l2` explicitly quarantined. One anatomy, no verified labels or CT;
  renderer-coordinate parity is established, independent simulator calibration is not.
- Binary threshold segmentation, physical reference resampling, Dice/MSSD/HD95/SSIM/PSNR, withheld-plane
  consistency, coverage/timing and strict JSON reports with undefined-value reasons.
- Hydra orchestration that withholds before fitting, keeps evaluation references outside model inputs,
  writes physical outputs and records configuration/environment provenance.
- PyVista educational display, physical slicing, label controls, frame comparisons and VTI/STL/PNG export.
- Adapted Lightning/MONAI DynUNet with synthetic subject separation, configurable loss/optimizer,
  actual CPU training, safe checkpoint reload and physically aligned sliding-window inference.
- Fixed validation-subject overlays/error maps per epoch, TensorBoard images and learning curves;
  separate final-case withheld residual galleries and labelled segmentation error panels. No test
  subjects are loaded by training diagnostics; missing liver labels remain unavailable.
- Adapted UltraNeRF-Studio per-case neural-field reconstruction: original-resolution r2 GPU smoke,
  Lightning optimization, separate frame validation, checkpoint inference/epoch resume, small-input
  upstream map/gradient parity and explicit display-surrogate volume semantics. This does not
  fulfill faithful original Ultra-NeRF reproduction.
- Adapted ImplicitVol per-case implicit volume (pinned `996f6ea`): upstream
  SIREN/encoding/SSIM loss/schedule on known poses, optional per-frame delta pose refinement,
  native plane rendering, checkpoint inference/resume; not the sensorless PlaneInVol pipeline.
- UltraGauss per-case Gaussian splatting written from the ICLR 2026 paper (no official code):
  plane-intersection rendering, triangular precision, chi-square boxes, Beer-Lambert shadow, paper
  initialisation and learning rates, 3DGS-style density control, snapshots at wall-clock budgets.

These features establish a reproducible software baseline. They do not establish real anatomical
accuracy or reproduce the proposal's advanced methods. [README.md](../README.md) contains runnable
commands; [architecture.md](architecture.md) describes interfaces and outputs.

## Next milestones

The current simulated-data milestone is complete for the supported `r2` subset. Next, investigate
corrected `l2` poses or a justified affine-aware conversion, obtain the complete permitted release
and seek independent geometry/reference evidence. Do not silently repair the current poses.
Static error diagnostics and an initial trainable Studio adaptation are now operational. Longer
controlled reconstruction experiments can build on this subset; supervised liver segmentation
still requires labelled independent subjects.

1. **Establish one scientifically usable real dataset.** Obtain permitted data; verify complete images,
   source spacing, calibration, poses and subject identity. Define registered reference availability,
   healthy-subject scope and missing/corrupt data rejection. Add small format fixtures and a manifest
   before implementing a source adapter. Do not force unposed LiverUSRecon data into a known-pose sweep.
2. **Pin a reproducible environment and installed-package workflow.** Record tested dependency versions,
   verify config discovery outside the repository, and exercise the supported optional visualization
   and training extras. Preserve CPU CI and mark GPU/external tests explicitly.
3. **Integrate one advanced method at a time.** Recheck authoritative sources and permissions, pin code
   and weights, test defining algorithmic behavior, then document deviations. Prioritize methods for
   which data, geometry, licences and compute permit a verifiable implementation. Do not substitute a
   generic network for Ultra-NeRF, ImplicitVol, UltraGauss, MedSAM2 or official nnU-Net.
4. **Define authorized real-data supervision before extending training.** The current DynUNet data
   module accepts synthetic simulated-label targets only. Keep real evaluation references separate
   from a future explicitly designated training-target source. Synthetic two-step execution is verified;
   meaningful model training and independent real anatomical validation remain outstanding.
5. **Run controlled experiments after protocols are fixed.** Separate subject-level training/tuning/test
   cohorts; retain withheld frames, original coverage and undefined metric counts. Compare accuracy
   and processing-time distributions on named hardware. Synthetic software results and real-data
   benchmarks must remain visibly distinct.

At every milestone run focused tests, relevant integration tests, the full CPU suite, Ruff lint/format
checks and mypy. Confirm artifact values and physical metadata by reload. Update the handoff with
executed commands, limitations and exact continuation work. Keep raw data, weights and large outputs
outside Git, and preserve external asset terms independently of the project code licence.
