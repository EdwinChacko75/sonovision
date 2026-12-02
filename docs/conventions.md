# Data, tensor and coordinate conventions

This document is the single source of truth for shapes, units and coordinate systems. Code that
violates it is a bug. All containers live in `sonovision.data.types`.

## Units and handedness

* All physical coordinates are **millimetres** in a right-handed world frame.
* Angles in code are radians; configuration files use degrees (suffix `_deg`).
* Intensities are `float32` in `[0, 1]`. Label maps are unsigned integers; `0` is background.

## 2D frames

| Symbol | Meaning |
| --- | --- |
| `images` | `float32 [N, H, W]`, N frames of one subject |
| `r`, `c` | row (axial / depth) and column (lateral) pixel indices |
| `spacing_rc` | `(row_mm, col_mm)` pixel spacing |
| `masks` | optional `uint8 [N, H, W]` per-frame label maps |

Frame-plane physical coordinates (mm) of pixel `(r, c)`:

```
x = c * spacing_rc[1]      # lateral
y = r * spacing_rc[0]      # depth (ultrasound propagates along +y)
z = 0                      # plane normal (elevational)
```

Pixel `(0, 0)` is the **centre** of the top-left pixel, i.e. the probe contact line is row 0.

## Frame poses

`poses` is `float64 [N, 4, 4]`, each a proper rigid transform `T_world_from_frame`:

```
p_world = T @ [x, y, 0, 1]^T
T[:3, 0]  world direction of the lateral axis (columns)
T[:3, 1]  world direction of the depth axis (rows, beam direction)
T[:3, 2]  plane normal
T[:3, 3]  world position of pixel (0, 0)
```

Dataset adapters are responsible for converting whatever the source provides (pixel-unit
matrices, probe-to-tracker chains, quaternions) into this convention and for recording the
provenance in `Sweep.pose_source` (`tracked | simulated | estimated | unknown`).

Geometry-changing preprocessing (`crop_sweep`, `resize_sweep`) updates `poses`/`spacing_rc` so
that every pixel centre keeps its world position (crop) or the outer image edges stay fixed
(resize, `align_corners=False` semantics).

## Volumes

`Volume.array` is `[D, H, W]`, indexed `(k, j, i)`. The lattice is described by `VolumeGrid`:

| Field | Order | Meaning |
| --- | --- | --- |
| `shape_zyx` | (D, H, W) | array shape |
| `spacing_xyz` | (sx, sy, sz) | voxel size, **x/y/z order** |
| `origin_xyz` | (x, y, z) | world position of the centre of voxel `(i=0, j=0, k=0)` |
| `direction` | 3x3 | columns are world directions of the i, j, k axes (identity = axis aligned) |

```
world(i, j, k) = origin_xyz + direction @ (i*sx, j*sy, k*sz)
```

Mixed ordering is deliberate and mirrors SimpleITK/ITK (`array[z, y, x]` with `(x, y, z)`
physical metadata); field names carry the order suffix so the mismatch is always explicit.
`VolumeGrid.to_sitk_params()` returns values ready for `SimpleITK.Image.SetOrigin/Spacing/Direction`.

## PyTorch tensors

* Volumes: `[C, D, H, W]` (channel first) inside models; batched as `[B, C, D, H, W]`.
* Frames: `[B, C, H, W]` with `C = 1`.
* Points: `[..., 3]` in `(x, y, z)` world mm; `torch_sampling.world_to_normalized` converts to the
  `grid_sample` convention (`align_corners=True`, last dim `(x, y, z)` indexing `(W, H, D)`).
* The only pose refinement in use is ImplicitVol's (`recon/implicitvol_core.py`): a per-frame Euler-angle
  and translation delta applied on the right, `T_new = T_known @ delta`, a perturbation in the frame's own
  coordinates. The twist helpers `se3_exp` and `apply_delta_pose` (`T_new = exp(xi) @ T_old`, a
  left-multiplied world-frame perturbation with `[..., 6] = [v, w]`) exist in `torch_sampling` and are used
  by no reconstructor.

## Reconstruction and evaluation contracts

* `Reconstructor.fit(sweep, grid)` sees **only** the sweep (frames + poses). Reference volumes
  live in `SweepCase` and never reach a reconstructor's fit (constraint C3). Evaluation consumes
  them. Reference labels also supervise segmentation training where the dataset's adapter allows it
  ([training.md](training.md#data-and-label-protocol)), and the nnU-Net also trains on TRUSTED source
  volumes ([nnunet.md](nnunet.md#3d-training-data-dataset501_trustedkidney3d)).
* Withheld-plane evaluation removes frames from the sweep *before* fitting
  (`eval.protocols.split_withheld`), then renders the withheld poses from the fitted result
  (`ReconstructionResult.render_plane`). Neural methods render from the model; volume methods
  resample the volume with trilinear interpolation. The report records which (`render_mode`).
* Surface distances are computed in millimetres using the grid spacing. A metric that cannot be
  computed (missing masks, empty prediction) is reported as `MetricValue(defined=False, reason=...)`.

## Provenance

* Every `MethodInfo` declares an `IntegrationStatus`: `faithful_integration`,
  `adapted_reimplementation`, `simplified_baseline` or `unimplemented`.
* Every synthetic `Sweep` carries `metadata["synthetic"] = True`; reports propagate this flag so
  synthetic results are never mistaken for experiments on real data.
