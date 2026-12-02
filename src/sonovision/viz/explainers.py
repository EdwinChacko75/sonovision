"""Slide-ready figures that explain the evaluation metrics and the withheld-plane protocol.

Each figure explains one idea using the repository's own code: every score comes from
``eval.metrics`` (Dice, MSSD, HD95, PSNR), the hold-out from ``eval.protocols``, the
reconstruction from ``recon.compounding`` and the frames from ``data.reslice``. The sweep,
frame, compounding and hold-out settings are read from the locked TRUSTED configs, so the
figures follow the protocol rather than a copy of it.

Inputs are a toy kidney-shaped mask and the synthetic phantom, never patient data, and every
figure says so. These figures explain what the metrics measure; they are not results and must
not be quoted as method performance.

    python -m sonovision.viz.explainers --out ../presentation-figures/explainers
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter, generate_binary_structure
from scipy.ndimage import label as label_components

from sonovision.data.reslice import FrameSpec, frame_validity, reslice_sweep
from sonovision.data.synthetic import PhantomConfig, SweepSpec, make_intensity_volume, make_label_volume
from sonovision.data.types import Sweep, Volume, VolumeGrid
from sonovision.eval.metrics import dice, surface_distances
from sonovision.eval.protocols import evaluate_withheld, split_withheld
from sonovision.geometry.transforms import frame_corners_world, frame_pixel_centers_world
from sonovision.recon.base import ReconstructionResult
from sonovision.recon.compounding import CompoundingReconstructor

REPO_ROOT = Path(__file__).resolve().parents[3]

# ----------------------------------------------------------------------------- palette
# Light-mode reference palette (validated: first three categorical slots pass all-pairs CVD
# checks). Text always uses the ink tokens; colour marks carry identity beside the text.
SURFACE = "#ffffff"
INK = "#191919"
INK_2 = "#666666"
GRIDLINE = "#e7e7e7"
AXIS = "#c2c2c2"
BLUE = "#257de0"  # reference / current hold-out
ORANGE = "#f47230"  # prediction / block hold-out
AQUA = "#00b894"  # unseen oblique planes
MATCH = "#d4d4d4"  # true-positive overlap: neutral so the errors carry the colour
NEUTRAL_LINE = "#4d4d4d"
BLUE_RAMP = ("#f2f8ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
ORANGE_RAMP = ("#fde6d8", "#f9b991", "#f47230", "#c9531a", "#7f300a")
SLIDE_INCHES = (13.333, 7.5)
TIMES, MINUS = "×", "−"  # noqa: RUF001 (typographic signs for slide text)

SYNTHETIC_NOTE = "Synthetic phantom, not patient data"
TOY_NOTE = "Toy kidney-shaped mask on a 0.6 mm grid (TRUSTED's evaluation grid), not patient data"


# ============================================================================ computation
@dataclass(frozen=True)
class ToyKidney:
    """A bean-shaped binary mask with its signed distance (mm, positive inside)."""

    reference: np.ndarray
    grid: VolumeGrid
    signed_distance_mm: np.ndarray

    @property
    def spacing_mm(self) -> float:
        return float(self.grid.spacing_xyz[0])


def toy_kidney(spacing_mm: float = 0.6) -> ToyKidney:
    """Kidney-sized bean (about 112 x 60 x 48 mm) with a medial notch, on an isotropic grid.

    The grid leaves room on the lateral (-x) side for the stray-blob example.
    """
    lo = np.array([-88.0, -34.0, -70.0])
    hi = np.array([48.0, 34.0, 70.0])
    n = np.floor((hi - lo) / spacing_mm).astype(int) + 1
    grid = VolumeGrid(
        shape_zyx=(int(n[2]), int(n[1]), int(n[0])),
        spacing_xyz=(spacing_mm, spacing_mm, spacing_mm),
        origin_xyz=(float(lo[0]), float(lo[1]), float(lo[2])),
    )
    x = (lo[0] + spacing_mm * np.arange(n[0]))[None, None, :]
    y = (lo[1] + spacing_mm * np.arange(n[1]))[None, :, None]
    z = (lo[2] + spacing_mm * np.arange(n[2]))[:, None, None]
    bent_x = x - 0.0025 * z**2  # poles curve towards the medial (+x) side
    body = (bent_x / 30.0) ** 2 + (y / 24.0) ** 2 + (z / 56.0) ** 2 <= 1.0
    notch = ((x - 27.0) / 13.0) ** 2 + (y / 14.0) ** 2 + (z / 20.0) ** 2 <= 1.0
    # Round the corners where the notch meets the body (about 2 mm), as a real outline would be.
    reference = gaussian_filter((body & ~notch).astype(np.float32), sigma=2.0 / spacing_mm) > 0.5
    sampling = grid.spacing_zyx
    signed = distance_transform_edt(reference, sampling=sampling) - distance_transform_edt(
        ~reference, sampling=sampling
    )
    return ToyKidney(reference, grid, signed.astype(np.float32))


def plausible_prediction(kidney: ToyKidney, *, wobble_mm: float = 2.0, correlation_mm: float = 10.0, seed: int = 0):
    """A segmenter-like mistake: the boundary moves in and out smoothly by about ``wobble_mm``."""
    rng = np.random.default_rng(seed)
    noise = gaussian_filter(rng.standard_normal(kidney.reference.shape), sigma=correlation_mm / kidney.spacing_mm)
    noise /= noise.std()
    return kidney.signed_distance_mm + wobble_mm * noise > 0


@dataclass(frozen=True)
class SurfaceBreakdown:
    """Per-point directed distances behind MSSD and HD95, computed exactly as ``eval.metrics``."""

    prediction_surface: np.ndarray
    reference_surface: np.ndarray
    to_reference_mm: np.ndarray  # distance field to the reference surface
    to_prediction_mm: np.ndarray  # distance field to the predicted surface

    @property
    def prediction_to_reference(self) -> np.ndarray:
        return self.to_reference_mm[self.prediction_surface]

    @property
    def reference_to_prediction(self) -> np.ndarray:
        return self.to_prediction_mm[self.reference_surface]

    @property
    def mssd_mm(self) -> float:
        return float(0.5 * (self.prediction_to_reference.mean() + self.reference_to_prediction.mean()))

    @property
    def hd95_mm(self) -> float:
        return float(
            max(
                np.percentile(self.prediction_to_reference, 95, method="linear"),
                np.percentile(self.reference_to_prediction, 95, method="linear"),
            )
        )

    @property
    def max_mm(self) -> float:
        """The maximum surface distance (HD100), for contrast with HD95."""
        return float(max(self.prediction_to_reference.max(), self.reference_to_prediction.max()))


def island_boundary_share(prediction: np.ndarray, breakdown: SurfaceBreakdown) -> float:
    """Share of the predicted boundary voxels that lie outside the prediction's largest component."""
    components, count = label_components(np.asarray(prediction, bool))
    if count <= 1:
        return 0.0
    largest = 1 + int(np.argmax(np.bincount(components.ravel())[1:]))
    surface = breakdown.prediction_surface
    return int(np.count_nonzero(surface & (components != largest))) / int(np.count_nonzero(surface))


def surface_breakdown(prediction: np.ndarray, reference: np.ndarray, grid: VolumeGrid) -> SurfaceBreakdown:
    """Directed distances under the repository's surface convention, checked against it.

    Raises if the summary disagrees with :func:`sonovision.eval.metrics.surface_distances`, so a
    figure can never show a different definition from the one the pipeline reports.
    """
    pred, ref = np.asarray(prediction, bool), np.asarray(reference, bool)
    if not pred.any() or not ref.any():
        raise ValueError("surface breakdown requires two nonempty masks")
    connectivity = generate_binary_structure(3, 1)
    pred_surface = pred & ~binary_erosion(pred, structure=connectivity, border_value=0)
    ref_surface = ref & ~binary_erosion(ref, structure=connectivity, border_value=0)
    breakdown = SurfaceBreakdown(
        pred_surface,
        ref_surface,
        distance_transform_edt(~ref_surface, sampling=grid.spacing_zyx),
        distance_transform_edt(~pred_surface, sampling=grid.spacing_zyx),
    )
    official = {m.name: m.value for m in surface_distances(pred, ref, grid)}
    if not (np.isclose(official["mssd_mm"], breakdown.mssd_mm) and np.isclose(official["hd95_mm"], breakdown.hd95_mm)):
        raise RuntimeError("explainer surface distances disagree with sonovision.eval.metrics")
    return breakdown


@dataclass(frozen=True)
class MaskScores:
    dice: float
    mssd_mm: float
    hd95_mm: float
    true_positive: int
    false_negative: int
    false_positive: int


def score_masks(prediction: np.ndarray, reference: np.ndarray, grid: VolumeGrid) -> MaskScores:
    """Dice, MSSD and HD95 from ``eval.metrics`` plus the voxel counts behind Dice."""
    pred, ref = np.asarray(prediction, bool), np.asarray(reference, bool)
    value = dice(pred, ref).value
    surface = {m.name: m.value for m in surface_distances(pred, ref, grid)}
    if value is None or surface["mssd_mm"] is None or surface["hd95_mm"] is None:
        raise ValueError("explainer masks must give defined scores")
    return MaskScores(
        float(value),
        float(surface["mssd_mm"]),
        float(surface["hd95_mm"]),
        int(np.count_nonzero(pred & ref)),
        int(np.count_nonzero(ref & ~pred)),
        int(np.count_nonzero(pred & ~ref)),
    )


def same_dice_cases(kidney: ToyKidney) -> dict[str, np.ndarray]:
    """Three different mistakes tuned to about the same Dice.

    ``inset``: boundary 2 mm inside everywhere. ``shift``: the right shape in the wrong place
    (lateral voxel shift chosen to match the inset's Dice). ``blob``: a slightly tight mask plus
    a stray island about 20 mm from the kidney (tightness chosen to match the same Dice).
    """
    ref, sdf = kidney.reference, kidney.signed_distance_mm
    inset = sdf > 2.0
    target = float(dice(inset, ref).value or 0.0)

    def dice_of(mask: np.ndarray) -> float:
        return float(dice(mask, ref).value or 0.0)

    shift_vox = min(range(1, 60), key=lambda k: abs(dice_of(np.roll(ref, k, axis=2)) - target))
    shift = np.roll(ref, shift_vox, axis=2)
    g = kidney.grid
    x = (g.origin_xyz[0] + kidney.spacing_mm * np.arange(g.shape_zyx[2]))[None, None, :]
    y = (g.origin_xyz[1] + kidney.spacing_mm * np.arange(g.shape_zyx[1]))[None, :, None]
    z = (g.origin_xyz[2] + kidney.spacing_mm * np.arange(g.shape_zyx[0]))[:, None, None]
    island = (x + 63.0) ** 2 + y**2 + (z - 4.0) ** 2 <= 12.0**2
    blob = min(
        ((sdf > t) | island for t in np.linspace(0.0, 2.5, 26)),
        key=lambda mask: abs(dice_of(mask) - target),
    )
    return {"inset": inset, "shift": shift, "blob": blob}


# ------------------------------------------------------------------------- hold-out study
@dataclass(frozen=True)
class ProtocolSettings:
    """The locked TRUSTED acquisition, reconstruction and hold-out settings."""

    sweeps: tuple[SweepSpec, ...]
    frame: FrameSpec
    compounding: dict[str, Any]
    withheld_fraction: float
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "sweeps": [asdict(s) for s in self.sweeps],
            "frame": asdict(self.frame),
            "compounding": self.compounding,
            "withheld_fraction": self.withheld_fraction,
            "seed": self.seed,
        }


def load_protocol(repo_root: Path = REPO_ROOT) -> ProtocolSettings:
    """Read the protocol from ``configs/`` (data=trusted, recon=compounding, top-level hold-out)."""
    from omegaconf import OmegaConf

    configs = repo_root / "configs"
    data: Any = OmegaConf.to_container(OmegaConf.load(configs / "data" / "trusted.yaml"), resolve=False)
    recon: Any = OmegaConf.to_container(OmegaConf.load(configs / "recon" / "compounding.yaml"), resolve=False)
    top: Any = OmegaConf.to_container(OmegaConf.load(configs / "config.yaml"), resolve=False)
    frame = data["frame"]
    compounding = {k: v for k, v in recon.items() if not k.startswith("_")}
    compounding["grid_spacing_xyz"] = tuple(float(v) for v in compounding["grid_spacing_xyz"])
    return ProtocolSettings(
        sweeps=tuple(SweepSpec(**spec) for spec in data["sweeps"]),
        frame=FrameSpec(
            shape_hw=(int(frame["shape_hw"][0]), int(frame["shape_hw"][1])),
            spacing_rc=(float(frame["spacing_rc"][0]), float(frame["spacing_rc"][1])),
            probe_offset_mm=float(frame["probe_offset_mm"]),
        ),
        compounding=compounding,
        withheld_fraction=float(top["withheld_fraction"]),
        seed=int(top["seed"]),
    )


def kidney_phantom(spacing_mm: float = 0.6, seed: int = 0) -> tuple[Volume, Volume]:
    """The repository's synthetic phantom, sized like a kidney, on a 140 mm cube.

    Organ radii (30, 24, 55) mm; texture correlation shortened to 0.6 mm and strengthened so
    the intensity varies on a speckle-like scale. Everything else is the phantom default.
    """
    n = round(140.0 / spacing_mm) + 1
    cfg = PhantomConfig(
        shape_zyx=(n, n, n),
        spacing_xyz=(spacing_mm, spacing_mm, spacing_mm),
        organ_radii_mm=(30.0, 24.0, 55.0),
        texture_sigma_mm=0.6,
        texture_strength=0.25,
    )
    rng = np.random.default_rng(seed)
    labels = make_label_volume(cfg, rng)
    return labels, make_intensity_volume(labels, cfg, rng)


def block_holdout_indices(
    sweep_ids: Sequence[str], sizes: Sequence[int] = (7, 15, 3), centres: Sequence[float] = (0.25, 0.5, 0.75)
) -> np.ndarray:
    """Contiguous withheld blocks inside every sweep (an exclusion-buffer style hold-out).

    Block ``i`` has ``sizes[i]`` frames centred at fraction ``centres[i]`` of the sweep. Blocks
    must not overlap and must leave fitting frames in every sweep.
    """
    if len(sizes) != len(centres):
        raise ValueError("sizes and centres must have the same length")
    ids = np.asarray(sweep_ids)
    chosen: list[int] = []
    for key in sorted(set(ids.tolist())):
        members = np.flatnonzero(ids == key)
        taken: set[int] = set()
        for size, centre in zip(sizes, centres, strict=True):
            mid = round(centre * (len(members) - 1))
            start = mid - size // 2
            block = list(range(start, start + size))
            if start < 0 or block[-1] >= len(members) or taken.intersection(block):
                raise ValueError(f"block of {size} at {centre} does not fit sweep {key!r}")
            taken.update(block)
        if len(taken) >= len(members):
            raise ValueError(f"blocks would withhold all of sweep {key!r}")
        chosen.extend(int(members[i]) for i in sorted(taken))
    return np.asarray(sorted(chosen), dtype=int)


def distance_to_inputs_mm(fitting: Sweep, frames: Sweep) -> np.ndarray:
    """``[N, H, W]`` distance (mm) from each pixel centre of ``frames`` to the nearest fitting pixel."""
    from scipy.spatial import cKDTree

    centres = np.concatenate(
        [frame_pixel_centers_world(p, fitting.frame_shape_hw, fitting.spacing_rc).reshape(-1, 3) for p in fitting.poses]
    )
    tree = cKDTree(centres)
    out = np.empty((len(frames), *frames.frame_shape_hw), dtype=np.float32)
    for i, pose in enumerate(frames.poses):
        points = frame_pixel_centers_world(pose, frames.frame_shape_hw, frames.spacing_rc).reshape(-1, 3)
        out[i] = tree.query(points, workers=-1)[0].reshape(frames.frame_shape_hw)
    return out


@dataclass
class HoldoutCondition:
    key: str
    label: str
    fitting: Sweep
    test: Sweep
    reconstruction: ReconstructionResult
    distance_mm: np.ndarray  # [N, H, W]
    squared_error: np.ndarray  # [N, H, W]
    valid: np.ndarray  # [N, H, W] pixel centre inside the source volume
    withheld_psnr: float
    withheld_ssim: float
    rendered_nonzero: np.ndarray  # [N, H, W] the reconstruction renders a value above zero


@dataclass
class HoldoutStudy:
    labels: Volume
    intensity: Volume
    sweep: Sweep
    protocol: ProtocolSettings
    conditions: dict[str, HoldoutCondition] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        rows = {}
        for key, c in self.conditions.items():
            d = c.distance_mm[c.valid]
            rows[key] = {
                "label": c.label,
                "test_frames": len(c.test),
                "fitting_frames": len(c.fitting),
                "withheld_psnr_db": c.withheld_psnr,
                "withheld_ssim": c.withheld_ssim,
                "distance_mm_median": float(np.median(d)),
                "distance_mm_p05": float(np.percentile(d, 5)),
                "distance_mm_p95": float(np.percentile(d, 95)),
                "share_within_1mm": float(np.mean(d <= 1.0)),
                "fit_seconds": c.reconstruction.fit_seconds,
                # Same per-frame-then-mean form as withheld_psnr, restricted to a support mask.
                "psnr_valid_db": _mean_masked_psnr(c.squared_error, c.valid),
                "psnr_organ_db": None
                if c.test.masks is None
                else _mean_masked_psnr(c.squared_error, c.valid & (c.test.masks > 0)),
                "empty_share_of_frames": float(1.0 - c.valid.mean()),
            }
        return {"protocol": self.protocol.to_dict(), "conditions": rows, "note": SYNTHETIC_NOTE}


def _mean_masked_psnr(squared_error: np.ndarray, mask: np.ndarray) -> float | None:
    """Mean over frames of PSNR (range 1) within ``mask``; frames with no masked pixel are skipped."""
    values = [10 * np.log10(1.0 / float(e[m].mean())) for e, m in zip(squared_error, mask, strict=True) if m.any()]
    return float(np.mean(values)) if values else None


UNSEEN_SWEEP = SweepSpec(kind="linear", n_frames=24, extent_mm=80.0, azimuth_deg=135.0, tilt_deg=25.0)


def _condition(
    key: str, label: str, fitting: Sweep, test: Sweep, recon: ReconstructionResult, source: Volume
) -> HoldoutCondition:
    scores = {m.name: m.value for m in evaluate_withheld(recon, test, None, mask_metrics=False)}
    rendered = np.stack([recon.render_plane(p, test.frame_shape_hw, test.spacing_rc) for p in test.poses])
    valid = np.stack([frame_validity(source.grid, p, test.frame_shape_hw, test.spacing_rc) for p in test.poses])
    return HoldoutCondition(
        key,
        label,
        fitting,
        test,
        recon,
        distance_to_inputs_mm(fitting, test),
        (rendered.astype(np.float64) - test.images.astype(np.float64)) ** 2,
        valid,
        float("nan") if scores["withheld_psnr"] is None else float(scores["withheld_psnr"]),
        float("nan") if scores["withheld_ssim"] is None else float(scores["withheld_ssim"]),
        rendered > 0,
    )


def run_holdout_study(protocol: ProtocolSettings | None = None, *, phantom_spacing_mm: float = 0.6) -> HoldoutStudy:
    """Fit compounding under the current and two harder hold-outs on the kidney phantom.

    ``current``: the locked protocol (random 10 % of each sweep, seed 0). ``block``: contiguous
    blocks of 3, 7 and 15 frames removed from every sweep. ``unseen``: the current fit scored on
    an extra tilted sweep that no input shares an orientation with.
    """
    protocol = protocol or load_protocol()
    labels, intensity = kidney_phantom(phantom_spacing_mm)

    def resliced(sweeps: Sequence[SweepSpec]) -> Sweep:
        sweep = reslice_sweep(
            intensity, labels, list(sweeps), protocol.frame, "kidney_phantom", dataset="synthetic_phantom_resliced"
        )
        return replace(sweep, metadata={**sweep.metadata, "synthetic": True})

    sweep = resliced(protocol.sweeps)
    reconstructor = CompoundingReconstructor(**protocol.compounding)
    study = HoldoutStudy(labels, intensity, sweep, protocol)

    fit_current, held_current = split_withheld(sweep, protocol.withheld_fraction, protocol.seed)
    assert held_current is not None
    recon_current = reconstructor.fit(fit_current)
    study.conditions["current"] = _condition(
        "current", "Current: random 10% of frames", fit_current, held_current, recon_current, intensity
    )
    fit_block, held_block = split_withheld(sweep, indices=block_holdout_indices(sweep.sweep_ids or []).tolist())
    assert held_block is not None
    study.conditions["block"] = _condition(
        "block", "Blocks of 3, 7, 15 frames", fit_block, held_block, reconstructor.fit(fit_block), intensity
    )
    study.conditions["unseen"] = _condition(
        "unseen", "Unseen tilted sweep", fit_current, resliced([UNSEEN_SWEEP]), recon_current, intensity
    )
    return study


def psnr_by_distance(
    study: HoldoutStudy, edges: Sequence[float] = (0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 14), min_pixels: int = 400
) -> dict[str, Any]:
    """PSNR (range 1) of all valid test pixels pooled over conditions, per distance bin."""
    distance = np.concatenate([c.distance_mm[c.valid] for c in study.conditions.values()])
    error = np.concatenate([c.squared_error[c.valid] for c in study.conditions.values()])
    bins = np.asarray(edges, dtype=np.float64)
    which = np.digitize(distance, bins) - 1
    centres, psnr, counts = [], [], []
    for b in range(len(bins) - 1):
        sel = which == b
        if sel.sum() < min_pixels:
            continue
        mse = float(error[sel].mean())
        centres.append(float(0.5 * (bins[b] + bins[b + 1])))
        psnr.append(float(10 * np.log10(1.0 / mse)) if mse > 0 else float("nan"))
        counts.append(int(sel.sum()))
    return {"edges": bins.tolist(), "centres_mm": centres, "psnr_db": psnr, "pixels": counts}


# ================================================================================ drawing
@contextmanager
def _style() -> Iterator[None]:
    import matplotlib as mpl

    with mpl.rc_context(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
            "font.size": 14,
            "text.color": INK,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 1.0,
            "axes.labelcolor": INK_2,
            "axes.labelsize": 14,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.facecolor": SURFACE,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelsize": 12.5,
            "ytick.labelsize": 12.5,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 6,
            "ytick.major.pad": 6,
            "grid.color": GRIDLINE,
            "grid.linewidth": 1.0,
            "legend.frameon": False,
            "figure.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "svg.fonttype": "none",
        }
    ):
        yield


def _figure(size: tuple[float, float] = SLIDE_INCHES) -> Any:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=size)
    FigureCanvasAgg(figure)
    return figure


def _header(figure: Any, title: str, subtitle: str) -> None:
    figure.text(0.045, 0.935, title, fontsize=25, fontweight="semibold", color=INK, va="top")
    figure.text(0.045, 0.862, subtitle, fontsize=15, color=INK_2, va="top", linespacing=1.4)


def _footer(figure: Any, text: str) -> None:
    figure.text(0.045, 0.03, text, fontsize=10.5, color=INK_2, va="bottom")


def _save(figure: Any, out_dir: Path, name: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{name}.png", out_dir / f"{name}.svg"]
    figure.savefig(paths[0], dpi=200)
    figure.savefig(paths[1])
    return paths


def _rgb(hex_colour: str) -> np.ndarray:
    value = hex_colour.lstrip("#")
    return np.array([int(value[i : i + 2], 16) / 255.0 for i in (0, 2, 4)])


def _ramp(colours: Sequence[str], name: str) -> Any:
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(name, list(colours))


def _overlap_image(prediction: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """RGB slice: overlap neutral, missed reference blue, extra prediction orange."""
    image = np.ones((*reference.shape, 3))
    image[prediction & reference] = _rgb(MATCH)
    image[reference & ~prediction] = _rgb(BLUE)
    image[prediction & ~reference] = _rgb(ORANGE)
    return image


def _coronal(kidney: ToyKidney, volume: np.ndarray) -> np.ndarray:
    """The y = 0 slice as rows = z (head up), columns = x."""
    j = round((0.0 - kidney.grid.origin_xyz[1]) / kidney.spacing_mm)
    return np.asarray(volume[:, j, :])


def _slice_extent(kidney: ToyKidney) -> tuple[float, float, float, float]:
    g, s = kidney.grid, kidney.spacing_mm
    x0, z0 = g.origin_xyz[0] - s / 2, g.origin_xyz[2] - s / 2
    return (x0, x0 + s * g.shape_zyx[2], z0, z0 + s * g.shape_zyx[0])


def _scale_bar(ax: Any, x: float, y: float, length_mm: float = 20.0) -> None:
    ax.plot([x, x + length_mm], [y, y], color=INK, lw=2.5, solid_capstyle="butt")
    ax.text(x + length_mm / 2, y - 3.0, f"{length_mm:g} mm", ha="center", va="top", fontsize=12, color=INK_2)


def _image_axes(ax: Any) -> None:
    ax.set_axis_off()
    ax.set_aspect("equal")


def _swatch_row(figure: Any, x: float, y: float, colour: str, label: str, value: str = "", size: float = 0.026) -> None:
    """A square colour swatch with its label in ink (identity never rides on text colour)."""
    from matplotlib.patches import FancyBboxPatch

    width_in, height_in = figure.get_size_inches()
    w = size * height_in / width_in
    figure.patches.append(
        FancyBboxPatch(
            (x, y - size / 2),
            w,
            size,
            boxstyle="round,pad=0,rounding_size=0.004",
            transform=figure.transFigure,
            facecolor=colour,
            edgecolor="none",
        )
    )
    figure.text(x + w + 0.010, y, label, fontsize=15, color=INK, va="center")
    if value:
        figure.text(x + 0.37, y, value, fontsize=15, color=INK, va="center", ha="right")


def _hline(figure: Any, x: float, y: float, width: float, *, colour: str = GRIDLINE, lw: float = 1.0) -> None:
    from matplotlib.lines import Line2D

    figure.add_artist(Line2D([x, x + width], [y, y], color=colour, lw=lw, transform=figure.transFigure))


# ---------------------------------------------------------------------------- metric figures
def figure_dice(kidney: ToyKidney, prediction: np.ndarray, out_dir: Path) -> dict[str, Any]:
    scores = score_masks(prediction, kidney.reference, kidney.grid)
    with _style():
        fig = _figure()
        _header(
            fig,
            "Dice: how much of the kidney the two masks share",
            "A prediction is compared with the expert mask voxel by voxel over the whole 3D volume.",
        )
        ax = fig.add_axes((0.04, 0.09, 0.46, 0.72))
        image = _overlap_image(_coronal(kidney, prediction), _coronal(kidney, kidney.reference))
        ax.imshow(image, origin="lower", extent=_slice_extent(kidney), interpolation="nearest")
        ax.set_xlim(-50, 45)
        ax.set_ylim(-68, 68)
        _image_axes(ax)
        _scale_bar(ax, -48, -64)
        ax.text(-2, 64, "One slice of the 3D masks", ha="center", va="bottom", fontsize=12.5, color=INK_2)

        x0, top = 0.53, 0.70
        fig.text(x0, top + 0.07, "Voxels counted over the whole volume", fontsize=13, color=INK_2, va="center")
        _swatch_row(fig, x0, top, MATCH, "Overlap: in both masks", f"{scores.true_positive:,}")
        _swatch_row(fig, x0, top - 0.065, BLUE, "Missed: expert only", f"{scores.false_negative:,}")
        _swatch_row(fig, x0, top - 0.13, ORANGE, "Extra: prediction only", f"{scores.false_positive:,}")
        _hline(fig, x0, top - 0.185, 0.37)
        fig.text(x0, 0.40, "Dice  =", fontsize=19, color=INK, va="center")
        centre = 0.735
        fig.text(centre, 0.435, f"2 {TIMES} overlap", fontsize=17, color=INK, va="center", ha="center")
        _hline(fig, centre - 0.13, 0.40, 0.26, colour=INK, lw=1.2)
        fig.text(centre, 0.365, f"2 {TIMES} overlap + missed + extra", fontsize=17, color=INK, va="center", ha="center")
        fig.text(x0, 0.27, f"= {scores.dice:.2f}", fontsize=34, fontweight="semibold", color=INK, va="center")
        fig.text(
            x0,
            0.17,
            "1 means identical masks, 0 means no overlap.\n"
            "Dice counts voxels, so it cannot say how far off the boundary is.",
            fontsize=14,
            color=INK_2,
            va="center",
            linespacing=1.45,
        )
        _footer(fig, TOY_NOTE + " · counts and Dice from sonovision.eval.metrics")
        paths = _save(fig, out_dir, "m1_dice")
    return {"figure": [str(p) for p in paths], **asdict(scores)}


def figure_surface_distance(kidney: ToyKidney, prediction: np.ndarray, out_dir: Path) -> dict[str, Any]:
    breakdown = surface_breakdown(prediction, kidney.reference, kidney.grid)
    p2r, r2p = breakdown.prediction_to_reference, breakdown.reference_to_prediction
    stats = {
        "prediction_to_reference_mean_mm": float(p2r.mean()),
        "prediction_to_reference_p95_mm": float(np.percentile(p2r, 95)),
        "reference_to_prediction_mean_mm": float(r2p.mean()),
        "reference_to_prediction_p95_mm": float(np.percentile(r2p, 95)),
        "mssd_mm": breakdown.mssd_mm,
        "hd95_mm": breakdown.hd95_mm,
        "prediction_surface_points": int(p2r.size),
        "reference_surface_points": int(r2p.size),
    }
    with _style():
        fig = _figure()
        _header(
            fig,
            "Surface distance: how far the predicted boundary is from the expert's",
            "Every boundary point is matched to the nearest point on the other surface, in millimetres, in 3D.",
        )
        ax = fig.add_axes((0.035, 0.20, 0.40, 0.56))
        ref_slice = _coronal(kidney, kidney.reference)
        extent = _slice_extent(kidney)
        ax.contour(
            ref_slice.astype(float),
            levels=[0.5],
            colors=[BLUE],
            linewidths=2.2,
            origin="lower",
            extent=extent,
        )
        surface = _coronal(kidney, breakdown.prediction_surface)
        distance = _coronal(kidney, breakdown.to_reference_mm)
        rows, cols = np.nonzero(surface)
        xs = extent[0] + (cols + 0.5) * kidney.spacing_mm
        zs = extent[2] + (rows + 0.5) * kidney.spacing_mm
        vmax = float(np.ceil(np.percentile(p2r, 99)))
        points = ax.scatter(
            xs, zs, c=distance[rows, cols], cmap=_ramp(ORANGE_RAMP[1:], "orange_ramp"), vmin=0, vmax=vmax, s=7, lw=0
        )
        ax.set_xlim(-50, 45)
        ax.set_ylim(-68, 68)
        _image_axes(ax)
        _scale_bar(ax, -48, -64)
        worst = int(np.argmax(distance[rows, cols]))
        ax.annotate(
            f"{distance[rows, cols][worst]:.1f} mm",
            (xs[worst], zs[worst]),
            xytext=(26, 10),
            textcoords="offset points",
            fontsize=12.5,
            color=INK,
            arrowprops={"arrowstyle": "-", "color": INK_2, "lw": 1},
        )
        legend_y = 0.79
        _hline(fig, 0.06, legend_y, 0.025, colour=BLUE, lw=2.4)
        fig.text(0.09, legend_y, "Expert boundary", fontsize=13, color=INK, va="center")
        fig.text(0.215, legend_y, "●", fontsize=13, color=ORANGE_RAMP[2], va="center")
        fig.text(0.23, legend_y, "Predicted boundary, darker = farther", fontsize=13, color=INK, va="center")
        cax = fig.add_axes((0.10, 0.125, 0.22, 0.018))
        bar = fig.colorbar(points, cax=cax, orientation="horizontal")
        bar.outline.set_visible(False)
        bar.set_label("Distance to the expert surface (mm)", fontsize=12, color=INK_2)

        hist_bins = np.arange(0, max(vmax, np.percentile(r2p, 99)) + 0.5, 0.5)
        rows_spec = [
            (0.50, p2r, ORANGE, "Predicted boundary → expert surface"),
            (0.21, r2p, BLUE, "Expert boundary → predicted surface"),
        ]
        for bottom, values, colour, label in rows_spec:
            hax = fig.add_axes((0.52, bottom, 0.43, 0.22))
            counts, edges = np.histogram(values, bins=hist_bins)
            share = counts / counts.sum() * 100
            hax.bar(edges[:-1], share, width=np.diff(edges), align="edge", color=colour, edgecolor=SURFACE, lw=1.5)
            mean, p95 = float(values.mean()), float(np.percentile(values, 95))
            top = share.max() * 1.25
            for x_value, text in ((mean, f"mean {mean:.1f} mm"), (p95, f"95th percentile {p95:.1f} mm")):
                hax.plot([x_value, x_value], [0, top * 0.86], color=INK, lw=1.3)
                hax.text(x_value, top * 0.9, text, fontsize=12, color=INK, ha="center", va="bottom")
            hax.set_ylim(0, top * 1.08)
            hax.set_xlim(0, hist_bins[-1])
            hax.set_yticks([])
            hax.spines["left"].set_visible(False)
            hax.text(0, top * 1.22, label, fontsize=14, color=INK, va="bottom")
            if bottom > 0.3:
                hax.set_xticklabels([])
            else:
                hax.set_xlabel("Distance (mm)")
        fig.text(
            0.52,
            0.10,
            f"MSSD = average of the two means = {breakdown.mssd_mm:.1f} mm",
            fontsize=15,
            color=INK,
            fontweight="semibold",
        )
        fig.text(
            0.52,
            0.06,
            f"HD95 = the larger 95th percentile = {breakdown.hd95_mm:.1f} mm",
            fontsize=15,
            color=INK,
            fontweight="semibold",
        )
        _footer(fig, TOY_NOTE + " · same prediction as the Dice figure · checked against sonovision.eval.metrics")
        paths = _save(fig, out_dir, "m2_surface_distance")
    return {"figure": [str(p) for p in paths], **stats}


def figure_same_dice(kidney: ToyKidney, cases: dict[str, np.ndarray], out_dir: Path) -> dict[str, Any]:
    titles = {
        "inset": ("Boundary 2 mm inside", "everywhere"),
        "shift": ("Right shape,", "wrong place"),
        "blob": ("Nearly right, plus a", "stray island"),
    }
    scores = {key: score_masks(mask, kidney.reference, kidney.grid) for key, mask in cases.items()}
    blob = surface_breakdown(cases["blob"], kidney.reference, kidney.grid)
    island_share = island_boundary_share(cases["blob"], blob)
    max_mm = {key: surface_breakdown(mask, kidney.reference, kidney.grid).max_mm for key, mask in cases.items()}
    # The subtitle's claims: HD95 ignores the farthest 5% of a boundary, so it sees the island only
    # because the island is more than 5% of the predicted boundary; the maximum sees any stray voxel.
    if not (island_share > 0.05 and max_mm["blob"] > scores["blob"].hd95_mm):
        raise RuntimeError("m3 subtitle no longer matches its cases")
    with _style():
        fig = _figure()
        mean_dice = np.mean([s.dice for s in scores.values()])
        _header(
            fig,
            f"Three different mistakes, nearly the same Dice (about {mean_dice:.2f})",
            "Dice can't tell them apart. MSSD is the typical boundary error. HD95 is a 95th percentile: "
            "the farthest 5% never counts.\n"
            f"HD95 sees this island only because it is {island_share:.0%} of the boundary. "
            f"The maximum ({max_mm['blob']:.0f} mm) would see a single stray voxel.",
        )
        for i, (key, mask) in enumerate(cases.items()):
            left = 0.045 + i * 0.315
            ax = fig.add_axes((left, 0.275, 0.27, 0.44))
            image = _overlap_image(_coronal(kidney, mask), _coronal(kidney, kidney.reference))
            ax.imshow(image, origin="lower", extent=_slice_extent(kidney), interpolation="nearest")
            ax.set_xlim(-82, 45)
            ax.set_ylim(-66, 66)
            _image_axes(ax)
            if i == 0:
                _scale_bar(ax, -78, -62)
            line_1, line_2 = titles[key]
            fig.text(left, 0.735, f"{line_1} {line_2}", fontsize=16, fontweight="semibold", color=INK, va="bottom")
            s = scores[key]
            for j, (name, value) in enumerate(
                (("Dice", f"{s.dice:.2f}"), ("MSSD", f"{s.mssd_mm:.1f} mm"), ("HD95", f"{s.hd95_mm:.1f} mm"))
            ):
                x = left + j * 0.095
                fig.text(x, 0.215, name, fontsize=13, color=INK_2, va="bottom")
                fig.text(x, 0.205, value, fontsize=21, fontweight="semibold", color=INK, va="top")
        legend_y = 0.105
        for x, colour, label in (
            (0.045, MATCH, "Overlap"),
            (0.17, BLUE, "Missed (expert only)"),
            (0.39, ORANGE, "Extra (prediction only)"),
        ):
            _swatch_row(fig, x, legend_y, colour, label)
        _footer(
            fig, TOY_NOTE + " · shift and island tuned so all three Dice match · scores from sonovision.eval.metrics"
        )
        paths = _save(fig, out_dir, "m3_same_dice")
    return {
        "figure": [str(p) for p in paths],
        **{k: asdict(v) for k, v in scores.items()},
        "max_mm": max_mm,
        "blob_island_boundary_share": island_share,
    }


def figure_empty_pixels(out_dir: Path) -> dict[str, Any]:
    """PSNR gain from pixels that are zero in both images: exactly -10 log10(1 - f)."""
    share = np.linspace(0, 0.9, 181)
    gain = -10 * np.log10(1 - share)
    marks = (0.5, 0.75)
    with _style():
        fig = _figure()
        _header(
            fig,
            "Empty pixels raise PSNR for free",
            "Pixels that are black in both the true frame and the reconstruction count as perfect matches.\n"
            "With the same errors in the tissue, PSNR rises as more of the frame is empty.",
        )
        ax = fig.add_axes((0.09, 0.17, 0.55, 0.56))
        ax.plot(share * 100, gain, color=BLUE, lw=2.5, solid_capstyle="round")
        for f in marks:
            g = -10 * np.log10(1 - f)
            ax.scatter([f * 100], [g], s=90, color=BLUE, edgecolor=SURFACE, lw=2, zorder=3)
            ax.annotate(
                f"{f:.0%} empty → +{g:.1f} dB",
                (f * 100, g),
                xytext=(-14, 12),
                textcoords="offset points",
                ha="right",
                fontsize=14,
                color=INK,
            )
        ax.set_xlim(0, 90)
        ax.set_ylim(0, 10.5)
        ax.set_xlabel("Share of the frame that is empty in both images (%)")
        ax.set_ylabel("PSNR gain (dB)")
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        fig.text(0.70, 0.66, "Why it matters here", fontsize=16, fontweight="semibold", color=INK, va="top")
        fig.text(
            0.70,
            0.60,
            "The current protocol scores whole frames.\n"
            "TRUSTED frames contain black regions\n"
            "outside the original scan, so withheld\n"
            "PSNR is probably inflated.\n\n"
            "Proposal: also report PSNR inside the\n"
            "scanned region and inside the kidney.\n\n"
            "How empty the TRUSTED frames are\n"
            "still has to be measured.",
            fontsize=14,
            color=INK_2,
            va="top",
            linespacing=1.45,
        )
        _footer(
            fig,
            f"Exact relation: gain = {MINUS}10·log10(1 {MINUS} empty share), from the PSNR definition in "
            "sonovision.eval.metrics",
        )
        paths = _save(fig, out_dir, "p1_empty_pixels")
    return {"figure": [str(p) for p in paths], "gain_db_at": {str(f): float(-10 * np.log10(1 - f)) for f in marks}}


# -------------------------------------------------------------------------- hold-out figures
CONDITION_COLOURS = {"current": BLUE, "block": ORANGE, "unseen": AQUA}
INPUT_GREY = "#a3a3a3"
ORGAN_GREY = "#c4c4c4"


def support_reach_mm(compounding: dict[str, Any]) -> float:
    """About how far from an input pixel compounding still produces a value (kernel + hole filling)."""
    spacing = max(float(s) for s in compounding.get("grid_spacing_xyz", (1.0, 1.0, 1.0)))
    fill_vox = int(compounding.get("hole_fill_radius_vox", 0)) * int(compounding.get("hole_fill_passes", 0))
    return float(compounding.get("kernel_radius_mm", 1.5)) + fill_vox * spacing


def rendered_reach_mm(study: HoldoutStudy) -> float:
    """Measured: the farthest any rendered test pixel with a value lies from an input pixel.

    :func:`support_reach_mm` describes voxel centres; trilinear rendering carries values a little
    further. Every test pixel farther than this from all inputs renders black.
    """
    reach = [c.distance_mm[c.rendered_nonzero] for c in study.conditions.values()]
    return float(max(float(r.max()) for r in reach if r.size))


def frame_p95_mm(condition: HoldoutCondition) -> np.ndarray:
    """Per test frame: 95th percentile of the distance to the nearest input pixel (valid pixels)."""
    return np.array(
        [
            float(np.percentile(d[v], 95)) if v.any() else np.nan
            for d, v in zip(condition.distance_mm, condition.valid, strict=True)
        ]
    )


def typical_frame(condition: HoldoutCondition) -> int:
    """The organ-showing test frame whose 95th-percentile distance is the median of its set.

    The same rule picks the example for every condition, so no panel is a hand-picked extreme.
    """
    p95 = frame_p95_mm(condition)
    masks = condition.test.masks
    shows_organ = np.ones(len(p95), bool) if masks is None else (masks > 0).any(axis=(1, 2))
    candidates = np.flatnonzero(shows_organ & np.isfinite(p95))
    ranked = candidates[np.argsort(p95[candidates], kind="stable")]
    return int(ranked[len(ranked) // 2])


def figure_distance_maps(study: HoldoutStudy, out_dir: Path) -> dict[str, Any]:
    cmap = _ramp(BLUE_RAMP, "blue_ramp")
    vmax = 8.0
    info: dict[str, Any] = {}
    with _style():
        fig = _figure()
        _header(
            fig,
            "How far is a test plane from the data the model saw?",
            "Colour = distance from each pixel of a held-out frame to the nearest input pixel. "
            "Pale means the answer is almost in the inputs.",
        )
        h, w = study.sweep.frame_shape_hw
        spacing = study.sweep.spacing_rc
        shown = None
        for i, key in enumerate(("current", "block", "unseen")):
            c = study.conditions[key]
            k = typical_frame(c)
            dist = np.where(c.valid[k], c.distance_mm[k], np.nan)
            left = 0.06 + i * 0.31
            ax = fig.add_axes((left, 0.215, 0.24, 0.50))
            shown = ax.imshow(
                dist,
                cmap=cmap,
                vmin=0,
                vmax=vmax,
                interpolation="nearest",
                extent=(0, w * spacing[1], h * spacing[0], 0),
            )
            if c.test.masks is not None:
                cols_mm = (np.arange(w) + 0.5) * spacing[1]
                rows_mm = (np.arange(h) + 0.5) * spacing[0]
                ax.contour(
                    cols_mm, rows_mm, (c.test.masks[k] > 0).astype(float), levels=[0.5], colors=[INK], linewidths=1.6
                )
            _image_axes(ax)
            ax.add_patch(_outline_patch(w * spacing[1], h * spacing[0]))
            p95 = float(np.nanpercentile(dist, 95))
            fig.text(left, 0.775, c.label, fontsize=16, fontweight="semibold", color=INK, va="bottom")
            fig.text(
                left, 0.762, f"Typical frame: 95% of pixels within {p95:.1f} mm", fontsize=13.5, color=INK_2, va="top"
            )
            info[key] = {
                "frame_id": c.test.frame_ids[k] if c.test.frame_ids else k,
                "p95_mm": p95,
                "rule": "median per-frame p95 among organ-showing test frames",
            }
        cax = fig.add_axes((0.06, 0.135, 0.24, 0.02))
        bar = fig.colorbar(shown, cax=cax, orientation="horizontal", extend="max")
        bar.outline.set_visible(False)
        bar.set_label("Distance to nearest input pixel (mm)", fontsize=12, color=INK_2)
        fig.text(
            0.37,
            0.145,
            "Black outline: the kidney in that frame. Depth increases downwards.",
            fontsize=12.5,
            color=INK_2,
            va="center",
        )
        _footer(
            fig,
            SYNTHETIC_NOTE + f", resliced with the locked TRUSTED sweeps, 160 {TIMES} 128 px at 0.6 mm · "
            "example frame chosen by the same rule in every panel",
        )
        paths = _save(fig, out_dir, "h2_distance_maps")
    return {"figure": [str(p) for p in paths], "examples": info}


def _outline_patch(width: float, height: float) -> Any:
    from matplotlib.patches import Rectangle

    return Rectangle((0, 0), width, height, fill=False, edgecolor=AXIS, lw=1.0)


def figure_psnr_vs_distance(study: HoldoutStudy, out_dir: Path) -> dict[str, Any]:
    curve = psnr_by_distance(study)
    summary = study.summary()["conditions"]
    reach = support_reach_mm(study.protocol.compounding)
    rendered = rendered_reach_mm(study)
    x_max = 12.0
    current_p95 = summary["current"]["distance_mm_p95"]
    fitting = {key: summary[key]["fitting_frames"] for key in summary}
    if not (rendered >= reach and fitting["current"] == fitting["unseen"] > fitting["block"]):
        raise RuntimeError("h3 notes no longer match the hold-out study")
    with _style():
        fig = _figure()
        _header(
            fig,
            "The score depends on how far the test plane is from the inputs",
            f"95% of the current hold-out's pixels sit within {current_p95:.1f} mm of an input pixel, "
            "where PSNR is highest.",
        )
        ax = fig.add_axes((0.07, 0.42, 0.63, 0.36))
        ax.axvspan(rendered, x_max, color="#f4f4f4", lw=0, zorder=0)
        ax.plot(
            curve["centres_mm"],
            curve["psnr_db"],
            color=NEUTRAL_LINE,
            lw=2.5,
            marker="o",
            ms=7,
            mec=SURFACE,
            mew=2,
            zorder=3,
        )
        ax.set_xlim(0, x_max)
        ax.set_ylabel("PSNR of pixels at\nthis distance (dB)")
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        ax.set_xticklabels([])
        top = ax.get_ylim()[1]
        ax.text(
            rendered + 0.2,
            top,
            f"Beyond {rendered:.1f} mm every test pixel renders black.\n"
            f"Compounding fills voxels up to {reach:g} mm from an input\n"
            "(kernel radius + hole filling); rendering reaches a bit further.",
            fontsize=12,
            color=INK_2,
            va="top",
        )

        rax = fig.add_axes((0.07, 0.12, 0.63, 0.24))
        order = ("current", "block", "unseen")
        for row, key in enumerate(order):
            s = summary[key]
            y = len(order) - 1 - row
            colour = CONDITION_COLOURS[key]
            rax.plot(
                [s["distance_mm_p05"], min(s["distance_mm_p95"], x_max)],
                [y, y],
                color=colour,
                lw=7,
                solid_capstyle="round",
                alpha=0.35,
            )
            rax.scatter([s["distance_mm_median"]], [y], s=110, color=colour, edgecolor=SURFACE, lw=2, zorder=3)
            rax.text(min(s["distance_mm_p95"], x_max) + 0.25, y, s["label"], fontsize=13, color=INK, va="center")
        rax.set_yticks([])
        rax.set_ylim(-0.6, len(order) - 0.4)
        rax.set_xlim(0, x_max)
        rax.set_xlabel("Distance from a test pixel to the nearest input pixel (mm)")
        rax.spines["left"].set_visible(False)
        rax.grid(axis="x")
        rax.set_axisbelow(True)
        rax.text(
            x_max,
            len(order) - 0.35,
            "dot = median, bar = middle 90% of test pixels",
            fontsize=11.5,
            color=INK_2,
            ha="right",
            va="bottom",
        )

        fig.text(
            0.75,
            0.78,
            "Withheld PSNR as the\nprotocol reports it",
            fontsize=15,
            fontweight="semibold",
            color=INK,
            va="top",
            linespacing=1.3,
        )
        for row, key in enumerate(order):
            s = summary[key]
            y_fig = 0.625 - row * 0.12
            fig.text(0.75, y_fig, "●", fontsize=16, color=CONDITION_COLOURS[key], va="center")
            fig.text(0.77, y_fig + 0.018, s["label"], fontsize=13, color=INK_2, va="center")
            fig.text(
                0.77,
                y_fig - 0.025,
                f"{s['withheld_psnr_db']:.1f} dB",
                fontsize=22,
                fontweight="semibold",
                color=INK,
                va="center",
            )
            fig.text(
                0.77,
                y_fig - 0.062,
                f"fit on {s['fitting_frames']} of {len(study.sweep)} input frames",
                fontsize=11.5,
                color=INK_2,
                va="center",
            )
        fig.text(
            0.75,
            0.25,
            "Same method, same phantom.\nThe block hold-out also fits\n"
            f"on {fitting['current'] - fitting['block']} fewer frames, so the "
            "test\nplanes are not all that changes.",
            fontsize=13,
            color=INK_2,
            va="top",
            linespacing=1.4,
        )
        _footer(
            fig,
            SYNTHETIC_NOTE + " · compounding with the locked settings · whole-frame PSNR from "
            "sonovision.eval.protocols · curve pools pixels from all three test sets",
        )
        paths = _save(fig, out_dir, "h3_psnr_vs_distance")
    return {
        "figure": [str(p) for p in paths],
        "curve": curve,
        "support_reach_mm": reach,
        "rendered_reach_mm": rendered,
        "fitting_frames": fitting,
    }


def figure_acquisition(study: HoldoutStudy, out_dir: Path) -> dict[str, Any]:
    """Small multiples: each input sweep with its held-out frames, then the unseen test sweep."""
    import mpl_toolkits.mplot3d  # noqa: F401  (registers the 3d projection)
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
    from skimage.measure import marching_cubes

    labels = study.labels
    step = 3
    organ = (labels.array[::step, ::step, ::step] > 0).astype(np.float32)
    verts, faces, _, _ = marching_cubes(organ, 0.5)
    world_zyx = verts * (np.asarray(labels.grid.spacing_zyx) * step) + np.asarray(labels.grid.origin_xyz)[::-1]
    world = world_zyx[:, ::-1]

    def view(p: np.ndarray) -> np.ndarray:  # plot (x, z, -y) so depth points down the screen
        return np.stack([p[..., 0], p[..., 2], -p[..., 1]], axis=-1)

    def outline(pose: np.ndarray, sweep: Sweep) -> list[np.ndarray]:
        c = view(frame_corners_world(pose, sweep.frame_shape_hw, sweep.spacing_rc))
        loop = np.array([c[0], c[1], c[3], c[2], c[0]])
        return [loop[i : i + 2] for i in range(4)]

    sweep = study.sweep
    current = study.conditions["current"]
    unseen = study.conditions["unseen"].test
    held_ids = set(current.test.frame_ids or [])
    frame_ids = sweep.frame_ids or [str(i) for i in range(len(sweep))]
    sweep_ids = np.asarray(sweep.sweep_ids)
    specs = study.protocol.sweeps
    panels: list[tuple[str, str, list[np.ndarray], list[np.ndarray], str]] = []
    for index, key in enumerate(dict.fromkeys(sweep_ids.tolist())):
        members = np.flatnonzero(sweep_ids == key)
        spec = specs[index]
        inputs, held = [], []
        for n, i in enumerate(members):
            if frame_ids[i] in held_ids:
                held.extend(outline(sweep.poses[i], sweep))
            elif n % 6 == 0:
                inputs.extend(outline(sweep.poses[i], sweep))
        n_held = sum(frame_ids[i] in held_ids for i in members)
        if spec.kind == "linear":
            title = f"Linear sweep {index + 1}" + ("" if spec.azimuth_deg == 0 else f", turned {spec.azimuth_deg:g}°")
            detail = f"{len(members)} frames over {spec.extent_mm:g} mm · {n_held} held out"
        else:
            title = f"Fan sweep, turned {spec.azimuth_deg:g}°"
            detail = f"{len(members)} frames over {spec.angle_deg:g}° · {n_held} held out"
        panels.append((title, detail, inputs, held, BLUE))
    unseen_lines = [seg for i, pose in enumerate(unseen.poses) if i % 2 == 0 for seg in outline(pose, unseen)]
    panels.append(
        (
            "Unseen tilted sweep",
            f"{len(unseen)} frames, tilted {UNSEEN_SWEEP.tilt_deg:g}° · never an input",
            [],
            unseen_lines,
            AQUA,
        )
    )

    with _style():
        fig = _figure()
        _header(
            fig,
            "What the model is given, and what it is tested on",
            "Frames are cut from one 3D volume along three sweeps. The current protocol holds back 10% of each sweep.",
        )
        lim = 72
        for p, (title, detail, inputs, highlighted, colour) in enumerate(panels):
            left = 0.025 + p * 0.243
            ax = fig.add_axes((left, 0.19, 0.235, 0.56), projection="3d")
            ax.add_collection3d(Poly3DCollection(view(world)[faces], facecolor=ORGAN_GREY, edgecolor="none", alpha=0.6))
            if inputs:
                ax.add_collection3d(Line3DCollection(inputs, colors=INPUT_GREY, linewidths=0.8))
            ax.add_collection3d(Line3DCollection(highlighted, colors=colour, linewidths=1.2))
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_zlim(-75, 35)
            ax.set_box_aspect((2 * lim, 2 * lim, 110), zoom=1.45)
            ax.view_init(elev=20, azim=-60)
            ax.set_axis_off()
            fig.text(left + 0.02, 0.775, title, fontsize=15, fontweight="semibold", color=INK, va="bottom")
            fig.text(left + 0.02, 0.765, detail, fontsize=12.5, color=INK_2, va="top")
        legend_y = 0.13
        for x, colour, label in (
            (0.045, INPUT_GREY, "Input frame (every 6th)"),
            (0.265, BLUE, "Held out by the current protocol"),
            (0.535, AQUA, "Unseen test frame (every 2nd)"),
            (0.79, ORGAN_GREY, "Phantom organ"),
        ):
            _swatch_row(fig, x, legend_y, colour, label)
        _footer(
            fig,
            SYNTHETIC_NOTE + f" · sweep settings read from configs/data/trusted.yaml · each frame 96 mm deep {TIMES} "
            "77 mm wide · resliced frames make extra test planes free",
        )
        paths = _save(fig, out_dir, "h1_acquisition")
    return {"figure": [str(p) for p in paths]}


# ------------------------------------------------------------------------------------ CLI
FIGURES = ("m1", "m2", "m3", "p1", "h1", "h2", "h3")


def build(out_dir: Path, figures: Sequence[str] = FIGURES, *, spacing_mm: float = 0.6) -> dict[str, Any]:
    """Render the requested figures and return every number they show."""
    unknown = set(figures) - set(FIGURES)
    if unknown:
        raise ValueError(f"unknown figures {sorted(unknown)}; choose from {FIGURES}")
    record: dict[str, Any] = {"note": "Explainer figures on toy/synthetic data. Not results."}
    if {"m1", "m2", "m3"} & set(figures):
        kidney = toy_kidney(spacing_mm)
        prediction = plausible_prediction(kidney)
        if "m1" in figures:
            record["m1_dice"] = figure_dice(kidney, prediction, out_dir)
        if "m2" in figures:
            record["m2_surface_distance"] = figure_surface_distance(kidney, prediction, out_dir)
        if "m3" in figures:
            record["m3_same_dice"] = figure_same_dice(kidney, same_dice_cases(kidney), out_dir)
    if "p1" in figures:
        record["p1_empty_pixels"] = figure_empty_pixels(out_dir)
    if {"h1", "h2", "h3"} & set(figures):
        study = run_holdout_study(phantom_spacing_mm=spacing_mm)
        record["holdout_study"] = study.summary()
        if "h1" in figures:
            record["h1_acquisition"] = figure_acquisition(study, out_dir)
        if "h2" in figures:
            record["h2_distance_maps"] = figure_distance_maps(study, out_dir)
        if "h3" in figures:
            record["h3_psnr_vs_distance"] = figure_psnr_vs_distance(study, out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    record_path = out_dir / "explainers.json"
    previous = json.loads(record_path.read_text()) if record_path.is_file() else {}
    merged = {**previous, **record}  # rendering a subset keeps the other figures' numbers
    record_path.write_text(json.dumps(merged, indent=2, allow_nan=False))
    return record


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path, help="directory for PNG/SVG figures and explainers.json")
    parser.add_argument("--figures", default=",".join(FIGURES), help=f"comma-separated subset of {','.join(FIGURES)}")
    parser.add_argument("--spacing-mm", type=float, default=0.6, help="voxel size of the toy and phantom volumes")
    args = parser.parse_args(argv)
    record = build(args.out, [f for f in args.figures.split(",") if f], spacing_mm=args.spacing_mm)
    for key, value in record.items():
        if isinstance(value, dict) and "figure" in value:
            print(key, "->", value["figure"][0])
    print("wrote", args.out / "explainers.json")


if __name__ == "__main__":
    main()
