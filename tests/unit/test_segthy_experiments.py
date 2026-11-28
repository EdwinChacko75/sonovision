"""E7 volumetry and E8 2D U-Net scripts on the miniature SegThy fixture, with parity against bench/."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch

from sonovision.data.datasets import segthy as module
from sonovision.data.types import Volume, VolumeGrid
from sonovision.eval import volumetry
from sonovision.seg import unet2d

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
bench_volumetry = pytest.importorskip("bench.volumetry")
_cudnn = torch.backends.cudnn.enabled
bench_segment2d = pytest.importorskip("bench.segment2d")
torch.backends.cudnn.enabled = _cudnn  # bench switches cuDNN off at import; keep the session's setting

EXPERT = ("004_P1_1_left", "004_P1_2_right", "011_P2_1_left", "019_P1_3_right")
NETWORK = ("005_P2_3_left", "021_P1_1_right")  # the first is one of the misnamed label files


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"scripts_{name}", REPO / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


segthy_volumetry = _load_script("segthy_volumetry")
segthy_segment2d = _load_script("segthy_segment2d")


def _volume(rng, shape, affine, labels=False):
    if labels:
        array = np.zeros(shape, dtype=np.uint8)
        array[3:9, 2:10, 2:7] = 1
        array[1:3, 1:4, 1:3] = 4  # carotid stored as 4
        array[9:11, 8:11, 5:8] = 5  # jugular stored as 5
    else:
        array = rng.integers(0, 248, shape, dtype=np.uint8)
    return nib.Nifti1Image(array, affine)


@pytest.fixture
def segthy_root(tmp_path):
    root = tmp_path / "US_volunteer_dataset"
    rng = np.random.default_rng(11)
    shape = (12, 16, 10)  # x, y, z voxels (NIfTI order)
    for source, cases in (("ground_truth_data", EXPERT), ("network_results", NETWORK)):
        (root / source / "US").mkdir(parents=True)
        (root / source / "US_thyroid_label").mkdir(parents=True)
        for n, case in enumerate(cases):
            affine = np.diag([0.5, 0.5, 0.5, 1.0])
            affine[:3, 3] = (3.0 + n, -7.0, 2.0)
            nib.save(_volume(rng, shape, affine), root / source / "US" / f"{case}_US.nii.gz")
            label_name = module.LABEL_TYPOS.get(case, case)
            nib.save(
                _volume(rng, shape, affine, labels=True), root / source / "US_thyroid_label" / f"{label_name}.nii.gz"
            )
    return root


def _blob_xyz(seed: int, shape=(14, 11, 9)) -> np.ndarray:
    """A lumpy ellipsoid in bench's [x, y, z] order with empty frames at both ends of the sweep axis."""
    rng = np.random.default_rng(seed)
    x, y, z = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij")
    centre = np.array(shape) / 2 + rng.uniform(-1, 1, 3)
    radii = np.array([4.5, 4.0, 3.2]) + rng.uniform(-0.5, 0.5, 3)
    mask = (
        ((x - centre[0]) / radii[0]) ** 2 + ((y - centre[1]) / radii[1]) ** 2 + ((z - centre[2]) / radii[2]) ** 2
    ) < 1
    mask &= rng.random(shape) > 0.05
    mask[0], mask[-1] = False, False
    return mask


def _label_volume(mask_xyz: np.ndarray, vox: float) -> Volume:
    array = mask_xyz.astype(np.uint8).transpose(2, 1, 0).copy()
    return Volume(array, VolumeGrid(array.shape, (vox, vox, vox)), kind="label", labels={1: "thyroid"})


# ----------------------------------------------------------------------------- E7 parity
@pytest.mark.parametrize("mode", ["nearest", "shape"])
@pytest.mark.parametrize("step", [1, 2, 3, 5])
def test_rebuild_matches_bench(mode, step):
    mask = _blob_xyz(1)
    ours = volumetry.rebuild(mask, step, mode)
    his = bench_volumetry.rebuild(mask, step, mode)
    assert ours.dtype == bool
    np.testing.assert_array_equal(ours, his)
    np.testing.assert_array_equal(volumetry.signed_distance(mask[6]), bench_volumetry.signed_distance(mask[6]))
    with pytest.raises(ValueError, match="mode"):
        volumetry.rebuild(mask, step, "linear")


def test_volumetry_row_and_report_match_bench(tmp_path):
    vox, gaps = 0.75, [1.0, 2.0, 3.5]
    cases = ["004_P1_1_left", "004_P2_1_left", "004_P1_2_left", "011_P2_1_right", "021_P1_1_right"]
    rows = []
    for n, case in enumerate(cases):
        mask = _blob_xyz(10 + n)
        row = volumetry.volumetry_row(case, "network", _label_volume(mask, vox), gaps)
        # bench's main loop body on the same [x, y, z] array
        ml = float(mask.sum() * vox**3 / 1000.0)
        assert row["reference_ml"] == pytest.approx(ml) and row["voxel_mm"] == vox and row["source"] == "network"
        assert (row["volunteer"], row["physician"], row["repeat"], row["lobe"]) == (
            case[:3],
            case[4:6],
            int(case[7]),
            case[9:],
        )
        for g in gaps:
            step = max(1, round(g / vox))
            for mode in ("nearest", "shape"):
                rec = bench_volumetry.rebuild(mask, step, mode)
                rml = float(rec.sum() * vox**3 / 1000.0)
                his = {
                    "volume_ml": rml,
                    "volume_error_pct": 100 * (rml - ml) / ml,
                    "dice": bench_volumetry.dice(rec, mask),
                }
                assert row["gaps"][f"{g:g}_{mode}"] == pytest.approx(his)
        rows.append(row)
    assert list(rows[0]) == [
        "case",
        "source",
        "voxel_mm",
        "reference_ml",
        "gaps",
        "volunteer",
        "physician",
        "repeat",
        "lobe",
    ]
    rows_path = tmp_path / "results.jsonl"
    rows_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    bench_volumetry.summarize(rows_path, gaps, tmp_path / "his.md")
    ours = volumetry.volumetry_report(rows, gaps)
    assert ours == (tmp_path / "his.md").read_text()
    assert "median CV **" in ours and "over 1 lobes" in ours
    # without repeat scans of the same lobe the tolerance column is n/a, as in his report
    single = rows[3:]
    single_path = tmp_path / "single.jsonl"
    single_path.write_text("".join(json.dumps(r) + "\n" for r in single))
    bench_volumetry.summarize(single_path, gaps, tmp_path / "his_single.md")
    assert volumetry.volumetry_report(single, gaps) == (tmp_path / "his_single.md").read_text()
    assert "n/a (no repeat scans)" in volumetry.volumetry_report(single, gaps)
    assert volumetry.volumetry_report([], gaps).startswith("# E7: sparse-sweep thyroid volumetry (0 scans, labels: ?)")


def test_rebuild_stack_matches_bench():
    masks = _blob_xyz(3).astype(np.uint8)
    for step in (1, 2, 4):
        np.testing.assert_array_equal(volumetry.rebuild_stack(masks, step), bench_segment2d.rebuild_stack(masks, step))


# ----------------------------------------------------------------------------- E7 script
def test_volumetry_script_end_to_end(segthy_root, tmp_path):
    out = tmp_path / "e7"
    args = ["--root", str(segthy_root), "--source", "expert", "--downsample", "2", "--gaps", "1,2", "--out", str(out)]
    segthy_volumetry.main([*args, "--limit", "3", "--cache-dir", str(tmp_path / "cache")])
    rows = [json.loads(line) for line in (out / "results.jsonl").open()]
    assert [r["case"] for r in rows] == sorted(EXPERT)[:3]
    assert set(rows[0]) == {
        "case",
        "source",
        "voxel_mm",
        "reference_ml",
        "gaps",
        "volunteer",
        "physician",
        "repeat",
        "lobe",
    }
    assert set(rows[0]["gaps"]) == {"1_nearest", "1_shape", "2_nearest", "2_shape"}
    assert set(rows[0]["gaps"]["2_shape"]) == {"volume_ml", "volume_error_pct", "dice"}
    assert rows[0]["voxel_mm"] == pytest.approx(1.0) and rows[0]["reference_ml"] > 0
    assert rows[0]["gaps"]["1_nearest"]["dice"] == pytest.approx(1.0)
    report = (out / "VOLUMETRY.md").read_text()
    assert report.startswith("# E7: sparse-sweep thyroid volumetry (3 scans, labels: expert)")
    assert "| 2 | shape |" in report and "n/a (no repeat scans)" in report
    # the row is what bench computes from the adapter's label volume
    labels = module.SegThyDataset(segthy_root, downsample=2).load(rows[0]["case"]).reference_label_volume
    mask = (labels.array == 1).transpose(2, 1, 0)
    rec = bench_volumetry.rebuild(mask, 2, "shape")
    assert rows[0]["gaps"]["2_shape"]["dice"] == pytest.approx(bench_volumetry.dice(rec, mask))
    assert rows[0]["gaps"]["2_shape"]["volume_ml"] == pytest.approx(float(rec.sum() / 1000.0))
    # a second run resumes: the three finished cases are skipped and the fourth appended; a truncated
    # last line from an interrupted write (no newline) is dropped and that case redone, never appended to
    with (out / "results.jsonl").open("a") as stream:
        stream.write('{"case": "031_P2_')
    segthy_volumetry.main(args)
    text = (out / "results.jsonl").read_text()
    rows = [json.loads(line) for line in text.splitlines()]
    assert [r["case"] for r in rows] == sorted(EXPERT) and text.endswith("\n")
    assert "(4 scans, labels: expert)" in (out / "VOLUMETRY.md").read_text()


# ----------------------------------------------------------------------------- E8 parity
def test_unet_pieces_match_bench():
    torch.manual_seed(0)
    ours = unet2d.UNet()
    torch.manual_seed(0)
    his = bench_segment2d.UNet()
    assert [k for k, _ in ours.state_dict().items()] == [k for k, _ in his.state_dict().items()]
    for (name, a), b in zip(ours.state_dict().items(), his.state_dict().values(), strict=True):
        assert torch.equal(a, b), name
    x = torch.rand(2, 1, 32, 32)
    ours.eval(), his.eval()
    with torch.no_grad():
        torch.testing.assert_close(ours(x), his(x))
    target = (torch.rand(2, 1, 32, 32) > 0.5).float()
    torch.testing.assert_close(unet2d.loss_fn(ours(x), target), bench_segment2d.loss_fn(his(x), target))
    frames = np.random.default_rng(5).random((3, 20, 17), dtype=np.float32)
    frames[:, :3] = 0.0
    np.testing.assert_array_equal(unet2d.pad_frames(frames), bench_segment2d.pad(frames))
    assert unet2d.pad_frames(frames).shape == (3, 128, 128) and unet2d.SIZE == bench_segment2d.SIZE
    np.testing.assert_array_equal(unet2d.otsu(frames), bench_segment2d.otsu(frames))
    np.testing.assert_array_equal(
        unet2d.predict(ours, unet2d.pad_frames(frames), "cpu", batch=2),
        bench_segment2d.predict(his, bench_segment2d.pad(frames), "cpu", batch=2),
    )
    a, b = _blob_xyz(7), _blob_xyz(8)
    assert unet2d.dice(a, b) == bench_segment2d.dice(a, b) == volumetry.dice(a, b)
    assert np.isnan(unet2d.dice(np.zeros(3), np.zeros(3)))


# ----------------------------------------------------------------------------- E8 script
def test_segment2d_script_end_to_end(segthy_root, tmp_path):
    out = tmp_path / "e8"
    segthy_segment2d.main(
        [
            "--root", str(segthy_root), "--cache-dir", str(tmp_path / "cache"), "--out", str(out),
            "--epochs", "2", "--max-train-scans", "2", "--max-test-scans", "2", "--gaps-mm", "1,2",
            "--downsample", "2", "--device", "cpu", "--no-cudnn", "--seed", "1",
        ]
    )  # fmt: skip
    assert torch.backends.cudnn.enabled is False
    torch.backends.cudnn.enabled = _cudnn
    stats = (out / "data_stats.csv").read_text().splitlines()
    assert stats[0] == (
        "case,split,frames,load_seconds,mean_intensity,max_intensity,"
        "thyroid_pixel_fraction,frames_with_thyroid,nan_pixels"
    )
    assert [line.split(",")[:2] for line in stats[1:]] == [[c, "train"] for c in sorted(NETWORK)] + [
        [c, "test"] for c in sorted(EXPERT)[:2]
    ]
    log = (out / "training_log.csv").read_text().splitlines()
    assert log[0] == (
        "epoch,train_loss,val_dice,learning_rate,grad_norm_mean,grad_norm_max,epoch_seconds,gpu_memory_mb,best_so_far"
    )
    assert len(log) == 3 and log[1].startswith("0,") and log[2].startswith("1,")
    training = json.loads((out / "training.json").read_text())
    assert set(training) == {
        "args",
        "environment",
        "train_scans",
        "train_frames",
        "val_frames",
        "val_volunteers",
        "best_val_dice",
        "train_minutes",
        "history",
    }
    assert training["args"]["epochs"] == 2 and training["args"]["device"] == "cpu" and training["args"]["no_cudnn"]
    assert training["train_scans"] == 2 and training["train_frames"] == training["val_frames"] == 14  # both sweeps
    assert training["val_volunteers"] == ["025", "027"] and len(training["history"]) == 2
    assert set(training["environment"]) >= {"python", "numpy", "code", "torch", "gpu"}
    rows = [json.loads(line) for line in (out / "results.jsonl").open()]
    assert [r["case"] for r in rows] == sorted(EXPERT)[:2]
    assert set(rows[0]) == {
        "case",
        "frames",
        "seconds_to_segment",
        "dice_2d_unet",
        "dice_2d_otsu",
        "volume_ml_expert",
        "gaps",
    }
    assert rows[0]["frames"] == 4  # sagittal frames only
    assert set(rows[0]["gaps"]) == {"1_expert_masks", "1_unet_masks", "2_expert_masks", "2_unet_masks"}
    assert rows[0]["gaps"]["1_expert_masks"] == {"dice_3d": 1.0, "volume_error_pct": 0.0}
    assert set(rows[0]["gaps"]["2_unet_masks"]) == {"dice_3d", "volume_error_pct"}
    summary = (out / "SEGMENTATION.md").read_text()
    assert summary.startswith("# E8: thyroid segmentation from the images, then 3D")
    assert "Trained on 2 network-labelled scans" in summary and "Tested on 2 expert-labelled scans" in summary
    assert "| Otsu threshold (no learning) |" in summary and "| 2 | U-Net predictions |" in summary
    assert "Median segmentation time per scan:" in summary
    assert (out / "unet_best.pt").is_file() and (out / "samples" / "epoch_01.npz").is_file()
    assert sorted(p.name for p in out.glob("example_*.npz")) == [f"example_{c}.npz" for c in sorted(EXPERT)[:2]]
    with np.load(out / f"example_{sorted(EXPERT)[0]}.npz") as example:
        assert set(example) == {"image", "truth", "pred"} and example["pred"].shape == (128, 128)


def test_second_round_guards():
    import pytest as _pytest

    from sonovision.data.datasets.base import subject_level_split
    from sonovision.eval.volumetry import rebuild
    from sonovision.recon.idw import IDWReconstructor
    from sonovision.seg.unet2d import pad_frames

    ids = [f"s{i}" for i in range(5)]
    assert subject_level_split(ids, (0.8, 0.0, 0.2), seed=0)["val"] == []
    with _pytest.raises(ValueError, match="test fraction"):
        subject_level_split(ids, (1.0, 0.0, 0.0), seed=0)
    assert subject_level_split(ids, (0.0, 0.0, 1.0), seed=0)["train"] == []
    with _pytest.raises(ValueError, match="exceed"):
        pad_frames(np.zeros((2, 200, 90), np.float32), 128)
    with _pytest.raises(ValueError, match="multiple of 8"):
        pad_frames(np.zeros((2, 20, 20), np.float32), 100)
    assert pad_frames(np.ones((1, 20, 30), np.float32), 32).shape == (1, 32, 32)
    for bad in (0, -2):
        with _pytest.raises(ValueError):
            IDWReconstructor(workers=bad)
    IDWReconstructor(workers=-1)
    single = np.zeros((1, 6, 6), bool)
    single[0, 2:4, 2:4] = True
    assert np.array_equal(rebuild(single, 3, "nearest"), single)
    assert np.array_equal(rebuild(single, 3, "shape"), single)
