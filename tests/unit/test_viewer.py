"""Headless rendering plus physical geometry/export verification."""

import json
from pathlib import Path

import numpy as np
import pytest

from sonovision.data.types import Sweep, Volume, VolumeGrid
from sonovision.geometry.transforms import make_pose, resample_plane, rotation_matrix
from sonovision.viz.viewer import DISCLAIMER, EducationalViewer, label_surface, volume_to_pyvista

pv = pytest.importorskip("pyvista")


def _scene():
    direction = rotation_matrix("z", 0.4) @ rotation_matrix("x", 0.2)
    grid = VolumeGrid((12, 14, 16), (0.8, 1.3, 1.7), (8, -12, 5), direction)
    k, j, i = np.indices(grid.shape_zyx)
    foreground = ((i - 7) / 4) ** 2 + ((j - 6) / 4) ** 2 + ((k - 5) / 3) ** 2 < 1
    intensity = Volume((0.1 + 0.7 * foreground + 0.1 * i / 16).astype(np.float32), grid)
    labels = Volume(foreground.astype(np.uint8), grid, kind="label", labels={1: "synthetic organ"})
    poses = np.stack([make_pose(direction, grid.index_to_world(np.array([0, 0, z]))) for z in (4, 6)])
    images = np.stack([resample_plane(intensity, pose, (14, 16), (1.3, 0.8)) for pose in poses])
    sweep = Sweep(images, poses, (1.3, 0.8), "synthetic_scene", pose_source="simulated")
    return intensity, labels, sweep


def test_pyvista_samples_match_rotated_physical_lattice():
    volume, _, _ = _scene()
    vtk_grid = volume_to_pyvista(volume)
    assert np.allclose(vtk_grid.points, volume.grid.voxel_centers_world().reshape(-1, 3))
    assert np.array_equal(vtk_grid.point_data["intensity"], volume.array.ravel())


def test_label_surface_follows_a_rotated_anisotropic_grid():
    _, labels, _ = _scene()
    surface = label_surface(labels, 1)
    points = np.asarray(surface.points, dtype=np.float64)
    inside = labels.grid.voxel_centers_world()[labels.array == 1]
    assert len(points) > 100
    # Every vertex of the 0.5 isosurface is halfway along a grid edge that leaves a labelled voxel.
    nearest = np.linalg.norm(points[:, None] - inside[None], axis=-1).min(1)
    assert nearest.max() <= max(labels.grid.spacing_xyz) / 2 + 1e-4
    np.testing.assert_allclose(points.mean(0), inside.mean(0), atol=0.3)
    assert label_surface(labels, 7).n_points == 0  # an absent label has no surface


def test_educational_viewer_offscreen_controls_comparison_and_exports(tmp_path):
    imageio = pytest.importorskip("imageio.v3")
    volume, labels, sweep = _scene()
    viewer = EducationalViewer(volume, labels, sweep, off_screen=True, window_size=(900, 420), interactive=True)
    try:
        assert "EDUCATIONAL ONLY" in DISCLAIMER
        assert len(viewer.plotter.widgets.slider_widgets) == 4
        assert viewer.plotter.render_window.GetClassName() in {
            "vtkEGLRenderWindow",
            "vtkOSOpenGLRenderWindow",
            "vtkXOpenGLRenderWindow",
        }
        viewer.set_frame(1)
        assert np.array_equal(viewer._comparison_grids[0].point_data["intensity"], sweep.images[1].ravel())
        assert np.allclose(viewer._comparison_grids[1].point_data["intensity"], sweep.images[1].ravel(), atol=1e-6)
        viewer.set_label_visible(1, False)
        assert not viewer.label_actors[1].GetVisibility()
        viewer.set_label_visible(1, True)
        viewer.set_slice(0, 5)
        assert viewer.slice_indices[0] == 5
        outputs = viewer.export(tmp_path)
        assert set(outputs) == {"volume", "segmentation", "label_1", "image"}
        assert all(Path(path).is_file() and Path(path).stat().st_size > 0 for path in outputs.values())
        restored = pv.read(outputs["volume"])
        assert np.allclose(restored.points, volume.grid.voxel_centers_world().reshape(-1, 3))
        assert np.array_equal(restored["intensity"], volume.array.ravel())
        assert np.array_equal(pv.read(outputs["segmentation"])["labels"], labels.array.ravel())
        mesh = pv.read(outputs["label_1"])
        assert np.allclose(mesh.bounds, viewer.label_meshes[1].bounds, atol=1e-5)
        screenshot = imageio.imread(outputs["image"])
        assert screenshot.shape[:2] == (420, 900)
        assert screenshot.std() > 5
        manifest = json.loads((tmp_path / "manifest.json").read_text())
        assert manifest["grid"] == volume.grid.to_dict()
        selected = viewer.export(tmp_path / "only_vti", formats=["vti"])
        assert set(selected) == {"volume", "segmentation"}
        with pytest.raises(ValueError, match="formats"):
            viewer.export(tmp_path / "bad", formats=["fake"])
    finally:
        viewer.close()


def test_viewer_rejects_misaligned_segmentation():
    volume, labels, _ = _scene()
    labels.grid = VolumeGrid(labels.shape_zyx, labels.grid.spacing_xyz, (0, 0, 0))
    with pytest.raises(ValueError, match="physical grids"):
        EducationalViewer(volume, labels, off_screen=True)


def test_label_colours_follow_the_label_id_not_its_position():
    from sonovision.viz.viewer import LABEL_COLORS, label_color

    assert label_color(1) == LABEL_COLORS[0] and label_color(3) == LABEL_COLORS[2]
    assert label_color(len(LABEL_COLORS) + 1) == LABEL_COLORS[0]
    volume, labels, _ = _scene()
    only_two = labels.with_array(np.where(labels.array > 0, 2, 0).astype(labels.array.dtype), labels={2: "second"})
    viewer = EducationalViewer(volume, only_two, off_screen=True, interactive=False)
    try:
        assert viewer.label_actors[2].GetProperty().GetColor() == pytest.approx(pv.Color(label_color(2)).float_rgb)
    finally:
        viewer.close()
    with pytest.raises(ValueError):
        label_color(0)


def test_negative_labels_mark_ignored_voxels_and_are_not_drawn():
    volume, labels, _ = _scene()
    with_ignored = Volume(np.where(labels.array > 0, 1, -1).astype(np.int16), labels.grid, "label")
    viewer = EducationalViewer(volume, with_ignored, off_screen=True, interactive=False)
    try:
        assert set(viewer.label_actors) == {1}
    finally:
        viewer.close()


def test_label_colours_stay_distinct_within_one_volume():
    from sonovision.viz.viewer import LABEL_COLORS, label_colors

    assert label_colors([0, 1, 2, 3]) == dict(zip((1, 2, 3), LABEL_COLORS[:3], strict=True))
    clash = label_colors([1, 1 + len(LABEL_COLORS)])
    assert clash[1] == LABEL_COLORS[0] and clash[1 + len(LABEL_COLORS)] != LABEL_COLORS[0]
    assert label_colors([-1, 0]) == {}
