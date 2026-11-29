"""Voxel-centre voxelisation of closed meshes."""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from sonovision.geometry.voxelize import voxelize_closed_mesh


def _centres(occupancy: np.ndarray, low: np.ndarray, pitch: float) -> np.ndarray:
    index = np.stack(np.meshgrid(*(np.arange(n) for n in occupancy.shape), indexing="ij"), -1)
    return (index + low) * pitch


def _moved(mesh: trimesh.Trimesh, seed: int) -> trimesh.Trimesh:
    """An off-lattice, arbitrarily oriented copy, so no face or axis lines up with the voxel grid."""
    rng = np.random.default_rng(seed)
    mesh = mesh.copy()
    mesh.apply_transform(trimesh.transformations.random_rotation_matrix(rng.uniform(size=3)))
    mesh.apply_translation(rng.uniform(-40, 40, 3))
    return mesh


@pytest.mark.parametrize("pitch", [0.5, 1.0])
@pytest.mark.parametrize("name", ["sphere", "thin_cylinder", "thick_cylinder", "capsule"])
def test_voxelised_volume_matches_the_mesh_volume(name, pitch):
    mesh = _moved(
        {
            "sphere": trimesh.creation.icosphere(subdivisions=4, radius=10.0),
            "thin_cylinder": trimesh.creation.cylinder(radius=6.0, height=40.0, sections=96),
            "thick_cylinder": trimesh.creation.cylinder(radius=12.0, height=40.0, sections=96),
            "capsule": trimesh.creation.capsule(radius=5.0, height=30.0),
        }[name],
        seed=3,
    )
    occupancy, _ = voxelize_closed_mesh(mesh.vertices, mesh.faces, pitch)
    # Marking every voxel the surface touches overshoots these shapes by 7 % to 32 %.
    assert occupancy.sum() * pitch**3 == pytest.approx(mesh.volume, rel=0.01)


def test_occupancy_is_the_set_of_voxel_centres_inside_a_sphere():
    centre, radius, pitch = np.array([3.21, -7.4, 11.13]), 9.0, 0.5
    mesh = trimesh.creation.icosphere(subdivisions=5, radius=radius)
    mesh.apply_translation(centre)
    occupancy, low = voxelize_closed_mesh(mesh.vertices, mesh.faces, pitch)
    distance = np.linalg.norm(_centres(occupancy, low, pitch) - centre, axis=-1)
    # The icosphere is inscribed, so its surface lies within 0.02 mm inside the analytic sphere.
    assert occupancy[distance < radius - 0.02].all()
    assert not occupancy[distance > radius].any()


def test_box_with_faces_on_voxel_centres_keeps_its_exact_volume():
    box = trimesh.creation.box(extents=(20.0, 30.0, 60.0))
    box.apply_translation([100.0, 50.0, 200.0])
    occupancy, low = voxelize_closed_mesh(box.vertices, box.faces, 1.0)
    assert int(occupancy.sum()) == 20 * 30 * 60
    assert low.tolist() == [90, 35, 170] and occupancy.shape == (21, 31, 61)
    # Half-open on every axis: the low faces are inside, the high faces outside.
    assert (
        occupancy[0, 0, 0] and not occupancy[-1].any() and not occupancy[:, -1].any() and not occupancy[..., -1].any()
    )


def test_overlapping_components_give_their_union_and_an_inverted_shell_a_cavity():
    pitch = 0.5
    a = trimesh.creation.icosphere(subdivisions=4, radius=8.0)
    b = a.copy()
    b.apply_translation([10.0, 0.3, 0.2])  # overlaps a, like the separately segmented bones of a merged model
    both = trimesh.util.concatenate([a, b])
    occupancy, low = voxelize_closed_mesh(both.vertices, both.faces, pitch)
    centres = _centres(occupancy, low, pitch)
    in_a = np.linalg.norm(centres, axis=-1) < 8.0 - 0.05
    in_b = np.linalg.norm(centres - [10.0, 0.3, 0.2], axis=-1) < 8.0 - 0.05
    assert (in_a & in_b).sum() > 100 and occupancy[in_a | in_b].all()

    inner = trimesh.creation.icosphere(subdivisions=4, radius=4.0)
    inner.invert()
    hollow = trimesh.util.concatenate([a, inner])
    occupancy, low = voxelize_closed_mesh(hollow.vertices, hollow.faces, pitch)
    radius = np.linalg.norm(_centres(occupancy, low, pitch), axis=-1)
    assert not occupancy[radius < 4.0 - 0.05].any() and occupancy[(radius > 4.0) & (radius < 8.0 - 0.05)].all()


def test_open_or_malformed_meshes_are_rejected():
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=10.0)
    with pytest.raises(ValueError, match="not closed"):
        voxelize_closed_mesh(sphere.vertices, sphere.faces[:-40], 0.5)
    with pytest.raises(ValueError, match="pitch"):
        voxelize_closed_mesh(sphere.vertices, sphere.faces, 0.0)
    with pytest.raises(ValueError, match="faces"):
        voxelize_closed_mesh(sphere.vertices, np.zeros((0, 3), int), 0.5)


def test_result_does_not_depend_on_the_chunk_size(monkeypatch):
    mesh = _moved(trimesh.creation.capsule(radius=5.0, height=30.0), seed=5)
    expected, low = voxelize_closed_mesh(mesh.vertices, mesh.faces, 0.5)
    monkeypatch.setattr("sonovision.geometry.voxelize._MAX_PAIRS", 257)
    chunked, chunked_low = voxelize_closed_mesh(mesh.vertices, mesh.faces, 0.5)
    assert np.array_equal(chunked, expected) and np.array_equal(chunked_low, low)
