"""Regression tests for mesh validity."""

import numpy as np
import pytest
from src.data.generation.dataset_quality_2d import audit_grid
from src.utils.metrics import QuadMeshQualityEvaluator, _polygons_overlap, CheckSelfIntersection
from src.data.mesh.topology import GenerateQuadMeshIndex
from src.metrics import evaluate_hexahedral_grid_quality
from src.evaluation.quality_3d import surface_quad_quality_fields


class TestDatasetQuality:
    def test_regular_grid_shared_edges_are_legal(self):
        x, y = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 7))
        result = audit_grid(np.stack((x, y), axis=-1), 9, 7)
        assert result["all_cells_legal"]

    def test_bow_tie_is_illegal(self):
        points = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
        result = audit_grid(points, 2, 2)
        assert (result["self_intersecting_cells"]) == (1)
        assert not result["all_cells_legal"]

    def test_double_wrapped_annulus_detects_global_overlap(self):
        angle = np.linspace(0, 4 * np.pi, 41)
        radius = np.linspace(1, 2, 4)
        # Reverse angular direction for positive orientation with increasing radius.
        x = radius[:, None] * np.cos(-angle)
        y = radius[:, None] * np.sin(-angle)
        result = audit_grid(np.stack((x, y), axis=-1), 41, 4)
        assert (result["local_invalid_cells"]) == (0)
        assert (result["overlapping_convex_cells"]) > (0)

    def test_single_wrapped_annulus_seam_is_contact(self):
        angle = np.linspace(0, 2 * np.pi, 41)
        radius = np.linspace(1, 2, 4)
        x = radius[:, None] * np.cos(-angle)
        y = radius[:, None] * np.sin(-angle)
        assert audit_grid(np.stack((x, y), axis=-1), 41, 4)["all_cells_legal"]


class TestSeamIntersection:
    def test_duplicate_endpoint_ids(self):
        points = np.array(
            [[0, 0], [1, 0], [1, 1], [0, 1], [1, 1], [2, 1], [2, 2], [1, 2]], float
        )
        evaluator = QuadMeshQualityEvaluator(points, np.arange(8).reshape(2, 4))
        assert not evaluator.IntersectingCells().any()

    def test_duplicate_full_edge_is_boundary_contact(self):
        left = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
        right = np.array([[1, 0], [2, 0], [2, 1], [1, 1]], float)
        points = np.vstack((left, right))
        evaluator = QuadMeshQualityEvaluator(points, np.arange(8).reshape(2, 4))
        assert not _polygons_overlap(left, right)
        assert not evaluator.IntersectingCells().any()

    def test_float32_shared_edge_roundoff_is_boundary_contact(self):
        left = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
        right = np.array(
            [
                [1 + 2e-7, 1e-7],
                [2, 0],
                [2, 1],
                [1 - 1e-7, 1 - 2e-7],
            ],
            dtype=np.float32,
        )
        evaluator = QuadMeshQualityEvaluator(
            np.vstack((left, right)), np.arange(8).reshape(2, 4)
        )
        assert not _polygons_overlap(left, right)
        assert not evaluator.IntersectingCells().any()

    def test_float32_periodic_seam_is_not_an_intersection(self):
        angles = np.linspace(0, 2 * np.pi, 41, dtype=np.float32)
        radii = np.linspace(1, 2, 5, dtype=np.float32)
        x = radii[:, None] * np.cos(angles)
        y = radii[:, None] * np.sin(angles)
        points = np.stack((x, y), axis=-1).reshape(-1, 2)
        faces = GenerateQuadMeshIndex(len(radii), len(angles))
        evaluator = QuadMeshQualityEvaluator(points, faces)
        assert not evaluator.IntersectingCells().any()

    def test_float32_real_overlap_is_retained(self):
        first = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], dtype=np.float32)
        second = first + np.array([0.25, 0.25], dtype=np.float32)
        evaluator = QuadMeshQualityEvaluator(
            np.vstack((first, second)), np.arange(8).reshape(2, 4)
        )
        assert _polygons_overlap(first, second)
        assert evaluator.IntersectingCells().all()

    def test_real_intersections_are_retained(self):
        square = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], float)
        cases = [
            square + [1, 1],
            square.copy(),
            np.array([[0, 0], [1, 0.2], [1, 1], [0.2, 1]]),
            np.array([[1, 0], [3, 0], [3, 1], [1, 1]]),
            np.array([[1, 2], [2, 3], [1, 4], [0, 3]]),
        ]
        for other in cases:
            assert _polygons_overlap(square, other)
            assert _polygons_overlap(other, square)
        assert CheckSelfIntersection([[0, 0], [1, 1], [0, 1], [1, 0]])


def rectangular_grid(nx=4, ny=5, nz=3):
    z, y, x = np.meshgrid(np.arange(nz)*4., np.arange(ny)*3.,
                         np.arange(nx)*2., indexing="ij")
    return np.stack((x, y, z), axis=-1)


@pytest.mark.parametrize("reverse", [False, True])
def test_rectangular_cell_metrics_and_orientation(reverse):
    grid = rectangular_grid()
    if reverse:
        grid = grid[:, :, ::-1]
    fields = evaluate_hexahedral_grid_quality(grid)
    expected = {"minimum_scaled_jacobian": -1 if reverse else 1,
                "center_jacobian": -24 if reverse else 24,
                "center_condition_number": 2, "cell_volume": 24,
                "edge_aspect_ratio": 2, "min_angle": 90, "max_angle": 90,
                "orthogonality": 1, "skewness": 0,
                "flipped_cell": float(reverse), "degenerate_cell": 0}
    for name, value in expected.items():
        np.testing.assert_allclose(fields[name], value, atol=1e-12)


def test_chunk_boundary_keeps_cell_order_and_metric_selection():
    # 33,280 cells crosses the 32,768-cell batch boundary.
    grid = rectangular_grid(65, 66, 9)
    grid[..., 0] += 0.01 * grid[..., 1] * grid[..., 2]
    full = evaluate_hexahedral_grid_quality(grid)
    slices = [evaluate_hexahedral_grid_quality(grid[k:k+2]) for k in range(8)]
    for name, values in full.items():
        np.testing.assert_allclose(values, np.concatenate([part[name] for part in slices]))
        np.testing.assert_allclose(
            evaluate_hexahedral_grid_quality(grid, metrics=[name])[name], values)


def test_surface_metrics_are_rigid_rotation_invariant():
    surface = rectangular_grid()[0]
    rotation, _ = np.linalg.qr(np.random.default_rng(17).normal(size=(3, 3)))
    first = surface_quad_quality_fields(surface)
    second = surface_quad_quality_fields(surface @ rotation + [3, 4, 5])
    for name in first:
        np.testing.assert_allclose(first[name], second[name], atol=1e-12)


def test_collapsed_hex_is_degenerate():
    grid = rectangular_grid(2, 2, 2)
    grid[:, :, 1] = grid[:, :, 0]
    fields = evaluate_hexahedral_grid_quality(grid)
    assert fields["degenerate_cell"][0] == 1
    assert fields["flipped_cell"][0] == 1
    assert fields["center_jacobian"][0] == 0
