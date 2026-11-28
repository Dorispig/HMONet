"""Regression tests for downstream pipeline."""

import numpy as np
import pytest
import json
from src.data.mesh.sampling import logical_grid
from src.numerics.downstream.q1_fem import (
    MeshAdmissibilityError,
    assemble_q1_system,
    shape_functions,
    structured_connectivity,
)
from src.numerics.downstream.boundary_conditions import (
    build_dirichlet_boundary,
    build_exact_dirichlet_boundary,
)
from src.numerics.downstream.field_comparison import compare_to_exact_solution, compare_to_reference
from src.numerics.downstream.manufactured_solutions import create_manufactured_solution
from src.numerics.downstream.poisson_2d import solve_poisson_2d
from src.data.geometry.parametric_curve_2d import BoundaryCurveSet2D, LineSegment
from src.evaluation.mesh_provider import (
    boundary_geometry_error,
    load_evaluated_meshes,
    replace_with_exact_boundary,
)
from src.evaluation.downstream import summarize_rows


def test_shape_functions_form_partition_of_unity():
    values, derivatives = shape_functions(0.27, -0.31)
    assert np.isclose(values.sum(), 1.0)
    assert np.allclose(derivatives.sum(axis=0), 0.0)


def test_structured_connectivity_is_counter_clockwise():
    points = logical_grid((4, 3))
    connectivity = structured_connectivity((4, 3))
    quads = points[connectivity]
    cross = np.cross(quads[:, 1] - quads[:, 0], quads[:, 3] - quads[:, 0])
    assert np.all(cross > 0)


def test_q1_assembly_is_symmetric_and_rejects_inversion():
    shape = (5, 4)
    points = logical_grid(shape)
    matrix, load, diagnostics = assemble_q1_system(points, shape, source=2.0)
    assert np.allclose((matrix - matrix.T).data, 0.0)
    assert np.isclose(load.sum(), 2.0)
    assert diagnostics.minimum_determinant > 0

    invalid = points.copy()
    invalid[[0, 1]] = invalid[[1, 0]]
    with pytest.raises(MeshAdmissibilityError):
        assemble_q1_system(invalid, shape)


def test_linear_harmonic_solution_is_reproduced_exactly():
    shape = (9, 7)
    points = logical_grid(shape)
    boundary = build_dirichlet_boundary(
        shape,
        {
            "bottom": lambda s: s,
            "right": lambda s: 1.0 + s,
            "top": lambda s: 1.0 + s,
            "left": lambda s: s,
        },
        corner_policy="error",
    )
    result = solve_poisson_2d(points, shape, boundary)
    exact = points[:, 0] + points[:, 1]
    assert np.max(np.abs(result.solution - exact)) < 1.0e-12
    assert result.relative_residual < 1.0e-12


def test_logical_reference_comparison_is_zero_for_same_field():
    source_shape = (17, 17)
    target_shape = (9, 9)
    source_points = logical_grid(source_shape)
    target_points = logical_grid(target_shape)
    reference = source_points[:, 0] + 2.0 * source_points[:, 1]
    candidate = target_points[:, 0] + 2.0 * target_points[:, 1]
    metrics = compare_to_reference(
        target_points, target_shape, candidate, reference, source_shape
    )
    assert metrics["nodal_maximum_absolute_error"] < 1.0e-14
    assert metrics["relative_l2_error"] < 1.0e-14


def test_manufactured_poisson_solution_is_compared_to_the_exact_physical_field():
    shape = (33, 33)
    points = logical_grid(shape)
    manufactured = create_manufactured_solution("sine_product", conductivity=1.0)
    boundary = build_exact_dirichlet_boundary(points, shape, manufactured.value)
    result = solve_poisson_2d(
        points,
        shape,
        boundary,
        conductivity=1.0,
        source=manufactured.source,
    )
    metrics = compare_to_exact_solution(
        points,
        shape,
        result.solution,
        manufactured.value,
        manufactured.gradient,
    )
    assert metrics["relative_l2_error"] < 2.0e-3
    assert metrics["relative_h1_seminorm_error"] < 6.0e-2
    assert metrics["nodal_maximum_absolute_error"] < 1.0e-3


def test_directional_manufactured_solution_has_consistent_source_and_converges():
    manufactured = create_manufactured_solution("exponential_sine", conductivity=1.0)
    point = np.array([[0.37, 0.41]])
    step = 1.0e-5
    offsets = np.eye(2) * step
    laplacian = sum(
        (
            manufactured.value(point + offset)
            - 2.0 * manufactured.value(point)
            + manufactured.value(point - offset)
        )
        / step**2
        for offset in offsets
    )
    assert np.allclose(manufactured.source(point), -laplacian, rtol=2.0e-5)

    shape = (33, 33)
    points = logical_grid(shape)
    boundary = build_exact_dirichlet_boundary(points, shape, manufactured.value)
    result = solve_poisson_2d(points, shape, boundary, source=manufactured.source)
    metrics = compare_to_exact_solution(
        points, shape, result.solution, manufactured.value, manufactured.gradient
    )
    assert metrics["relative_l2_error"] < 8.0e-3
    assert metrics["relative_h1_seminorm_error"] < 1.2e-1


def unit_square_boundary():
    return BoundaryCurveSet2D(
        LineSegment((0, 0), (1, 0)),
        LineSegment((1, 0), (1, 1)),
        LineSegment((0, 1), (1, 1)),
        LineSegment((0, 0), (0, 1)),
        metadata={"parameter_order": "computational"},
    )


def test_mesh_provider_loads_standard_archive_and_exact_control(tmp_path):
    shape = (5, 5)
    directory = tmp_path / "2D" / "demo" / "5x5" / "0.5"
    directory.mkdir(parents=True)
    exact = logical_grid(shape)
    perturbed = exact.copy()
    perturbed[:5, 1] += 0.01
    np.savez_compressed(
        directory / "generated_meshes.npz",
        PDE_Winslow=exact,
        MeshONet=perturbed,
    )
    (directory / "results.json").write_text(
        json.dumps({"timings": {"MeshONet": {"total_model_seconds": 0.2}}}),
        encoding="utf-8",
    )
    meshes, timings, _ = load_evaluated_meshes(
        tmp_path, "demo", shape, 0.5, ["pde", "meshonet"]
    )
    assert set(meshes) == {"PDE_Winslow", "MeshONet"}
    assert timings["MeshONet"]["total_model_seconds"] == 0.2
    geometry = unit_square_boundary()
    corrected = replace_with_exact_boundary(meshes["MeshONet"], geometry, shape)
    assert (
        boundary_geometry_error(corrected, geometry, shape)["boundary_max_error"] == 0.0
    )


def test_downstream_summary_computes_refinement_orders(tmp_path):
    rows = []
    for count in (11, 21, 41):
        h = 1.0 / (count - 1)
        rows.append(
            {
                "dataset": "demo",
                "parameter_value": 0.5,
                "grid_shape": f"{count}x{count}",
                "manufactured_solution": "sine_product",
                "protocol": "raw",
                "method": "HMONet",
                "status": "success",
                "relative_l2_error": h**2,
                "relative_h1_seminorm_error": h,
                "nodal_maximum_absolute_error": h**2,
            }
        )
    frame = summarize_rows(rows, tmp_path / "aggregate")
    finest = frame.sort_values("nominal_h").iloc[0]
    assert np.isclose(finest["l2_convergence_order"], 2.0)
    assert np.isclose(finest["h1_convergence_order"], 1.0)
