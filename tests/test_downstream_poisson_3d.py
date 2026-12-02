"""Checks for trilinear assembly, physical error integration and periodic seams."""

import numpy as np
import pytest

from src.numerics.downstream.poisson_3d import (
    ManufacturedSolution3D,
    compare_to_exact_3d,
    solve_poisson_3d,
)
from src.numerics.downstream.q1_fem import MeshAdmissibilityError


def _grid(n):
    z, y, x = np.meshgrid(*[np.linspace(0, 1, n)] * 3, indexing="ij")
    return np.stack((x, y, z), axis=-1)


def test_manufactured_3d_errors_show_q1_refinement_rates():
    field = ManufacturedSolution3D("sine_product")
    errors = []
    for n in (7, 13):
        points = _grid(n).reshape(-1, 3)
        result, = solve_poisson_3d(points, (n,) * 3, [field])
        metrics = compare_to_exact_3d(points, (n,) * 3, result.solution, field)
        assert result.relative_residual < 1e-10
        errors.append([metrics["relative_l2_error"], metrics["relative_h1_seminorm_error"]])
    assert np.allclose(np.array(errors[0]) / errors[1], [4, 2], rtol=.03)


def test_three_dimensional_inversion_is_rejected():
    points = _grid(5).reshape(-1, 3)
    points[[0, 1]] = points[[1, 0]]
    with pytest.raises(MeshAdmissibilityError, match="flipped"):
        solve_poisson_3d(points, (5,) * 3, [ManufacturedSolution3D("sine_product")])


def test_periodic_seam_shares_free_degrees_of_freedom():
    class AffineField:
        def value(self, points):
            return points @ np.array([1., 2., 3.])

        def source(self, points):
            return np.zeros(len(points))

    points = _grid(9)
    theta = -2 * np.pi * points[..., 0]
    radius = 1 + points[..., 1]
    points[..., 0] = radius * np.cos(theta)
    points[..., 1] = radius * np.sin(theta)
    field = AffineField()
    result, = solve_poisson_3d(points.reshape(-1, 3), (9,) * 3, [field], periodic_axes=(2,))
    assert result.free_dof_count == 8 * 7 * 7
    assert np.allclose(result.solution, field.value(points.reshape(-1, 3)), atol=1e-11)
    points[4, 4, -1, 0] += .001
    with pytest.raises(MeshAdmissibilityError, match="seam"):
        solve_poisson_3d(points.reshape(-1, 3), (9,) * 3, [field], periodic_axes=(2,))
