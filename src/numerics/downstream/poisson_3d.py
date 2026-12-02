"""Q1 hexahedral Poisson operators for the downstream manufactured benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import time
import warnings

import numpy as np
from scipy import sparse
from scipy.sparse import linalg

from src.metrics.hex_vectorized import evaluate_hexahedral_grid_quality
from .poisson_2d import PoissonResult
from .q1_fem import AssemblyDiagnostics, MeshAdmissibilityError

# Binary (z, y, x) connectivity with x varying fastest.
CORNERS = np.array(list(product((-1., 1.), repeat=3)))[:, ::-1]
AXES = range(3)


@dataclass(frozen=True)
class ManufacturedSolution3D:
    name: str

    def _factors(self, points):
        x, y, z = np.asarray(points, dtype=float).T
        ky = 2 * np.pi if self.name == "exponential_sine" else np.pi
        if self.name == "exponential_sine":
            a = np.exp(x / 2)
            da = a / 2
        else:
            a = np.sin(np.pi * x)
            da = np.pi * np.cos(np.pi * x)
        return a, da, np.sin(ky * y), ky * np.cos(ky * y), np.sin(np.pi * z), np.pi * np.cos(np.pi * z)

    def value(self, points):
        a, _, b, _, c, _ = self._factors(points)
        return a * b * c

    def gradient(self, points):
        a, da, b, db, c, dc = self._factors(points)
        return np.column_stack((da * b * c, a * db * c, a * b * dc))

    def source(self, points):
        factor = 5 * np.pi**2 - 0.25 if self.name == "exponential_sine" else 3 * np.pi**2
        return factor * self.value(points)


def structured_hex_connectivity(shape):
    nx, ny, nz = map(int, shape)
    nodes = np.arange(nx * ny * nz).reshape(nz, ny, nx)
    lower = nodes[:-1, :-1, :-1].ravel()
    offsets = ((CORNERS + 1) / 2).astype(int) @ np.array([1, nx, nx * ny])
    return lower[:, None] + offsets


def _basis(query):
    factors = 1 + CORNERS * query
    n = np.prod(factors, axis=1) / 8
    dn = np.column_stack([
        CORNERS[:, axis] * factors[:, (axis + 1) % 3] * factors[:, (axis + 2) % 3] / 8
        for axis in AXES
    ])
    return n, dn


def _quadrature(coordinates, order, tolerance):
    abscissae, weights = np.polynomial.legendre.leggauss(order)
    for indices in product(range(order), repeat=3):
        ijk = list(indices)
        n, dn = _basis(abscissae[ijk])
        jacobian = coordinates.transpose(0, 2, 1) @ dn
        det = np.linalg.det(jacobian)
        if np.any(det <= tolerance):
            raise MeshAdmissibilityError(
                f"Nonpositive/singular Q1 Jacobian at a Gauss point: minimum {det.min():.6g}"
            )
        physical = n @ coordinates
        gradient = dn @ np.linalg.inv(jacobian)
        yield n, gradient, physical, det * np.prod(weights[ijk]), det


def _validate_mesh(points, shape, coordinates, tolerance):
    nx, ny, nz = shape
    quality = evaluate_hexahedral_grid_quality(
        points.reshape(nz, ny, nx, 3), metrics=("flipped_cell", "degenerate_cell")
    )
    invalid = int(np.count_nonzero(
        (quality["flipped_cell"] > 0) | (quality["degenerate_cell"] > 0)
    ))
    if invalid:
        raise MeshAdmissibilityError(f"{invalid} flipped or degenerate hexahedra")
    low, high = np.inf, -np.inf
    # Check the reference corners and center in addition to all quadrature points.
    for q in (*CORNERS, np.zeros(3)):
        _, dn = _basis(q)
        det = np.linalg.det(coordinates.transpose(0, 2, 1) @ dn)
        low, high = min(low, det.min()), max(high, det.max())
    if low <= tolerance:
        raise MeshAdmissibilityError(f"Nonpositive/singular corner or center Jacobian: {low:.6g}")
    return low, high


def _degrees_of_freedom(points, shape, periodic_axes, seam_tolerance):
    nx, ny, nz = shape
    node_ids = np.arange(len(points)).reshape(nz, ny, nx)
    representative = node_ids.copy()
    boundary_mask = np.zeros_like(node_ids, dtype=bool)
    points = points.reshape(nz, ny, nx, 3)
    for axis in range(3):
        first = tuple(0 if d == axis else slice(None) for d in AXES)
        last = tuple(-1 if d == axis else slice(None) for d in AXES)
        if axis in periodic_axes:
            gap = np.max(np.abs(points[first] - points[last]))
            if gap > seam_tolerance:
                raise MeshAdmissibilityError(
                    f"Periodic seam nodes do not coincide: gap={gap:.6g}, tolerance={seam_tolerance:.6g}"
                )
            representative[last] = representative[first]
        else:
            boundary_mask[first] = boundary_mask[last] = True
    unique, dofs = np.unique(representative.ravel(), return_inverse=True)
    boundary = np.unique(dofs[boundary_mask.ravel()])
    return unique, dofs, boundary


def solve_poisson_3d(points, shape, fields, *, solver="direct", periodic_axes=(),
                     tolerance=1e-10, determinant_tolerance=1e-12, seam_tolerance=1e-8):
    """Assemble stiffness once per mesh and solve each manufactured load independently."""
    started = time.perf_counter()
    points = np.asarray(points, dtype=float)
    if len(shape) != 3 or min(shape) < 3 or points.shape != (int(np.prod(shape)), 3):
        raise ValueError("Expected flattened x-fastest 3-D coordinates with an interior")
    if not np.isfinite(points).all():
        raise MeshAdmissibilityError("Non-finite mesh coordinates")
    connectivity = structured_hex_connectivity(shape)
    coordinates = points[connectivity]
    low, high = _validate_mesh(points, shape, coordinates, determinant_tolerance)
    unique, dofs, boundary = _degrees_of_freedom(points, shape, periodic_axes, seam_tolerance)
    ids = dofs[connectivity]
    stiffness = np.zeros((len(ids), 8, 8))
    loads = np.zeros((len(ids), 8, len(fields)))
    for n, grad, physical, measure, det in _quadrature(coordinates, 2, determinant_tolerance):
        low, high = min(low, det.min()), max(high, det.max())
        stiffness += (grad @ grad.transpose(0, 2, 1)) * measure[:, None, None]
        sources = np.column_stack([field.source(physical) for field in fields])
        loads += n[None, :, None] * (measure[:, None] * sources)[:, None, :]

    ndof = len(unique)
    matrix = sparse.coo_matrix(
        (stiffness.ravel(), (np.repeat(ids, 8, axis=1).ravel(), np.tile(ids, (1, 8)).ravel())),
        shape=(ndof, ndof),
    ).tocsr()
    load = np.zeros((ndof, len(fields)))
    np.add.at(load, ids.ravel(), loads.reshape(-1, len(fields)))
    free = np.setdiff1d(np.arange(ndof), boundary, assume_unique=True)
    reduced = matrix[free][:, free].tocsr()
    boundary_values = np.column_stack([field.value(points[unique[boundary]]) for field in fields])
    rhs = load[free] - matrix[free][:, boundary] @ boundary_values
    assembly_seconds = time.perf_counter() - started
    diagnostics = AssemblyDiagnostics(len(ids), float(low), float(high), 0)

    results = []
    for index in range(len(fields)):
        solve_started = time.perf_counter()
        iterations = 0

        def count_iteration(_):
            nonlocal iterations
            iterations += 1

        try:
            if solver == "direct":
                with warnings.catch_warnings():
                    warnings.simplefilter("error", linalg.MatrixRankWarning)
                    interior = linalg.spsolve(reduced, rhs[:, index])
            elif solver == "cg":
                preconditioner = sparse.diags(1 / reduced.diagonal())
                interior, status = linalg.cg(
                    reduced, rhs[:, index], M=preconditioner, rtol=tolerance,
                    atol=0, callback=count_iteration,
                )
                if status != 0:
                    raise RuntimeError(f"CG stopped with status {status}")
            else:
                raise ValueError(f"Unknown solver {solver}")
            solve_seconds = time.perf_counter() - solve_started
            residual_norm = float(np.linalg.norm(reduced @ interior - rhs[:, index]))
            relative_residual = residual_norm / max(np.linalg.norm(rhs[:, index]), np.finfo(float).eps)
            if not np.isfinite(relative_residual) or relative_residual > tolerance:
                raise RuntimeError(f"Linear residual {relative_residual:.6g} exceeds {tolerance:.6g}")
            solution = np.empty(ndof)
            solution[boundary] = boundary_values[:, index]
            solution[free] = interior
            results.append(PoissonResult(
                solution[dofs], True, solver, assembly_seconds, solve_seconds,
                assembly_seconds + solve_seconds, residual_norm, float(relative_residual),
                iterations, len(free), None, diagnostics.minimum_determinant,
                diagnostics.maximum_determinant,
            ))
        except (RuntimeError, linalg.MatrixRankWarning) as error:
            results.append(error)
    return results


def compare_to_exact_3d(points, shape, solution, field):
    """Integrate value and gradient errors with a higher-order error quadrature."""
    connectivity = structured_hex_connectivity(shape)
    nodal = solution[connectivity]
    error_l2 = exact_l2 = error_h1 = exact_h1 = 0.
    for n, grad, physical, measure, _ in _quadrature(points[connectivity], 3, 0.0):
        exact = field.value(physical)
        exact_gradient = field.gradient(physical)
        error_l2 += np.sum(measure * (nodal @ n - exact)**2)
        exact_l2 += np.sum(measure * exact**2)
        difference = np.einsum("ei,eij->ej", nodal, grad) - exact_gradient
        error_h1 += np.sum(measure * np.sum(difference**2, axis=1))
        exact_h1 += np.sum(measure * np.sum(exact_gradient**2, axis=1))
    error = solution - field.value(points)
    return {
        "relative_l2_error": float(np.sqrt(error_l2 / exact_l2)),
        "relative_h1_seminorm_error": float(np.sqrt(error_h1 / exact_h1)),
        "nodal_maximum_absolute_error": float(np.max(np.abs(error))),
    }
