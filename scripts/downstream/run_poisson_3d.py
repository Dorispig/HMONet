"""Run the 3-D manufactured Poisson benchmark on archived six-method meshes."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.hmonet_runs import formal_hmonet_artifact
from src.data.mesh.sampling import boundary_indices
from src.evaluation.artifacts import read_json, write_json
from src.evaluation.mesh_provider import canonical_method
from src.numerics.downstream.poisson_3d import (
    ManufacturedSolution3D,
    compare_to_exact_3d,
    solve_poisson_3d,
)
from src.numerics.downstream.q1_fem import MeshAdmissibilityError
from src.utils.paths import resolve_project_path

PROTOCOLS = ("exact_boundary_control", "raw")
SOLUTIONS = ("sine_product", "exponential_sine")
TRADITIONAL = {"TFI", "PDE_Winslow"}
METHOD_TITLES = {"PDE_Winslow": "PDE"}
FIELDS = (
    "dataset", "parameter_value", "grid_shape", "protocol", "method",
    "manufactured_solution", "status", "error", "boundary_max_error",
    "boundary_mean_error", "periodic_seam_gap", "periodic_seam_tolerance", "relative_l2_error", "relative_h1_seminorm_error",
    "nodal_maximum_absolute_error", "minimum_element_jacobian",
    "maximum_element_jacobian", "relative_residual", "residual_norm",
    "free_dof_count", "solver", "iterations", "assembly_seconds", "solve_seconds",
    "total_seconds", "condition_estimate", "success",
)


def grid_shape(text):
    try:
        result = tuple(map(int, str(text).lower().split("x")))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use NxMxK for a 3-D grid") from error
    if len(result) != 3 or min(result) < 3:
        raise argparse.ArgumentTypeError("Use NxMxK with at least three nodes per direction")
    return result


def load_case(root, method_names, name, shape, value):
    tag = "x".join(map(str, shape))
    leaf = root / name / tag / f"{value:g}"
    path = formal_hmonet_artifact(leaf, "generated_meshes.npz")
    metadata = read_json(path.parent / "results.json", {})
    with np.load(path, allow_pickle=False) as bundle:
        if "TFI" not in bundle or "PDE_Winslow" not in bundle:
            raise ValueError(f"Expected both traditional boundary references in {path}")
        mesh = {key: bundle[key] for key in {"TFI", "PDE_Winslow", *method_names} if key in bundle}
    raw_path = formal_hmonet_artifact(leaf, "generated_raw_model_meshes.npz")
    raw = {}
    if raw_path.is_file():
        with np.load(raw_path, allow_pickle=False) as bundle:
            raw = {method: bundle[method] for method in method_names if method in bundle}
    for method in method_names:
        if method in mesh and (
            method in TRADITIONAL or method == "ResMetaMesh"
            or metadata.get("boundary_projection", {}).get(method) == "none"
        ):
            raw.setdefault(method, mesh[method])
        if method not in raw:
            # Joint archives can omit a method that already has a saved Raw mesh.
            directory = Path("PDE" if method == "PDE_Winslow" else method)
            relative = (directory if method in TRADITIONAL else
                        directory / ("CCAP/raw" if method == "HMONet" else "raw"))
            path_raw = (formal_hmonet_artifact(leaf, relative / "mesh.npy")
                        if method == "HMONet" else leaf / relative / "mesh.npy")
            if path_raw.is_file():
                raw[method] = np.load(path_raw, allow_pickle=False)

    boundary = boundary_indices(shape)
    exact = mesh["PDE_Winslow"][boundary]
    if not np.isfinite(exact).all() or not np.allclose(
        exact, mesh["TFI"][boundary], rtol=1e-9, atol=1e-10
    ):
        raise ValueError("The two archived exact-boundary references disagree")
    nx, ny, nz = shape
    reference = mesh["PDE_Winslow"].reshape(nz, ny, nx, 3)
    periodic_axes = tuple(
        axis for axis in range(3)
        if np.allclose(reference.take(0, axis=axis), reference.take(-1, axis=axis),
                       rtol=0.0, atol=1e-9)
    )
    return raw, boundary, exact, periodic_axes, path


def sample_z_plane(points, solution, shape, z):
    """Sample the physical plane along logical z edges for a section plot."""
    nx, ny, nz = shape
    positions = points.reshape(nz, ny, nx, 3)
    values = solution.reshape(nz, ny, nx)
    heights = positions[..., 2]
    if np.any(np.diff(heights, axis=0) <= 0) or np.any(heights[0] > z) or np.any(heights[-1] < z):
        return None
    lower = np.clip(np.sum(heights < z, axis=0) - 1, 0, nz - 2)
    j, i = np.indices((ny, nx))
    weight = (z - heights[lower, j, i]) / (heights[lower + 1, j, i] - heights[lower, j, i])
    coords = positions[lower, j, i] + weight[..., None] * (
        positions[lower + 1, j, i] - positions[lower, j, i]
    )
    samples = values[lower, j, i] + weight * (values[lower + 1, j, i] - values[lower, j, i])
    return coords, samples


def plot_sections(path, solutions, methods, shape, z, field):
    sections = {}
    for method, (points, solution) in solutions.items():
        section = sample_z_plane(points, solution, shape, z)
        if section is not None:
            coordinates, samples = section
            exact = field.value(coordinates.reshape(-1, 3)).reshape(samples.shape)
            sections[method] = (coordinates, samples, np.abs(samples - exact))
    if not sections:
        return
    lo = min(float(v[1].min()) for v in sections.values())
    hi = max(float(v[1].max()) for v in sections.values())
    error_max = max(float(v[2].max()) for v in sections.values())
    centers = np.concatenate([v[0].reshape(-1, 3) for v in sections.values()])
    limits = np.column_stack((centers.min(axis=0), centers.max(axis=0)))
    figure, axes = plt.subplots(2, len(methods), figsize=(2.75 * len(methods), 5.5),
                                squeeze=False, layout="constrained")
    for row, (label, cmap, bounds) in enumerate((
        ("Numerical solution", "coolwarm", (lo, hi)),
        ("Absolute error", "magma", (0, error_max)),
    )):
        image = None
        for axis, method in zip(axes[row], methods):
            if row == 0:
                axis.set_title(METHOD_TITLES.get(method, method))
            if method in sections:
                coordinates, *fields = sections[method]
                image = axis.pcolormesh(coordinates[..., 0], coordinates[..., 1], fields[row],
                                        shading="gouraud", cmap=cmap, vmin=bounds[0], vmax=bounds[1])
            else:
                label_text = "Section unavailable" if method in solutions else "Solve unavailable"
                axis.text(.5, .5, label_text, transform=axis.transAxes, ha="center")
            axis.set(xlim=limits[0], ylim=limits[1], aspect="equal", xticks=[], yticks=[])
        figure.colorbar(image, ax=axes[row], shrink=.78, label=label)
    figure.suptitle(f"Physical section z = {z:g}")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def evaluate_case(dataset, value, shape, evaluation_root, output_root, methods, protocols,
                  fields, solver, plots):
    raw, boundary, exact, periodic, archive = load_case(evaluation_root, methods, dataset, shape, value)
    shape_tag = "x".join(map(str, shape))
    case_dir = output_root / dataset / f"{value:g}" / shape_tag
    rows = []
    z = float((exact[:, 2].min() + exact[:, 2].max()) / 2)
    print(f"{dataset} value={value:g} grid={shape_tag}, reusing {archive.name}", flush=True)
    for protocol in protocols:
        output = case_dir / protocol
        output.mkdir(parents=True, exist_ok=True)
        sections = {field.name: {} for field in fields}
        for method in methods:
            base = {
                "dataset": dataset, "parameter_value": value, "grid_shape": shape_tag,
                "protocol": protocol, "method": method,
            }
            points = None
            if method not in raw:
                status, detail = "missing_mesh", "Raw mesh unavailable in evaluation archive"
                if method == "ResMetaMesh":
                    leaf = evaluation_root / dataset / shape_tag / f"{value:g}"
                    failure = read_json(leaf / method / "raw" / "adaptation_failure.json", {})
                    if failure:
                        status, detail = "generation_failed", failure.get("message") or failure.get("reason") or "ResMetaMesh adaptation failure recorded by the evaluator"
                solved = [None] * len(fields)
            else:
                source = raw[method]
                points = source.astype(np.float64)
                if points.shape != (int(np.prod(shape)), 3):
                    raise ValueError(f"{method}: invalid archived grid shape {points.shape}")
                if protocol == "exact_boundary_control":
                    points[boundary] = exact
                distances = np.linalg.norm(points[boundary] - exact, axis=1)
                base.update(boundary_mean_error=float(distances.mean()), boundary_max_error=float(distances.max()))
                seam_tolerance = 1e-8
                if periodic:
                    if protocol == "raw" and np.issubdtype(source.dtype, np.floating):
                        coordinate_scale = max(1.0, float(np.max(np.abs(points))))
                        seam_tolerance = max(seam_tolerance, 16 * np.finfo(source.dtype).eps * coordinate_scale)
                    lattice = points.reshape(*shape[::-1], 3)
                    seam_gap = max(np.max(np.abs(lattice.take(0, axis) - lattice.take(-1, axis)))
                                   for axis in periodic)
                    base.update(periodic_seam_gap=float(seam_gap), periodic_seam_tolerance=float(seam_tolerance))
                try:
                    solved = solve_poisson_3d(
                        points, shape, fields, solver=solver, periodic_axes=periodic,
                        seam_tolerance=seam_tolerance,
                    )
                    status, detail = "success", ""
                except MeshAdmissibilityError as error:
                    solved = [None] * len(fields)
                    status, detail = "mesh_rejected", str(error)
            for field, result in zip(fields, solved):
                row = {**base, "manufactured_solution": field.name, "status": status, "error": detail}
                if isinstance(result, Exception):
                    row.update(status="solve_failed", error=str(result))
                elif result is not None:
                    try:
                        errors = compare_to_exact_3d(points, shape, result.solution, field)
                    except MeshAdmissibilityError as error:
                        row.update(status="mesh_rejected", error=str(error))
                    else:
                        row.update(result.metrics(), **errors)
                        sections[field.name][method] = (points, result.solution)
                        np.savez_compressed(
                            output / f"{field.name}_{method}.npz", points=points,
                            solution=result.solution, exact=field.value(points),
                        )
                row["success"] = row["status"] == "success"
                rows.append(row)
            print(f"  {protocol} / {method}: {', '.join(r['status'] for r in rows[-len(fields):])}", flush=True)
        if plots:
            for field in fields:
                plot_sections(output / f"{field.name}_z_mid.png", sections[field.name],
                              methods, shape, z, field)
    write_json(case_dir / "case_summary.json", {
        "mesh_archive": archive, "section_z": z, "periodic_axes_zyx": periodic,
        "stiffness_assembly_reused_between_fields": True, "rows": rows,
    })
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/downstream/poisson_3d.yaml")
    parser.add_argument("--dataset", action="append")
    parser.add_argument("--values", nargs="+", type=float)
    parser.add_argument("--grids", nargs="+", type=grid_shape, metavar="NxMxK")
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--protocols", nargs="+", choices=PROTOCOLS)
    parser.add_argument("--solutions", nargs="+", choices=SOLUTIONS)
    parser.add_argument("--evaluation-root")
    parser.add_argument("--output-root")
    parser.add_argument("--solver", choices=("direct", "cg"))
    parser.add_argument("--plots", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Verify archived inputs without assembling or solving.")
    args = parser.parse_args(argv)
    config_path = resolve_project_path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    evaluation = resolve_project_path(args.evaluation_root or config["evaluation_root"])
    if evaluation.name != "3D":
        evaluation /= "3D"
    output = resolve_project_path(args.output_root or config["output_root"])
    methods = list(dict.fromkeys(map(canonical_method, args.methods or config["methods"])))
    protocols = args.protocols or config["protocols"]
    fields = [ManufacturedSolution3D(name) for name in (args.solutions or config["solutions"])]
    solver = args.solver or config["solver"]
    plots = config["plots"] if args.plots is None else args.plots
    started = time.perf_counter()
    for name in args.dataset or config["datasets"]:
        if Path(name).name != name or name in (".", ".."):
            parser.error("--dataset must be a dataset name")
        case = config["datasets"].get(name, {})
        shapes = args.grids or [grid_shape(value) for value in case.get("grids", ())]
        values = args.values or case.get("values", ())
        if not shapes or not values or not np.isfinite(values).all():
            parser.error(f"Specify finite --values and --grids for {name}")
        for value in values:
            for shape in shapes:
                if args.dry_run:
                    raw, _, _, _, archive = load_case(evaluation, methods, name, shape, value)
                    missing = ", ".join(method for method in methods if method not in raw)
                    size = "x".join(map(str, shape))
                    print(f"{name}, {value:g}, {size}: {archive}"
                          + (f" [unavailable: {missing}]" if missing else ""))
                    continue
                evaluate_case(name, value, shape, evaluation, output, methods, protocols, fields, solver, plots)
    if args.dry_run:
        return
    aggregate = output / "aggregate"
    aggregate.mkdir(parents=True, exist_ok=True)
    rows = [row for file in sorted(output.glob("*/*/*/case_summary.json"))
            for row in read_json(file)["rows"]]
    with (aggregate / "metrics_by_case.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    elapsed = time.perf_counter() - started
    write_json(aggregate / "run_manifest.json", {
        "config": config_path, "elapsed_seconds": elapsed, "evaluation_root": evaluation,
        "solver": solver, "datasets": args.dataset or list(config["datasets"]),
    })
    print(f"Downstream benchmark finished in {elapsed:.2f} s, output: {output}", flush=True)


if __name__ == "__main__":
    main()
