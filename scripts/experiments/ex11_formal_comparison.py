"""Assemble an ex11 e1 comparison from archived formal methods and one new mesh."""

from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np

from scripts.evaluate.evaluation_common import comparison_directory
from src.engine.training_comparison import completed_training_runs, ensure_training_comparison_in_dataset
from src.evaluation.analysis import load_quality, save_comparison, save_point_errors
from src.evaluation.artifacts import (
    clear_managed_files, digest, file_digest, manifest_valid, read_json, save_manifest,
    save_timing_tables, write_csv, write_json,
)
from src.evaluation.configuration import ROOT, build_parser, create_geometry, evaluation_options
from src.evaluation.method_order import ordered_methods
from src.utils.hmonet_runs import formal_hmonet_artifact
from src.utils.paths import portable_project_path, prepare_output_file

METHODS = tuple(ordered_methods(("TFI", "PDE_Winslow", "MeshONet", "PI-MeshONet", "ResMetaMesh", "HMONet")))
REFERENCE_DIRS = {
    "TFI": "TFI", "PDE_Winslow": "PDE", "MeshONet": "MeshONet/raw",
    "PI-MeshONet": "PI-MeshONet/raw", "ResMetaMesh": "ResMetaMesh/raw",
}
FORMAL_GROUP = "comparisons/CCAP/H_raw__M_raw"


def formal_case_root(dimension, dataset, shape, value):
    return ROOT / f"outputs/results/{dimension}D" / dataset / "x".join(map(str, shape)) / f"{float(value):g}"


def _archived_group(source):
    for name in ("TFI_PDE_M_PI_H_RM", "TFI_PDE_M_PI_H"):
        path = formal_hmonet_artifact(source, Path(FORMAL_GROUP) / name / "evaluation_result.json", "v1")
        record = read_json(path)
        if record:
            return path.parent, record
    return None, {}


def compare_training(run, history, dataset, dimension):
    """Use the formal three-model training comparison protocol with the e1 run."""
    selected = {"hmonet": Path(history)}
    checkpoint_root = ROOT / f"outputs/checkpoints/{dimension}D" / dataset
    training_root = ROOT / f"outputs/training/{dimension}D" / dataset
    results_root = ROOT / f"outputs/results/{dimension}D" / dataset
    ids = {"meshonet": set(), "pimeshonet": set()}
    for grid in sorted(results_root.glob("*x*")):
        for leaf in sorted(grid.iterdir()):
            _, record = _archived_group(leaf)
            for key, name in (("meshonet", "MeshONet"), ("pimeshonet", "PI-MeshONet")):
                checkpoint = record.get("checkpoints", {}).get(name)
                if checkpoint:
                    ids[key].add(Path(checkpoint.replace("\\", "/")).parent.name)
    for key, candidates in ids.items():
        checkpoints = completed_training_runs(checkpoint_root, key)
        logs = completed_training_runs(training_root, key)
        if not candidates:
            runs = {path.name for path, _ in (*logs, *checkpoints)}
            if len(runs) == 1:
                candidates = runs
        if len(candidates) == 1:
            selected[key] = next(
                (path for path, _ in (*logs, *checkpoints) if path.name in candidates),
                None,
            )
    result = ensure_training_comparison_in_dataset(
        run, dimension, selected_runs=selected, external=True, dataset_name=dataset,
    )
    if result["missing_models"]:
        write_json(Path(run) / "comparison_missing.json", result)
    else:
        (Path(run) / "comparison_missing.json").unlink(missing_ok=True)
    return result


def publish_joint_comparison(leaf, dataset, dimension, config, *, force=False):
    """Write a joint record without running any archived method."""
    leaf = Path(leaf)
    e1 = read_json(leaf / "results.json", {})
    shape = tuple(e1["grid_shape"])
    value = e1["value"]
    case = config["cases"][dataset]
    args = build_parser(dimension).parse_args([])
    options = evaluation_options(config, case, args)
    actual_options = read_json(leaf / "evaluation_parameters.json", {}).get("evaluation", {})
    for key in ("save_plots", "save_png", "save_pdf", "save_distribution_plots",
                "quality_plot_metrics", "exact_boundary_overlay", "volume_evaluation", "middle_sections"):
        if key in actual_options:
            options[key] = actual_options[key]
    for model in ("hmonet", "meshonet", "pimeshonet"):
        options[f"{model}_boundary_projection"] = "none"
    source = formal_case_root(dimension, dataset, shape, value)
    archived_directory, archived = _archived_group(source)
    if archived and (
        tuple(archived["grid_shape"]) != shape
        or digest(archived.get("parameters")) != digest(e1.get("parameters"))
    ):
        archived_directory, archived = None, {}

    target = comparison_directory(leaf, "CCAP", options, METHODS)
    missing, directories, timing, checkpoints = {}, {}, {}, {}
    boundary = []
    for method in METHODS:
        record = e1 if method == "HMONet" else archived
        directory = leaf / "HMONet/CCAP/raw" if method == "HMONet" else source / REFERENCE_DIRS[method]
        mesh = directory / "mesh.npy"
        quality = directory / "grid_quality" / "quality_data.npz"
        if not mesh.is_file() or not quality.is_file() or method not in record.get("metrics", {}):
            failure = read_json(directory / "adaptation_failure.json")
            missing[method] = {
                "reason": "archived adaptation failed" if failure else "no matching saved mesh and quality",
                "directory": portable_project_path(directory),
            }
            if failure:
                missing[method]["adaptation_failure"] = failure
            continue
        directories[method] = directory
        timing[method] = record.get("timings", {}).get(method, {})
        if method in record.get("checkpoints", {}):
            checkpoints[method] = record["checkpoints"][method]
        boundary.extend(item for item in record.get("boundary_errors", []) if item.get("method") == method)

    paths = {
        method: {
            "directory": portable_project_path(directory),
            "mesh_sha256": file_digest(directory / "mesh.npy"),
            "quality_sha256": file_digest(directory / "grid_quality/quality_data.npz"),
        }
        for method, directory in directories.items()
    }
    signature = digest({
        "source": paths, "missing": missing, "timing": timing, "checkpoints": checkpoints,
        "shape": shape, "parameters": e1["parameters"],
        "plots": [options[key] for key in ("save_plots", "save_png", "save_pdf", "quality_plot_metrics")],
    })
    if (
        not force and e1.get("comparison_directory") == str(target)
        and (target / "evaluation_result.json").is_file()
        and manifest_valid(target, signature)
    ):
        print(f"Reuse joint evaluation: {target}", flush=True)
        return
    meshes, qualities = {}, {}
    for method, directory in directories.items():
        points = np.load(directory / "mesh.npy", allow_pickle=False)
        if points.shape != (int(np.prod(shape)), dimension) or not np.isfinite(points).all():
            raise ValueError(f"Invalid comparison mesh for {method}: {directory}")
        meshes[method] = points
        qualities[method] = load_quality(directory / "grid_quality", points, shape, options)

    metadata = {
        "case": dataset, "grid_shape": shape, "value": value, "parameters": e1["parameters"],
        "nx": shape[0], "ny": shape[1], "method_order": list(meshes),
        "boundary_projection": {name: "none" for name in ("HMONet","MeshONet","PI-MeshONet","ResMetaMesh")},
        "quality_evaluation": e1["quality_evaluation"],
        "formal_comparison_source": portable_project_path(archived_directory) if archived_directory else None,
        "source_meshes": paths, "missing_methods": missing,
        "status": "incomplete" if missing else "complete",
    }
    if dimension == 3:
        metadata["nz"] = shape[2]
    if "HMONet" not in meshes:
        raise FileNotFoundError(f"No saved e1 mesh and quality at {leaf}")
    saved_geometry = read_json(source / "PDE/generation_metadata.json", {}).get("inputs", {}).get("geometry")
    if dimension == 3 and archived and saved_geometry:
        from src.data.geometry.parametric_geometry_3d import BoundarySurfaceSet3D

        geometry = BoundarySurfaceSet3D.from_dict(saved_geometry)
    else:
        geometry, _ = create_geometry(dimension, case, float(value))
    clear_managed_files(target)
    summary = save_comparison(
        target, meshes, qualities, shape, metadata, options, geometry,
        section_quality_dirs=directories if dimension == 3 else None,
    )
    raw = {method: meshes[method] for method in ("MeshONet", "PI-MeshONet", "ResMetaMesh", "HMONet") if method in meshes}
    save_point_errors(target, meshes, raw, shape, {**options, "save_plots": False})
    save_timing_tables(target, timing)
    write_json(target / "boundary_error_summary.json", boundary)
    write_csv(target / "boundary_error_summary.csv", boundary, [
        "method", "stage", "boundary_point_count", "boundary_max_error",
        "boundary_mean_error", "boundary_rms_error",
    ])
    raw_metrics = {
        method: record["raw_metrics"][method]
        for method in raw
        for record in (e1 if method == "HMONet" else archived,)
        if method in record.get("raw_metrics", {})
    }
    joint = {
        **e1, **metadata, "metrics": summary, "timings": timing, "checkpoints": checkpoints,
        "requested_methods": list(METHODS), "skipped_methods": [
            {"method": method, **info} for method, info in missing.items()
        ],
        "comparison_directory": str(target),
        "boundary_errors": boundary, "raw_metrics": raw_metrics,
    }
    if "PDE_Winslow" in meshes:
        shape_storage = (*shape[::-1], dimension)
        interior = (slice(1, -1),) * dimension
        pde = meshes["PDE_Winslow"].astype(float).reshape(shape_storage)[interior]
        joint["interior_mse_vs_pde"] = {
            method: float(np.mean((points.astype(float).reshape(shape_storage)[interior] - pde) ** 2))
            for method, points in meshes.items()
        }
    if dimension == 3:
        joint["middle_section_metrics"] = read_json(target / "surface_quality_summary.json", {})
    write_json(target / "evaluation_result.json", joint)
    shutil.copy2(
        target / "comparison_mesh_data.npz",
        prepare_output_file(leaf / "generated_meshes.npz", context="ex11 combined mesh bundle"),
    )
    np.savez_compressed(
        prepare_output_file(leaf / "generated_raw_model_meshes.npz", context="ex11 raw model mesh bundle"),
        **raw,
    )
    save_timing_tables(leaf, timing)
    for filename in ("boundary_error_summary.json", "boundary_error_summary.csv"):
        shutil.copy2(target / filename, leaf / filename)
    write_json(leaf / "evaluation_timing.json", {
        "evaluation_seconds": joint.get("evaluation_seconds"), "methods": timing,
    })
    write_json(leaf / "evaluation_summary.json", [joint])
    write_json(leaf / "results.json", joint)
    save_manifest(target, signature)
    print(f"Joint evaluation ({len(meshes)}/6): {target}", flush=True)
