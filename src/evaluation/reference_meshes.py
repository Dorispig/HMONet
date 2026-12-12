"""Read compatible archived reference coordinates without modifying the archive."""

from pathlib import Path

import numpy as np

from .artifacts import array_digest, digest, file_digest, read_json
from .generation import generation_inputs, generation_inputs_match
from src.utils.hmonet_runs import formal_hmonet_artifact
from src.utils.quality_selection import quality_settings


def _matches_case(record, name, shape, parameters):
    return (
        record.get("case") == name
        and record.get("grid_shape") == list(shape)
        and digest(record.get("parameters")) == digest(parameters)
    )


def _same_boundary(saved, requested, geometry):
    """Allow roundoff in unchanged PDE cap splines across solver platforms."""
    if digest(saved) == digest(requested):
        return True
    if not isinstance(saved, dict) or not isinstance(requested, dict):
        return False
    if saved.get("type") != "boundary_surface_set_3d" or saved.keys() != requested.keys():
        return False
    if any(digest(saved[key]) != digest(requested[key]) for key in saved if key != "surfaces"):
        return False
    previous_faces = saved.get("surfaces", {})
    current_faces = requested.get("surfaces", {})
    if previous_faces.keys() != current_faces.keys():
        return False
    from src.data.geometry.pde_surface_3d import PdeCapSurface3D

    ignored = {"coefficients_zlib_f64", "solver_info"}
    for face, previous in previous_faces.items():
        current = current_faces[face]
        if digest(previous) == digest(current):
            continue
        if previous.get("type") != "planar_pde_cap_3d" or digest({
            key: value for key, value in previous.items() if key not in ignored
        }) != digest({
            key: value for key, value in current.items() if key not in ignored
        }):
            return False
        try:
            coefficients = PdeCapSurface3D.from_dict(previous).coefficients
        except (KeyError, TypeError, ValueError):
            return False
        if not np.allclose(coefficients, getattr(geometry, face).coefficients, rtol=0, atol=1e-8):
            return False
    return True


def read_reference_mesh(source, method, name, shape, geometry, parameters, exact, ids, options):
    """Reuse signed meshes or legacy formal meshes with verified case metadata."""
    directory = Path(source) / ("PDE" if method == "PDE_Winslow" else "TFI")
    mesh = directory / "mesh.npy"
    if not mesh.is_file():
        return None
    source = Path(source)
    result = read_json(source / "results.json", {})
    saved_parameters = read_json(source / "evaluation_parameters.json", {})
    if not _matches_case(result, name, shape, parameters):
        result = read_json(formal_hmonet_artifact(source, "results.json"), {})
        if not _matches_case(result, name, shape, parameters):
            return None
    timing = result.get("timings", {}).get(method)
    sidecar = directory / "generation_metadata.json"
    if sidecar.is_file():
        saved = read_json(sidecar, {})
        requested = generation_inputs(method, geometry, shape, None, options, None, None, None)
        inputs = saved.get("inputs")
        if not isinstance(inputs, dict):
            return None
        if not generation_inputs_match(
            {key: value for key, value in inputs.items() if key != "geometry"},
            {key: value for key, value in requested.items() if key != "geometry"},
            analysis_only=True,
        ) or not _same_boundary(inputs.get("geometry"), requested["geometry"], geometry):
            return None
        if saved.get("file_sha256") != file_digest(mesh):
            return None
        timing = saved.get("timing") or timing
    else:
        # Older formal outputs predate signed per-method mesh files but retain
        # the case protocol, method metadata and a separately saved mesh bundle.
        info = read_json(directory / "mesh_metadata.json", {})
        if info.get("method") != method or info.get("grid_shape") != list(shape):
            return None
        if method == "PDE_Winslow":
            settings = result.get("evaluation_identity", {}).get("evaluation") or saved_parameters.get("evaluation", {})
            keys = ("winslow_max_iter", "winslow_tolerance", "require_pde_convergence")
            if any(settings.get(key) != options[key] for key in keys):
                return None

    if not isinstance(timing, dict) or timing.get("total_seconds") is None:
        return None
    if method == "PDE_Winslow" and options["require_pde_convergence"]:
        if not (timing.get("pde") or {}).get("converged", False):
            return None
    try:
        points = np.load(mesh, allow_pickle=False)
        if (
            points.shape != (int(np.prod(shape)), len(shape))
            or not np.isfinite(points).all()
            or not np.allclose(points[ids], exact, rtol=0, atol=1e-7)
        ):
            return None
        if not sidecar.is_file():
            bundle = formal_hmonet_artifact(source, "generated_meshes.npz")
            if bundle.is_file():
                with np.load(bundle, allow_pickle=False) as data:
                    if method not in data or not np.array_equal(data[method], points):
                        return None
            else:
                # Some legacy downloads retain only the per-method mesh pair.
                with np.load(directory / "mesh_data.npz", allow_pickle=False) as data:
                    if "vertices" not in data or not np.array_equal(data["vertices"], points):
                        return None
    except (OSError, TypeError, ValueError):
        return None
    mesh_digest = array_digest(points)
    quality = directory / "grid_quality"
    requested_quality = quality_settings(options, len(shape))["metrics"]
    quality_summary = read_json(quality / "quality_summary.json")
    if (
        result.get("evaluation_identity", {}).get("quality_revision") != "endpoint-contact-v2"
        or result.get("quality_evaluation", {}).get("metrics") != requested_quality
        or not isinstance(quality_summary, dict)
        or not (quality / "quality_data.npz").is_file()
    ):
        quality = None
    print(f"  reuse formal reference {method}: {mesh}", flush=True)
    return (
        points,
        dict(timing, cache_hit=True, reference_mesh_source=str(mesh), reference_coordinates_sha256=mesh_digest),
        digest({"reference_method": method, "mesh": mesh_digest}),
        quality,
    )
