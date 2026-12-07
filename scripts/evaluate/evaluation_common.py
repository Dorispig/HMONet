"""Orchestrate selected-method evaluation without sharing model result labels."""

from pathlib import Path
import shutil
import time

import numpy as np

from src.data.mesh.sampling import boundary_indices, logical_grid, sample_boundary
from src.evaluation.artifacts import (
    array_digest,
    file_digest,
    digest,
    read_json,
    write_json,
    write_csv,
    manifest_valid,
    save_manifest,
    clear_managed_files,
    boundary_error,
    save_boundary_errors,
    save_timing_tables,
)
from src.evaluation.configuration import jobs, evaluation_options, resolve_path
from src.evaluation.generation import (
    generate,
    implementation_version,
    solve_pde,
    execute_prediction_batches,
)
from src.evaluation.inference import find_checkpoint, postprocess
from src.evaluation.analysis import (
    save_method,
    load_quality,
    save_comparison,
    save_point_errors,
)
from src.evaluation.local_views import run_local_views
from src.evaluation.resmetamesh import ResMetaMeshAdaptationError
from src.evaluation.retention import compact_evaluation_directory
from src.evaluation.reference_meshes import read_reference_mesh
from src.models.mapping_modes import mapping_mode_path_name
from src.utils.quality_selection import quality_settings
from src.utils.paths import (
    ensure_output_directory,
    prepare_output_file,
    resolve_project_path,
)


EVALUATION_FINGERPRINT_SCHEMA_VERSION = 1
_CHECKPOINT_DIGEST_CACHE = {}
_FINGERPRINT_OPTION_EXCLUSIONS = {
    # Device selection changes execution placement, not numerical evaluation
    # semantics.  Keep it in evaluation_parameters.json for provenance but do
    # not invalidate an otherwise identical cached result.
    "device",
    "output_root",
    "output_layout",
    "reference_results_root",
    "require_reference_results",
    "hmonet_run_tag",
    "shared_formal_methods",
    "save_plots",
    "save_png",
    "save_pdf",
    "save_distribution_plots",
    "compact_outputs",
    "reuse_generated_results",
    "reuse_analysis_results",
    "force_regenerate",
    "force_reanalyze",
    "analysis_only",
    "zoom_views",
    "local",
    "xlim",
    "ylim",
    "zlim",
    "metric",
    "center_on",
    "cell_padding",
    "zoom_mode",
    "slice",
    "checkpoint",
    "hmonet_checkpoint",
    "qghmonet_checkpoint",
    "meshonet_checkpoint",
    "pimeshonet_checkpoint",
    "resmetamesh_checkpoint",
}


def _evaluation_root(output_root, dimension, name, shape, tag, output_layout="standard"):
    """Return the one visible result root for an evaluation job."""
    output = resolve_path(output_root)
    if output_layout == "case_root":
        return output / "x".join(map(str, shape)) / tag
    if output.name != f"{dimension}D":
        output /= f"{dimension}D"
    return output / name / "x".join(map(str, shape)) / tag


def _job_root(dimension, name, shape, value, options, *, shared=False):
    layout = options.get("output_layout", "standard")
    root = _evaluation_root(options["output_root"], dimension, name, shape, value, layout)
    run_tag = options.get("hmonet_run_tag")
    if not shared and run_tag and layout == "standard" and "HMONet" in options["methods"]:
        return root / run_tag
    return root


def _shared_network_result(root, method, mapping, shape, parameters, options, checkpoint):
    """Read a matching published comparison input without changing its files."""
    mode = "none" if method == "ResMetaMesh" else options[f"{method.lower().replace('-', '')}_boundary_projection"]
    raw_dir = method_directory(root, method, mapping, "raw")
    directory = method_directory(root, method, mapping, mode)
    mesh_path = directory / "mesh.npy"
    quality_dir = directory / "grid_quality"
    if not mesh_path.is_file() or not (quality_dir / "quality_data.npz").is_file():
        return None
    archives = [
        root / "results.json",
        root / "v1/results.json",
        raw_dir / "evaluation_result.json",
        *root.glob("comparisons/v1/**/evaluation_result.json"),
        *root.glob("v1/comparisons/**/evaluation_result.json"),
        *root.glob("comparisons/**/evaluation_result.json"),
    ]
    expected_checkpoint = _checkpoint_digest(checkpoint)
    for path in archives:
        record = read_json(path, {})
        identity = record.get("evaluation_identity", {})
        if (
            record.get("grid_shape") != list(shape)
            or digest(record.get("parameters")) != digest(parameters)
            or identity.get("checkpoint_sha256", {}).get(method) != expected_checkpoint
            or record.get("boundary_projection", {}).get(method, "none") != mode
            or method not in record.get("timings", {})
        ):
            continue
        if mode == "inverse_distance" and identity.get("evaluation", {}).get("inverse_distance_power") != options["inverse_distance_power"]:
            continue
        points = np.load(mesh_path, allow_pickle=False)
        raw = points if mode == "none" else np.load(raw_dir / "mesh.npy", allow_pickle=False)
        if any(mesh.shape != (int(np.prod(shape)), len(shape)) or not np.isfinite(mesh).all() for mesh in (points, raw)):
            raise ValueError(f"Invalid shared evaluation mesh: {directory}")
        return points, raw, dict(record["timings"][method], cache_hit=True), directory
    return None


def _write_evaluation_parameters_placeholder(root, *, dimension, name, shape, tag, options):
    """Create a real, readable evaluation artifact before batched inference."""
    root = ensure_output_directory(root, context="Evaluation staging root")
    if (root / "results.json").is_file() and (root / "evaluation_parameters.json").is_file():
        return root
    write_json(
        root / "evaluation_parameters.json",
        {
            "dimension": int(dimension),
            "case": name,
            "grid_shape": list(shape),
            "parameter": tag,
            "evaluation_started_unix_seconds": time.time(),
            "evaluation": options,
        },
    )
    return root


def _checkpoint_digest(path):
    """Hash a checkpoint once per path/size/mtime combination."""
    path = resolve_project_path(path)
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _CHECKPOINT_DIGEST_CACHE:
        _CHECKPOINT_DIGEST_CACHE[key] = file_digest(path)
    return _CHECKPOINT_DIGEST_CACHE[key]


def _fingerprint_options(options):
    return {
        key: value
        for key, value in options.items()
        if key not in _FINGERPRINT_OPTION_EXCLUSIONS
    }


def _identity_without_device(value):
    """Remove execution-device fields for legacy result compatibility."""
    if isinstance(value, dict):
        return {
            key: _identity_without_device(item)
            for key, item in value.items()
            if key != "device"
        }
    if isinstance(value, list):
        return [_identity_without_device(item) for item in value]
    return value


def evaluation_identity(
    name,
    case,
    tag,
    shape,
    parameters,
    options,
    mapping,
    checkpoints,
    skipped,
):
    """Describe every numerical input needed to reuse a compact summary."""
    return {
        "schema_version": EVALUATION_FINGERPRINT_SCHEMA_VERSION,
        "case": name,
        "split": case.get("split"),
        "parameter": case.get("parameter"),
        "value": parameters.get(case.get("parameter"), tag),
        "parameters": parameters,
        "grid_shape": list(shape),
        "requested_methods": list(options["methods"]),
        "skipped_methods": skipped,
        "hmonet_mapping_mode": mapping,
        "checkpoint_sha256": {
            method: _checkpoint_digest(path) for method, path in checkpoints.items()
        },
        "quality_revision": "endpoint-contact-v2",
        "evaluation": _fingerprint_options(options),
    }


def evaluation_identity_from_record(record, options):
    """Build the same identity for a pre-compaction legacy result."""
    checkpoint_sha256 = {}
    for method, path in (record.get("checkpoints") or {}).items():
        timing = (record.get("timings") or {}).get(method, {})
        checksum = timing.get("checkpoint_sha256")
        if checksum:
            checkpoint_sha256[method] = checksum
            continue
        try:
            checkpoint_sha256[method] = _checkpoint_digest(path)
        except (OSError, TypeError):
            checkpoint_sha256[method] = str(path)
    return {
        "schema_version": EVALUATION_FINGERPRINT_SCHEMA_VERSION,
        "case": record.get("case"),
        "split": record.get("split"),
        "parameter": record.get("parameter"),
        "value": record.get("value"),
        "parameters": record.get("parameters"),
        "grid_shape": record.get("grid_shape"),
        "requested_methods": record.get("requested_methods"),
        "skipped_methods": record.get("skipped_methods", []),
        "hmonet_mapping_mode": record.get(
            "hmonet_mapping_mode", "rational_affine"
        ),
        "checkpoint_sha256": checkpoint_sha256,
        "quality_revision": "endpoint-contact-v2",
        "evaluation": _fingerprint_options(options),
    }


def _reusable_compact_record(root, current_identity, options, *, announce=True):
    """Return a matching top-level summary without requiring deleted caches."""
    if (
        not options.get("compact_outputs", False)
        or not options.get("reuse_generated_results", True)
        or not options.get("reuse_analysis_results", True)
        or options.get("force_regenerate")
        or options.get("force_reanalyze")
        or options.get("generation_only")
    ):
        return None
    record = read_json(Path(root) / "results.json")
    if not record:
        return None
    exact_match = record.get("evaluation_fingerprint") == digest(current_identity)
    legacy_device_only_match = (
        not exact_match
        and isinstance(record.get("evaluation_identity"), dict)
        and _identity_without_device(record["evaluation_identity"])
        == _identity_without_device(current_identity)
    )
    if not exact_match and not legacy_device_only_match:
        return None
    if announce:
        suffix = " (legacy device-compatible)" if legacy_device_only_match else ""
        print(f"  reuse compact evaluation summary {root}{suffix}", flush=True)
    return record


def _resolve_checkpoints(name, case, mapping, options, dimension):
    checkpoints = {}
    skipped = []
    selected = list(options["methods"])
    model_methods = {
        "HMONet",
        "MeshONet",
        "PI-MeshONet",
        "QG-HMONet",
        "ResMetaMesh",
    }
    for method in selected:
        if method not in model_methods:
            continue
        path = find_checkpoint(
            dimension,
            name,
            method,
            selected_mapping(method, mapping, options),
            options,
            case.get("split"),
        )
        if path is None:
            if not options["skip_missing_checkpoints"]:
                raise FileNotFoundError(
                    f"No matching {method}/{mapping} checkpoint for {name}"
                )
            skipped.append(
                {"method": method, "reason": "matching checkpoint not found"}
            )
        else:
            checkpoints[method] = path
    selected = [m for m in selected if not any(s["method"] == m for s in skipped)]
    if not selected:
        raise RuntimeError("None of the requested methods is available")
    return checkpoints, skipped, selected


def selected_mapping(method, mapping, options):
    """Return the hard-boundary mode shared by the HMONet variants."""
    return mapping


def method_path_name(method):
    """Use concise, unambiguous method names in evaluation directories."""
    return {"PDE_Winslow": "PDE"}.get(method, method)


def projection_path_name(projection):
    """Return the reader-facing artifact folder for boundary handling.

    ``none`` means that no boundary operation is applied.  It is therefore
    exactly the network's raw output, not a second result variant.  Persist it
    only under ``raw`` so a no-op postprocessing pass cannot create an
    identical ``none`` directory beside the original mesh.
    """
    return {
        "none": "raw",
        "inverse_distance": "idw",
        "idw": "idw",
    }.get(projection, projection)


def mapping_combinations(options):
    """Expand requested hard-constraint variants without mixing checkpoint types."""

    def variants(key, method):
        value = options[key]
        if value == "both":
            return (
                ("rational_affine", "coons_residual")
                if method in options["methods"]
                else ("rational_affine",)
            )
        return (value,)

    return [
        (h, {**options, "hmonet_mapping_mode": h})
        for h in variants("hmonet_mapping_mode", "HMONet")
    ]


def method_directory(root, method, mapping, projection=None, *, run_tag=None):
    """Keep weights' internal mapping and external boundary processing separate."""
    path = root / method_path_name(method)
    if method.startswith("HMONet") or method == "QG-HMONet":
        path = root / "HMONet"
        if run_tag is not None and method.startswith("HMONet"):
            path /= run_tag
        path /= mapping_mode_path_name(mapping)
    if projection is not None:
        path /= projection_path_name(projection)
    if method == "HMONet_PDE_refined":
        path /= "pde_refined"
    return path


def _job_method_directory(root, case_root, method, mapping, projection=None):
    if root != case_root and method.startswith("HMONet"):
        return method_directory(case_root, method, mapping, projection, run_tag=root.name)
    return method_directory(root, method, mapping, projection)


def save_generation_with_mesh(dimension, options):
    """Final 3-D outputs carry reuse information beside the published mesh."""
    return (
        (dimension == 3 or (options.get("hmonet_run_tag") and "HMONet" in options["methods"]))
        and options.get("output_layout", "standard") == "standard"
        and not options.get("compact_outputs", False)
    )


def comparison_directory(root, mapping, options, names, *, run_tag=None):
    """Return one flat comparison path for the selected method combination.

    The innermost directory already records every compared method. Therefore
    default PI-MeshONet postprocessing does not need another directory level.
    Non-default PI postprocessing is appended to the existing projection
    directory so distinct configurations still cannot overwrite each other.
    """
    if list(names) == ["ResMetaMesh"]:
        return method_directory(root, "ResMetaMesh", mapping, "raw")
    tags = {"inverse_distance": "idw", "direct": "direct", "none": "raw"}
    parent = root / "comparisons"
    if run_tag is not None:
        parent /= run_tag
    pimeshonet_projection = tags[options["pimeshonet_boundary_projection"]]
    if "HMONet" in names:
        parent /= mapping_mode_path_name(mapping)
        projection_group = (
            f"H_{tags[options['hmonet_boundary_projection']]}"
            f"__M_{tags[options['meshonet_boundary_projection']]}"
        )
        if "PI-MeshONet" in names and pimeshonet_projection != "raw":
            projection_group += f"__PI_{pimeshonet_projection}"
        parent /= projection_group
    elif "MeshONet" in names:
        projection_group = f"M_{tags[options['meshonet_boundary_projection']]}"
        if "PI-MeshONet" in names and pimeshonet_projection != "raw":
            projection_group += f"__PI_{pimeshonet_projection}"
        parent /= projection_group
    elif "PI-MeshONet" in names:
        parent /= f"PI_{pimeshonet_projection}"
    slugs = {
        "TFI": "TFI",
        "PDE_Winslow": "PDE",
        "MeshONet": "M",
        "PI-MeshONet": "PI",
        "HMONet": "H",
        "QG-HMONet": "QG",
        "ResMetaMesh": "RM",
        "HMONet_PDE_refined": "H_PDE",
    }
    return parent / "_".join(slugs[name] for name in names)


def analyze_method(
    directory,
    method,
    points,
    shape,
    signature,
    exact,
    options,
    raw=False,
    clone_from=None,
    exact_boundary_geometry=None,
):
    """Reuse complete analysis; repair missing files without repeating inference."""
    plot_settings = {
        key: options[key]
        for key in (
            "save_plots",
            "save_png",
            "save_pdf",
            "save_distribution_plots",
            "quality_plot_metrics",
        )
    }
    if exact_boundary_geometry is not None:
        plot_settings["exact_boundary_overlay"] = options.get("exact_boundary_overlay", True)
    signature = digest(
        {
            "generation": signature,
            "quality_revision": "endpoint-contact-v2",
            "plots": plot_settings,
            "quality": quality_settings(options, len(shape)),
            "stage": "raw" if raw else "postprocessed",
        }
    )
    reusable = (
        options["reuse_analysis_results"]
        and not options["force_reanalyze"]
        and manifest_valid(directory, signature)
    )
    if reusable:
        print(
            f"  reuse analysis {method} ({'raw' if raw else 'processed'})", flush=True
        )
        return load_quality(directory / "grid_quality", points, shape, options)
    if clone_from is not None and Path(clone_from).resolve() != Path(directory).resolve():
        print(f"  clone identical analysis {method} (raw -> processed)", flush=True)
        clear_managed_files(directory)
        ensure_output_directory(directory, context="Evaluation analysis directory")
        shutil.copytree(clone_from, directory, dirs_exist_ok=True)
        raw_metadata = Path(directory) / "raw_output_metadata.json"
        if raw_metadata.is_file():
            raw_metadata.unlink()
        save_boundary_errors(
            directory,
            points,
            exact,
            boundary_indices(shape),
            method,
            "postprocessed",
            {
                **options,
                "save_plots": options["save_plots"]
                and bool(
                    quality_settings(options, len(shape))["plot_metrics"]
                    or quality_settings(options, len(shape))["surface_plot_metrics"]
                ),
            },
        )
        write_json(
            Path(directory) / "mesh_metadata.json",
            {
                "method": method,
                "grid_shape": shape,
                "stage": "postprocessed",
                "signature": signature,
                "analysis_cloned_from": "raw",
            },
        )
        save_manifest(directory, signature)
        return load_quality(Path(directory) / "grid_quality", points, shape, options)
    print(f"  analyze {method} ({'raw' if raw else 'processed'})", flush=True)
    clear_managed_files(directory)
    quality = save_method(
        directory, method, points, shape, options, exact_boundary_geometry=exact_boundary_geometry,
    )
    if method in ("HMONet", "QG-HMONet", "MeshONet", "PI-MeshONet", "ResMetaMesh"):
        save_boundary_errors(
            directory,
            points,
            exact,
            boundary_indices(shape),
            method,
            "raw" if raw else "postprocessed",
            {
                **options,
                "save_plots": options["save_plots"]
                and bool(
                    quality_settings(options, len(shape))["plot_metrics"]
                    or quality_settings(options, len(shape))["surface_plot_metrics"]
                ),
            },
        )
    write_json(
        directory / "mesh_metadata.json",
        {
            "method": method,
            "grid_shape": shape,
            "stage": "raw" if raw else "postprocessed",
            "signature": signature,
        },
    )
    if raw:
        write_json(
            directory / "raw_output_metadata.json",
            {
                "method": method,
                "boundary_projection": "none",
                "comparison_eligible": True,
                "inference_reused_for_projected_output": True,
                "grid_shape": shape,
                "signature": signature,
            },
        )
    save_manifest(directory, signature)
    return quality


def evaluate_object(
    name,
    case,
    tag,
    shape,
    geometry,
    parameters,
    options,
    args,
    mapping,
    version,
    models,
):
    started = time.perf_counter()
    dimension = len(shape)
    root = _job_root(dimension, name, shape, tag, options)
    shared_root = _job_root(dimension, name, shape, tag, options, shared=True)
    tagged = root != shared_root
    shared_only = tagged and options.get("shared_formal_methods", False)
    source_root = None
    if options.get("reference_results_root"):
        source_root = _evaluation_root(options["reference_results_root"], dimension, name, shape, tag)
        if source_root.resolve() == root.resolve():
            raise ValueError("The reference case and output case must use separate directories.")
    if source_root is None and (tagged or options.get("shared_formal_methods")):
        source_root = shared_root if tagged else _evaluation_root(
            "outputs/results", dimension, name, shape, tag,
        )
        if source_root.resolve() == root.resolve():
            source_root = None
    exact = sample_boundary(geometry, shape)
    ids = boundary_indices(shape)
    checkpoints, skipped, selected = _resolve_checkpoints(
        name, case, mapping, options, dimension
    )
    standalone_resmetamesh = selected == ["ResMetaMesh"]
    # Case-root GPU workers still publish a private root summary for promotion.
    raw_only = standalone_resmetamesh and options.get("output_layout") != "case_root"
    if not raw_only:
        _write_evaluation_parameters_placeholder(
            root, dimension=dimension, name=name, shape=shape, tag=tag, options=options,
        )
    for item in skipped:
        print(
            f"  skip {item['method']}: no matching checkpoint for {name}/{mapping}",
            flush=True,
        )
    identity = evaluation_identity(
        name,
        case,
        tag,
        shape,
        parameters,
        options,
        mapping,
        checkpoints,
        skipped,
    )
    evaluation_fingerprint = digest(identity)
    reused_record = None if standalone_resmetamesh else _reusable_compact_record(
        root, identity, options
    )
    if reused_record is not None:
        return reused_record
    keep_generation_with_mesh = save_generation_with_mesh(dimension, options)
    meshes, raw_meshes, timings, signatures, directories = {}, {}, {}, {}, {}
    generation_sources = {}
    identical_raw_analyses = {}
    reference_quality = {}
    error_records = []
    for method in selected:
        method_root = root if method == "HMONet" else shared_root
        generation_options = options
        if shared_only and method != "HMONet":
            generation_options = {**options, "force_regenerate": False, "force_reanalyze": False}
        cache = method_root / ".cache" / method_path_name(method)
        method_mapping = selected_mapping(method, mapping, options)
        network = method in ("HMONet", "QG-HMONet", "MeshONet", "PI-MeshONet", "ResMetaMesh")
        published = _job_method_directory(
            method_root, shared_root, method, method_mapping, "raw" if network else None,
        )
        if shared_only and network and method != "HMONet":
            archived = _shared_network_result(shared_root, method, method_mapping, shape, parameters, options, checkpoints[method])
            if archived is not None:
                points, raw, timing, directory = archived
                meshes[method], raw_meshes[method], timings[method] = points, raw, timing
                directories[method] = directory
                signatures[method] = digest({"raw": array_digest(raw), "mesh": array_digest(points)})
                reference_quality[method] = directory / "grid_quality"
                for stage, mesh in (("raw", raw), ("postprocessed", points)):
                    if stage == "postprocessed" and mesh is raw:
                        continue
                    summary, _ = boundary_error(mesh, exact, ids)
                    error_records.append(dict(method=method, stage=stage, **summary))
                print(f"  reuse shared {method}: {directory}", flush=True)
                continue
            failure = read_json(published / "adaptation_failure.json", {})
            if method == "ResMetaMesh" and failure:
                skipped.append({"method": method, "reason": "archived adaptation failed", "failure": failure})
                continue
            if (published / "mesh.npy").is_file():
                raise ValueError(f"Shared {method} result is missing the requested projection or matching checkpoint: {published}")
        if method in ("HMONet", "QG-HMONet"):
            cache /= mapping_mode_path_name(method_mapping)
        reference = None
        if source_root is not None and method in {"TFI", "PDE_Winslow"}:
            reference = read_reference_mesh(
                source_root, method, name, shape, geometry, parameters, exact, ids, options,
            )
            if reference is None:
                message = f"formal reference missing or incompatible for {method}: {source_root}"
                if options.get("require_reference_results") or (shared_only and (published / "mesh.npy").is_file()):
                    raise FileNotFoundError(message)
                print(f"  {message}", flush=True)
        if reference is not None:
            points, timing, source_signature, quality_directory = reference
            if quality_directory is not None:
                reference_quality[method] = quality_directory
            elif shared_only:
                # A compatible shared mesh can still lack the requested quality fields.
                # Any newly requested analysis belongs to the tagged run.
                method_root = root
        else:
            points, timing, source_signature = generate(
                cache,
                method,
                geometry,
                shape,
                selected_mapping(method, mapping, options),
                generation_options,
                checkpoints.get(method),
                args.train_config,
                version,
                models,
                published_directory=(
                    published
                    if keep_generation_with_mesh or method == "ResMetaMesh" or options["analysis_only"]
                    else None
                ),
            )
        if method == "ResMetaMesh" and not options["analysis_only"]:
            (published / "adaptation_failure.json").unlink(missing_ok=True)
        if reference is None and (keep_generation_with_mesh or method == "ResMetaMesh"):
            generation_sources[published] = (cache, source_signature)
        if network:
            raw_meshes[method] = points.copy()
            raw_summary, _ = boundary_error(points, exact, ids)
            error_records.append(dict(method=method, stage="raw", **raw_summary))
            raw_directory = _job_method_directory(
                method_root, shared_root, method, method_mapping, "raw",
            )
            if options["generation_only"]:
                ensure_output_directory(raw_directory, context="Evaluation method directory")
                np.save(
                    prepare_output_file(
                        raw_directory / "mesh.npy", context="Evaluation mesh artifact"
                    ),
                    points,
                )
                save_boundary_errors(
                    raw_directory,
                    points,
                    exact,
                    ids,
                    method,
                    "raw",
                    {**options, "save_plots": False},
                )
            else:
                analyze_method(
                    raw_directory,
                    method,
                    points,
                    shape,
                    source_signature,
                    exact,
                    options,
                    raw=True,
                    exact_boundary_geometry=geometry if method == "ResMetaMesh" else None,
                )
            mode = (
                "none" if method == "ResMetaMesh"
                else options[f"{method.lower().replace('-', '')}_boundary_projection"]
            )
            if mode == "none":
                # No correction or copy is performed; report zero postprocessing
                # time instead of timing an otherwise unnecessary array copy.
                timing["boundary_projection_seconds"] = 0.0
                identical_raw_analyses[method] = raw_directory
            else:
                projection_started = time.perf_counter()
                points = postprocess(
                    points, exact, ids, mode, options["inverse_distance_power"]
                )
                timing["boundary_projection_seconds"] = (
                    time.perf_counter() - projection_started
                )
            timing["total_model_seconds"] = (
                timing.get("network_inference_seconds", timing.get("total_seconds"))
                + timing["boundary_projection_seconds"]
            )
            # ``none`` is represented by the raw artifact itself.  Do not
            # record or analyze an artificial second, identical stage.
            if mode != "none":
                post_summary, _ = boundary_error(points, exact, ids)
                error_records.append(
                    dict(method=method, stage="postprocessed", **post_summary)
                )
            signatures[method] = digest(
                {
                    "raw": source_signature,
                    "projection": mode,
                    "power": options["inverse_distance_power"],
                }
            )
            directories[method] = _job_method_directory(
                method_root, shared_root, method, method_mapping, mode,
            )
        else:
            signatures[method] = source_signature
            directories[method] = method_directory(method_root, method, mapping)
        meshes[method] = points
        timings[method] = timing
        network_seconds = timing.get(
            "network_inference_seconds", timing.get("total_seconds")
        )
        print(
            f"  {method}: generation={network_seconds:.6f}s, "
            f"postprocess={timing.get('boundary_projection_seconds', 0):.6f}s, "
            f"reused={timing['cache_hit']}",
            flush=True,
        )
    if options["hmonet_pde_iterations"] and "HMONet" in meshes:
        method = "HMONet_PDE_refined"
        refined_options = {
            **options,
            "winslow_max_iter": options["hmonet_pde_iterations"],
            "require_pde_convergence": False,
        }
        refine_sig = digest(
            {
                "initial": signatures["HMONet"],
                "iterations": options["hmonet_pde_iterations"],
                "tolerance": options["winslow_tolerance"],
            }
        )
        cache = root / ".cache/HMONet" / mapping_mode_path_name(mapping) / "refinement"
        meta = read_json(cache / "metadata.json", {})
        directories[method] = _job_method_directory(
            root, shared_root, method, mapping, options["hmonet_boundary_projection"],
        )
        saved_mesh = cache / "mesh.npy"
        if keep_generation_with_mesh and not saved_mesh.is_file():
            saved_mesh = directories[method] / "mesh.npy"
            meta = read_json(directories[method] / "refinement_metadata.json", {})
        if (
            not options["force_regenerate"]
            and options["reuse_generated_results"]
            and meta.get("signature") == refine_sig
            and saved_mesh.is_file()
            and meta.get("file_sha256") == file_digest(saved_mesh)
        ):
            meshes[method] = np.load(saved_mesh)
            timings[method] = {**meta["timing"], "cache_hit": True}
        else:
            if options["analysis_only"]:
                raise RuntimeError(
                    "analysis-only requires matching HMONet PDE refinement cache"
                )
            start = time.perf_counter()
            meshes[method], info = solve_pde(
                geometry,
                shape,
                refined_options,
                meshes["HMONet"],
                options["hmonet_pde_iterations"],
            )
            timings[method] = {
                "total_seconds": time.perf_counter() - start,
                "pde": info,
                "cache_hit": False,
            }
            ensure_output_directory(cache, context="Evaluation cache directory")
            np.save(
                prepare_output_file(cache / "mesh.npy", context="Evaluation cache artifact"),
                meshes[method],
            )
            write_json(
                cache / "metadata.json",
                {
                    "signature": refine_sig,
                    "timing": timings[method],
                    "file_sha256": file_digest(cache / "mesh.npy"),
                },
            )
        signatures[method] = digest(
            {"input": refine_sig, "mesh": array_digest(meshes[method])}
        )
    metadata = {
        "case": name,
        "split": case.get("split"),
        "parameter": case.get("parameter"),
        "value": parameters.get(case.get("parameter"), tag),
        "parameters": parameters,
        "grid_shape": shape,
        "nx": shape[0],
        "ny": shape[1],
        "quality_evaluation": quality_settings(options, dimension),
        "method_order": list(meshes),
        "requested_methods": options["methods"],
        "skipped_methods": skipped,
        "hmonet_mapping_mode": mapping,
        "boundary_projection": {
            "HMONet": options["hmonet_boundary_projection"],
            "QG-HMONet": options["qghmonet_boundary_projection"],
            "MeshONet": options["meshonet_boundary_projection"],
            "PI-MeshONet": options["pimeshonet_boundary_projection"],
        },
        "checkpoints": {m: str(p) for m, p in checkpoints.items()},
    }
    if tagged:
        metadata["hmonet_run_tag"] = options["hmonet_run_tag"]
    if dimension == 3:
        metadata["nz"] = shape[2]
    comparison = comparison_directory(
        shared_root, mapping, options, list(meshes), run_tag=root.name if tagged else None,
    )
    # Keep the recorded artifact directory valid even when plots are disabled;
    # compact JSON/CSV summaries and manifests still belong to this group.
    if not options["generation_only"]:
        ensure_output_directory(comparison, context="Evaluation comparison directory")
    if options["generation_only"]:
        for method, points in meshes.items():
            if shared_only and method in reference_quality:
                continue
            ensure_output_directory(
                directories[method], context="Evaluation method directory"
            )
            np.save(
                prepare_output_file(
                    directories[method] / "mesh.npy", context="Evaluation mesh artifact"
                ),
                points,
            )
    else:
        qualities = {}
        for method, points in meshes.items():
            if method in reference_quality:
                try:
                    qualities[method] = load_quality(reference_quality[method], points, shape, options)
                except (OSError, ValueError, KeyError):
                    if shared_only and method != "HMONet":
                        raise ValueError(f"Unreadable shared {method} quality: {reference_quality[method]}")
                else:
                    print(f"  reuse reference quality {method}", flush=True)
                    continue
            raw_directory = identical_raw_analyses.get(method)
            if raw_directory is not None:
                # The default/no-op projection is the already analyzed raw
                # mesh.  Reuse its quality summary instead of cloning it to a
                # separate ``none`` directory.
                qualities[method] = load_quality(
                    Path(raw_directory) / "grid_quality", points, shape, options
                )
                continue
            qualities[method] = analyze_method(
                directories[method],
                method,
                points,
                shape,
                signatures[method],
                exact,
                options,
            )
        if not standalone_resmetamesh:
            analysis_signature = digest(
                {
                    "sources": signatures,
                    "quality_revision": "endpoint-contact-v2",
                    "metadata": metadata,
                    "plots": {
                        k: options[k]
                        for k in (
                            "save_plots",
                            "save_png",
                            "save_pdf",
                            "save_distribution_plots",
                            "quality_plot_metrics",
                            "exact_boundary_overlay",
                        )
                    },
                    "quality": quality_settings(options, dimension),
                }
            )
            analysis_reused = (
                options["reuse_analysis_results"]
                and not options["force_reanalyze"]
                and manifest_valid(comparison, analysis_signature)
            )
            if not analysis_reused:
                clear_managed_files(comparison)
                print(f"  compare {' / '.join(meshes)}", flush=True)
                save_comparison(
                    comparison,
                    meshes,
                    qualities,
                    shape,
                    metadata,
                    options,
                    exact_boundary_geometry=geometry,
                    section_quality_dirs=directories if dimension == 3 else None,
                )
                save_point_errors(
                    comparison,
                    meshes,
                    raw_meshes,
                    shape,
                    {
                        **options,
                        "save_plots": options["save_plots"]
                        and bool(
                            metadata["quality_evaluation"]["plot_metrics"]
                            or metadata["quality_evaluation"]["surface_plot_metrics"]
                        ),
                    },
                )
            else:
                print(f"  reuse comparison {comparison.name}", flush=True)
            write_json(comparison / "boundary_error_summary.json", error_records)
            write_csv(
                comparison / "boundary_error_summary.csv",
                error_records,
                [
                    "method",
                    "stage",
                    "boundary_point_count",
                    "boundary_max_error",
                    "boundary_mean_error",
                    "boundary_rms_error",
                ],
            )
            save_timing_tables(comparison, timings)
            save_manifest(comparison, analysis_signature)
            run_local_views(comparison, dimension, options)
            # Root-level records describe the last invocation; each group retains
            # its own complete metadata, so different model/projection runs coexist.
    record = {
        **metadata,
        "timings": timings,
        "boundary_errors": error_records,
        "metrics": (
            {m: q["summary"] for m, q in qualities.items()}
            if not options["generation_only"]
            else {}
        ),
        "raw_metrics": {
            m: next(
                r for r in error_records if r["method"] == m and r["stage"] == "raw"
            )
            for m in raw_meshes
        },
        "comparison_directory": (
            str(comparison) if not options["generation_only"] else None
        ),
        "generation_only": options["generation_only"],
        "evaluation_seconds": time.perf_counter() - started,
        "evaluation_identity": identity,
        "evaluation_fingerprint": evaluation_fingerprint,
    }
    if dimension == 2 and not options["generation_only"] and "PDE_Winslow" in meshes:
        reference = np.asarray(meshes["PDE_Winslow"], dtype=np.float64).reshape(*shape, 2)[1:-1, 1:-1]
        if reference.size:
            errors = {}
            for method, mesh in meshes.items():
                interior = np.asarray(mesh, dtype=np.float64).reshape(*shape, 2)[1:-1, 1:-1]
                mse = float(np.mean((interior - reference) ** 2))
                errors[method] = mse if np.isfinite(mse) else None
            record["interior_mse_vs_pde"] = errors
    if dimension == 3 and not options["generation_only"]:
        record["middle_section_metrics"] = (
            read_json(comparison / "surface_quality_summary.json", {})
            if metadata["quality_evaluation"]["surface_metrics"]
            else {}
        )
    if raw_only or (generation_sources and not options.get("compact_outputs", False)):
        for published, (cache, signature) in generation_sources.items():
            cached = read_json(cache / "generation_metadata.json", {})
            mesh_file = published / "mesh.npy"
            if cached and mesh_file.is_file() and digest({
                "input": cached.get("signature"),
                "mesh": array_digest(np.load(mesh_file)),
            }) == signature:
                write_json(
                    published / "generation_metadata.json",
                    {**cached, "file_sha256": file_digest(mesh_file)},
                )
    if standalone_resmetamesh:
        standalone_directory = directories["ResMetaMesh"]
        write_json(standalone_directory / "evaluation_result.json", record)
        save_timing_tables(standalone_directory, timings)
        if not options["generation_only"]:
            run_local_views(standalone_directory, dimension, options)
        if raw_only:
            # The published mesh and its verified sidecar replace this temporary cache.
            for published, (cache, source_signature) in generation_sources.items():
                sidecar = read_json(published / "generation_metadata.json", {})
                if sidecar and digest({
                    "input": sidecar.get("signature"),
                    "mesh": array_digest(meshes["ResMetaMesh"]),
                }) == source_signature:
                    for filename in ("generation.npz", "generation_metadata.json"):
                        (cache / filename).unlink(missing_ok=True)
                    for directory in (cache, cache.parent):
                        if directory.is_dir() and not any(directory.iterdir()):
                            directory.rmdir()
            print(f"results={standalone_directory}", flush=True)
            return record
    write_json(root / "evaluation_parameters.json", {**metadata, "evaluation": options})
    write_json(
        root / "evaluation_timing.json",
        {"evaluation_seconds": record["evaluation_seconds"], "methods": timings},
    )
    write_json(root / "results.json", record)
    if not standalone_resmetamesh and not options.get("compact_outputs", False) and not options["generation_only"]:
        write_json(comparison / "evaluation_result.json", record)
    write_json(root / "evaluation_summary.json", [record])
    write_json(root / "boundary_error_summary.json", error_records)
    write_csv(
        root / "boundary_error_summary.csv",
        error_records,
        [
            "method",
            "stage",
            "boundary_point_count",
            "boundary_max_error",
            "boundary_mean_error",
            "boundary_rms_error",
        ],
    )
    save_timing_tables(root, timings)
    np.savez_compressed(
        prepare_output_file(root / "generated_meshes.npz", context="Evaluation mesh bundle"),
        **meshes,
    )
    np.savez_compressed(
        prepare_output_file(
            root / "generated_raw_model_meshes.npz", context="Evaluation mesh bundle"
        ),
        **raw_meshes,
    )
    write_json(
        root / "generation_metadata.json", {"signatures": signatures, **metadata}
    )
    if options.get("compact_outputs", False) and not options["generation_only"]:
        compact_evaluation_directory(root)
    elif keep_generation_with_mesh and not options["generation_only"]:
        refined = directories.get("HMONet_PDE_refined")
        if refined is not None:
            write_json(
                refined / "refinement_metadata.json",
                {
                    "signature": refine_sig,
                    "timing": timings["HMONet_PDE_refined"],
                    "file_sha256": file_digest(refined / "mesh.npy"),
                },
            )
    print(f"results={root}", flush=True)
    return record


class EvaluationTasksFailed(RuntimeError):
    """Report failed work after the evaluation loop has completed."""

    def __init__(self, failures, records):
        self.failures = failures
        self.records = records
        super().__init__(f"{len(failures)} evaluation task(s) failed: {failures}")


def run_evaluation(dimension, args, config, *, excluded_jobs=()):
    version = implementation_version()
    models = {}
    records = []
    failures = []
    excluded = set(excluded_jobs)
    pending_jobs = [
        job for job in jobs(dimension, args, config)
        if (job[0], job[2], job[3]) not in excluded
    ]
    requests = []
    for name, case, tag, shape, geometry, parameters in pending_jobs:
        options = evaluation_options(config, case, args)
        if options["inference_batch_size"] <= 1 or options["analysis_only"]:
            continue
        mappings = mapping_combinations(options)
        root = _job_root(dimension, name, shape, tag, options)
        shared_root = _job_root(dimension, name, shape, tag, options, shared=True)
        for mapping, options in mappings:
            if options["methods"] == ["ResMetaMesh"]:
                continue
            _write_evaluation_parameters_placeholder(
                root,
                dimension=dimension,
                name=name,
                shape=shape,
                tag=tag,
                options=options,
            )
            if options.get("compact_outputs", False):
                try:
                    checkpoints, skipped, _ = _resolve_checkpoints(
                        name, case, mapping, options, dimension
                    )
                    identity = evaluation_identity(
                        name,
                        case,
                        tag,
                        shape,
                        parameters,
                        options,
                        mapping,
                        checkpoints,
                        skipped,
                    )
                    if _reusable_compact_record(
                        root, identity, options, announce=False
                    ) is not None:
                        continue
                except Exception:
                    # evaluate_object retains the normal diagnostics and error policy.
                    pass
            for method in options["methods"]:
                if method != "HMONet" and options.get("shared_formal_methods"):
                    continue
                if method not in ("HMONet", "QG-HMONet", "MeshONet", "PI-MeshONet"):
                    continue
                try:
                    checkpoint = find_checkpoint(
                        dimension,
                        name,
                        method,
                        selected_mapping(method, mapping, options),
                        options,
                        case.get("split"),
                    )
                    if checkpoint is None:
                        continue
                    method_root = root if method == "HMONet" else shared_root
                    cache = method_root / ".cache" / method_path_name(method)
                    if method in ("HMONet", "QG-HMONet"):
                        cache /= mapping_mode_path_name(selected_mapping(method, mapping, options))
                    request = generate(
                        cache,
                        method,
                        geometry,
                        shape,
                        selected_mapping(method, mapping, options),
                        options,
                        checkpoint,
                        args.train_config,
                        version,
                        models,
                        defer=True,
                        published_directory=(
                            _job_method_directory(
                                method_root, shared_root, method, selected_mapping(method, mapping, options), "raw",
                            )
                            if save_generation_with_mesh(dimension, options)
                            or options["analysis_only"]
                            else None
                        ),
                    )
                except Exception as error:
                    # Preserve ordinary per-case error reporting/stop_on_error.
                    print(f"  defer {method} batch preparation: {error}", flush=True)
                    continue
                if request is not None:
                    requests.append(request)
    try:
        execute_prediction_batches(requests, models)
    except Exception as error:
        # If one item prevents a batch, evaluate items through the original
        # path so valid cases can still finish under stop_on_error=False.
        print(f"Batch inference fallback to individual cases: {error}", flush=True)
    for index, (name, case, tag, shape, geometry, parameters) in enumerate(
        pending_jobs, 1
    ):
        options = evaluation_options(config, case, args)
        mappings = mapping_combinations(options)
        cache_to_clean = None
        for mapping, options in mappings:
            print(
                f"[{dimension}D evaluation {index}] {name}, parameter={tag}, grid={'x'.join(map(str, shape))}, mapping={mapping}",
                flush=True,
            )
            try:
                records.append(
                    evaluate_object(
                        name,
                        case,
                        tag,
                        shape,
                        geometry,
                        parameters,
                        options,
                        args,
                        mapping,
                        version,
                        models,
                    )
                )
                if (
                    save_generation_with_mesh(dimension, options)
                    and not options["generation_only"]
                    and records[-1]["method_order"] != ["ResMetaMesh"]
                ):
                    cache_to_clean = _job_root(dimension, name, shape, tag, options) / ".cache"
            except Exception as error:
                failure = {
                    "case": name,
                    "parameter": tag,
                    "shape": shape,
                    "mapping": mapping,
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
                adaptation_failed = isinstance(error, ResMetaMeshAdaptationError)
                if adaptation_failed:
                    failure.update(method="ResMetaMesh", stage="adaptation", checkpoint=error.checkpoint)
                    root = _evaluation_root(
                        options["output_root"], dimension, name, shape, tag,
                        options.get("output_layout", "standard"),
                    )
                    report = method_directory(root, "ResMetaMesh", mapping, "raw") / "adaptation_failure.json"
                    try:
                        write_json(report, failure)
                    except (OSError, ValueError) as report_error:
                        failure["report_error"] = str(report_error)
                failures.append(failure)
                if adaptation_failed:
                    print(f"  recorded adaptation failure; continuing: {error}", flush=True)
                else:
                    print(f"ERROR: {type(error).__name__}: {error}", flush=True)
                if not adaptation_failed and case.get("stop_on_error", config.get("stop_on_error", True)):
                    raise
        if cache_to_clean is not None and cache_to_clean.is_dir():
            shutil.rmtree(cache_to_clean)
    if failures:
        raise EvaluationTasksFailed(failures, records)
    if not records:
        raise RuntimeError("No enabled evaluation tasks were selected")
    return records
