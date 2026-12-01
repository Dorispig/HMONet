"""Measure end-to-end 2-D refinement costs for the airfoil in Table X."""
import argparse
import json
import platform
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.mesh.sampling import boundary_indices, logical_grid, sample_boundary
from src.evaluation.configuration import DEFAULTS, create_geometry
from src.evaluation.generation import solve_pde, tfi
from src.evaluation.inference import load_network, postprocess, predict
from src.evaluation.quality_output import quad_quality_fields
from src.evaluation.resmetamesh import generate_resmetamesh



DIRECT_METHODS = ("MeshONet", "PI-MeshONet")


def time_direct_models(methods, geometry, shape, device, options):
    queries = logical_grid(shape)
    exact = sample_boundary(geometry, shape)
    ids = boundary_indices(shape)
    rows = {}
    for method, (model, input_shape) in methods.items():
        raw, timing = predict(model, method, geometry, input_shape, queries, device, options)
        postprocess(raw, exact, ids, "direct")
        repair_trials = []
        for _ in range(int(options["inference_timing_repeats"])):
            start = perf_counter()
            repaired = postprocess(raw, exact, ids, "direct")
            repair_trials.append(perf_counter() - start)
        network_time = timing["network_inference_seconds"]
        trimmed = sorted(repair_trials)[1:-1] if len(repair_trials) > 2 else repair_trials
        repair_time = float(np.mean(trimmed))
        if not np.array_equal(repaired[ids], exact):
            raise RuntimeError(f"{method} did not recover the prescribed trace")
        fields, _ = quad_quality_fields(
            repaired, *shape, metrics=("concave_vertex_count", "self_intersection",
                                        "flipping_cell", "degenerate_cell", "jacobian"),
        )
        invalid = ((fields["concave_vertex_count"] > 0) | (fields["self_intersection"] > 0)
                   | (fields["flipping_cell"] > 0) | (fields["degenerate_cell"] > 0)
                   | (fields["jacobian"] <= 1e-12) | ~np.isfinite(fields["jacobian"]))
        rows[method] = {
            "network_seconds": network_time,
            "direct_seconds": repair_time,
            "total_seconds": network_time + repair_time,
            "locally_invalid_cells": int(np.count_nonzero(invalid)),
        }
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--nodes", nargs="+", type=int, default=(101, 201, 401, 801))
    parser.add_argument("--resume", action="store_true", help="Continue an existing timing file.")
    parser.add_argument("--direct-only", action="store_true", help="Benchmark only MeshONet and PI-MeshONet.")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "configs/2D/evaluate.yaml").read_text(encoding="utf-8"))
    dataset = "air_t_ext_1_500_41_41"
    geometry, _ = create_geometry(2, cfg["cases"][dataset], 0.65)
    records = ROOT / "outputs/results/2D" / dataset / "401x401/0.65/generation_metadata.json"
    checkpoints = json.loads(records.read_text(encoding="utf-8"))["checkpoints"]
    device = torch.device(args.device)
    options = {**DEFAULTS, **cfg["evaluation"], "require_pde_convergence": False}
    output = {
        "dataset": dataset, "parameter": 0.65, "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cpu": platform.processor(), "winslow_tolerance": options["winslow_tolerance"],
        "winslow_max_iter": options["winslow_max_iter"],
        "checkpoints": {method: checkpoints[method] for method in ("HMONet", "ResMetaMesh")},
        "grid_timings": {},
    }
    if args.resume:
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        if any(previous[key] != value for key, value in output.items() if key != "grid_timings"):
            parser.error("Resume requires the original dataset, checkpoints, device, and solver settings.")
        output = previous
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        staging = args.output.with_suffix(args.output.suffix + ".tmp")
        staging.write_text(json.dumps(output, indent=2), encoding="utf-8")
        staging.replace(args.output)

    sizes = sorted(set(args.nodes))
    if not sizes or sizes[0] < 3:
        parser.error("--nodes requires grid sizes of at least 3")
    direct_checkpoints = {method: checkpoints[method] for method in DIRECT_METHODS}
    if output.get("direct_checkpoints", direct_checkpoints) != direct_checkpoints:
        parser.error("Resume requires the original Direct comparison checkpoints.")
    output["direct_checkpoints"] = direct_checkpoints
    direct_sizes = [n for n in sizes if not all(method in output["grid_timings"].get(str(n), {})
                                                for method in DIRECT_METHODS)]
    if direct_sizes:
        direct_models = {}
        for method in DIRECT_METHODS:
            model, input_shape, _ = load_network(Path(checkpoints[method]), method, 2,
                                                 "corner_corrected_affine", device)
            direct_models[method] = model, input_shape
        for n in direct_sizes:
            row = output["grid_timings"].setdefault(str(n), {})
            row.update(time_direct_models(direct_models, geometry, (n, n), device, options))
            save()
            print(n, {method: row[method] for method in DIRECT_METHODS}, flush=True)
    if args.direct_only:
        return

    missing_network = [n for n in sizes if "ResMetaMesh" not in output["grid_timings"].get(str(n), {})]
    runtime = {}
    if missing_network:
        model, input_shape, _ = load_network(
            Path(checkpoints["HMONet"]), "HMONet", 2, "corner_corrected_affine", device
        )
    for n in missing_network:
        shape = (n, n)
        _, hmonet = predict(model, "HMONet", geometry, input_shape, logical_grid(shape), device, options)
        _, resmeta = generate_resmetamesh(geometry, shape, Path(checkpoints["ResMetaMesh"]),
                                          "table-x-fixed-checkpoint", device, options, runtime)
        row = {"HMONet": hmonet["network_inference_seconds"],
               "ResMetaMesh": resmeta["total_seconds"],
               "resmetamesh_adaptation": resmeta["total_seconds"] - resmeta["output_grid_seconds"]}
        output["grid_timings"][str(n)].update(row)
        save()
        print(n, row, flush=True)

    for n in sizes:
        shape = (n, n)
        row = output["grid_timings"][str(n)]
        if "TFI" not in row:
            tfi(geometry, shape)
            trials = []
            for _ in range(5):
                start = perf_counter()
                tfi(geometry, shape)
                trials.append(perf_counter() - start)
            row["TFI"] = float(np.median(trials))
            save()
        if row.get("pde_info", {}).get("converged"):
            continue
        print(f"{n}: starting Winslow solve", flush=True)
        start = perf_counter()
        _, info = solve_pde(geometry, shape, options)
        row.update(PDE_Winslow=perf_counter() - start, pde_info=info)
        save()
        print(n, row, flush=True)


if __name__ == "__main__":
    main()
