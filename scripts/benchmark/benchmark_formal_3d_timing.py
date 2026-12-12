"""Remeasure the nine 3-D formal cases on one workstation without publishing meshes."""

import argparse
import csv
from datetime import datetime
import gc
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter, sleep

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.mesh.sampling import boundary_indices, logical_grid, sample_boundary
from src.evaluation.artifacts import file_digest
from src.evaluation.configuration import DEFAULTS, create_geometry
from src.evaluation.generation import solve_pde, tfi
from src.evaluation.inference import (
    find_checkpoint, load_network, postprocess, predict, summarize_inference_samples,
)
from src.evaluation.resmetamesh import generate_resmetamesh

NETWORKS = ("MeshONet", "PI-MeshONet", "HMONet")
SOFT_BOUNDARY = NETWORKS[:2]
RESULTS = ROOT / "outputs/results/3D"
PAPER_CASES = {
    "cah_t_ext_2_500_21_21_11": 0.38,
    "swb_a_ext_2_500_21_21_11": 0.34,
    "run_e_ext_2_500_41_41_11": 1.55,
    "teb_b_ext_2_500_21_21_11": 0.36,
    "srt_r_ext_2_500_21_21_11": 0.96,
    "lad_a_ext_2_500_21_21_11": 0.2,
}
PAPER_SHAPE = (81, 81, 11)

COLUMNS = (
    "TFI", "PDE", "MeshONet", "MeshONet Direct", "MeshONet IDW",
    "PI-MeshONet", "PI-MeshONet Direct", "PI-MeshONet IDW", "ResMetaMesh", "HMONet",
)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def case_directory(dataset, value, shape):
    return RESULTS / dataset / "x".join(map(str, shape)) / f"{value:g}"


def select_checkpoints(dataset, cases, options):
    archives = [case_directory(dataset, value, shape)
                for value in cases["values"] for shape in cases["grid_shapes"]]
    paths = {}
    for method in (*NETWORKS, "ResMetaMesh"):
        path = find_checkpoint(3, dataset, method, "CCAP", options)
        if path is None:
            raise FileNotFoundError(f"{dataset}: no formal checkpoint for {method}")
        filename = Path(method, "raw", "generation_metadata.json")
        if method == "HMONet":
            filename = Path(method, "v1/CCAP/raw/generation_metadata.json")
        hashes = {
            load_json(case / filename)["inputs"].get("checkpoint_sha256")
            for case in archives if (case / filename).is_file()
        } - {None}
        actual = file_digest(path)
        if hashes and hashes != {actual}:
            raise ValueError(f"{dataset}: {method} checkpoint does not match archived weights")
        paths[method] = dict(path=str(path.relative_to(ROOT)), sha256=actual,
                             archive_hash_confirmed=bool(hashes))
    return paths


def gpu_idle(device):
    """Wait for other CUDA compute jobs, without touching their processes."""
    if device.type != "cuda":
        return
    command = ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits",
               f"--id={device.index or 0}"]
    last = None
    while True:
        response = subprocess.run(command, capture_output=True, text=True, check=True)
        others = sorted(int(pid) for pid in response.stdout.splitlines()
                        if pid.strip().isdigit() and int(pid) != os.getpid())
        if not others:
            if last:
                print("GPU ready", flush=True)
            return
        if others != last:
            print(f"Waiting for existing GPU PID(s): {others}", flush=True)
        last = others
        sleep(25)


def repeated(function, warmups, repeats):
    for _ in range(warmups):
        function()
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        result = function()
        samples.append(perf_counter() - start)
    seconds, _ = summarize_inference_samples(samples)
    return result, dict(seconds=seconds, samples_seconds=samples)


def timed_postprocess(raw, geometry, shape, options, row, measured):
    ids = boundary_indices(shape)
    exact = sample_boundary(geometry, shape)
    for method in SOFT_BOUNDARY:
        if method not in raw:
            continue
        for label, mode, warmup, repeats in (("Direct", "direct", 3, 10),
                                             ("IDW", "inverse_distance", 0, 1)):
            key = f"{method} {label}"
            if row.get(key, {}).get("status") == "ok":
                continue

            def run():
                return postprocess(raw[method], exact, ids, mode, options["inverse_distance_power"])

            def work():
                repaired, timing = repeated(run, warmup, repeats)
                if not np.array_equal(repaired[ids], exact):
                    raise ValueError(f"{key} did not recover the prescribed boundary")
                repair = timing.pop("seconds")
                network = row[method]["seconds"]
                return dict(seconds=network + repair, network_seconds=network,
                            postprocess_seconds=repair, postprocess_samples_seconds=timing["samples_seconds"])

            measured(key, work)


def full_grid_network(models, runtime, device, geometry, shape, options, row, measured):
    queries = logical_grid(shape)
    raw = {}
    for method, (model, input_shape, _) in models.items():
        # Recreate raw grids on resume if a repair is still missing.
        need_raw = method in SOFT_BOUNDARY and any(
            row.get(f"{method} {mode}", {}).get("status") != "ok" for mode in ("Direct", "IDW")
        )
        if row.get(method, {}).get("status") == "ok" and not need_raw:
            continue

        def work():
            points, timing = predict(model, method, geometry, input_shape, queries, device,
                                     options, runtime=runtime)
            raw[method] = points
            return dict(seconds=timing["network_inference_seconds"],
                        samples_seconds=timing["inference_samples_seconds"],
                        curve_kernel_calls=timing["curve_kernel_calls"])

        measured(method, work)
    timed_postprocess(raw, geometry, shape, options, row, measured)


def row_key(dataset, value, shape):
    return f"{dataset}/{value:g}/{'x'.join(map(str, shape))}"


def save_report(destination, report):
    temporary = destination / "timings.json.tmp"
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for attempt in range(12):
        try:
            temporary.replace(destination / "timings.json")
            break
        except PermissionError:
            if attempt == 11:
                raise
            sleep(0.25 * (attempt + 1))
    fields = ["dataset", "parameter", "shape", *COLUMNS, "ResMetaMesh output only",
              "ResMetaMesh base", "ResMetaMesh adaptation", "ResMetaMesh status"]
    with (destination / "timings.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        for key, row in report["cases"].items():
            resmeta = row.get("ResMetaMesh", {})
            values = [row.get(method, {}).get("seconds",
                       "FAILED" if row.get(method, {}).get("status") == "failed" else "")
                      for method in COLUMNS]
            writer.writerow([*key.split("/"), *values,
                             resmeta.get("output_grid_seconds"), resmeta.get("adaptation_base_seconds"),
                             resmeta.get("adaptation_seconds"), resmeta.get("status")])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--resmetamesh-paper-cases", action="store_true",
        help="Time ResMetaMesh only on the six displayed 3-D cases in the manuscript.",
    )
    scope.add_argument(
        "--resmetamesh-paper-families", action="store_true",
        help="Time ResMetaMesh on both values and both grids of the six manuscript families.",
    )
    args = parser.parse_args()
    destination = args.output.resolve()
    if not destination.is_relative_to(ROOT / "outputs"):
        raise ValueError("Keep benchmark outputs in this project")
    device = torch.device(args.device)
    cfg = yaml.safe_load((ROOT / "configs/3D/evaluate.yaml").read_text(encoding="utf-8"))
    options = {**DEFAULTS, **cfg["evaluation"], "device": str(device), "hmonet_run_tag": "v1"}
    datasets = cfg["evaluation"]["default_cases"]
    paths = {name: select_checkpoints(name, cfg["cases"][name], options) for name in datasets}
    if args.dry_run:
        for name in datasets:
            case = cfg["cases"][name]
            print(name, case["values"], case["grid_shapes"],
                  {method: data["archive_hash_confirmed"] for method, data in paths[name].items()})
        return
    settings = {
        "checkpoints": paths, "device": str(device), "machine": platform.node(),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cpu": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()), "torch": torch.__version__,
        "grid_timing": "seconds; TFI, Direct and network: 3 warm-ups, 10 repeats, trimmed mean",
        "single_measurements": "one PDE solve and one IDW application per case",
        "pde": {key: options[key] for key in ("winslow_max_iter", "winslow_tolerance", "require_pde_convergence")},
        "query_batch_size": options["query_batch_size"],
    }
    destination.mkdir(parents=True, exist_ok=True)
    report = {"settings": settings, "started": datetime.now().isoformat(timespec="seconds"), "cases": {}}
    if args.resume:
        report = load_json(destination / "timings.json")
        if report["settings"] != settings:
            raise ValueError("Cannot combine timings from different benchmark settings")
    elif (destination / "timings.json").exists():
        raise FileExistsError("Choose a fresh output folder or use --resume")
    if args.resmetamesh_paper_cases:
        for dataset, value in PAPER_CASES.items():
            case = cfg["cases"][dataset]
            if value not in case["values"] or list(PAPER_SHAPE) not in case["grid_shapes"]:
                raise ValueError(f"Paper case {dataset}/{value:g} is absent from the evaluation configuration")
        report["resmetamesh_scope"] = [row_key(n, v, PAPER_SHAPE) for n, v in PAPER_CASES.items()]
    elif args.resmetamesh_paper_families:
        report["resmetamesh_scope"] = [
            row_key(name, value, shape)
            for name in PAPER_CASES
            for value in cfg["cases"][name]["values"]
            for shape in cfg["cases"][name]["grid_shapes"]
        ]
    else:
        report["resmetamesh_scope"] = "all"
    save_report(destination, report)

    stages = ("traditional", "network", "resmetamesh")
    for stage in stages:
        if stage != "traditional":
            gpu_idle(device)
        print(f"Starting {stage}", flush=True)
        for dataset in datasets:
            case = cfg["cases"][dataset]
            models = {
                method: load_network(ROOT / paths[dataset][method]["path"], method, 3, "CCAP", device)
                for method in NETWORKS
            } if stage == "network" else {}
            runtime = {}
            for value in case["values"]:
                geometry = None
                for raw_shape in case["grid_shapes"]:
                    shape = tuple(raw_shape)
                    key = row_key(dataset, value, shape)
                    if (stage == "resmetamesh" and report["resmetamesh_scope"] != "all"
                            and key not in report["resmetamesh_scope"]):
                        continue
                    row = report["cases"].setdefault(key, {})
                    if stage == "traditional":
                        required = ("TFI", "PDE")
                    elif stage == "network":
                        required = (*NETWORKS, *(f"{name} {mode}" for name in SOFT_BOUNDARY
                                                for mode in ("Direct", "IDW")))
                    else:
                        required = ("ResMetaMesh",)
                    if all(method in row for method in required):
                        continue
                    if geometry is None:
                        geometry, _ = create_geometry(3, case, value)

                    def measured(method, function):
                        try:
                            result = {"status": "ok", **function()}
                        except Exception as error:
                            result = dict(status="failed", error=f"{type(error).__name__}: {error}")
                        row[method] = result
                        save_report(destination, report)
                        print(key, method, result.get("seconds", result.get("error")), flush=True)

                    if stage == "traditional":
                        if "TFI" not in row:
                            def measure_tfi():
                                mesh, timing = repeated(lambda: tfi(geometry, shape), 3, 10)
                                archive = case_directory(dataset, value, shape) / "TFI/mesh.npy"
                                if archive.is_file():
                                    expected = np.load(archive, mmap_mode="r").reshape(-1, 3)
                                    if not np.allclose(mesh, expected, rtol=2e-6, atol=2e-6):
                                        raise ValueError(f"Reconstructed TFI differs from the archived geometry at {key}")
                                return timing
                            measured("TFI", measure_tfi)
                        if "PDE" not in row:
                            def measure_pde():
                                (_, info), timing = repeated(lambda: solve_pde(geometry, shape, options), 0, 1)
                                return {**timing, "pde": info}
                            measured("PDE", measure_pde)
                    elif stage == "network":
                        gpu_idle(device)
                        full_grid_network(models, runtime, device, geometry, shape, options, row, measured)
                    else:
                        gpu_idle(device)
                        checkpoint = paths[dataset]["ResMetaMesh"]

                        def measure_rm():
                            samples = []
                            for i in range(13):
                                mesh, timing = generate_resmetamesh(
                                    geometry, shape, ROOT / checkpoint["path"], checkpoint["sha256"],
                                    device, options, runtime,
                                )
                                if not np.isfinite(mesh).all():
                                    raise FloatingPointError("ResMetaMesh returned non-finite output coordinates")
                                if i >= 3:
                                    samples.append(timing["output_grid_seconds"])
                            grid_time, _ = summarize_inference_samples(samples)
                            return {**timing, "output_grid_seconds": grid_time,
                                    "output_samples_seconds": samples,
                                    "seconds": timing["adaptation_base_seconds"] + timing["adaptation_seconds"] + grid_time}

                        measured("ResMetaMesh", measure_rm)
            del models, runtime
            gc.collect()
    print(destination / "timings.csv", flush=True)


if __name__ == "__main__":
    main()

