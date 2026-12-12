"""Compare archived ex13 CAH meshes and time both native CUDA forward paths."""

import argparse
import csv
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.geometry.parametric_geometry_3d import BoundarySurfaceSet3D
from src.data.mesh.sampling import logical_grid, sample_boundary
from src.evaluation.artifacts import file_digest, read_json
from src.evaluation.inference import load_network, validate_training_geometry
from src.data.backend.curve_kernels import curve_kernel_mode, kernel_status

DATASET = "cah_t_ext_2_500_21_21_11"
EXPERIMENT = ROOT / "experiments/ex13"
FORMAL = ROOT / "outputs/results/3D" / DATASET
RUN = Path(DATASET) / "seed_20261030/v1"
VARIANTS = {"baseline": "CCAP", "e1": "coons_residual"}
SHAPES = ((41, 41, 11), (81, 81, 11))


def archived_case(parameter, shape, variant):
    grid = "x".join(map(str, shape))
    formal = FORMAL / grid / parameter
    directory = formal / "v1" if variant == "baseline" else EXPERIMENT / "eval" / RUN / variant / grid / parameter
    record = read_json(directory / "results.json", {})
    reference = np.load(formal / "PDE/mesh.npy")
    with np.load(directory / "generated_meshes.npz") as bundle:
        if not np.array_equal(reference, bundle["PDE_Winslow"]):
            raise ValueError(f"PDE coordinates differ for {directory}")
        prediction = bundle["HMONet"]
    nz, ny, nx = reversed(shape)
    logical_shape = nz, ny, nx, 3
    difference = prediction.astype(np.float64) - reference.astype(np.float64)
    interior = difference.reshape(logical_shape)[1:-1, 1:-1, 1:-1]
    metrics = record["metrics"]["HMONet"]
    return prediction, {
        "parameter": parameter,
        "nodes": grid,
        "cells": "x".join(str(n - 1) for n in shape),
        "variant": variant,
        "interior_mse": float(np.square(interior).mean()),
        "invalid_cells": metrics["invalid_cells"]["count"],
        "minimum_scaled_jacobian": metrics["minimum_scaled_jacobian"]["minimum"],
        "mesh_source": str(directory.relative_to(ROOT)),
        "reference_sha256": file_digest(formal / "PDE/mesh.npy"),
        "checkpoint_sha256": record["timings"]["HMONet"]["checkpoint_sha256"],
    }


class StageClock:
    """Record GPU events around native coordinate decoding and coefficient heads."""

    def __init__(self):
        self.events = {}

    def wrap(self, name, forward):
        def measured(*args, **kwargs):
            start = torch.cuda.Event(enable_timing=True)
            finish = torch.cuda.Event(enable_timing=True)
            start.record()
            result = forward(*args, **kwargs)
            finish.record()
            self.events[name] = (start, finish)
            return result

        return measured

    def elapsed(self, name):
        events = self.events.get(name)
        return events[0].elapsed_time(events[1]) if events else 0.0


def forward_grid(model, arguments, geometry, clock=None):
    """Use the same chunking, dtype and forward call as evaluation.predict."""
    stages = dict(total=0.0, raw=0.0, coefficients=0.0, boundary=0.0)
    outputs = []
    for args in arguments:
        start = torch.cuda.Event(enable_timing=True)
        finish = torch.cuda.Event(enable_timing=True)
        if clock is not None:
            clock.events.clear()
        start.record()
        output = model(*args, boundary_geometry=geometry)
        finish.record()
        finish.synchronize()
        total = start.elapsed_time(finish)
        stages["total"] += total
        if clock is not None:
            raw = clock.elapsed("raw")
            coefficients = clock.elapsed("coefficients")
            stages["raw"] += raw
            stages["coefficients"] += coefficients
            stages["boundary"] += total - raw - coefficients
        outputs.append(output)
    return stages, outputs


def collect(models, arguments, geometry, repeats, clocks=None):
    samples = {variant: [] for variant in VARIANTS}
    outputs = {}
    for repetition in range(repeats):
        # Alternate the first method in each matched repeat.
        order = tuple(VARIANTS) if repetition % 2 == 0 else tuple(reversed(VARIANTS))
        for variant in order:
            clock = clocks[variant] if clocks is not None else None
            timing, outputs[variant] = forward_grid(models[variant], arguments, geometry, clock)
            samples[variant].append(timing)
    return samples, outputs


def trimmed_mean(samples):
    """Trim by total duration so the retained phase means share the same trials."""
    kept = sorted(samples, key=lambda row: row["total"])[1:-1]
    return {key: float(np.mean([row[key] for row in kept])) for key in kept[0]}


def geometry_for(parameter):
    grid = "x".join(map(str, SHAPES[0]))
    source = FORMAL / grid / parameter / "PDE/generation_metadata.json"
    record = read_json(source, {})
    return BoundarySurfaceSet3D.from_dict(record["inputs"]["geometry"])


@torch.inference_mode()
def run(args):
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("This comparison requires a CUDA GPU")
    torch.cuda.set_device(device)
    models, checkpoint_hashes = {}, {}
    training_shape = None
    for variant, mapping in VARIANTS.items():
        checkpoint = EXPERIMENT / variant / RUN / "checkpoints/best.pt"
        model, grid, metadata = load_network(checkpoint, "HMONet", 3, mapping, device)
        if training_shape is not None and training_shape != grid:
            raise ValueError("Training grids differ")
        training_shape = grid
        models[variant] = model
        checkpoint_hashes[variant] = metadata["checkpoint_sha256"]
    rows, raw_samples = [], {}
    backend_before = kernel_status()["calls"]
    with curve_kernel_mode(True):
        for parameter in ("0.36", "0.38"):
            geometry = geometry_for(parameter)
            for model in models.values():
                validate_training_geometry(model, geometry)
            boundary = torch.as_tensor(sample_boundary(geometry, training_shape), dtype=torch.float32, device=device)
            for shape in SHAPES:
                query = torch.as_tensor(logical_grid(shape), dtype=torch.float32, device=device)
                arguments = [
                    (*boundary.unbind(-1), *chunk.unbind(-1))
                    for chunk in query.split(args.chunk_size, dim=-2)
                ]
                collect(models, arguments, geometry, args.warmups)
                full, outputs = collect(models, arguments, geometry, args.repeats)
                clocks = {v: StageClock() for v in VARIANTS}
                with ExitStack() as stack:
                    for variant, model in models.items():
                        clock = clocks[variant]
                        stack.enter_context(patch.object(
                            model, "_forward_hmonet_geometry",
                            clock.wrap("raw", model._forward_hmonet_geometry),
                        ))
                        if variant == "baseline":
                            stack.enter_context(patch.object(
                                model, "projection_coefficients",
                                clock.wrap("coefficients", model.projection_coefficients),
                            ))
                    collect(models, arguments, geometry, args.warmups, clocks)
                    phases, _ = collect(models, arguments, geometry, args.repeats, clocks)
                for variant in VARIANTS:
                    expected, row = archived_case(parameter, shape, variant)
                    if row["checkpoint_sha256"] != checkpoint_hashes[variant]:
                        raise ValueError(f"Weights differ from the saved evaluation: {row['mesh_source']}")
                    actual = torch.cat([torch.cat(chunk, -1) for chunk in outputs[variant]], -2).cpu().numpy()
                    deviation = float(np.max(np.abs(expected - actual)))
                    if not np.allclose(expected, actual, rtol=0, atol=8e-6):
                        raise ValueError(f"Current forward differs from the saved mesh by {deviation:g}: {row['mesh_source']}")
                    net = trimmed_mean(phases[variant])
                    total = trimmed_mean(full[variant])["total"]
                    row.update(
                        generation_ms=total,
                        neural_ms=net["raw"] + net["coefficients"],
                        boundary_ms=net["boundary"],
                        profiled_total_ms=net["total"],
                        coordinate_net_ms=net["raw"],
                        coefficient_heads_ms=net["coefficients"],
                        maximum_saved_mesh_difference=deviation,
                        chunks=len(arguments),
                    )
                    key = f"{parameter}/{row['nodes']}/{variant}"
                    raw_samples[key] = {"forward_ms": full[variant], "phase_ms": phases[variant]}
                    rows.append(row)
                    print(f"{key} total={total:.4f} ms, neural={row['neural_ms']:.4f} ms, boundary={row['boundary_ms']:.4f} ms, archive error={deviation:.3g}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "comparison_036_038_local.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "device": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "precision": "float32",
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "warmups_per_method_per_pass": args.warmups,
        "repeats_per_method_per_pass": args.repeats,
        "chunk_size": args.chunk_size,
        "curve_kernel_calls": kernel_status()["calls"] - backend_before,
        "checkpoint_sha256": checkpoint_hashes,
        "samples_ms": raw_samples,
    }
    (args.output / "timing_samples.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--chunk-size", type=int, default=65536)
    parser.add_argument("--output", type=Path, default=EXPERIMENT / "benchmarks/cah_v1_local")
    args = parser.parse_args()
    if args.warmups < 1 or args.repeats < 3 or args.chunk_size < 1:
        parser.error("Use positive warmups and chunk size, and at least three repeats.")
    run(args)


if __name__ == "__main__":
    main()

