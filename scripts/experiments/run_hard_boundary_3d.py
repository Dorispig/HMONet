"""Compare two exact boundary constructions on the same 3-D HMONet protocol."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import time_ns

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.artifacts import file_digest
from src.utils.hmonet_runs import formal_hmonet_artifact
from src.utils.gpu_queue import (
    GpuQueueError,
    GpuQueueInterrupted,
    GpuTask,
    parse_gpu_ids,
    run_gpu_queue,
)

TRAIN_CONFIG = ROOT / "configs/3D/train.yaml"
EVALUATE_CONFIG = ROOT / "configs/3D/evaluate.yaml"
DEFAULT_DATASET = "run_e_ext_2_500_41_41_11"
FORMAL_RESULTS = ROOT / "outputs/results"
VARIANTS = {"baseline": "CCAP", "e1": "coons_residual"}
FIELDS = (
    "dataset", "seed", "grid", "value", "variant", "mapping", "status",
    "interior_mse_vs_pde", "invalid_cells", "invalid_fraction", "pde_invalid_cells",
    "minimum_scaled_jacobian", "raw_boundary_max_error",
    "generation_seconds", "training_seconds", "best_epoch", "checkpoint", "error",
)


def _json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _run(command, *, dry_run):
    print(shlex.join(map(str, command)), flush=True)
    if not dry_run:
        subprocess.run(command, cwd=ROOT, check=True)


def _row(record, meshes, shape, summary, checkpoint):
    if not {"PDE_Winslow", "HMONet"} <= record["metrics"].keys():
        raise ValueError("Missing HMONet or Winslow volume quality.")
    volume = record["metrics"]["HMONet"]
    with np.load(meshes, allow_pickle=False) as bundle:
        nx, ny, nz = map(int, shape.split("x"))
        # The evaluator writes x-fastest flattened coordinates.
        reference = bundle["PDE_Winslow"].reshape(nz, ny, nx, 3).astype(np.float64)
        prediction = bundle["HMONet"].reshape(nz, ny, nx, 3).astype(np.float64)
        mse = np.square(prediction[1:-1, 1:-1, 1:-1] - reference[1:-1, 1:-1, 1:-1]).mean()
    if not np.isfinite(mse):
        raise ValueError("Non-finite interior MSE.")
    invalid = volume["invalid_cells"]
    return {
        "status": "invalid_mesh" if invalid["count"] else "valid",
        "interior_mse_vs_pde": float(mse),
        "invalid_cells": invalid["count"],
        "invalid_fraction": invalid["fraction"],
        "pde_invalid_cells": record["metrics"]["PDE_Winslow"]["invalid_cells"]["count"],
        "minimum_scaled_jacobian": volume["minimum_scaled_jacobian"]["minimum"],
        "raw_boundary_max_error": record["raw_metrics"]["HMONet"]["boundary_max_error"],
        "generation_seconds": record["timings"]["HMONet"]["total_model_seconds"],
        "training_seconds": summary["training_time_seconds"],
        "best_epoch": summary["best_epoch"],
        "checkpoint": str(checkpoint),
    }


def _formal_baseline(dataset, seed, shapes, values):
    """Use the precise v1 checkpoint recorded by all four formal evaluations."""
    root = FORMAL_RESULTS / "3D" / dataset
    cases = []
    for shape in shapes:
        for value in values:
            leaf = root / shape / f"{value:g}"
            result = _json(formal_hmonet_artifact(leaf, "results.json"))
            if (result["case"] != dataset or result["grid_shape"] != list(map(int, shape.split("x")))
                    or result["value"] != value
                    or result["hmonet_mapping_mode"] != "corner_corrected_affine"
                    or result.get("hmonet_run_tag", "v1") != "v1"):
                raise ValueError(f"Incompatible formal CCAP case: {leaf}")
            cases.append((shape, value, leaf, result))

    fingerprints = {result["timings"]["HMONet"]["checkpoint_sha256"]
                    for _, _, _, result in cases}
    if len(fingerprints) != 1:
        raise ValueError(f"The formal v1 evaluations for {dataset} use different checkpoints.")
    checkpoint_root = ROOT / "outputs/checkpoints/3D" / dataset / "HMONet/CCAP/v1"
    if not checkpoint_root.is_dir():
        checkpoint_root = checkpoint_root.parent
    for checkpoint in sorted(checkpoint_root.glob("*/best.pt")):
        if file_digest(checkpoint) in fingerprints:
            summary = _json(checkpoint.with_name("training_summary.json"))
            if summary["seed"] == seed:
                break
    else:
        raise FileNotFoundError(f"No formal v1 best.pt for {dataset}, seed {seed}, matching all archived evaluations.")
    print(f"Reusing archived CCAP results and checkpoint {checkpoint}", flush=True)
    rows = []
    for shape, value, leaf, result in cases:
        meshes = formal_hmonet_artifact(leaf, "generated_meshes.npz")
        if not (leaf / "PDE/mesh.npy").is_file():
            raise FileNotFoundError(leaf / "PDE/mesh.npy")
        rows.append({
            "dataset": dataset, "seed": seed, "variant": "baseline", "mapping": "CCAP",
            "grid": shape, "value": value, **_row(result, meshes, shape, summary, checkpoint),
        })
    return rows


def _write_reports(home, rows, failures, *, raise_on_failure=True):
    home.mkdir(parents=True, exist_ok=True)
    if rows:
        # Update the requested groups while keeping earlier seeds or variants.
        output = home / "comparison.csv"
        keys = ("seed", "variant", "grid", "value")
        if output.exists():
            with output.open(newline="", encoding="utf-8") as stream:
                old = list(csv.DictReader(stream))
            requested = {tuple(str(row[k]) for k in keys) for row in rows}
            rows = [row for row in old if tuple(row[k] for k in keys) not in requested] + rows
        with output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Comparison: {output}", flush=True)
    _write_json(home / "failures.json", failures)
    if failures and raise_on_failure:
        raise SystemExit(f"{len(failures)} failed records. See {home / 'failures.json'}.")


def _run_queued(args, gpu_ids, home, selected):
    suite = args.experiment
    folder = ROOT / "experiments" / suite
    if suite == "ex1":
        folder /= "3D"
    log_root = (args.queue_log_root or folder / "queue_logs").resolve()
    common = ["--experiment", suite, "--dataset", args.dataset, "--device", "cuda:0", "--tag", args.tag]
    if args.epochs is not None:
        common += ["--epochs", str(args.epochs)]
    phase = "train_evaluate"
    if args.train_only:
        phase = "training"
        common.append("--train-only")
    if args.evaluate_only:
        phase = "evaluation"
        common.append("--evaluate-only")
    if not args.dry_run:
        log_root.mkdir(parents=True, exist_ok=True)
    scratch = nullcontext(log_root) if args.dry_run else TemporaryDirectory(dir=log_root)
    with scratch as result_root:
        tasks, results = [], []
        for seed in args.seed:
            for variant in selected:
                result = Path(result_root) / f"{seed}_{variant}.json"
                results.append(result)
                tasks.append(GpuTask(
                    name=f"{suite}/{args.dataset}/{args.tag}/{seed}/{variant}",
                    command=[
                        sys.executable, "-m", "scripts.experiments.run_hard_boundary_3d",
                        variant, *common, "--seed", str(seed), "--worker-result", str(result),
                    ],
                    log_relative_path=(
                        Path(args.dataset) / variant / f"seed_{seed}" / args.tag / f"{phase}.log"
                    ),
                    metadata={"dataset": args.dataset, "seed": seed, "variant": variant},
                ))
        interrupted = None
        try:
            records = run_gpu_queue(
                tasks, gpu_ids, cwd=ROOT, log_root=log_root,
                dry_run=args.dry_run, continue_on_error=True,
                terminal_interval=args.queue_terminal_interval,
            )
        except GpuQueueError as error:
            records = error.records
        except GpuQueueInterrupted as error:
            records = error.records
            interrupted = error
        if args.dry_run:
            return records
        rows, failures = [], []
        for record in records:
            metadata = record.get("metadata", {})
            log = record.get("log")
            result = results[record["index"]]
            if result.is_file():
                try:
                    report = _json(result)
                    rows.extend(report["rows"])
                    failures.extend(report["failures"])
                except (OSError, ValueError, KeyError) as error:
                    failures.append({**metadata, "log": log, "error": str(error)})
            elif record["status"] != "cancelled":
                failures.append({
                    **metadata, "log": log,
                    "error": record.get("error", f"{record['task']}: {record['status']} without a report"),
                })
        if interrupted:
            try:
                _write_reports(home, rows, failures)
            finally:
                raise interrupted
        _write_reports(home, rows, failures)
        return records


def _completed_protocol_run(root, request):
    marker = root / "training_protocol.json"
    checkpoint = root / "checkpoints/best.pt"
    summary = root / "training/training_summary.json"
    if not (marker.is_file() and checkpoint.is_file() and summary.is_file()):
        return False
    try:
        return _json(marker) == request
    except (OSError, ValueError):
        return False


def _can_retry_empty_run(root, home, case):
    """Allow a same-tag retry only after a recorded training failure without weights."""
    if not root.is_dir() or not (home / "failures.json").is_file():
        return False
    if any(root.rglob("*.pt")) or any(root.rglob("*.pth")):
        return False
    if any((root / entry).exists() for entry in (
        "training_protocol.json", "training/training_summary.json"
    )):
        return False
    try:
        return any(
            all(record.get(key) == value for key, value in case.items())
            and (record.get("stage") == "training"
                 or "scripts/train/train_3d.py" in record.get("error", ""))
            for record in _json(home / "failures.json")
        )
    except (OSError, ValueError):
        return False


def _archive_empty_run(root, experiment_root):
    source = root.resolve()
    experiment_root = experiment_root.resolve()
    relative = source.relative_to(experiment_root)
    archive = experiment_root / ".interrupted" / relative.with_name(
        f"{relative.name}_{time_ns()}"
    )
    if source != root or archive.resolve() != archive or not archive.is_relative_to(experiment_root):
        raise ValueError(f"Unexpected incomplete-run directory: {root}")
    archive.parent.mkdir(parents=True, exist_ok=True)
    return root.rename(archive)


def _matching_ex11_e1(profile, request):
    """Reuse a completed ex11 e1 checkpoint only when the training protocols match."""
    tag = profile.get("reuse_ex11_e1_tag")
    if not tag or request["mapping"] != "CCAP":
        return None
    source = (
        ROOT / "experiments/ex11/3D/e1_geometry_only" / request["dataset"]
        / f"seed_{request['seed']}" / tag
    )
    return source if _completed_protocol_run(source, request) else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variants", nargs="*", metavar="VARIANT", help="baseline, e1, or all (default).")
    parser.add_argument("--experiment", choices=("ex1", "ex13"), default="ex13", help=argparse.SUPPRESS)
    parser.add_argument("--dataset")
    parser.add_argument("--seed", "--seeds", nargs="+", type=int)
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--device", help="Run serially on a single device (default: cuda:0).")
    device.add_argument("--gpus", nargs="+", help="Dynamic queue, for example --gpus 0 3 or --gpus 0,3.")
    parser.add_argument("--queue-log-root", type=Path, help="Directory for GPU queue logs and summary.")
    parser.add_argument("--queue-terminal-interval", type=int, default=500)
    parser.add_argument("--worker-result", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--tag", default="v1")
    parser.add_argument("--epochs", type=int, help="Optional shared epoch cap for smoke tests.")
    parser.add_argument("--dry-run", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train-only", action="store_true")
    mode.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args(argv)
    formal = args.experiment == "ex1"
    aliases = {"coons_residual": "e1", "e1_2": "e1"} if formal else {}
    args.variants = [aliases.get(name, name) for name in args.variants]
    if set(args.variants) - {*VARIANTS, "all"}:
        parser.error("Variants must be baseline, e1, or all.")
    if formal and args.epochs is not None:
        parser.error("The formal ex1 comparison uses the formal training budget.")
    cases = yaml.safe_load(EVALUATE_CONFIG.read_text(encoding="utf-8"))["cases"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        parser.error("--tag may contain letters, digits, underscores and hyphens.")
    experiment_root = ROOT / "experiments" / args.experiment
    if formal:
        experiment_root /= "3D"
    profile_path = experiment_root / "configs/geom_v1.yaml"
    profile = yaml.safe_load(profile_path.read_text(encoding="utf-8")) if not formal and args.tag == "geom_v1" else {}
    args.dataset = args.dataset or profile.get("dataset", DEFAULT_DATASET)
    args.seed = args.seed or profile.get("seeds", [20261030])
    if args.dataset not in cases or "_ext_2_" not in args.dataset:
        parser.error("--dataset must be a formal version-2 extrapolation case.")
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive.")
    if len(set(args.seed)) != len(args.seed) or any(seed < 0 for seed in args.seed):
        parser.error("--seed requires distinct nonnegative integers.")
    case = cases[args.dataset]
    shapes = ["x".join(map(str, grid)) for grid in case["grid_shapes"]]
    values = [float(value) for value in case["values"]]
    selected = VARIANTS if not args.variants or "all" in args.variants else args.variants
    selected = dict.fromkeys(selected)
    if formal:
        selected = {"e1": None} if "e1" in selected else {"baseline": None}
    home = experiment_root / "comparisons" / args.dataset / args.tag
    if args.queue_terminal_interval < 1:
        parser.error("--queue-terminal-interval must be positive.")
    if args.gpus:
        try:
            gpu_ids = parse_gpu_ids(args.gpus)
        except ValueError as error:
            parser.error(str(error))
        return _run_queued(args, gpu_ids, home, selected)
    args.device = args.device or "cuda:0"
    train_hash = hashlib.sha256(TRAIN_CONFIG.read_bytes()).hexdigest()
    rows, failures = [], []
    for seed in args.seed:
        if formal and not args.train_only:
            rows.extend(_formal_baseline(args.dataset, seed, shapes, values))
        for variant in selected:
            if formal and variant == "baseline":
                continue
            mapping = VARIANTS[variant]
            root = experiment_root / variant / args.dataset / f"seed_{seed}" / args.tag
            evaluation_root = experiment_root / "eval" / args.dataset / f"seed_{seed}" / args.tag / variant
            request = {
                "dataset": args.dataset, "seed": seed, "mapping": mapping,
                "epochs": args.epochs, "formal_train_config_sha256": train_hash,
            }
            marker = root / "training_protocol.json"
            mode = profile.get("projection_coefficient_mode")
            if mode:
                request["projection_coefficient_mode"] = mode
            source = None if root.exists() else _matching_ex11_e1(profile, request)
            checkpoint = (source or root) / "checkpoints/best.pt"
            summary_path = (source or root) / "training/training_summary.json"
            train = [
                sys.executable, "scripts/train/train_3d.py", "--config", str(TRAIN_CONFIG),
                "--dataset", args.dataset, "--model", "hmonet", "--device", args.device,
                "--seed", str(seed), "--flat-run-root", str(root),
                "--hmonet-mapping-mode", mapping,
            ]
            if mode:
                train += ["--projection-coefficient-mode", mode]
            if args.epochs is not None:
                train += ["--epochs", str(args.epochs)]
            evaluate = [
                sys.executable, "scripts/evaluate/evaluate_3d.py", "--config", str(EVALUATE_CONFIG),
                "--case", args.dataset, "--methods", "pde,hmonet", "--grids", *shapes,
                "--values", *[f"{value:g}" for value in values],
                "--hmonet-checkpoint", str(checkpoint), "--hmonet-mapping-mode", mapping,
                "--hmonet-boundary-projection", "none", "--device", args.device,
                "--output-root", str(evaluation_root), "--output-layout", "case_root",
                "--no-compact-outputs", "--volume-evaluation", "--middle-sections", "z_mid",
            ]
            reference = profile.get("reference_results_root")
            if formal:
                evaluate += ["--reference-results-root", str(FORMAL_RESULTS), "--require-reference-results"]
            elif reference:
                evaluate += ["--reference-results-root", str(ROOT / reference)]
            base = {"dataset": args.dataset, "seed": seed, "variant": variant, "mapping": mapping}
            reusable = source is not None or _completed_protocol_run(root, request)
            retry = formal and not reusable and not args.evaluate_only and _can_retry_empty_run(root, home, base)
            if args.dry_run:
                if reusable:
                    print(f"Reusing {checkpoint}", flush=True)
                elif not args.evaluate_only:
                    if retry:
                        print(f"Archive the prior failed run and retry under {root}", flush=True)
                    _run(train, dry_run=True)
                if not args.train_only:
                    _run(evaluate, dry_run=True)
                continue
            try:
                if reusable:
                    print(f"Reusing {checkpoint}", flush=True)
                elif args.evaluate_only or (root.exists() and not retry):
                    raise ValueError(f"No completed matching training in {root}; check the tag and epoch cap.")
                else:
                    if retry:
                        archived = _archive_empty_run(root, experiment_root)
                        print(f"Archived failed run: {archived}", flush=True)
                    _run(train, dry_run=False)
                    if not checkpoint.is_file():
                        raise FileNotFoundError(checkpoint)
                    _write_json(marker, request)
                summary = _json(summary_path)
                if not args.train_only:
                    try:
                        _run(evaluate, dry_run=False)
                    except subprocess.CalledProcessError as error:
                        eval_error = f"Evaluator exited with status {error.returncode}"
                        failures.append({**base, "error": eval_error})
            except (OSError, ValueError, subprocess.CalledProcessError) as error:
                failures.append({**base, "error": str(error)})
                if not args.train_only:
                    rows.extend({**base, "grid": shape, "value": value,
                                 "status": "failed", "error": str(error)}
                                for shape in shapes for value in values)
                continue
            if args.train_only:
                continue
            for shape in shapes:
                for value in values:
                    row = {**base, "grid": shape, "value": value}
                    try:
                        leaf = evaluation_root / shape / f"{value:g}"
                        row.update(_row(_json(leaf / "results.json"), leaf / "generated_meshes.npz",
                                        shape, summary, checkpoint))
                    except (OSError, ValueError, KeyError) as error:
                        row.update(status="failed", error=str(error))
                        failures.append(row)
                    rows.append(row)
    if args.dry_run:
        return
    if args.worker_result:
        _write_json(args.worker_result, {"rows": rows, "failures": failures})
        if failures:
            for failure in failures:
                print(failure["error"], flush=True)
            raise SystemExit(1)
        return
    _write_reports(home, rows, failures)


if __name__ == "__main__":
    main()
