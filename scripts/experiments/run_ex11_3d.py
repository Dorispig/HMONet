"""Run the 3-D ex11 coefficient-factor ablation on formal HMONet datasets."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import yaml

from scripts.experiments.run_hard_boundary_3d import (
    EVALUATE_CONFIG, ROOT, TRAIN_CONFIG, _json, _row, _run, _write_json, _write_reports,
)
from src.utils.gpu_queue import GpuQueueError, GpuQueueInterrupted, GpuTask, parse_gpu_ids, run_gpu_queue

SUITE = ROOT / "experiments/ex11/3D"
MODES = {"baseline": "full", "e1": "geometry_only", "e2": "location_only"}
FOLDERS = {"baseline": "baseline", "e1": "e1_geometry_only", "e2": "e2_location_only"}


def _case_settings(args, case):
    shapes = args.grids or ["x".join(map(str, shape)) for shape in case["grid_shapes"]]
    values = args.values if args.values is not None else case["values"]
    return shapes, [float(value) for value in values]


def _run_task(args, dataset, seed, variant, case):
    mode = MODES[variant]
    scope = Path(dataset) / f"seed_{seed}" / args.tag
    root = SUITE / FOLDERS[variant] / scope
    evaluation_root = SUITE / "eval" / scope / variant
    checkpoint = root / "checkpoints/best.pt"
    summary_path = root / "training/training_summary.json"
    marker = root / "training_protocol.json"
    shapes, values = _case_settings(args, case)
    request = {
        "dataset": dataset, "seed": seed, "mapping": "CCAP", "projection_coefficient_mode": mode,
        "epochs": args.epochs,
        "formal_train_config_sha256": hashlib.sha256(TRAIN_CONFIG.read_bytes()).hexdigest(),
    }
    train = [
        sys.executable, "scripts/train/train_3d.py", "--config", str(TRAIN_CONFIG),
        "--dataset", dataset, "--model", "hmonet", "--device", args.device,
        "--seed", str(seed), "--flat-run-root", str(root),
        "--hmonet-mapping-mode", "CCAP", "--projection-coefficient-mode", mode,
    ]
    if args.epochs is not None:
        train += ["--epochs", str(args.epochs)]
    evaluate = [
        sys.executable, "scripts/evaluate/evaluate_3d.py", "--config", str(EVALUATE_CONFIG),
        "--case", dataset, "--methods", "pde,hmonet", "--hmonet-checkpoint", str(checkpoint),
        "--hmonet-mapping-mode", "CCAP", "--hmonet-boundary-projection", "none", "--device", args.device,
        "--output-root", str(evaluation_root), "--output-layout", "case_root",
        "--no-compact-outputs", "--volume-evaluation", "--middle-sections", "z_mid",
    ]
    if variant == "e1":
        evaluate += ["--reference-results-root", str(ROOT / "outputs/results"), "--require-reference-results"]
    if args.quality_plots:
        evaluate += ["--quality-plots", *args.quality_plots]
    if not args.plots:
        evaluate.append("--no-plots")
    if args.force:
        evaluate.append("--force-reanalyze")
    base = {"dataset": dataset, "seed": seed, "variant": variant, "mapping": "CCAP"}
    rows, failures = [], []
    try:
        reuse = marker.is_file() and _json(marker) == request and checkpoint.is_file() and summary_path.is_file()
        if args.dry_run:
            state = "reuse training" if reuse else (
                "missing or incompatible training" if args.evaluate_only or root.exists() else "train"
            )
            print(f"[ex11 3D] {dataset}/{variant}/{seed}: {state} | {root}", flush=True)
            if not reuse and not args.evaluate_only:
                _run(train, dry_run=True)
            if not args.train_only:
                _run([*evaluate, "--grids", *shapes, "--values", *[f"{v:g}" for v in values]], dry_run=True)
            return rows, failures
        if reuse:
            print(f"Reusing {checkpoint}", flush=True)
        elif args.evaluate_only or root.exists():
            raise ValueError(f"No completed matching training in {root}; verify the protocol or choose a new tag.")
        else:
            _run(train, dry_run=False)
            if not checkpoint.is_file() or not summary_path.is_file():
                raise FileNotFoundError(f"Training did not publish best.pt and its summary in {root}")
            _write_json(marker, request)
        summary = _json(summary_path)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        failures.append({**base, "error": str(error)})
        return rows, failures
    if variant == "e1":
        from scripts.experiments.ex11_formal_comparison import compare_training
        compare_training(root, summary_path.parent, dataset, 3)
    if args.train_only:
        return rows, failures
    from src.evaluation.artifacts import file_digest, read_json
    from src.evaluation.configuration import build_parser, evaluation_options

    comparison_config = yaml.safe_load(EVALUATE_CONFIG.read_text(encoding="utf-8"))
    desired = evaluation_options(comparison_config, case, build_parser(3).parse_args(evaluate[2:]))
    checkpoint_sha256 = file_digest(checkpoint)
    missing_by_values = {}
    for shape in shapes:
        missing = []
        for value in values:
            leaf = evaluation_root / shape / f"{value:g}"
            record = read_json(leaf / "results.json", {})
            saved = read_json(leaf / "evaluation_parameters.json", {}).get("evaluation", {})
            if (
                args.force
                or record.get("timings", {}).get("HMONet", {}).get("checkpoint_sha256") != checkpoint_sha256
                or record.get("generation_only")
                or not (leaf / "generated_meshes.npz").is_file()
                or not (leaf / "HMONet/CCAP/raw/grid_quality/quality_data.npz").is_file()
                or not (leaf / "HMONet/CCAP/raw/mesh.npy").is_file()
                or any(saved.get(key) != desired.get(key) for key in (
                    "save_plots", "save_png", "save_pdf", "quality_plot_metrics", "quality_metrics",
                    "volume_evaluation", "middle_sections", "exact_boundary_overlay",
                ))
            ):
                missing.append(value)
            else:
                print(f"Reuse evaluation: {leaf}", flush=True)
        if missing:
            missing_by_values.setdefault(tuple(missing), []).append(shape)
    for missing, pending_shapes in missing_by_values.items():
        try:
            _run([*evaluate, "--grids", *pending_shapes, "--values", *[f"{v:g}" for v in missing]], dry_run=False)
        except subprocess.CalledProcessError as error:
            failures.append({**base, "error": f"Evaluator exited with status {error.returncode}"})
    from scripts.experiments.ex11_formal_comparison import publish_joint_comparison
    for shape in shapes:
        for value in values:
            row = {**base, "grid": shape, "value": value}
            try:
                row.update(_row(root, evaluation_root, shape, value, summary))
                if variant == "e1":
                    publish_joint_comparison(
                        evaluation_root / shape / f"{value:g}", dataset, 3,
                        comparison_config, force=args.force,
                    )
            except (OSError, ValueError, KeyError) as error:
                row.update(status="failed", error=str(error))
                failures.append(row)
            rows.append(row)
    return rows, failures


def _queue(args, tasks, gpu_ids, rows_by_dataset, failures_by_dataset):
    logs = (args.queue_log_root or SUITE / "queue_logs").resolve()
    if not args.dry_run:
        logs.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=None if args.dry_run else logs) as scratch:
        jobs, result_paths = [], []
        for index, (dataset, seed, variant) in enumerate(tasks):
            result = Path(scratch) / f"{index}.json"
            result_paths.append(result)
            command = [
                sys.executable, "-m", "scripts.experiments.run", "ex11", variant, "--dimension", "3",
                "--dataset", dataset, "--seed", str(seed), "--tag", args.tag, "--device", "cuda:0",
                "--worker-result", str(result),
            ]
            for name in ("grids", "values", "quality_plots"):
                values = getattr(args, name)
                if values is not None:
                    command += ["--" + name.replace("_", "-"), *map(str, values)]
            if args.epochs is not None:
                command += ["--epochs", str(args.epochs)]
            for name in ("train_only", "evaluate_only", "force"):
                if getattr(args, name):
                    command.append("--" + name.replace("_", "-"))
            if not args.plots:
                command.append("--no-plots")
            phase = "training" if args.train_only else "evaluation" if args.evaluate_only else "train_evaluate"
            jobs.append(GpuTask(
                name=f"ex11/3D/{dataset}/{variant}/{seed}",
                command=command,
                log_relative_path=Path(dataset) / variant / f"seed_{seed}" / args.tag / f"{phase}.log",
                metadata={"dataset":dataset, "seed":seed, "variant":variant},
            ))
        interrupted = None
        try:
            records = run_gpu_queue(
                jobs, gpu_ids, cwd=ROOT, log_root=logs, dry_run=args.dry_run,
                continue_on_error=args.continue_on_error, terminal_interval=args.queue_terminal_interval,
            )
        except (GpuQueueError, GpuQueueInterrupted) as error:
            records = error.records
            if isinstance(error, GpuQueueInterrupted):
                interrupted = error
        if args.dry_run:
            return
        for record in records:
            metadata = record["metadata"]
            dataset = metadata["dataset"]
            result = result_paths[record["index"]]
            if result.is_file():
                report = _json(result)
                rows_by_dataset[dataset].extend(report["rows"])
                failures_by_dataset[dataset].extend(report["failures"])
            elif record["status"] != "cancelled":
                failures_by_dataset[dataset].append({
                    **metadata, "log": record.get("log"),
                    "error": record.get("error") or "Worker did not publish a result.",
                })
        return interrupted


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variants", nargs="*", metavar="{baseline,e1,e2,all}")
    parser.add_argument("--dataset", action="append")
    parser.add_argument("--all-datasets", action="store_true")
    parser.add_argument("--seed", "--seeds", nargs="+", type=int, default=[20261030])
    parser.add_argument("--tag", default="v1")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--grids", nargs="+")
    parser.add_argument("--values", nargs="+", type=float)
    parser.add_argument("--plots", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--quality-plots", nargs="+")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--force", action="store_true", help="Reanalyze the selected evaluation grids.")
    parser.add_argument("--parallel-datasets", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--queue-log-root", type=Path)
    parser.add_argument("--queue-terminal-interval", type=int, default=500)
    parser.add_argument("--worker-result", type=Path, help=argparse.SUPPRESS)
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--device")
    device.add_argument("--gpus", nargs="+")
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--train-only", action="store_true")
    phase.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args(argv)
    from scripts.experiments.run_ablation_2d import validate_run_tag

    try:
        args.tag = validate_run_tag(args.tag)
        gpu_ids = parse_gpu_ids(args.gpus) if args.gpus else None
    except ValueError as error:
        parser.error(str(error))
    args.device = args.device or "cuda:0"
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive.")
    if args.queue_terminal_interval < 1:
        parser.error("--queue-terminal-interval must be positive.")
    if len(set(args.seed)) != len(args.seed) or any(seed < 0 for seed in args.seed):
        parser.error("--seed requires distinct nonnegative integers.")
    if set(args.variants) - (MODES.keys() | {"all"}):
        parser.error("Select baseline, e1, e2, or all.")
    if args.all_datasets and args.dataset:
        parser.error("--all-datasets and --dataset are mutually exclusive.")
    if args.grids and any(
        not (len(shape.split("x")) == 3 and all(n.isdigit() and int(n) >= 3 for n in shape.split("x")))
        for shape in args.grids
    ):
        parser.error("--grids requires shapes such as 41x41x11, with at least three nodes per axis.")
    config = yaml.safe_load(EVALUATE_CONFIG.read_text(encoding="utf-8"))
    cases = config["cases"]
    default_cases = config["evaluation"]["default_cases"]
    datasets = list(dict.fromkeys(args.dataset or (default_cases if args.all_datasets else default_cases[:1])))
    if set(datasets) - set(default_cases):
        parser.error("Choose a case from the nine formal version-2 extrapolation datasets.")
    if args.values and len(datasets) != 1:
        parser.error("--values is only valid for a single dataset.")
    selection = args.variants or ["all"]
    variants = list(dict.fromkeys(v for item in selection for v in (("e1","e2") if item=="all" else (item,))))
    tasks = [(dataset, seed, variant) for dataset in datasets for variant in variants for seed in args.seed]
    if args.worker_result and (gpu_ids or len(tasks) != 1):
        parser.error("A worker must receive exactly one serial task.")
    rows = {dataset: [] for dataset in datasets}
    failures = {dataset: [] for dataset in datasets}
    interrupted = None
    if gpu_ids:
        interrupted = _queue(args, tasks, gpu_ids, rows, failures)
    else:
        for dataset, seed, variant in tasks:
            task_rows, task_failures = _run_task(args, dataset, seed, variant, cases[dataset])
            rows[dataset].extend(task_rows)
            failures[dataset].extend(task_failures)
            if task_failures and not args.continue_on_error:
                break
    if args.dry_run:
        return
    if args.worker_result:
        _write_json(args.worker_result, {"rows": rows[dataset], "failures": failures[dataset]})
    else:
        for dataset in datasets:
            if rows[dataset] or failures[dataset]:
                home = SUITE / "comparisons" / dataset / args.tag
                _write_reports(home, rows[dataset], failures[dataset], raise_on_failure=False)
    if interrupted:
        raise interrupted
    count = sum(map(len, failures.values()))
    if count:
        raise SystemExit(f"ex11 3D ended with {count} failed records. See the per-dataset reports and queue logs.")
