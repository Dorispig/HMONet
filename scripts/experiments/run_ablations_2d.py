"""Run multiple or all 2-D ablation experiments with shared options."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime
import json
from pathlib import Path
import re
import sys
import time
import traceback

import yaml


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.experiments import run_ablation_2d
from src.utils.gpu_queue import (
    GpuQueueError,
    GpuQueueInterrupted,
    GpuTask,
    parse_gpu_ids,
    run_gpu_queue,
)
from src.utils.run_status import ablation_process_status, print_completion_summary


ALL_ABLATIONS = run_ablation_2d.ABLATIONS
DATASET_FIRST_SUITES = {"ex11", "ex12"}


def _natural_experiment_key(path: Path):
    """Sort e2 before e10 while retaining deterministic name ordering."""
    return tuple(
        int(part) if part.isdigit() else part
        for part in re.split(r"(\d+)", path.name)
    )


def _experiment_aliases(experiment_root: Path, available: tuple[str, ...]) -> dict[str, str]:
    """Return stable short CLI aliases without renaming result directories.

    ``e1_2_fd0_001`` is addressed as ``e1_2``.  Definitions whose directory
    names predate the numbered convention can declare ``cli_alias`` in their
    local YAML file.  The canonical directory name remains the storage and
    fingerprint identity, preserving all existing results.
    """
    aliases: dict[str, str] = {}
    for canonical in available:
        definition = experiment_root / canonical / "experiment.yaml"
        declared = run_ablation_2d._load_yaml_mapping(definition).get("cli_alias")
        if declared:
            alias = str(declared)
        else:
            match = re.match(r"^(e\d+(?:_\d+)?)(?:_|$)", canonical)
            if not match:
                continue
            alias = match.group(1)
        if alias in aliases and aliases[alias] != canonical:
            raise ValueError(
                f"Duplicate short experiment alias {alias!r}: "
                f"{aliases[alias]!r}, {canonical!r}"
            )
        aliases[alias] = canonical
    return aliases


def resolve_experiment_aliases(
    values: list[str], experiment_root: Path, available: tuple[str, ...]
) -> list[str]:
    """Translate documented short aliases to canonical experiment directories."""
    aliases = _experiment_aliases(experiment_root, available)
    return [aliases.get(value, value) for value in values]


def resolve_ablations(
    values: list[str], available: tuple[str, ...] | list[str] | None = None
) -> list[str]:
    """Resolve experiments while allowing one explicit canonical baseline run."""
    experiments = list(available if available is not None else ALL_ABLATIONS)
    if not values:
        return experiments
    if len(set(values)) != len(values):
        raise ValueError("Ablation names must not contain duplicates")
    include_baseline = run_ablation_2d.BASELINE_ABLATION in values
    if "all" in values:
        allowed = {"all", run_ablation_2d.BASELINE_ABLATION}
        invalid = [value for value in values if value not in allowed]
        if invalid:
            raise ValueError(
                "Use 'all' alone, 'baseline all', or list individual experiments"
            )
        return (
            [run_ablation_2d.BASELINE_ABLATION] if include_baseline else []
        ) + experiments
    unknown = [
        value
        for value in values
        if value != run_ablation_2d.BASELINE_ABLATION and value not in experiments
    ]
    if unknown:
        raise ValueError(f"Unknown ablations: {', '.join(unknown)}")
    selected_experiments = [
        value for value in values if value != run_ablation_2d.BASELINE_ABLATION
    ]
    return (
        [run_ablation_2d.BASELINE_ABLATION] if include_baseline else []
    ) + selected_experiments


def _shared_declared_config(
    experiment_root: Path, ablations: list[str], key: str
) -> Path | None:
    """Resolve one shared config declared consistently by selected experiments."""
    declared = []
    for ablation in ablations:
        definition = experiment_root / ablation / "experiment.yaml"
        value = run_ablation_2d.declared_config_path(definition, key)
        if value is not None and value not in declared:
            declared.append(value)
    if len(declared) > 1:
        rendered = ", ".join(str(path) for path in declared)
        raise ValueError(
            f"Selected ablations declare different {key} files: {rendered}"
        )
    return declared[0] if declared else None


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ablations",
        nargs="+",
        default=["all"],
        help=(
            "Short experiment aliases or canonical names, 'all', or an explicit 'baseline' followed by "
            "one or more experiments/'all'. Available experiments: "
            + ", ".join(ALL_ABLATIONS)
        ),
    )
    parser.add_argument(
        "--dataset",
        action="append",
        help="Dataset name/path; repeat for multiple datasets. Config defaults apply when omitted.",
    )
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument(
        "--evaluation-grid-shapes",
        "--grid-shapes",
        dest="evaluation_grid_shapes",
        nargs="+",
        metavar="NXxNY",
    )
    parser.add_argument("--evaluation-values", nargs="+", type=float)
    parser.add_argument(
        "--evaluation-plots",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Generate mesh visualizations and mesh-comparison figures (default: enabled).",
    )
    parser.add_argument(
        "--quality-plots",
        nargs="+",
        metavar="METRIC",
        help=(
            "Opt in to quality figures: 'all' or selected metric names such as "
            "scaled_jacobian max_angle. Default: summaries only, no quality figures."
        ),
    )
    parser.add_argument("--experiment-set", default=run_ablation_2d.DEFAULT_EXPERIMENT_SET)
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--baseline-config",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--evaluate-config",
        type=Path,
        default=None,
    )
    parser.add_argument("--experiment-root", type=Path)
    parser.add_argument("--run-tag", default="default")
    parser.add_argument("--device")
    parser.add_argument(
        "--gpus",
        nargs="+",
        help="Dynamic GPU queue, for example --gpus 0 1 2 3 or --gpus 0,1,2,3.",
    )
    parser.add_argument(
        "--queue-log-root",
        type=Path,
        help="Directory for one log per dynamically scheduled task.",
    )
    parser.add_argument(
        "--queue-terminal-interval",
        type=int,
        default=500,
        help="Print one complete queued epoch summary every N epochs.",
    )
    parser.add_argument("--standalone", action="store_true")
    parser.add_argument("--parallel-datasets", action="store_true",
                        help="Let idle GPUs claim tasks from later datasets.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    return parser


def _forward_common_arguments(args, ablation: str) -> list[str]:
    baseline_config = getattr(
        args,
        "baseline_config",
        getattr(args, "train_config", ROOT / "experiments" / run_ablation_2d.DEFAULT_EXPERIMENT_SET / "baseline/experiment.yaml"),
    )
    command = [
        "--ablation",
        ablation,
        "--config",
        str(args.config),
        "--baseline-config",
        str(baseline_config),
        "--evaluate-config",
        str(args.evaluate_config),
        "--experiment-root",
        str(args.experiment_root),
        "--run-tag",
        args.run_tag,
    ]
    if getattr(args, "experiment_set", None) == "ex11":
        command += ["--experiment-set", args.experiment_set]
    for dataset in args.dataset or []:
        command += ["--dataset", dataset]
    if args.seeds:
        command += ["--seeds", *map(str, args.seeds)]
    if getattr(args, "evaluation_grid_shapes", None):
        command += [
            "--evaluation-grid-shapes",
            *map(str, args.evaluation_grid_shapes),
        ]
    if getattr(args, "evaluation_values", None):
        command += ["--evaluation-values", *map(str, args.evaluation_values)]
    if not getattr(args, "evaluation_plots", True):
        command.append("--no-evaluation-plots")
    if getattr(args, "quality_plots", None):
        command += ["--quality-plots", *map(str, args.quality_plots)]
    if args.device:
        command += ["--device", args.device]
    for flag in (
        "dry_run",
        "train_only",
        "evaluate_only",
        "force",
        "continue_on_error",
    ):
        if getattr(args, flag):
            command.append("--" + flag.replace("_", "-"))
    if getattr(args, "standalone", False):
        command.append("--standalone")
    return command


def _write_batch_summary(args, summary):
    if args.dry_run:
        return
    output = args.experiment_root.resolve() / "batch_runs"
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{args.run_tag}.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def _configured_variants(args, ablation: str):
    if ablation == run_ablation_2d.BASELINE_ABLATION:
        return [run_ablation_2d.Variant("baseline", "baseline", ())]
    definition_path = args.experiment_root / ablation / "experiment.yaml"
    definition = run_ablation_2d._load_yaml_mapping(definition_path)
    variants = run_ablation_2d.variants_from_definition(
        definition, getattr(args, "variant_overrides", None)
    )
    if not variants:
        raise ValueError(
            f"{definition_path} must explicitly declare at least one variant"
        )
    return variants


def _ablation_task_metadata(args, ablation: str, dataset: str, variant, seed: int):
    """Describe one concrete train/evaluate process without a hash directory."""
    root = args.experiment_root.resolve()
    destination = (
        run_ablation_2d.baseline_directory(root, dataset, seed, args.run_tag)
        if ablation == run_ablation_2d.BASELINE_ABLATION
        else run_ablation_2d.run_directory(
            root, ablation, dataset, variant.name, seed, args.run_tag
        )
    )
    return {
        "ablation": ablation,
        "dataset": dataset,
        "experiment": variant.name,
        "seed": int(seed),
        "run_tag": args.run_tag,
        "manifest_path": str(destination / "run_manifest.json"),
        "failure_path": str(destination / "failure.json"),
        "train_requested": not args.evaluate_only,
        "evaluation_requested": not args.train_only,
    }


def _task_name(ablation: str, dataset: str, variant, seed: int) -> str:
    return f"{ablation}__{dataset}__{variant.name}__seed_{int(seed)}"


def _dataset_scopes(args, config):
    datasets = args.dataset or config.get("datasets", [])
    if args.experiment_set not in DATASET_FIRST_SUITES or len(datasets) < 2:
        return [args]
    scopes = []
    for dataset in datasets:
        scope = copy.copy(args)
        scope.dataset = [str(dataset)]
        scopes.append(scope)
    return scopes


def _expected_serial_tasks(args, selected, config, experiment_records):
    """Return one status record per requested dataset/variant/seed process."""
    by_ablation = {
        (record.get("dataset"), record["ablation"]): record
        for record in experiment_records
    }
    datasets = args.dataset or config.get("datasets", [])
    seeds = args.seeds or config.get("seeds", [])
    tasks = []
    serial_jobs = (
        (dataset, ablation)
        for scope in _dataset_scopes(args, config)
        for ablation in selected
        for dataset in (scope.dataset or datasets)
    )
    for dataset, ablation in serial_jobs:
        outer = by_ablation.get(
            (str(dataset), ablation), by_ablation.get((None, ablation), {})
        )
        # A baseline-compatibility error is raised after the runnable work.
        completed_despite_report_error = bool(outer.get("tasks_completed"))
        status = (
            "dry_run"
            if args.dry_run
            else "completed" if completed_despite_report_error
            else outer.get("status", "not-run")
        )
        label = run_ablation_2d.dataset_name(
            run_ablation_2d.resolve_dataset(str(dataset))
        )
        for variant in _configured_variants(args, ablation):
            for seed in seeds:
                record = {
                    "task": _task_name(ablation, label, variant, int(seed)),
                    "status": status,
                    "metadata": _ablation_task_metadata(
                        args, ablation, label, variant, int(seed)
                    ),
                }
                if outer.get("error") and not completed_despite_report_error:
                    record["error"] = outer["error"]
                tasks.append(record)
    return tasks


def _attach_and_print_completion_summary(summary, task_records, *, title):
    """Persist and render the per-process train/evaluate state once."""
    processes = [ablation_process_status(record) for record in task_records]
    summary["processes"] = processes
    print_completion_summary(processes, title=title)
    return summary


def _build_gpu_tasks(args, selected, datasets, seeds):
    """Expand every experiment/dataset/seed/variant into one GPU task."""
    tasks = []
    phase_log_name = (
        "training.log"
        if args.train_only
        else "evaluation.log" if args.evaluate_only else "train_evaluate.log"
    )
    pairs = (
        [(dataset, ablation) for dataset in datasets for ablation in selected]
        if getattr(args, "parallel_datasets", False)
        else [(dataset, ablation) for ablation in selected for dataset in datasets]
    )
    for dataset, ablation in pairs:
        variants = _configured_variants(args, ablation)
        for variant in variants:
            for seed in seeds:
                worker_args = copy.copy(args)
                worker_args.dataset = [str(dataset)]
                worker_args.seeds = [int(seed)]
                worker_args.device = "cuda:0"
                worker_args.gpus = None
                dataset_path = run_ablation_2d.resolve_dataset(str(dataset))
                dataset_label = run_ablation_2d.dataset_name(dataset_path)
                fingerprint, _ = run_ablation_2d.effective_training_identity(
                    worker_args, dataset_path, variant, int(seed)
                )
                command = [
                    sys.executable,
                    str(ROOT / "scripts/experiments/run_ablation_2d.py"),
                    *_forward_common_arguments(worker_args, ablation),
                    "--variants",
                    variant.name,
                    "--defer-finalization",
                ]
                metadata = _ablation_task_metadata(
                    args, ablation, dataset_label, variant, int(seed)
                )
                metadata["training_fingerprint"] = fingerprint
                tasks.append(
                    GpuTask(
                        name=_task_name(
                            ablation, dataset_label, variant, int(seed)
                        ),
                        command=command,
                        log_relative_path=(
                            Path(dataset_label)
                            / variant.name
                            / f"seed_{seed}"
                            / args.run_tag
                            / phase_log_name
                        ),
                        clear_log_directory=True,
                        metadata=metadata,
                    )
                )
    return tasks


def _run_dynamic_gpu_queue(args, selected, config):
    if args.device:
        raise ValueError("Use either --device for serial execution or --gpus for the queue")
    gpu_ids = parse_gpu_ids(args.gpus)
    datasets = args.dataset or config.get("datasets", [])
    seeds = args.seeds or config.get("seeds", [])
    if not datasets or not seeds:
        raise ValueError("The GPU queue requires at least one dataset and one seed")
    scopes = [args] if args.parallel_datasets else _dataset_scopes(args, config)
    dataset_first = len(scopes) > 1
    log_root = args.queue_log_root or args.experiment_root / "queue_logs"
    records = []
    finalize_records = []
    finalization_errors = []
    queue_error = None
    for scope in scopes:
        tasks = _build_gpu_tasks(scope, selected, scope.dataset or datasets, seeds)
        dataset = tasks[0].metadata["dataset"] if dataset_first else None
        if dataset is not None:
            print(f"\n=== Dataset: {dataset} ===", flush=True)
        summary_name = f"{dataset}/queue_summary.json" if dataset else "queue_summary.json"
        try:
            scoped_records = run_gpu_queue(
                tasks,
                gpu_ids,
                cwd=ROOT,
                log_root=log_root,
                continue_on_error=args.continue_on_error,
                dry_run=args.dry_run,
                terminal_interval=args.queue_terminal_interval,
                summary_name=summary_name,
            )
        except (GpuQueueError, GpuQueueInterrupted) as error:
            queue_error = error
            scoped_records = error.records
        index_offset = len(records)
        records.extend(
            {**record, "index": index_offset + record["index"]}
            for record in scoped_records
        )
        if queue_error is not None:
            break
        if args.dry_run:
            continue

        # Workers defer reporting. Finalize successful datasets individually,
        # including when a single queue dispatches tasks from multiple datasets.
        final_scopes = (
            _dataset_scopes(args, config) if args.parallel_datasets else [scope]
        )
        for final_scope in final_scopes:
            name = final_scope.dataset[0] if len(final_scope.dataset or []) == 1 else dataset
            scoped = [
                record for record in scoped_records
                if name is None or record["metadata"]["dataset"] == name
            ]
            if not scoped or any(record["status"] != "completed" for record in scoped):
                continue
            try:
                for ablation in selected:
                    finalize_args = copy.copy(final_scope)
                    finalize_args.force = False
                    finalize_args.device = "cuda:0"
                    finalize_args.gpus = None
                    command = _forward_common_arguments(finalize_args, ablation)
                    print(f"\n=== Finalizing ablation: {ablation} ===", flush=True)
                    completed = run_ablation_2d.main(command)
                    finalize_records.append(
                        {"ablation": ablation, "dataset": name, "run_count": len(completed)}
                    )
            except Exception as error:
                finalization_errors.append(
                    {"dataset": name, "error": repr(error), "traceback": traceback.format_exc()}
                )
                if not args.continue_on_error:
                    break
        if finalization_errors and not args.continue_on_error:
            break

    failed = any(record["status"] == "failed" for record in records)
    if args.dry_run and queue_error is None:
        summary = {
            "run_tag": args.run_tag,
            "selected_ablations": selected,
            "status": "dry_run",
            "tasks": records,
        }
        return _attach_and_print_completion_summary(
            summary, records, title="Ablation GPU queue dry-run summary"
        )
    summary = {
        "run_tag": args.run_tag,
        "selected_ablations": selected,
        "status": (
            "interrupted" if isinstance(queue_error, GpuQueueInterrupted)
            else "failed" if queue_error
            else "completed_with_failures" if failed
            else "failed_finalization" if finalization_errors
            else "completed"
        ),
        "gpu_ids": gpu_ids,
        "tasks": records,
        "finalization": finalize_records,
    }
    if queue_error is not None:
        summary["queue_error"] = str(queue_error)
    if finalization_errors:
        summary["finalization_errors"] = finalization_errors
    _attach_and_print_completion_summary(
        summary, records, title="Ablation GPU queue completion summary"
    )
    _write_batch_summary(args, summary)
    if queue_error is not None:
        raise queue_error
    if finalization_errors:
        raise RuntimeError("; ".join(item["error"] for item in finalization_errors))
    return summary


def main(argv=None):
    args = build_parser().parse_args(argv)
    run_ablation_2d.validate_experiment_set_name(args.experiment_set)
    args.run_tag = run_ablation_2d.validate_run_tag(args.run_tag)
    suite_root = (ROOT / "experiments" / args.experiment_set).resolve()
    if args.experiment_set == "ex11":
        suite_root /= "2D"
    args.experiment_root = (args.experiment_root or suite_root).resolve()
    args.config = run_ablation_2d.suite_configuration_path(suite_root, args.run_tag, args.config)
    if args.train_only and args.evaluate_only:
        raise ValueError("--train-only and --evaluate-only are mutually exclusive")
    config = run_ablation_2d._load_yaml_mapping(args.config)
    profile_variants = config.get("variant_overrides")
    available = tuple(
        path.name
        for path in sorted(args.experiment_root.iterdir(), key=_natural_experiment_key)
        if (
            path.is_dir()
            and path.name != run_ablation_2d.BASELINE_ABLATION
            and (path / "experiment.yaml").is_file()
            and (profile_variants is None or path.name in profile_variants)
        )
    )
    args.ablations = resolve_experiment_aliases(args.ablations, args.experiment_root, available)
    selected = resolve_ablations(args.ablations, available)
    if (
        run_ablation_2d.BASELINE_ABLATION in selected
        and not (suite_root / "baseline/experiment.yaml").is_file()
    ):
        raise FileNotFoundError(
            f"Baseline configuration not found: {suite_root / 'baseline/experiment.yaml'}"
        )
    args.baseline_config = (
        args.baseline_config
        or _shared_declared_config(
            args.experiment_root, selected, "baseline_config"
        )
        or suite_root / "baseline/experiment.yaml"
    ).resolve()
    args.evaluate_config = (
        args.evaluate_config
        or _shared_declared_config(
            args.experiment_root, selected, "evaluation_config"
        )
        or (
            suite_root / "baseline/evaluate.yaml"
            if (suite_root / "baseline/evaluate.yaml").is_file()
            else ROOT / "configs/2D/evaluate.yaml"
        )
    ).resolve()
    run_ablation_2d.apply_training_profile(args, config)
    run_ablation_2d.apply_suite_evaluation_grid_defaults(args, config)
    if args.standalone and run_ablation_2d.BASELINE_ABLATION in selected:
        raise ValueError("--standalone requires selecting variants without baseline")
    if args.gpus:
        # GPU-queue dry-runs do not enter the individual worker process, so
        # perform the same non-blocking portability preview here.
        if args.dry_run:
            for ablation in selected:
                preview_args = copy.copy(args)
                preview_args.ablation = ablation
                run_ablation_2d.report_dry_run_output_paths(
                    preview_args,
                    config,
                    _configured_variants(args, ablation),
                )
        return _run_dynamic_gpu_queue(args, selected, config)
    started = datetime.now()
    records = []
    failures = []
    baseline_compatibility_failures = []
    scopes = _dataset_scopes(args, config)
    for scope in scopes:
        dataset = scope.dataset[0] if len(scopes) > 1 else None
        if dataset is not None:
            print(f"\n=== Dataset: {dataset} ===", flush=True)
        for ablation in selected:
            command = _forward_common_arguments(scope, ablation)
            print(f"\n=== Running ablation: {ablation} ===", flush=True)
            begin = time.perf_counter()
            try:
                completed = run_ablation_2d.main(command)
                records.append(
                    {
                        "ablation": ablation,
                        "dataset": dataset,
                        "status": "completed",
                        "run_count": len(completed),
                        "elapsed_seconds": time.perf_counter() - begin,
                        "arguments": command,
                    }
                )
            except Exception as error:
                failure = {
                    "ablation": ablation,
                    "dataset": dataset,
                    "status": "failed",
                    "error": repr(error),
                    "traceback": traceback.format_exc(),
                    "elapsed_seconds": time.perf_counter() - begin,
                    "arguments": command,
                }
                failure["tasks_completed"] = isinstance(
                    error, run_ablation_2d.BaselineCompatibilityError
                )
                records.append(failure)
                failures.append(failure)
                if isinstance(error, run_ablation_2d.BaselineCompatibilityError):
                    # The individual experiment has already completed every variant's
                    # training and per-model evaluation. Defer this scientific-validity
                    # error so the remaining selected ablations can also finish.
                    baseline_compatibility_failures.append(failure)
                    continue
                if not args.continue_on_error:
                    summary = {
                        "run_tag": args.run_tag,
                        "selected_ablations": selected,
                        "started_at": started.isoformat(timespec="seconds"),
                        "finished_at": datetime.now().isoformat(timespec="seconds"),
                        "status": "failed",
                        "experiments": records,
                    }
                    _attach_and_print_completion_summary(
                        summary,
                        _expected_serial_tasks(args, selected, config, records),
                        title="Ablation serial completion summary",
                    )
                    _write_batch_summary(args, summary)
                    raise
    summary = {
        "run_tag": args.run_tag,
        "selected_ablations": selected,
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "status": "completed_with_failures" if failures else "completed",
        "experiments": records,
    }
    _attach_and_print_completion_summary(
        summary,
        _expected_serial_tasks(args, selected, config, records),
        title="Ablation serial completion summary",
    )
    _write_batch_summary(args, summary)
    if baseline_compatibility_failures:
        names = ", ".join(
            item["ablation"] for item in baseline_compatibility_failures
        )
        raise run_ablation_2d.BaselineCompatibilityError(
            "Baseline configuration mismatch affected these ablations: "
            f"{names}. All selected ablations finished their runnable training "
            "and per-model evaluation; baseline comparison and aggregate "
            "evaluation were skipped. See each experiment's "
            "baseline_compatibility_errors.json."
        )
    return summary


if __name__ == "__main__":
    main()
