"""Run all default formal cases, with an evaluation-only resume mode for 3-D ResMetaMesh."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.utils.gpu_queue import GpuTask, parse_gpu_ids, run_gpu_queue

METHODS = "tfi,pde,meshonet,pimeshonet,hmonet,resmetamesh"


def resmetamesh_comparison_command(dimension, dataset, config_path, config, checkpoint, device_args, *, run_tag="v1"):
    from scripts.train.train_evaluate import existing_evaluation_commands

    [command] = existing_evaluation_commands(
        dimension, [dataset], config_path, config, (), "best", METHODS.rsplit(",", 1)[0], run_tag=run_tag,
    )
    command[command.index("--methods") + 1] = METHODS
    return [
        *command, "--resmetamesh-checkpoint", str(checkpoint),
        "--hmonet-run-tag", run_tag, "--shared-formal-methods",
        "--analysis-only", "--no-skip-missing-checkpoints", *device_args,
    ]


def run_resmetamesh_case(dimension, dataset, seed, run_tag, device, config_path, config):
    """Train and evaluate ResMetaMesh, then compare six saved meshes."""
    from scripts.train.train_evaluate import main as train_evaluate
    from importlib import import_module
    from scripts.evaluate.evaluation_common import EvaluationTasksFailed

    device_args = ["--device", device] if device else []
    print(f"[{dataset}] ResMetaMesh training and evaluation", flush=True)
    adaptation_error = None
    excluded_jobs = set()
    try:
        [summary] = train_evaluate([
            "--dimension", str(dimension), "--dataset", dataset,
            "--models", "resmetamesh", "--evaluate-methods", "resmetamesh",
            "--checkpoint", "final", "--seed", str(seed), "--run-tag", run_tag,
            *device_args,
        ])
        checkpoint = Path(summary["final_checkpoint"]).resolve()
    except EvaluationTasksFailed as error:
        if dimension != 3 or not error.records or any(
            failure.get("stage") != "adaptation" for failure in error.failures
        ):
            raise
        adaptation_error = error
        checkpoint = Path(error.failures[0]["checkpoint"]).resolve()
        excluded_jobs = {
            (failure["case"], failure["parameter"], tuple(failure["shape"]))
            for failure in error.failures
        }
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    print(f"[{dataset}] Six-method comparison from saved meshes", flush=True)
    evaluate = import_module(f"scripts.evaluate.evaluate_{dimension}d")
    comparison_args = resmetamesh_comparison_command(
        dimension, dataset, config_path, config, checkpoint, device_args, run_tag=run_tag,
    )
    if adaptation_error is None:
        evaluate.main(comparison_args)
    else:
        try:
            comparisons = evaluate.main(comparison_args, excluded_jobs=excluded_jobs)
        except EvaluationTasksFailed as error:
            raise EvaluationTasksFailed(
                adaptation_error.failures + error.failures,
                adaptation_error.records + error.records,
            ) from error
        raise EvaluationTasksFailed(
            adaptation_error.failures, adaptation_error.records + comparisons
        ) from adaptation_error
    return 0


def archived_resmetamesh_checkpoint(directory, mesh_name):
    """Read checkpoint provenance only from a verified saved mesh."""
    from src.evaluation.artifacts import file_digest, read_json

    mesh = directory / mesh_name
    metadata = read_json(directory / "generation_metadata.json", {})
    inputs = metadata.get("inputs", {})
    if (
        inputs.get("method") == "ResMetaMesh"
        and inputs.get("checkpoint_sha256")
        and mesh.is_file()
        and metadata.get("file_sha256") == file_digest(mesh)
    ):
        return inputs
    return None


def resume_checkpoint(dataset, archived, explicit):
    """Pin a final.pt by archived content identity, or reject ambiguity."""
    from src.evaluation.artifacts import file_digest
    from src.evaluation.configuration import resolve_path

    signatures = {item["checkpoint_sha256"] for item in archived}
    if len(signatures) > 1:
        raise ValueError(f"{dataset}: saved ResMetaMesh meshes use different checkpoints")
    expected = next(iter(signatures), None)
    if explicit is not None:
        path = resolve_path(explicit).resolve()
        if path.name != "final.pt" or not path.is_file():
            raise FileNotFoundError(f"{dataset}: expected an existing final.pt, got {path}")
        if expected and file_digest(path) != expected:
            raise ValueError(f"{dataset}: requested final.pt differs from saved ResMetaMesh meshes")
        return path

    root = ROOT / "outputs/checkpoints/3D" / dataset / "ResMetaMesh"
    candidates = sorted(path.resolve() for path in root.rglob("final.pt") if path.is_file())
    if expected:
        candidates = [path for path in candidates if file_digest(path) == expected]
        recorded_paths = {
            Path(item["checkpoint"]).resolve() for item in archived if item.get("checkpoint")
        }
        recorded = [path for path in candidates if path in recorded_paths]
        if len(recorded) == 1:
            return recorded[0]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError(f"{dataset}: no final.pt matches the saved evaluation under {root}")
    raise ValueError(
        f"{dataset}: ambiguous final.pt: {[str(path) for path in candidates]}. "
        "Specify a path in --resmetamesh-checkpoints."
    )


def resume_resmetamesh_case(dataset, device, config_path, config, *, explicit_checkpoint=None, dry_run=False, run_tag="v1"):
    """Reuse archived meshes first, then adapt and compare only the needed cases."""
    from scripts.evaluate.evaluation_common import (
        EvaluationTasksFailed, _evaluation_root, method_directory, run_evaluation,
    )
    from src.evaluation.artifacts import read_json
    from src.evaluation.configuration import evaluation_options, load_configuration

    case = config["cases"][dataset]
    shapes = case.get("grid_shapes") or [case.get("grid_shape") or case["train_grid"]]
    targets = {
        (dataset, "default" if value is None else f"{value:g}", tuple(map(int, shape)))
        for value in case.get("values", [None])
        for shape in shapes
    }
    device_args = ["--device", device] if device else []
    raw_command = [
        "--config", str(config_path), "--case", dataset, "--methods", "resmetamesh",
        "--no-skip-missing-checkpoints", *device_args,
    ]

    def run(command, selected):
        if not selected:
            return [], []
        args, settings = load_configuration(3, command)
        try:
            return run_evaluation(
                3, args, {**settings, "stop_on_error": False},
                excluded_jobs=targets - selected,
            ), []
        except EvaluationTasksFailed as error:
            return error.records, error.failures

    def failed_jobs(failures):
        return {
            (failure["case"], failure["parameter"], tuple(failure["shape"]))
            for failure in failures
        }

    raw_args, raw_config = load_configuration(3, raw_command)
    options = evaluation_options(raw_config, case, raw_args)
    raw_directories = {}
    provenance = {}
    protected = set()
    for job in targets:
        name, tag, shape = job
        root = _evaluation_root(
            options["output_root"], 3, name, shape, tag, options["output_layout"]
        )
        raw = method_directory(root, "ResMetaMesh", None, "raw")
        cache = method_directory(root / ".cache", "ResMetaMesh", None)
        raw_directories[job] = raw, cache
        published = archived_resmetamesh_checkpoint(raw, "mesh.npy")
        if published and (raw / "evaluation_result.json").is_file():
            protected.add(job)
        saved = published or archived_resmetamesh_checkpoint(cache, "generation.npz")
        if saved:
            provenance[job] = saved

    checkpoint = resume_checkpoint(dataset, provenance.values(), explicit_checkpoint)
    print(f"[{dataset}] ResMetaMesh checkpoint: {checkpoint}", flush=True)
    raw_command += ["--resmetamesh-checkpoint", str(checkpoint)]
    if dry_run:
        basis = (
            "显式指定（已核对可用的归档校验值）" if explicit_checkpoint is not None else
            "已保存网格的检查点 SHA-256" if provenance else
            "无可核验归档，只有一个 final.pt 候选"
        )
        print(f"  选择依据: {basis}", flush=True)
    archived = set()
    for job, (raw, cache) in raw_directories.items():
        failure = read_json(raw / "adaptation_failure.json", {})
        failed_checkpoint = failure.get("checkpoint")
        failed_current = bool(failure) and (
            not failed_checkpoint or Path(failed_checkpoint).resolve() == checkpoint
        )
        has_mesh = (raw / "mesh.npy").is_file() or (cache / "generation.npz").is_file()
        if failed_current:
            protected.discard(job)
        elif has_mesh:
            archived.add(job)

    if dry_run:
        from src.evaluation.artifacts import digest
        from src.evaluation.configuration import jobs
        from src.evaluation.generation import generation_inputs, saved_generation_matches

        geometries = {}
        if archived and options["reuse_generated_results"]:
            args, settings = load_configuration(3, [*raw_command, "--analysis-only"])
            geometries = {
                (name, tag, shape): geometry
                for name, _, tag, shape, geometry, _ in jobs(3, args, settings)
            }
        blocked = False
        for job in sorted(targets):
            _, tag, shape = job
            raw, cache = raw_directories[job]
            matches = False
            if job in archived and job in geometries:
                # The real resume reads the archive in analysis-only mode, which ignores
                # generator source revisions and checks geometry and checkpoint inputs.
                inputs = generation_inputs(
                    "ResMetaMesh", geometries[job], shape, None, options,
                    checkpoint, args.train_config, None,
                )
                matches = any(
                    saved_generation_matches(
                        directory / filename, read_json(directory / "generation_metadata.json", {}),
                        digest(inputs), inputs, analysis_only=True,
                    )
                    for directory, filename in ((cache, "generation.npz"), (raw, "mesh.npy"))
                )
            if matches:
                action = "复用已保存网格"
            elif job in protected:
                action = "已完成结果与当前输入不兼容，保留并报告"
                blocked = True
            elif job in archived:
                action = "重新适配（网格或输入校验不通过）"
            else:
                action = "重新适配（缺少网格或上次适配失败）"
            print(f"  {tag} | {'x'.join(map(str, shape))} | {action}", flush=True)
        return int(blocked)

    records, cache_failures = run([*raw_command, "--analysis-only"], archived)
    reusable = archived - failed_jobs(cache_failures)
    # An incompatible saved success is reported rather than overwritten.
    failures = [failure for failure in cache_failures if failed_jobs([failure]) & protected]
    pending = targets - reusable - failed_jobs(failures)
    print(f"[{dataset}] ResMetaMesh resume: reused={len(reusable)}, pending={len(pending)}", flush=True)
    new_records, retry_failures = run([*raw_command, "--force-regenerate"], pending)
    records.extend(new_records)
    failures.extend(retry_failures)
    successful = targets - failed_jobs(failures)
    if successful:
        print(f"[{dataset}] Six-method comparison from saved meshes", flush=True)
        command = resmetamesh_comparison_command(3, dataset, config_path, config, checkpoint, device_args, run_tag=run_tag)
        comparisons, comparison_failures = run(command, successful)
        failures.extend(comparison_failures)
        records.extend(comparisons)
    if failures:
        raise EvaluationTasksFailed(failures, records)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension", type=int, choices=(2, 3), required=True)
    devices = parser.add_mutually_exclusive_group()
    devices.add_argument("--device", default=None)
    devices.add_argument("--gpus", nargs="+")
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--hmonet-only", action="store_true", help="Train or evaluate tagged HMONet; reuse the other five formal methods.")
    models.add_argument(
        "--resmetamesh-only", action="store_true",
        help="Train only ResMetaMesh and compare with five existing method results.",
    )
    parser.add_argument(
        "--evaluate-only", action="store_true",
        help="Resume 3-D ResMetaMesh evaluations from final.pt without training.",
    )
    parser.add_argument(
        "--resmetamesh-checkpoints", type=Path, metavar="JSON",
        help="Map dataset names to final.pt paths for evaluation-only resume.",
    )
    parser.add_argument("--dataset", action="append", help="Restrict the batch to named default cases; repeat to select more than one.")
    parser.add_argument("--projection-coefficient-mode", choices=("full", "geometry_only", "location_only"))
    parser.add_argument("--worker-dataset", help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, default=20261030)
    parser.add_argument("--run-tag", default="v1")
    parser.add_argument("--dry-run", action="store_true",
                        help="List tasks without opening datasets or starting training.")
    args = parser.parse_args(argv)
    if args.evaluate_only and not (args.hmonet_only or (args.dimension == 3 and args.resmetamesh_only)):
        parser.error("--evaluate-only requires --hmonet-only or 3-D --resmetamesh-only")
    if args.projection_coefficient_mode and args.resmetamesh_only:
        parser.error("--projection-coefficient-mode requires HMONet training")
    if args.resmetamesh_checkpoints and not args.evaluate_only:
        parser.error("--resmetamesh-checkpoints requires --evaluate-only")
    checkpoints = {}
    if args.resmetamesh_checkpoints:
        args.resmetamesh_checkpoints = args.resmetamesh_checkpoints.resolve()
        checkpoints = json.loads(args.resmetamesh_checkpoints.read_text(encoding="utf-8-sig"))
        if not isinstance(checkpoints, dict) or not all(
            isinstance(path, str) and path for path in checkpoints.values()
        ):
            parser.error("--resmetamesh-checkpoints must map dataset names to final.pt paths")

    from scripts.train.train_evaluate import validate_formal_run_tag
    args.run_tag = validate_formal_run_tag(args.run_tag)
    dimension = f"{args.dimension}D"
    config_path = ROOT / "configs" / dimension / "evaluate.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    datasets = config["evaluation"]["default_cases"]
    if not datasets or len(set(datasets)) != len(datasets):
        raise ValueError(f"{config_path}: expected a nonempty list of unique default cases")
    if args.dataset is not None:
        invalid = set(args.dataset) - set(datasets)
        if invalid:
            parser.error(f"Unknown default dataset(s): {', '.join(sorted(invalid))}")
        datasets = list(dict.fromkeys(args.dataset))
    if args.worker_dataset is not None:
        if (not args.resmetamesh_only or args.gpus
                or args.worker_dataset not in datasets
                or args.worker_dataset not in config["cases"]
                or Path(args.worker_dataset).name != args.worker_dataset):
            parser.error("Invalid ResMetaMesh batch worker arguments")
        if args.evaluate_only:
            return resume_resmetamesh_case(
                args.worker_dataset, args.device, config_path, config,
                explicit_checkpoint=checkpoints.get(args.worker_dataset), run_tag=args.run_tag,
            )
        return run_resmetamesh_case(
            args.dimension, args.worker_dataset, args.seed, args.run_tag,
            args.device, config_path, config,
        )

    commands = {}
    for dataset in datasets:
        if dataset not in config["cases"] or Path(dataset).name != dataset:
            raise ValueError(f"Invalid default case in {config_path}: {dataset!r}")
        command = [
            sys.executable, "-u", "scripts/train/train_evaluate.py",
            "--dimension", str(args.dimension), "--dataset", dataset,
            "--models", "hmonet" if args.hmonet_only else "formal-four", "--evaluate-methods", METHODS,
            "--seed", str(args.seed), "--run-tag", args.run_tag,
        ]
        if args.projection_coefficient_mode:
            command += ["--projection-coefficient-mode", args.projection_coefficient_mode]
        if args.resmetamesh_only:
            command = [
                sys.executable, "-u", "scripts/train/run_formal_batch.py",
                "--dimension", str(args.dimension), "--resmetamesh-only",
                "--worker-dataset", dataset, "--seed", str(args.seed),
                "--run-tag", args.run_tag,
            ]
        if args.evaluate_only:
            command.append("--evaluate-only")
            if args.resmetamesh_checkpoints:
                command += ["--resmetamesh-checkpoints", str(args.resmetamesh_checkpoints)]
        if args.gpus or args.device:
            command += ["--device", "cuda:0" if args.gpus else args.device]
        commands[dataset] = command

    if args.resmetamesh_only and args.evaluate_only and args.dry_run:
        failed = []
        for dataset in datasets:
            print(f"[{dataset}] ResMetaMesh 续评预检", flush=True)
            try:
                status = resume_resmetamesh_case(
                    dataset, args.device or ("cuda:0" if args.gpus else None),
                    config_path, config, explicit_checkpoint=checkpoints.get(dataset),
                    dry_run=True, run_tag=args.run_tag,
                )
                if status:
                    failed.append(dataset)
            except (OSError, ValueError, RuntimeError) as error:
                failed.append(dataset)
                print(f"  未选中 final.pt: {error}", flush=True)
        print("预检需处理: " + (", ".join(failed) if failed else "无"), flush=True)
        preflight_failed = bool(failed)
    else:
        preflight_failed = False

    if args.gpus:
        log_root = ROOT / "outputs/gpu_queue/formal" / (
            Path(dimension) / "resmetamesh"
            if args.resmetamesh_only else Path("batch") / dimension / ("hmonet" if args.hmonet_only else "all")
        ) / f"seed_{args.seed}" / args.run_tag
        if args.evaluate_only:
            log_root /= "resume"
        records = run_gpu_queue(
            [GpuTask(name, command, log_relative_path=Path(name) / "run.log")
             for name, command in commands.items()],
            parse_gpu_ids(args.gpus), cwd=ROOT, log_root=log_root,
            continue_on_error=True, dry_run=args.dry_run,
        )
        if args.dry_run:
            return int(preflight_failed)
        print(f"Queue summary: {log_root / 'queue_summary.json'}", flush=True)
        failed = [record["task"] for record in records if record["status"] != "completed"]
    elif args.dry_run:
        for command in commands.values():
            print(shlex.join(command))
        return int(preflight_failed)
    else:
        failed = []
        for name, command in commands.items():
            print(f"[formal batch] {name}", flush=True)
            if subprocess.run(command, cwd=ROOT).returncode:
                failed.append(name)

    print("Failed datasets: " + (", ".join(failed) if failed else "none"), flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
