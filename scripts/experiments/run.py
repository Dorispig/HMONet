"""Compact entry point for experiment suites.

Examples::

    python scripts/experiments/run.py ex1 rational_affine
    python scripts/experiments/run.py ex1 baseline rational_affine coons_residual --grids 101 201 401
    python scripts/experiments/run.py ex2 all --dataset air_t_ext_1_500_21_21

Dataset, seeds and evaluation grids fall back to the selected suite configs.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.experiments import run_ablations_2d


def _grid_name(value: str) -> str:
    text = str(value).lower().strip()
    if "x" in text:
        parts = text.split("x")
        if len(parts) != 2 or parts[0] != parts[1]:
            raise argparse.ArgumentTypeError("Use N or NxN for a square 2-D grid")
        text = parts[0]
    try:
        size = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Grid size must be an integer") from error
    if size < 2:
        raise argparse.ArgumentTypeError("Grid size must be at least 2")
    return f"{size}x{size}"


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", help="Experiment suite, for example ex1 or ex9")
    parser.add_argument(
        "experiments",
        nargs="*",
        default=["all"],
        help=(
            "Experiment aliases (for example e1_6), canonical names "
            "(for example e1_6_fd0_008), baseline, or all"
        ),
    )
    parser.add_argument("--dimension", choices=(2, 3), type=int, help="Select the spatial dimension for ex1 or ex11.")
    parser.add_argument("--dataset", action="append")
    parser.add_argument("--all-datasets", action="store_true", help="Run all nine formal datasets (ex11).")
    parser.add_argument("--parallel-datasets", action="store_true",
                        help="Let idle GPUs claim tasks from later datasets.")
    parser.add_argument("--seed", "--seeds", dest="seeds", nargs="+", type=int)
    parser.add_argument("--grids", nargs="+", type=_grid_name)
    parser.add_argument("--values", nargs="+", type=float)
    parser.add_argument("--tag", default="default")
    parser.add_argument("--device")
    parser.add_argument(
        "--gpus",
        nargs="+",
        help="Run independent tasks dynamically on the selected GPU IDs.",
    )
    parser.add_argument("--queue-log-root")
    parser.add_argument(
        "--queue-terminal-interval",
        type=int,
        default=500,
        help="Print one complete queued epoch summary every N epochs.",
    )
    parser.add_argument("--standalone", action="store_true", help="For ex11, evaluate a variant without requiring a baseline.")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument(
        "--plots", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--quality-plots",
        nargs="+",
        metavar="METRIC",
        help="Generate only the requested quality figures; use 'all' for every enabled metric.",
    )
    return parser


def command_from_args(args):
    command = [
        "--experiment-set", args.suite,
        "--ablations", *(args.experiments or ["all"]),
        "--run-tag", args.tag,
    ]
    for dataset in args.dataset or ():
        command += ["--dataset", dataset]
    if args.seeds:
        command += ["--seeds", *map(str, args.seeds)]
    if args.grids:
        command += ["--evaluation-grid-shapes", *args.grids]
    if args.values:
        command += ["--evaluation-values", *map(str, args.values)]
    if args.device:
        command += ["--device", args.device]
    if args.gpus:
        command += ["--gpus", *args.gpus]
    if args.parallel_datasets:
        command.append("--parallel-datasets")
    if args.queue_log_root:
        command += ["--queue-log-root", args.queue_log_root]
    command += ["--queue-terminal-interval", str(args.queue_terminal_interval)]
    if not args.plots:
        command.append("--no-evaluation-plots")
    if args.quality_plots:
        command += ["--quality-plots", *args.quality_plots]
    for name in ("standalone", "train_only", "evaluate_only", "force", "dry_run", "continue_on_error"):
        if getattr(args, name):
            command.append("--" + name.replace("_", "-"))
    return command


def main(argv=None):
    arguments = sys.argv[1:] if argv is None else list(argv)
    if arguments and arguments[0] == "ex13":
        from scripts.experiments import run_hard_boundary_3d

        return run_hard_boundary_3d.main(arguments[1:])
    if arguments and arguments[0] == "ex14":
        from scripts.experiments import run_few_shape_comparison_2d

        return run_few_shape_comparison_2d.main(arguments[1:])
    if arguments and arguments[0] in {"ex1", "ex11"}:
        dimension = argparse.ArgumentParser(add_help=False)
        dimension.add_argument("--dimension", type=int, choices=(2, 3), default=2)
        selection, remaining = dimension.parse_known_args(arguments[1:])
        if selection.dimension == 3:
            if arguments[0] == "ex1":
                from scripts.experiments import run_hard_boundary_3d

                return run_hard_boundary_3d.main(["--experiment", "ex1", *remaining])
            from scripts.experiments import run_ex11_3d

            return run_ex11_3d.main(remaining)
        arguments = [arguments[0], *remaining]
    parser = build_parser()
    args = parser.parse_args(arguments)
    if args.dimension is not None:
        parser.error("--dimension is available for ex1 and ex11.")
    if args.standalone and args.suite != "ex11":
        parser.error("--standalone is available for ex11.")
    if args.all_datasets:
        if args.suite != "ex11" or args.dataset:
            parser.error("--all-datasets is available for ex11 and conflicts with --dataset.")
        import yaml

        config = yaml.safe_load((ROOT / "configs/2D/evaluate.yaml").read_text(encoding="utf-8"))
        args.dataset = config["evaluation"]["default_cases"]
    return run_ablations_2d.main(command_from_args(args))


if __name__ == "__main__":
    main()
