"""Compare HMONet and ResMetaMesh on few-shape 2D datasets."""

from __future__ import annotations

import argparse
import traceback

from scripts.train.train_evaluate import main as train_evaluate
from scripts.train.train_evaluate import validate_formal_run_tag

DATASET = "run_ext_3_10_41_41"
BATCH_DATASETS = (
    "air_t_ext_3_10_41_41",
    "air_t_ext_3_50_41_41",
    "air_t_ext_3_100_41_41",
    "run_ext_3_50_41_41",
    "run_ext_3_100_41_41",
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", nargs="?", choices=("all",), default="all")
    parser.add_argument("--seed", type=int, default=20261030)
    parser.add_argument("--tag", default="v1")
    datasets = parser.add_mutually_exclusive_group()
    datasets.add_argument("--batch", action="store_true", help="Run all five additional datasets.")
    datasets.add_argument("--dataset", choices=(DATASET, *BATCH_DATASETS),
                          help="Run only the selected dataset.")
    devices = parser.add_mutually_exclusive_group()
    devices.add_argument("--device", help="Device for serial training and evaluation.")
    devices.add_argument("--gpus", nargs="+", help="GPU IDs for the formal model queue.")
    parser.add_argument("--grids", nargs="+", help="Override the default 101 and 201 nodes.")
    parser.add_argument("--values", nargs="+", help="Override the selected dataset's evaluation values.")
    parser.add_argument("--quality-plots", nargs="+")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true", help="Recompute evaluation.")
    parser.add_argument("--force-train", action="store_true", help="Retrain both models.")
    args = parser.parse_args(argv)
    if args.batch and args.values:
        parser.error("--values requires a single dataset because AIR and RUN use different parameters")
    try:
        tag = validate_formal_run_tag(args.tag)
    except ValueError as error:
        parser.error(str(error))

    root = "experiments/ex14"
    scope = f"seed_{args.seed}/{tag}"
    command = [
        "--dimension", "2",
        "--models", "hmonet", "resmetamesh",
        "--evaluate-methods", "tfi,pde,hmonet,resmetamesh",
        "--seed", str(args.seed),
        "--run-tag", tag,
        "--train-args", (
            f"--output-root {root}/training/{scope}/2D "
            f"--checkpoint-root {root}/checkpoints/{scope} "
            f"--tensorboard-root {root}/tensorboard/{scope}"
        ),
        "--evaluate-args", f"--output-root {root}/eval/{scope}",
        "--queue-log-root", f"{root}/queue_logs/{scope}",
    ]
    if args.device:
        command.extend(("--device", args.device))
        command[command.index("--evaluate-args") + 1] += f" --device {args.device}"
    for flag, values in (
        ("--gpus", args.gpus),
        ("--grids", args.grids),
        ("--values", args.values),
        ("--quality-plots", args.quality_plots),
    ):
        if values:
            command.extend((flag, *values))
    for flag, enabled in (
        ("--dry-run", args.dry_run),
        ("--force", args.force),
        ("--force-train", args.force_train),
    ):
        if enabled:
            command.append(flag)
    if not args.batch:
        return train_evaluate([*command, "--dataset", args.dataset or DATASET])

    failures = []
    results = []
    for index, dataset in enumerate(BATCH_DATASETS, 1):
        print(f"[ex14 {index}/{len(BATCH_DATASETS)}] {dataset}", flush=True)
        try:
            results.extend(train_evaluate([*command, "--dataset", dataset]))
        except Exception as error:
            failures.append((dataset, error))
            traceback.print_exc()
    if failures:
        names = ", ".join(dataset for dataset, _ in failures)
        raise RuntimeError(f"ex14 batch finished with {len(failures)} failing dataset(s): {names}") from failures[0][1]
    print(f"ex14 batch finished: {len(BATCH_DATASETS)} datasets", flush=True)
    return results
