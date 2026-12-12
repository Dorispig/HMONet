"""Compare the eight ex12 sampling budgets using the archived v1 runs."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import os
from tempfile import TemporaryDirectory

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
COUNTS = {
    100: "e1_uniform100",
    200: "e2_uniform200",
    400: "baseline",
    600: "e3_uniform600",
    800: "e4_uniform800",
    1000: "e5_uniform1000",
    1200: "e6_uniform1200",
    1500: "e7_uniform1500",
}
FAMILIES = {
    "AIR": ("air_t_ext_1_500_41_41", ("0.62", "0.65"), "#285475"),
    "RUN": ("run_ext_1_500_41_41", ("1.52", "1.55"), "#9C5132"),
}
NODE_COUNTS = (101, 201)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def collect_run(archive, dataset, values, count, variant, seed):
    run = Path(f"seed_{seed}") / "v1"
    directory = archive / variant / dataset / run
    if load_json(directory / "completed.json")["status"] != "completed":
        raise ValueError(f"Incomplete run at {directory}")

    summary = load_json(directory / "training/training_summary.json")
    config = load_json(directory / "training_identity.json")["effective_training_config"]
    training = config["hmonet_training"]
    if (summary["dataset_name"], summary["seed"], summary["mse_scope"],
        summary["dataset_mse_scale"]) != (dataset, seed, "fixed_interior_nodes", 2.0):
        raise ValueError(f"Unexpected training MSE protocol at {directory}")
    if (training["random_loss_sample_count"], training["random_loss_global_sample_count"],
        training["random_loss_sampling_mode"]) != (count, count, "uniform"):
        raise ValueError(f"Unexpected sampling configuration at {directory}")

    with (directory / "training/mse_history.csv").open(encoding="utf-8-sig", newline="") as file:
        history = list(csv.DictReader(file))
    epochs = np.array([int(row["epoch"]) for row in history])
    mse = np.array([float(row["dataset_mse"]) for row in history])
    if (not len(mse) or any(~np.isfinite(mse)) or any(mse <= 0)
        or not np.array_equal(epochs, summary["dataset_mse_epochs"])):
        raise ValueError(f"Invalid training MSE history at {directory}")

    best = int(np.argmin(mse))
    method_key = variant.split("_", 1)[0]
    cases = []
    for nodes in NODE_COUNTS:
        for value in values:
            path = archive / "eval" / dataset / run / method_key / f"{nodes}x{nodes}" / value / "results.json"
            record = load_json(path)
            if (record["case"], record["grid_shape"], record["value"]) != (dataset, [nodes, nodes], float(value)):
                raise ValueError(f"Unexpected evaluation metadata at {path}")
            metrics = record["metrics"]["HMONet"]
            cases.append({
                "mse": record["interior_mse_vs_pde"]["HMONet"],
                "invalid": metrics["invalid_cells"]["count"],
                "scaled_jacobian": metrics["scaled_jacobian"]["minimum"],
                "maximum_angle": metrics["max_angle"]["maximum"],
                "minimum_angle": metrics["min_angle"]["minimum"],
            })

    completed_epochs = summary["completed_epochs"]
    seconds = summary["training_time_seconds"]
    row = {
        "dataset": dataset,
        "sample_count": count,
        "minimum_training_mse": float(mse[best]),
        "minimum_mse_epoch": int(epochs[best]),
        "best_checkpoint_training_mse": summary["best_model_dataset_mse"],
        "best_checkpoint_epoch": summary["best_epoch"],
        "completed_epochs": completed_epochs,
        "training_hours": seconds / 3600,
        "seconds_per_epoch": seconds / completed_epochs,
        "evaluation_cases": len(cases),
        "mean_evaluation_interior_mse": mean(case["mse"] for case in cases),
        "maximum_evaluation_interior_mse": max(case["mse"] for case in cases),
        "valid_meshes": sum(case["invalid"] == 0 for case in cases),
        "invalid_cells": sum(case["invalid"] for case in cases),
        "minimum_scaled_jacobian": min(case["scaled_jacobian"] for case in cases),
        "maximum_angle_deg": max(case["maximum_angle"] for case in cases),
        "minimum_angle_deg": min(case["minimum_angle"] for case in cases),
    }
    return row, (epochs, np.minimum.accumulate(mse))


def draw_budget_comparison(plt, summaries, destination, *, paper=False):
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.05) if paper else (10.4, 3.65), layout="constrained")
    for label, (_, _, color), marker in zip(FAMILIES, FAMILIES.values(), ("o", "s"), strict=True):
        rows = summaries[label]
        for ax, field, scale in zip(
            axes, ("minimum_training_mse", "mean_evaluation_interior_mse"), (1e6, 1),
            strict=True,
        ):
            x = [row["sample_count"] for row in rows]
            y = [row[field] * scale for row in rows]
            display = {"AIR": "Case-1", "RUN": "Case-4"}[label] if paper else label
            ax.plot(x, y, label=display, color=color, marker=marker,
                    lw=1.15 if paper else 1.8, ms=3 if paper else 4.5)
            baseline = x.index(400)
            ax.scatter(400, y[baseline], marker=marker, color=color, s=26 if paper else 59,
                       edgecolor="white", linewidth=.9, zorder=4)
    axes[0].set(title="(a) Minimum training MSE" if paper else "(a) Lowest logged training MSE",
                ylabel=r"MSE ($10^{-6}$)" if paper else r"Training MSE ($10^{-6}$)")
    axes[1].set(title="(b) Extrapolation MSE" if paper else "(b) Mean held-out MSE",
                ylabel=None if paper else "Interior coordinate MSE", yscale="log")
    for ax in axes:
        ax.set(xticks=[100, 400, 800, 1200, 1500] if paper else list(COUNTS))
        if paper:
            ax.tick_params(axis="x", labelrotation=30)
        else:
            ax.set_xlabel("Uniform collocation points per geometry")
        ax.axvline(400, color="#75828C", linestyle="--", lw=1.0)
        ax.grid(axis="y", color="#DCE4EA", lw=.7)
        ax.set_axisbelow(True)
    if paper:
        fig.supxlabel("Uniform collocation points per geometry", fontsize=7.5)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center",
                   ncol=2, frameon=False)
    else:
        axes[0].legend(frameon=False)
    filename = "fig20_ex12_budget.png" if paper else "best_training_mse.png"
    fig.savefig(destination / filename, dpi=450 if paper else 260)
    plt.close(fig)


def draw_training_histories(plt, histories, destination):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1), sharey=True, layout="constrained")
    colors = ("#A45328", "#CA842B", "#102C4A", "#1B877C",
              "#3C9FBC", "#6D6AB3", "#977191", "#526A50")
    for label, ax in zip(FAMILIES, axes, strict=True):
        for count, color in zip(COUNTS, colors, strict=True):
            epochs, running_best = histories[label, count]
            late = epochs >= 1000
            line, = ax.plot(epochs[late] / 1000, running_best[late], color=color, label=str(count),
                            lw=2.25 if count == 400 else 1.25, zorder=4 if count == 400 else 2)
            ax.scatter(epochs[-1] / 1000, running_best[-1], color=line.get_color(), s=11)
        ax.set(xlabel="Training epoch (thousands)", title=label, yscale="log")
        ax.grid(axis="y", color="#DCE4EA", lw=.7)
    axes[0].set_ylabel("Running minimum training MSE")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center",
               ncol=len(COUNTS), frameon=False, title="Uniform collocation points per geometry")
    fig.savefig(destination / "running_best_training_mse.png", dpi=260)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "experiments/ex12_1")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/reports/2D/ex12_sampling")
    parser.add_argument("--seed", type=int, default=20261030)
    parser.add_argument("--paper", action="store_true", help="Draw the single-column manuscript figure")
    args = parser.parse_args()

    summaries, histories = {}, {}
    for label, (dataset, values, _) in FAMILIES.items():
        summaries[label] = []
        for count, variant in COUNTS.items():
            row, history = collect_run(args.archive, dataset, values, count, variant, args.seed)
            summaries[label].append(row)
            histories[label, count] = history

    args.output.mkdir(parents=True, exist_ok=True)
    rows = [row for cases in summaries.values() for row in cases]
    with (args.output / "ex12_sampling_summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with TemporaryDirectory(prefix=".mpl-ex12-", dir=args.output) as cache:
        os.environ["MPLCONFIGDIR"] = cache
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9.5})
        if args.paper:
            plt.rcParams.update({"font.family": "serif", "font.size": 7,
                                 "axes.titlesize": 8, "axes.labelsize": 7.5})
        draw_budget_comparison(plt, summaries, args.output, paper=args.paper)
        if not args.paper:
            draw_training_histories(plt, histories, args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
