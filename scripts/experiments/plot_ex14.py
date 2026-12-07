'''Build the ex14 report from saved training logs and evaluation artifacts.'''

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATASET = "run_ext_3_10_41_41"
METHODS = ("TFI", "PDE_Winslow", "HMONet", "ResMetaMesh")
MODELS = ("HMONet", "ResMetaMesh")
LABELS = {**{name: name for name in METHODS}, "PDE_Winslow": "Winslow PDE"}
COLORS = dict(zip(METHODS, ("#64748b", "#278263", "#1a63a3", "#c66b2f")))
INVALID = "#c62828"
METHOD_DIRS = dict(zip(METHODS, ("TFI", "PDE", "HMONet/CCAP/raw", "ResMetaMesh/raw")))
JOBS = tuple((size, depth) for size in (101, 201) for depth in ("1.52", "1.55"))
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def curve(ax, history, column, model, *, label=None, running_best=False):
    x = np.asarray([int(row["epoch"]) for row in history])
    y = np.asarray([float(row[column]) for row in history])
    ax.plot(x, np.minimum.accumulate(y) if running_best else y,
            color=COLORS[model], lw=2 if running_best else 0.8,
            alpha=1 if running_best else 0.78, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("Optimizer updates")
    ax.grid(alpha=0.22, which="major")


def training_report(training_root, destination):
    histories, summaries = {}, {}
    for model, folder in zip(MODELS, ("hmonet/CCAP", "ResMetaMesh")):
        base = training_root / DATASET / folder
        candidates = sorted(base.glob("*/training_summary.json"))
        if len(candidates) != 1:
            raise ValueError(f"Expected one training run for {model}: {candidates}")
        summaries[model] = load_json(candidates[0])
        histories[model] = read_csv(candidates[0].with_name("training_history.csv"))

    fig, axes = plt.subplots(2, 3, figsize=(14.4, 7.7), layout="constrained")
    for model in MODELS:
        values = histories[model]
        curve(axes[0, 0], values, "dataset_mse", model, label=model)
        curve(axes[0, 1], values, "dataset_mse", model, label=model, running_best=True)
        used = summaries[model]
        axes[0, 0].scatter(used["best_epoch"], used["best_model_dataset_mse"],
                           s=55, marker="D", color=COLORS[model],
                           edgecolor="white", zorder=5)
    axes[0, 0].set_title("Fixed training-grid MSE")
    axes[0, 0].legend(frameon=False, fontsize=9)
    axes[0, 0].text(0.98, 0.97, "Diamonds: evaluated checkpoints",
                    transform=axes[0, 0].transAxes, ha="right", va="top", fontsize=8)
    axes[0, 1].set_title("Best observed training-grid MSE")

    for model, ax in zip(MODELS, (axes[0, 2], axes[1, 0])):
        for column, label in (
            ("training_loss", "Total objective"),
            ("loss_pde", "PDE term"),
            ("loss_latent", "Weighted latent penalty"),
        ):
            if column in histories[model][0]:
                y = np.asarray([float(row[column]) for row in histories[model]])
                if column == "loss_pde" and np.allclose(
                    y, [float(row["training_loss"]) for row in histories[model]],
                    rtol=2e-6, atol=1e-9,
                ):
                    continue
                curve(ax, histories[model], column, model if column != "loss_latent" else "TFI",
                      label=label if model == "ResMetaMesh" else "Total = normalized PDE")
        ax.set_title(f"{model} optimization objective")
        ax.lines[0].set_label("Total ~ raw PDE" if model == "ResMetaMesh" else "Total = normalized PDE")
        ax.legend(frameon=False, fontsize=9)

    result_rows = []
    for model in MODELS:
        summary = summaries[model]
        low = min(histories[model], key=lambda row: float(row["dataset_mse"]))
        result_rows.append({
            "model": model, "updates": summary["completed_epochs"],
            "time_seconds": summary["training_time_seconds"],
            "ms_per_update": 1000 * summary["training_time_seconds"] / summary["completed_epochs"],
            "first_mse": float(histories[model][0]["dataset_mse"]),
            "mse_at_5000": float(histories[model][4999]["dataset_mse"]),
            "lowest_logged_mse": float(low["dataset_mse"]),
            "lowest_logged_mse_update": int(low["epoch"]),
            "final_mse": summary["final_dataset_mse"],
            "evaluated_checkpoint_update": summary["best_epoch"] if model == "HMONet" else summary["completed_epochs"],
            "evaluated_checkpoint_mse": summary["best_model_dataset_mse"] if model == "HMONet" else summary["final_dataset_mse"],
            "best_training_objective": summary["best_training_loss"],
        })
    for ax, metric, title in (
        (axes[1, 1], "time_seconds", "Training time (min)"),
        (axes[1, 2], "ms_per_update", "Average training time per update (ms)"),
    ):
        values = [row[metric] / (60 if metric == "time_seconds" else 1) for row in result_rows]
        bars = ax.bar(MODELS, values, width=0.59, color=[COLORS[m] for m in MODELS])
        ax.bar_label(bars, fmt="%.2f", padding=4)
        ax.set_ylim(0, max(values) * 1.23)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    fig.suptitle("ex14 | Training on 10 rounded U-notch geometries", fontsize=17, fontweight="bold")
    fig.savefig(destination / "training_comparison.png", dpi=210)
    plt.close(fig)
    write_csv(destination / "training_comparison.csv", result_rows)


def boundary_rect(grid):
    return np.concatenate((grid[0], grid[1:, -1], grid[-1, -2::-1],
                           grid[-2:0:-1, 0], grid[0, :1]))


def draw_grid(ax, grid, bad, boundary, window, local):
    stride = 1 if local else (grid.shape[0] - 1) // 50
    ax.add_collection(PolyCollection(bad, facecolors=INVALID, edgecolors="none",
                                     alpha=0.30 if local else 0.32, zorder=2))
    lines = np.concatenate((grid[::stride], grid.transpose(1, 0, 2)[::stride]))
    ax.add_collection(LineCollection(lines, colors="#335470", linewidths=0.27 if local else 0.31,
                                      alpha=0.85, zorder=3))
    if 0 < len(bad) <= 50:
        ax.add_collection(PolyCollection(bad, facecolors="none", edgecolors=INVALID,
                                         linewidths=0.72 if local else 0.45, zorder=4))
    ax.plot(*boundary.T, color="#182431", lw=0.9, zorder=4)
    xmin, xmax, ymin, ymax = window
    if local:
        ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax))
    else:
        ax.set(xlim=(-0.03, 3.03), ylim=(-0.03, 2.03))
        ax.add_patch(Rectangle((xmin, ymin), xmax-xmin, ymax-ymin, fill=False,
                               edgecolor=INVALID, linestyle="--", lw=1.15, zorder=5))
    ax.set_aspect("equal")
    ax.set_axis_off()


def evaluation_report(evaluation_root, destination):
    rows = []
    for size, depth in JOBS:
        case = evaluation_root / DATASET / f"{size}x{size}" / depth
        record = load_json(case / "results.json")
        if set(record["method_order"]) != set(METHODS):
            raise ValueError(f"Missing methods in {case}")
        comparison, = case.glob("comparisons/**/comparison_mesh_data.npz")
        fig, axes = plt.subplots(2, 4, figsize=(14, 6.8), layout="constrained")
        window = (0.95, 1.34, 0.48, 0.85)
        with np.load(comparison) as archive:
            boundary = boundary_rect(archive["PDE_Winslow"].reshape(size, size, 2))
            for j, method in enumerate(METHODS):
                metrics = record["metrics"][method]
                times = record["timings"][method]
                bad = read_csv(case / METHOD_DIRS[method] / "grid_quality" / "invalid_cells.csv")
                invalid_polygons = [json.loads(cell["node_coordinates"]) for cell in bad]
                if len(bad) != metrics["invalid_cells"]["count"]:
                    raise ValueError(f"Invalid-cell count mismatch for {case} / {method}")
                grid = archive[method].reshape(size, size, 2)
                draw_grid(axes[0, j], grid, invalid_polygons, boundary, window, False)
                draw_grid(axes[1, j], grid, invalid_polygons, boundary, window, True)
                axes[0, j].set_title(f"{LABELS[method]}\nInvalid cells: {len(bad):,}",
                                     fontweight="bold", color=COLORS[method])
                err = next((x["boundary_max_error"] for x in record["boundary_errors"]
                            if x["method"] == method and x["stage"] == "raw"), None)
                rows.append({
                    "nodes": size, "depth": depth, "method": method,
                    "interior_mse_vs_pde": record["interior_mse_vs_pde"][method],
                    "invalid_cells": len(bad), "invalid_pct": 100 * metrics["invalid_cells"]["fraction"],
                    "minimum_scaled_jacobian": metrics["scaled_jacobian"]["minimum"],
                    "mean_scaled_jacobian": metrics["scaled_jacobian"]["mean"],
                    "maximum_angle": metrics["max_angle"]["maximum"],
                    "minimum_angle": metrics["min_angle"]["minimum"],
                    "max_raw_boundary_error": err,
                    "generation_seconds": times.get("total_model_seconds", times.get("total_seconds")),
                    "adaptation_seconds": times.get("adaptation_seconds"),
                    "output_grid_seconds": times.get("output_grid_seconds"),
                })
        fig.suptitle(f"Depth {depth} | {size} × {size} nodes\n"
                     "Red: flagged cells  ·  Top: sampled mesh lines  ·  Bottom: same physical window",
                     fontsize=15, fontweight="bold")
        fig.savefig(destination / f"mesh_{size}x{size}_{depth.replace('.', 'p')}.png", dpi=210)
        plt.close(fig)

    write_csv(destination / "evaluation_comparison.csv", rows)
    fig, axes = plt.subplots(2, 4, figsize=(15.8, 8.4), layout="constrained")
    panels = (
        ("interior_mse_vs_pde", "Interior coordinate MSE vs. PDE", "log"),
        ("invalid_pct", "Invalid cells (%)", "symlog"),
        ("minimum_scaled_jacobian", "Worst scaled Jacobian", "linear"),
        ("mean_scaled_jacobian", "Mean scaled Jacobian", "linear"),
        ("maximum_angle", "Worst maximum angle (°)", "linear"),
        ("minimum_angle", "Worst minimum angle (°)", "linear"),
        ("max_raw_boundary_error", "Maximum raw boundary error", "linear"),
        ("generation_seconds", "Generation time (s)", "log"),
    )
    x = np.arange(len(JOBS))
    for ax, (key, label, scale) in zip(axes.ravel(), panels):
        for method in METHODS:
            y = np.asarray([row[key] if row[key] is not None else np.nan for row in rows
                            if row["method"] == method])
            if scale == "log":
                y[y <= 0] = np.nan
            ax.plot(x, y, marker="o", lw=2, color=COLORS[method], label=LABELS[method])
        ax.set_yscale(scale, **({"linthresh": 0.01} if scale == "symlog" else {}))
        if key == "minimum_scaled_jacobian":
            ax.axhline(0, color="#666666", linewidth=0.8, linestyle=":")
        if key == "max_raw_boundary_error":
            ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        ax.set_title(label, fontsize=11)
        ax.set_xticks(x, [f"{depth}\n{size}² nodes" for size, depth in JOBS], fontsize=9)
        ax.grid(axis="y", alpha=0.22)
    axes[0, 0].text(.98, .24, "PDE = 0 (reference)", ha="right",
                    transform=axes[0, 0].transAxes, fontsize=8)
    axes[1, 3].text(.04, .67, "ResMetaMesh includes adaptation",
                    va="top", transform=axes[1, 3].transAxes, fontsize=8)
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle("ex14 | Held-out mesh quality and generation cost", fontsize=17, fontweight="bold")
    fig.savefig(destination / "evaluation_comparison.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="v1")
    parser.add_argument("--seed", default=20261030, type=int)
    args = parser.parse_args()
    root = ROOT / "experiments" / "ex14"
    scope = Path(f"seed_{args.seed}") / args.tag
    destination = root / "reports" / scope / "report"
    destination.mkdir(parents=True, exist_ok=True)
    training_report(root / "training" / scope / "2D", destination)
    evaluation_report(root / "eval" / scope / "2D", destination)
    print(destination)


if __name__ == "__main__":
    main()
