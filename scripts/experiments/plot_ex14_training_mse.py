"""Plot ex14 training MSE from archived CSV logs, using Adam updates on the x-axis."""

import argparse
from math import ceil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

from plot_ex14 import load_json, read_csv, write_csv
from plot_ex14_sample_sizes import COUNTS, FAMILIES, MODELS, ROOT


def read_run(training_root, family, count, method):
    base = training_root / f"{family}_ext_3_{count}_41_41" / MODELS[method][0]
    summary_path, = base.glob("*/training_summary.json")
    summary = load_json(summary_path)
    config = load_json(summary_path.with_name("config.json"))
    history = read_csv(summary_path.with_name("training_history.csv"))
    batches = ceil(count / config["training"]["batch_size"])
    epoch = np.array([int(row["epoch"]) for row in history])
    updates = epoch * batches
    total_updates = summary.get("completed_optimizer_updates", int(updates[-1]))
    updates = np.minimum(updates, total_updates)
    mse = np.array([float(row["dataset_mse"]) if row["dataset_mse"] else np.nan for row in history])
    pde = np.array([float(row["loss_pde"]) if row["loss_pde"] else np.nan for row in history])
    assert epoch[-1] == summary["completed_epochs"]
    assert np.isclose(mse[-1], summary["final_dataset_mse"], rtol=1e-9)
    return updates, mse, pde


def rolling_median(values, width=101):
    half = width // 2
    padded = np.pad(values, half, mode="edge")
    return np.nanmedian(np.lib.stride_tricks.sliding_window_view(padded, width), axis=1)


def draw_model_comparison(histories, destination):
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 6.9), sharex=True, sharey=True,
                             layout="constrained")
    for row, family in enumerate(FAMILIES):
        family_label = "AIR" if family == "air_t" else "RUN"
        for column, count in enumerate(COUNTS):
            ax = axes[row, column]
            for method, (_, _, color) in MODELS.items():
                updates, mse, _ = histories[family, count, method]
                ax.plot(updates, mse, color=color, lw=0.65, alpha=0.17)
                ax.plot(updates, rolling_median(mse), color=color, lw=1.7)
                ax.scatter(updates[-1], mse[-1], color=color, s=27,
                           edgecolors="white", linewidths=0.45, zorder=4)
            ax.axvline(5000, color="#7c8994", lw=0.85, linestyle=":")
            ax.set(xscale="log", yscale="log", title=f"{family_label}  |  {count} shapes")
            ax.grid(alpha=0.22)
    for ax in axes[-1]:
        ax.set_xlabel("Adam updates")
    for ax in axes[:, 0]:
        ax.set_ylabel("Training MSE (logged)")
    handles = [Line2D([], [], color=color, lw=1.8, label=method)
               for method, (_, _, color) in MODELS.items()]
    handles.append(Line2D([], [], color="#7c8994", linestyle=":", lw=1,
                          label="5,000 updates"))
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("ex14  |  Training MSE on AIR and RUN", fontweight="bold", fontsize=17)
    fig.savefig(destination / "training_mse_by_sample_size.png", dpi=220)
    plt.close(fig)


def draw_air_budget(histories, destination):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.9), sharex=True, layout="constrained")
    for count, color in zip(COUNTS, ("#697487", "#168373", "#ba5133")):
        updates, mse, pde = histories["air_t", count, "ResMetaMesh"]
        for ax, series in zip(axes, (mse, pde)):
            mask = updates >= 1000
            ax.plot(updates[mask], series[mask], color=color, lw=1.65, label=f"{count} shapes")
            ax.scatter(updates[-1], series[-1], color=color, s=24, zorder=4)
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{1000 * y:.1f}"))
    axes[0].set_ylabel(r"Training MSE ($10^{-3}$)")
    axes[1].set(yscale="log", ylabel="Training PDE residual loss")
    for ax in axes:
        ax.set_xlabel("Adam updates")
        ax.grid(alpha=0.22)
    axes[1].legend(frameon=False)
    fig.suptitle("AIR  |  ResMetaMesh at a fixed Adam budget", fontweight="bold", fontsize=15)
    fig.savefig(destination / "air_resmetamesh_adam_budget.png", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261030)
    parser.add_argument("--tag", default="v1")
    args = parser.parse_args()
    root = ROOT / "experiments" / "ex14"
    scope = Path(f"seed_{args.seed}") / args.tag
    destination = root / "reports" / scope / "sample_size_report"
    destination.mkdir(parents=True, exist_ok=True)
    keys = [(family, count, method) for family in FAMILIES for count in COUNTS for method in MODELS]
    histories = {key: read_run(root / "training" / scope / "2D", *key) for key in keys}
    draw_model_comparison(histories, destination)
    draw_air_budget(histories, destination)
    rows = []
    for (family, count, method), (updates, mse, pde) in histories.items():
        for step in sorted({1000, 2000, 3000, 4000, 4500, 5000, int(updates[-1])}):
            index = np.searchsorted(updates, step)
            if index < len(updates) and updates[index] == step:
                rows.append(dict(family=family, samples=count, method=method, adam_updates=step,
                                 dataset_mse=mse[index], loss_pde=pde[index]))
    write_csv(destination / "training_mse_snapshots.csv", rows)
    print(destination)


if __name__ == "__main__":
    main()
