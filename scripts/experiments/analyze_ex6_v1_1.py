"""Summarize the completed, matched airfoil ex6 v1_1 finite-difference sweep."""

import csv
import json
import os
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "experiments/ex6"
OUTPUT = ROOT / "outputs/reports/2D/ex6_v1_1"
DATASET = "air_t_ext_1_500_41_41"
SEED = 20261030
RUN = Path(DATASET) / f"seed_{SEED}" / "v1_1"
STEPS = {
    "0.0005": "e1_1_fd0_0005",
    "0.001": "e1_2_fd0_001",
    "0.005": "e1_3_fd0_005",
    "0.008": "e1_6_fd0_008",
    "0.01": "baseline",
    "0.03": "e1_8_fd0_03",
    "0.05": "e1_4_fd0_05",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def training_summary(step, variant):
    run_dir = ARCHIVE / variant / RUN
    manifest = read_json(run_dir / "run_manifest.json")
    if manifest["status"] != "completed":
        raise ValueError(f"Unfinished training: {run_dir}")
    identity = read_json(run_dir / "training_identity.json")
    config = identity["effective_training_config"]
    recorded = read_json(ROOT / manifest["training_summary"])
    expected = (DATASET, SEED, "fixed_interior_nodes", 2.0, [float(step)] * 2)
    actual = tuple(recorded[key] for key in (
        "dataset_name", "seed", "mse_scope", "dataset_mse_scale", "pde_fd_step"
    ))
    if actual != expected:
        raise ValueError(f"Unexpected training MSE protocol at {run_dir}: {actual}")
    values = np.array(recorded["dataset_mse_history"], dtype=float)
    epochs = np.array(recorded["dataset_mse_epochs"])
    if len(values) != len(epochs) or not len(values) or not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError(f"Invalid training MSE history: {run_dir}")
    minimum = int(values.argmin())
    summary = {
        "step": step,
        "variant": variant,
        "minimum_training_mse": values[minimum],
        "minimum_mse_epoch": epochs[minimum],
        "selected_epoch": recorded["best_epoch"],
        "selection_metric": recorded["best_model_metric"],
        "selected_training_mse": recorded["best_model_dataset_mse"],
        "completed_epochs": recorded["completed_epochs"],
        "training_hours": recorded["training_time_seconds"] / 3600,
        "training_source": manifest["training_summary"],
    }
    return summary, (epochs, np.minimum.accumulate(values)), config


def evaluate(step, variant):
    method = variant.split("_", 2)
    key = "baseline" if variant == "baseline" else "_".join(method[:2])
    cases = []
    for nodes in (101, 201, 401):
        for value in ("0.62", "0.65"):
            path = ARCHIVE / "eval" / RUN / key / f"{nodes}x{nodes}" / value / "results.json"
            record = read_json(path)
            if (record["case"], record["grid_shape"], record["value"]) != (DATASET, [nodes, nodes], float(value)):
                raise ValueError(f"Unexpected evaluation metadata: {path}")
            metrics = record["metrics"]["HMONet"]
            cases.append({
                "step": step,
                "thickness": value,
                "nodes_per_direction": nodes,
                "interior_mse": record["interior_mse_vs_pde"]["HMONet"],
                "invalid_cells": metrics["invalid_cells"]["count"],
                "minimum_scaled_jacobian": metrics["scaled_jacobian"]["minimum"],
                "maximum_angle_deg": metrics["max_angle"]["maximum"],
                "minimum_angle_deg": metrics["min_angle"]["minimum"],
                "result_source": str(path.relative_to(ROOT)),
            })
    return cases


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw(plt, summaries, cases, histories):
    xs = range(len(summaries))
    base = list(STEPS).index("0.01")
    blue = "#225679"
    orange = "#aa572d"
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.7), layout="constrained")
    ax = axes[0, 0]
    ax.plot(xs, [row["minimum_training_mse"] for row in summaries],
            marker="o", color=blue, label="Minimum logged MSE")
    ax.plot(xs, [row["selected_training_mse"] for row in summaries],
            marker="s", color=orange, linestyle="--", label="PDE-best checkpoint")
    ax.set(title="(a) Training interior MSE", ylabel="MSE", yscale="log")
    ax.legend(frameon=False)
    ax = axes[0, 1]
    ax.plot(xs, [row["mean_evaluation_interior_mse"] for row in summaries],
            marker="o", color=blue, label="Mean of six meshes")
    ax.plot(xs, [row["maximum_evaluation_interior_mse"] for row in summaries],
            marker="s", color=orange, linestyle="--", label="Maximum of six meshes")
    ax.set(title="(b) Extrapolation interior MSE", ylabel="MSE", yscale="log")
    ax.legend(frameon=False)
    for ax, field, title, ylabel in (
        (axes[1, 0], "minimum_scaled_jacobian", "(c) Worst scaled Jacobian", "Minimum scaled Jacobian"),
        (axes[1, 1], "maximum_angle_deg", "(d) Worst maximum angle", "Maximum angle (degrees)"),
    ):
        for value, color, marker in (("0.62", blue, "o"), ("0.65", orange, "s")):
            extreme = min if field == "minimum_scaled_jacobian" else max
            ys = [extreme(case[field] for case in cases
                          if case["step"] == step and case["thickness"] == value)
                  for step in STEPS]
            ax.plot(xs, ys, marker=marker, color=color, label=f"Thickness {value}")
        ax.set(title=title, ylabel=ylabel)
        ax.legend(frameon=False)
    for ax in axes.flat:
        ax.set(xticks=xs, xticklabels=list(STEPS), xlabel=r"Tested PDE difference step $\Delta$")
        ax.axvline(xs[base], color="#71808a", linestyle=":", lw=1.25)
        ax.grid(axis="y", color="#dfe8ed", lw=.65)
        ax.set_axisbelow(True)
    fig.savefig(OUTPUT / "fd_step_comparison.png", dpi=230)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.0), layout="constrained")
    colors = ("#c8832b", "#99534d", "#478c6b", "#53a4b8", "#142f4e", "#7661a5", "#667442")
    for (step, (epochs, values)), color in zip(histories.items(), colors, strict=True):
        tail = epochs >= 1000
        default = step == "0.01"
        ax.plot(epochs[tail], values[tail], color=color, label=step,
                lw=2.2 if default else 1.15, zorder=4 if default else 2)
        ax.scatter(epochs[-1], values[-1], color=color, s=12)
    ax.set(xlabel="Training epoch", ylabel="Running minimum of interior MSE", yscale="log")
    ax.legend(frameon=False, ncol=4, title=r"PDE difference step $\Delta$")
    ax.grid(axis="y", color="#dfe8ed", lw=.65)
    fig.savefig(OUTPUT / "fd_step_training_mse_histories.png", dpi=230)
    plt.close(fig)


def main():
    summaries, all_cases, histories, configs = [], [], {}, {}
    for step, variant in STEPS.items():
        summary, histories[step], configs[step] = training_summary(step, variant)
        cases = evaluate(step, variant)
        summary.update({
            "mean_evaluation_interior_mse": mean(case["interior_mse"] for case in cases),
            "maximum_evaluation_interior_mse": max(case["interior_mse"] for case in cases),
            "invalid_cells": sum(case["invalid_cells"] for case in cases),
            "invalid_meshes": sum(case["invalid_cells"] > 0 for case in cases),
            "minimum_scaled_jacobian": min(case["minimum_scaled_jacobian"] for case in cases),
            "maximum_angle_deg": max(case["maximum_angle_deg"] for case in cases),
            "minimum_angle_deg": min(case["minimum_angle_deg"] for case in cases),
        })
        summaries.append(summary)
        all_cases.extend(cases)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT / "fd_step_summary.csv", summaries)
    write_csv(OUTPUT / "fd_step_cases.csv", all_cases)

    baseline = configs["0.01"]
    for step, config in configs.items():
        differences = {key for key in config.keys() | baseline.keys() if config.get(key) != baseline.get(key)}
        if differences:
            print(f"{step} differing configuration sections: {', '.join(sorted(differences))}")
        for key in differences:
            section, reference = config.get(key), baseline.get(key)
            if isinstance(section, dict) and isinstance(reference, dict):
                fields = {field for field in section.keys() | reference.keys()
                          if section.get(field) != reference.get(field)}
                print(f"  {key}: {', '.join(sorted(fields))}")

    with TemporaryDirectory(prefix=".mpl-ex6-", dir=OUTPUT) as cache:
        os.environ["MPLCONFIGDIR"] = cache
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10.5})
        draw(plt, summaries, all_cases, histories)

    print(OUTPUT)


if __name__ == "__main__":
    main()

