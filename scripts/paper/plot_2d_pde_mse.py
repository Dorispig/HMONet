"""Plot four-model interior coordinate MSE from the saved formal 2-D meshes."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, NullLocator
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.hmonet_runs import formal_hmonet_artifact

RESULTS = ROOT / "outputs" / "results" / "2D"
FIGURES = ROOT / "paper" / "IEEE" / "figures"
METHODS = {
    "MeshONet": "MeshONet/raw",
    "PI-MeshONet": "PI-MeshONet/raw",
    "ResMetaMesh": "ResMetaMesh/raw",
    "HMONet": "HMONet/CCAP/raw",
}
STYLES = {
    "MeshONet": ("#0072b2", "o"),
    "PI-MeshONet": ("#d55e00", "s"),
    "ResMetaMesh": ("#8062a2", "^"),
    "HMONet": ("#00836b", "D"),
}
FAMILIES = {
    "air_t": "Airfoil",
    "esa": "Eccentric semi-annulus",
    "fca_a": "Four convex arcs",
    "gsp_a": "Gear spline",
    "rse": "Semi-elliptic roof",
    "run": "Rounded U-notch",
    "scc": "Constricted channel",
    "tri_p": "Triangular protrusions",
    "vsc": "Variable-width S-channel",
}


def read_grid(folder, shape):
    path = folder / "mesh.npy"
    if not path.is_file():
        return None
    grid = np.load(path).reshape(*shape, 2)
    if not np.isfinite(grid).all():
        raise ValueError(f"Non-finite coordinates in {path}")
    return grid


def invalid_cells(folder):
    path = folder / "grid_quality" / "quality_summary.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))["invalid_cells"]["count"]
    return None


def compare_case(dataset, spec):
    rows = []
    for shape in spec["grid_shapes"]:
        for value in spec["values"]:
            tokens = dict.fromkeys((str(value), format(value, ".12g")))
            grid_dir = RESULTS / dataset / "x".join(map(str, shape))
            folders = [grid_dir / token for token in tokens if (grid_dir / token / "PDE" / "mesh.npy").is_file()]
            if len(folders) != 1:
                raise ValueError(f"Expected one saved PDE mesh for {dataset}, {shape}, {value}: {folders}")
            folder = folders[0]
            reference = read_grid(folder / "PDE", shape)[1:-1, 1:-1]
            pde_invalid = invalid_cells(folder / "PDE")
            for model, subdir in METHODS.items():
                model_dir = formal_hmonet_artifact(folder, subdir) if model == "HMONet" else folder / subdir
                grid = read_grid(model_dir, shape)
                invalid = invalid_cells(model_dir)
                mse = None if grid is None else float(
                    np.mean((grid[1:-1, 1:-1].astype(np.float64) - reference) ** 2)
                )
                rows.append({
                    "parameter": value, "nx": shape[0], "ny": shape[1],
                    "model": model, "interior_mse": mse, "invalid_cells": invalid,
                    "pde_invalid_cells": pde_invalid,
                })
    return rows


def score(rows):
    """Compare HMONet with the lowest-MSE competitor on a valid Winslow case."""
    ratios = []
    for nx, value in dict.fromkeys((r["nx"], r["parameter"]) for r in rows):
        case = {r["model"]: r for r in rows if r["nx"] == nx and r["parameter"] == value}
        hmonet = case["HMONet"]
        if hmonet["pde_invalid_cells"] != 0 or hmonet["invalid_cells"] != 0:
            continue
        if any(r["interior_mse"] is None for r in case.values()):
            continue
        competitor = min(r["interior_mse"] for name, r in case.items() if name != "HMONet")
        if competitor > 0:
            ratios.append(hmonet["interior_mse"] / competitor)
    return median(ratios) if ratios else float("inf")


def plot_panel(ax, rows, value, *, ylabel):
    subset = [r for r in rows if r["parameter"] == value]
    grids = sorted({r["nx"] for r in subset})
    positive = [r["interior_mse"] for r in subset if (r["interior_mse"] or 0) > 0]
    zero_level = min(positive) / 3 if positive else 1e-16
    for model, (color, marker) in STYLES.items():
        series = sorted((r for r in subset if r["model"] == model), key=lambda r: r["nx"])
        values = [np.nan if r["interior_mse"] is None else r["interior_mse"] or zero_level for r in series]
        ax.plot(grids, values, color=color, lw=1.35)
        for r, mse in zip(series, values):
            if np.isfinite(mse):
                style = "x" if r["interior_mse"] == 0 else marker
                ax.plot(r["nx"], mse, linestyle="none", marker=style, ms=4.3,
                        color=color, mfc=color if r["invalid_cells"] == 0 else "white")
    for nx in {r["nx"] for r in subset if (r["pde_invalid_cells"] or 0) > 0}:
        ax.axvspan(nx / 1.06, nx * 1.06, color="#dfdfdf", zorder=0)
    ax.set(xscale="log", yscale="log", xticks=grids, xticklabels=[str(n) for n in grids],
           xlabel="Nodes per direction")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_title(rf"$\mu={value:g}$", pad=4)
    if ylabel:
        ax.set_ylabel("Interior MSE")
    ax.grid(axis="y", alpha=0.22)


def legend(fig):
    handles = [Line2D([], [], color=color, marker=marker, lw=1.35, label=name)
               for name, (color, marker) in STYLES.items()]
    return fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)


def plot_dataset(rows, family, outfile):
    values = sorted({r["parameter"] for r in rows})
    columns = min(3, len(values))
    nrows = (len(values) + columns - 1) // columns
    fig, axes = plt.subplots(nrows, columns, figsize=(3.05 * columns, 2.45 * nrows + 0.50),
                             squeeze=False)
    for i, ax in enumerate(axes.flat):
        if i < len(values):
            plot_panel(ax, rows, values[i], ylabel=i % columns == 0)
        else:
            ax.set_axis_off()
    fig.suptitle(f"{FAMILIES[family]} · interior coordinate MSE against PDE")
    legend(fig).set_bbox_to_anchor((0.5, 0.055))
    fig.text(0.5, 0.025, "Open markers: invalid or unverified mesh · Gray band: invalid Winslow mesh · "
             "Gaps: no saved model mesh · ×: zero", ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.15 / nrows, 1, 0.93))
    fig.savefig(outfile, dpi=300)
    plt.close(fig)


def plot_repair():
    # Keep the plot tied to the matched 48-case values already reported in the manuscript.
    tex = (ROOT / "paper" / "IEEE" / "paper.tex").read_text(encoding="utf-8")
    section = tex.split(r"\label{tab:boundary-repair-sensitivity}", 1)[1].split(r"\end{tabular}", 1)[0]
    rows = [line.split(" & ") for line in section.splitlines() if line.split(" & ")[0] in METHODS]
    if len(rows) != 8:
        raise ValueError("Expected eight method / boundary mode rows in the repair table")
    modes = {"raw": ("#577590", -0.24), "direct": ("#d88b31", 0), "idw": ("#279781", 0.24)}
    methods = {name: index for index, name in enumerate(METHODS)}
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 1.62))
    for ax, column, ylabel in zip(axes, (4, 5, 9), ("Invalid meshes", "Minimum scaled Jacobian", "Total time (s)")):
        for row in rows:
            method, boundary_mode = row[:2]
            repaired_model = method in ("MeshONet", "PI-MeshONet")
            mode = boundary_mode.lower() if repaired_model else "raw"
            color, offset = modes[mode]
            x = methods[method] + (offset if repaired_model else 0)
            value = float(row[column].strip().split()[0])
            ax.bar(x, value, color=color, width=0.22, zorder=3)
        ax.set(xticks=range(len(methods)), xticklabels=["M", "PI", "RM", "H"], ylabel=ylabel)
        ax.tick_params(axis="x", length=0, pad=3)
        if column == 9:
            ax.set_yscale("log")
        else:
            ax.yaxis.set_major_locator(MaxNLocator(4, integer=column == 4))
            ax.axhline(0, color="#555555", linewidth=0.65)
        ax.grid(axis="y", alpha=0.25)
    keys = [Patch(facecolor=color, label=label) for label, (color, _) in zip(("Raw", "Direct", "IDW"), modes.values())]
    fig.legend(handles=keys, loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=0.071, right=0.994, bottom=0.29, top=0.97, wspace=0.55)
    fig.savefig(FIGURES / "figS1_2d_repair_tradeoffs.png", dpi=450)
    plt.close(fig)


def six_family_mse_cases():
    """Yield matched per-case MSE values in the manuscript's Case-1 to Case-6 order."""
    grids = (101, 201, 401)
    for family in ("air_t", "esa", "rse", "run", "vsc", "tri_p"):
        path = RESULTS / f"{family}_ext_1_500_41_41" / "summary_comparisons/interior_mse.csv"
        with path.open(encoding="utf-8", newline="") as stream:
            archive = list(csv.DictReader(stream))
        expected = {(row["parameter"], n, n) for row in archive for n in grids}
        for model in METHODS:
            selected = [row for row in archive if row["model"] == model]
            cases = {(row["parameter"], int(row["nx"]), int(row["ny"])) for row in selected}
            if not expected or cases != expected or len(selected) != len(expected):
                raise ValueError(f"Incomplete or duplicate MSE cases in {path}: {model}")
            for row in selected:
                value = float(row["interior_mse"])
                if not np.isfinite(value) or value <= 0:
                    raise ValueError(f"Expected finite positive interior MSE in {path}: {row}")
                yield family, int(row["nx"]), model, value


def plot_six_family_preview(output):
    """Pool per-case interior MSE across the six main families at each resolution."""
    grids = (101, 201, 401)
    pooled = {(n, model): [] for n in grids for model in METHODS}
    for _, n, model, value in six_family_mse_cases():
        pooled[n, model].append(value)

    rows = [
        {"nodes_per_direction": n, "model": model, "cases": len(values),
         "mean_case_interior_mse": float(np.mean(values)), "max_case_interior_mse": max(values)}
        for (n, model), values in pooled.items()
    ]

    output.mkdir(parents=True, exist_ok=True)
    with (output / "pooled_six_family_mse.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.4), sharey=True)
    for ax, field, title in zip(
            axes, ("mean_case_interior_mse", "max_case_interior_mse"),
            ("(a) Mean across test cases", "(b) Maximum across test cases")):
        for model, (color, marker) in STYLES.items():
            values = [row[field] for row in rows if row["model"] == model]
            ax.plot(grids, values, color=color, marker=marker, linewidth=1.45, markersize=4.6)
        ax.set(title=title, xlabel="Nodes per direction", xscale="log", yscale="log",
               xticks=grids, xticklabels=[str(n) for n in grids])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.margins(x=0.11)
        ax.grid(axis="y", alpha=0.23)
    axes[0].set_ylabel("Interior MSE vs. PDE")
    legend(fig).set_bbox_to_anchor((0.5, 0.01))
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.28, top=0.89, wspace=0.14)
    fig.savefig(output / "pooled_six_family_mse.png", dpi=400)
    plt.close(fig)


def plot_family_bars(output, *, manuscript=False):
    """Compare means and maxima across the parameter-resolution cases of each family."""
    grouped = {}
    for family, _, model, value in six_family_mse_cases():
        grouped.setdefault((family, model), []).append(value)
    families = tuple(dict.fromkeys(family for family, _ in grouped))
    case_labels = [f"Case-{i}" for i in range(1, len(families) + 1)]
    rows = [
        {"case": label, "family": family, "model": model, "cases": len(grouped[family, model]),
         "mean_case_interior_mse": float(np.mean(grouped[family, model])),
         "max_case_interior_mse": max(grouped[family, model])}
        for label, family in zip(case_labels, families) for model in METHODS
    ]
    output.mkdir(parents=True, exist_ok=True)
    if not manuscript:
        with (output / "six_family_mse_bars.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    fields = ("mean_case_interior_mse", "max_case_interior_mse")
    values = [row[field] for field in fields for row in rows]
    ymin = 10.0 ** np.floor(np.log10(min(values)))
    ymax = 10.0 ** np.ceil(np.log10(max(values)))
    positions = np.arange(len(families))
    width = 0.19
    def draw_bars(ax, field, title):
        for i, (model, (color, _)) in enumerate(STYLES.items()):
            heights = [row[field] - ymin for row in rows if row["model"] == model]
            ax.bar(positions + (i - 1.5) * width, heights, width * 0.91,
                   bottom=ymin, color=color, label=model, zorder=3)
        ax.set(title=title, yscale="log", ylim=(ymin, ymax),
               xticks=positions, xticklabels=case_labels)
        if manuscript:
            ax.tick_params(axis="x", labelsize=7, pad=2)
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(axis="y", alpha=0.24)

    if manuscript:
        fig, axes = plt.subplots(1, 2, figsize=(7.15, 1.93), sharey=True)
        draw_bars(axes[0], fields[0], "(a) Mean MSE")
        draw_bars(axes[1], fields[1], "(b) Maximum case MSE")
        axes[0].set_ylabel("Interior MSE vs. PDE")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
        fig.subplots_adjust(left=0.103, right=0.988, top=0.87, bottom=0.27, wspace=0.12)
        fig.savefig(output / "fig07_2d_interior_mse.png", dpi=450)
        plt.close(fig)
        return

    for field, title, filename in zip(
            fields, ("Mean MSE across test cases", "Maximum MSE across test cases"),
            ("mean_mse_bars.png", "maximum_mse_bars.png")):
        fig, ax = plt.subplots(figsize=(7.15, 2.65))
        draw_bars(ax, field, title)
        ax.set_ylabel("Interior MSE vs. PDE")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=False)
        fig.subplots_adjust(left=0.11, right=0.985, top=0.87, bottom=0.215)
        fig.savefig(output / filename, dpi=400)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--six-family-preview", type=Path, metavar="OUTPUT_DIR",
                        help="Pool the six main families by resolution without replacing paper figures.")
    parser.add_argument("--family-bars-preview", type=Path, metavar="OUTPUT_DIR",
                        help="Draw the mean and maximum MSE bars for Case-1 through Case-6.")
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.facecolor": "white",
    })
    if args.family_bars_preview is not None:
        plot_family_bars(args.family_bars_preview)
        return
    if args.six_family_preview is not None:
        plot_six_family_preview(args.six_family_preview)
        return

    settings = yaml.safe_load((ROOT / "configs" / "2D" / "evaluate.yaml").read_text(encoding="utf-8"))
    for dataset in settings["evaluation"]["default_cases"]:
        family = dataset.split("_ext_", 1)[0]
        rows = compare_case(dataset, settings["cases"][dataset])
        folder = RESULTS / dataset / "summary_comparisons"
        folder.mkdir(exist_ok=True)
        with (folder / "interior_mse.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        plot_dataset(rows, family, folder / "interior_mse.png")
        print(f"{family}: {len(rows) // len(METHODS)} cases, "
              f"{sum(row['interior_mse'] is None for row in rows)} missing model meshes, median ratio {score(rows):.4g}")
    plot_family_bars(FIGURES, manuscript=True)
    plot_repair()


if __name__ == "__main__":
    main()

