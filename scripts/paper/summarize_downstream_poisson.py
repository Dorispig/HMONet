"""Plot manuscript panels and tabulate the archived manufactured Poisson benchmark."""
import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
METHODS = ["TFI", "PDE_Winslow", "MeshONet", "PI-MeshONet", "HMONet", "ResMetaMesh"]
NAMES = ["TFI", "PDE", "MeshONet", "PI-MeshONet", "HMONet", "ResMetaMesh"]
GEOMETRY_NAMES = {
    "air_t": "Airfoil",
    "esa": "Eccentric semi-annulus",
    "rse": "Semi-elliptic roof",
    "run": "U-notch",
    "vsc": "S-channel",
    "tri_p": "Triangular protrusions",
}
FIELDS = {"sine_product": "Field 1", "exponential_sine": "Field 2"}
PROTOCOLS = ["exact_boundary_control", "raw"]
ERR = ["relative_l2_error", "relative_h1_seminorm_error"]
GRIDS = [101, 201, 401]
CELL_COUNTS = [n - 1 for n in GRIDS]
COLORS = ["#78818C", "#172D49", "#BB5B24", "#7D5486", "#137785", "#9B8740"]
KEY = ["dataset", "parameter_value", "nodes", "manufactured_solution"]


def fit_orders(rows):
    records = []
    group = ["protocol", "method", "dataset", "parameter_value", "manufactured_solution"]
    for key, block in rows.groupby(group, sort=False):
        block = block.sort_values("nodes")
        if block.nodes.tolist() == GRIDS and block.success.all():
            record = dict(zip(group, key))
            log_h = -np.log(block.nodes.to_numpy(dtype=float) - 1)
            centered_h = log_h - log_h.mean()
            for name, metric in zip(("order_l2", "order_h1"), ERR):
                errors = block[metric].to_numpy(dtype=float)
                if np.isfinite(errors).all() and np.all(errors > 0):
                    record[name] = float(centered_h @ np.log(errors) / (centered_h @ centered_h))
            records.append(record)
    return pd.DataFrame(records, columns=[*group, "order_l2", "order_h1"])


def export_tables(rows, output):
    rows.to_csv(output / f"all_{len(rows)}_attempts.csv", index=False, float_format="%.9g")
    orders = fit_orders(rows)
    orders.to_csv(output / "three_grid_orders.csv", index=False, float_format="%.9g")
    rows.loc[~rows.success].to_csv(output / "failed_attempts.csv", index=False)
    group = ["protocol", "method", "manufactured_solution"]
    coverage = rows.groupby(group).success.agg(succeeded="sum", attempted="size")
    fine_cols = [*ERR, "nodal_maximum_absolute_error", "assembly_seconds",
                 "solve_seconds", "fem_seconds"]
    fine = rows.loc[(rows.nodes == 401) & rows.success].groupby(group)[fine_cols].median()
    stats = coverage.join(fine).join(orders.groupby(group)[["order_l2", "order_h1"]].median())
    fine_counts = rows.loc[rows.nodes == 401].groupby(group).success.agg(fine_success="sum", fine_attempts="size")
    stats.join(fine_counts).to_csv(output / "table_XII_by_field.csv", float_format="%.9g")
    ok = rows.loc[rows.success]
    ok.groupby(["protocol", "method", "nodes"])[["assembly_seconds", "solve_seconds", "fem_seconds"]].median().to_csv(
        output / "timing_by_grid.csv", float_format="%.9g")
    selection = ok.loc[ok.protocol == PROTOCOLS[0]]
    h = selection.loc[selection.method == "HMONet"].set_index(KEY)
    pde = selection.loc[selection.method == "PDE_Winslow"].set_index(KEY)
    pairs = h[[*ERR, "fem_seconds"]].join(pde[[*ERR, "fem_seconds"]], how="inner", lsuffix="_hmonet", rsuffix="_pde")
    for metric in [*ERR, "fem_seconds"]:
        pairs[metric + "_ratio_hmonet_to_pde"] = pairs[metric + "_hmonet"] / pairs[metric + "_pde"]
    pairs.to_csv(output / "paired_hmonet_winslow.csv", float_format="%.9g")


def save(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_success(rows, output):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4), layout="constrained", sharey=True)
    for axis, protocol, title in zip(axes, PROTOCOLS, ["Common boundary", "Raw meshes"]):
        counts = rows.loc[rows.protocol == protocol].groupby("method").success.agg(["sum", "size"]).reindex(METHODS)
        bars = axis.barh(NAMES, counts["sum"], color=COLORS, height=.63)
        axis.bar_label(bars, labels=[f"{ok}/{total}" for ok, total in counts.itertuples(index=False)], padding=4)
        limit = int(counts["size"].max())
        axis.set(xlim=(0, 1.23 * limit), xticks=np.linspace(0, limit, 5), title=title,
                 xlabel="Successful solves")
        axis.grid(axis="x", alpha=.22)
        axis.set_axisbelow(True)
    axes[0].invert_yaxis()
    save(fig, output, "solver_success")


def plot_convergence(rows, output, protocol, cases, *, methods=METHODS):
    fig, axes = plt.subplots(len(cases), 4, figsize=(12.6, 2.35 * len(cases) + .4),
                             layout="constrained", squeeze=False)
    subset = rows.loc[rows.protocol == protocol]
    for ix, (geometry, dataset, values) in enumerate(cases):
        for jx, field in enumerate(FIELDS):
            panel = subset.loc[(subset.dataset == dataset) & (subset.manufactured_solution == field)]
            for kx, (metric, title) in enumerate(zip(ERR, [r"Relative $L_2$", r"Relative $H^1$ seminorm"])):
                ax = axes[ix, jx * 2 + kx]
                for method, name, color, marker in zip(METHODS, NAMES, COLORS, ["v", "s", "D", "^", "o", "X"]):
                    if method not in methods:
                        continue
                    series = panel.loc[panel.method == method]
                    extremes = [(values[-1], "-")]
                    if len(values) > 1:
                        extremes.insert(0, (values[0], "--"))
                    for value, style in extremes:
                        y = series.loc[series.parameter_value == value].set_index("nodes")[metric].reindex(GRIDS)
                        if not y.isna().all():
                            ax.plot(CELL_COUNTS, y, style, marker=marker, color=color, ms=3.5, lw=1.2,
                                    label=name if value == values[1] else None)
                errors = panel.loc[panel.success, metric]
                if errors.empty:
                    ax.text(.5, .5, "No successful solves", transform=ax.transAxes, ha="center")
                else:
                    anchor = errors.max() * 1.24
                    ax.plot(CELL_COUNTS, anchor * (100 / (np.array(GRIDS) - 1)) ** (2 - kx), ":",
                            color="#41464d", lw=1.1, label="Q1 reference")
                ax.set(xscale="log", yscale="log", xlabel="Cells per direction",
                       title=f"{geometry}, {FIELDS[field]} | {title}")
                ax.set_xticks(CELL_COUNTS, [str(n) for n in CELL_COUNTS])
                ax.xaxis.set_minor_locator(NullLocator())
                ax.grid(axis="y", alpha=.21)
    handles = {}
    for axis in axes.flat:
        h, labels = axis.get_legend_handles_labels()
        handles.update(zip(labels, h))
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=len(handles), frameon=False)
    title = "Common boundary" if protocol == PROTOCOLS[0] else "Raw meshes"
    fig.suptitle(f"{title}  |  dashed: lower parameter; solid: higher parameter", fontsize=12)
    save(fig, output, "figS2_poisson_convergence" if protocol == PROTOCOLS[0] else "supp_convergence_raw")


def plot_timing(rows, output):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.35), layout="constrained", sharey=True)
    for i, (ax, protocol) in enumerate(zip(axes, PROTOCOLS)):
        subset = rows.loc[(rows.protocol == protocol) & rows.success]
        for method, name, color in zip(METHODS, NAMES, COLORS):
            median = subset.loc[subset.method == method].groupby("nodes").fem_seconds.median().reindex(GRIDS)
            if median.notna().any():
                ax.plot(CELL_COUNTS, median, marker="o", color=color, lw=1.25, label=name)
        ax.set(xscale="log", yscale="log", title=["Common boundary", "Raw meshes"][i],
               xlabel="Cells per direction")
        ax.set_xticks(CELL_COUNTS, [str(n) for n in CELL_COUNTS])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.grid(axis="y", alpha=.23)
    axes[0].set_ylabel("Median assembly + solve (s)")
    h, labels = axes[1].get_legend_handles_labels()
    fig.legend(h, labels, loc="outside lower center", ncols=len(h), frameon=False)
    save(fig, output, "fem_time")


def load_field(source, dataset, value, field, method):
    path = source / dataset / f"{value:g}" / "201x201" / field / PROTOCOLS[0] / "fields" / f"{method}.npz"
    if not path.is_file():
        return None
    with np.load(path) as archive:
        return [archive[k] for k in ("points", "solution", "error")]


def plot_fields(sources, rows, output, cases):
    for geometry, dataset, values in cases:
        source = sources[dataset]
        value = max(values)
        fig, axes = plt.subplots(2, 6, figsize=(13.2, 5), layout="constrained",
                                 gridspec_kw={"width_ratios": [1, 1, .065, 1, 1, .065]})
        for k, (field, label) in enumerate(FIELDS.items()):
            selection = rows.loc[(rows.dataset == dataset) & (rows.parameter_value == value)
                                 & (rows.nodes == 201) & (rows.manufactured_solution == field)
                                 & (rows.protocol == PROTOCOLS[0])].set_index("method")
            data = []
            for method in ("PDE_Winslow", "HMONet"):
                result = load_field(source, dataset, value, field, method.lower()) if selection.at[method, "success"] else None
                if result is None and selection.at[method, "success"]:
                    raise FileNotFoundError(f"Missing nodal field for {dataset}, {value:g}, {field}, {method}")
                data.append(result)
            available = [x for x in data if x is not None]
            solutions = np.concatenate([x[1] for x in available]) if available else np.array([0, 1])
            errors = np.abs(np.concatenate([x[2] for x in available])) if available else np.array([0])
            hi = 10 ** math.ceil(math.log10(max(errors.max(), 1e-16)))
            lo = hi / 10000
            norms = [Normalize(solutions.min(), solutions.max()), LogNorm(lo, hi)]
            for i, label_type in enumerate(("solution", "absolute error")):
                im = None
                for j, name in enumerate(("PDE", "HMONet")):
                    ax = axes[k, i * 3 + j]
                    ax.set(title=f"{name} | {label_type}", aspect="equal")
                    if data[j] is None:
                        ax.text(.5, .5, "Mesh rejected", transform=ax.transAxes, ha="center", va="center")
                        ax.set_axis_off()
                        continue
                    points, solution, error = data[j]
                    query = np.indices((201, 201)).reshape(2, -1)
                    lower = (query[0] < 200) & (query[1] < 200)
                    k0 = np.flatnonzero(lower)
                    triangles = np.vstack([np.column_stack((k0, k0 + 201, k0 + 202)),
                                           np.column_stack((k0, k0 + 202, k0 + 1))])
                    ax = axes[k, i * 3 + j]
                    scalar = solution if i == 0 else np.maximum(np.abs(error), lo)
                    im = ax.tripcolor(*points.T, triangles, scalar, shading="gouraud",
                                      cmap=["viridis", "magma"][i], norm=norms[i], rasterized=True)
                    ax.set(title=f"{name} | {label_type}", aspect="equal")
                    ax.set_xticks([])
                    ax.set_yticks([])
                    for spine in ax.spines.values():
                        spine.set_visible(False)
                    if j == 0 and i == 0:
                        ax.set_ylabel(label)
                cax = axes[k, i * 3 + 2]
                if im is None:
                    cax.set_axis_off()
                else:
                    fig.colorbar(im, cax=cax)
        case = next(index for index, prefix in enumerate(GEOMETRY_NAMES, start=1)
                    if dataset.startswith(prefix + "_ext_"))
        fig.suptitle(f"2D Case-{case}, parameter {value:g} | 200 x 200 cells | common boundary", fontsize=12)
        slug = {"Airfoil": "airfoil", "U-notch": "u_notch"}.get(geometry, dataset.split("_ext_")[0])
        name = "fig16_u_notch_fields" if slug == "u_notch" else f"{slug}_fields"
        save(fig, output, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, action="append",
                        help="Downstream output root. Repeat to join disjoint dataset runs.")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/reports/2D/downstream_poisson_paper")
    args = parser.parse_args()
    frames = []
    sources = {}
    for source in args.source or [ROOT / "outputs/downstream/poisson_2d"]:
        frame = pd.read_csv(source / "aggregate/metrics_by_case.csv")
        for dataset in frame.dataset.unique():
            if dataset in sources:
                parser.error(f"Dataset appears in multiple archives: {dataset}")
            sources[dataset] = source
        frames.append(frame)
    rows = pd.concat(frames, ignore_index=True)
    cases = []
    for prefix, name in GEOMETRY_NAMES.items():
        dataset = f"{prefix}_ext_1_500_41_41"
        if dataset in sources:
            values = sorted(rows.loc[rows.dataset == dataset, "parameter_value"].unique())
            cases.append((name, dataset, values))
    if {dataset for _, dataset, _ in cases} != set(sources):
        parser.error("This report expects archives for the six manuscript geometry families.")
    rows["nodes"] = rows.grid_shape.str.split("x").str[0].astype(int)
    rows["success"] = rows.status.eq("success")
    rows["fem_seconds"] = rows.assembly_seconds + rows.solve_seconds
    expected = {(dataset, value, n, p, m, f)
                for _, dataset, values in cases for value in values for n in GRIDS
                for p in PROTOCOLS for m in METHODS for f in FIELDS}
    keys = [*KEY, "protocol", "method"]
    observed = {(r.dataset, r.parameter_value, r.nodes, r.protocol, r.method, r.manufactured_solution)
                for r in rows.itertuples()}
    if observed != expected or rows.duplicated(keys).any():
        parser.error(f"Expected one row per case for all {len(expected)} attempts.")
    if not rows.loc[rows.success, [*ERR, "fem_seconds"]].notna().all().all():
        parser.error("A successful solve is missing error or timing data.")
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
    export_tables(rows, args.output)
    plot_fields(sources, rows, args.output, cases)
    plot_success(rows, args.output)
    manuscript_cases = [case for case in cases if case[0] in ("Airfoil", "U-notch")]
    plot_convergence(rows, args.output, PROTOCOLS[0], manuscript_cases,
                     methods=("TFI", "PDE_Winslow", "HMONet"))
    plot_convergence(rows, args.output, PROTOCOLS[1], cases)
    plot_timing(rows, args.output)


if __name__ == "__main__":
    main()
