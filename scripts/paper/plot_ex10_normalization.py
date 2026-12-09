"""Build the ex10 rounded U-notch comparison from the paired evaluation archive."""

import csv
import json
import os
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "experiments/ex10/eval"
SETS = (
    ("run_ext_0_1000_61_21", "60x20", (101, 201)),
    ("run_ext_1_500_41_41", "40x40", (101, 201, 401)),
)
DEPTHS = ("1.52", "1.55")
LOSSES = (
    ("Raw", "e1", "#A14E2C"),
    ("Normalized", "baseline", "#087E77"),
)


def load_rows():
    rows = []
    for dataset, training_mesh, sizes in SETS:
        for loss, variant, _ in LOSSES:
            for points in sizes:
                for depth in DEPTHS:
                    path = ARCHIVE / dataset / "seed_20261030/v1" / variant / f"{points}x{points}" / depth / "results.json"
                    record = json.loads(path.read_text(encoding="utf-8-sig"))
                    if (record["case"], record["grid_shape"], record["value"]) != (
                        dataset, [points, points], float(depth),
                    ):
                        raise ValueError(f"Unexpected evaluation identity at {path}")
                    mesh = record["metrics"]["HMONet"]
                    rows.append({
                        "dataset": dataset, "training_cells": training_mesh,
                        "seed": 20261030, "loss": loss, "depth": depth,
                        "evaluation_cells_per_direction": points - 1,
                        "interior_mse": record["interior_mse_vs_pde"]["HMONet"],
                        "minimum_scaled_jacobian": mesh["scaled_jacobian"]["minimum"],
                        "maximum_cell_angle_deg": mesh["max_angle"]["maximum"],
                        "invalid_cells": mesh["invalid_cells"]["count"],
                        "invalid_cell_fraction": mesh["invalid_cells"]["fraction"],
                    })
    return rows


def table_body(rows):
    lines = [
        r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}llrrr@{}}\toprule",
        r"Training mesh & Loss & Valid & Mean MSE & Min. $J_s$\\\midrule",
    ]
    for index, (_, mesh, _) in enumerate(SETS):
        width, height = mesh.split("x")
        if index:
            lines.append(r"\midrule")
        for i, (loss, _, _) in enumerate(LOSSES):
            cases = [r for r in rows if r["training_cells"] == mesh and r["loss"] == loss]
            valid = sum(r["invalid_cells"] == 0 for r in cases)
            mse, exponent = f"{mean(r['interior_mse'] for r in cases):.3e}".split("e")
            worst = min(r["minimum_scaled_jacobian"] for r in cases)
            printed_mesh = "$" + rf"{width}\times{height}$" if i == 0 else ""
            mse_tex = "$" + rf"{mse}\times10^{{{int(exponent)}}}$"
            lines.append(rf"{printed_mesh} & {loss} & {valid}/{len(cases)} & {mse_tex} & {worst:.4g}\\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular*}", ""])


def case_table_body(rows):
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrrr@{}}\toprule",
        r"& & & \multicolumn{2}{c}{Invalid cells} & \multicolumn{2}{c}{Interior MSE}"
        r" & \multicolumn{2}{c}{Min. $J_s$} & \multicolumn{2}{c}{Max. angle ($^\circ$)}\\",
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(l){10-11}",
        r"Training mesh & Test mesh & Depth & Raw & Norm. & Raw & Norm."
        r" & Raw & Norm. & Raw & Norm.\\\midrule",
    ]
    for index, (_, mesh, sizes) in enumerate(SETS):
        if index:
            lines.append(r"\midrule")
        width, height = mesh.split("x")
        for points in sizes:
            for depth in DEPTHS:
                pair = [
                    row for row in rows if row["training_cells"] == mesh
                    and row["evaluation_cells_per_direction"] == points - 1
                    and row["depth"] == depth
                ]
                training_mesh = rf"\({width}\times{height}\)" if points == sizes[0] and depth == DEPTHS[0] else ""
                cells = points - 1
                test_mesh = rf"\({cells}\times{cells}\)" if depth == DEPTHS[0] else ""
                errors = []
                for row in pair:
                    mse, exponent = f"{row['interior_mse']:.3e}".split("e")
                    errors.append(rf"\({mse}\times10^{{{int(exponent)}}}\)")
                fields = [training_mesh, test_mesh, depth]
                fields.extend(str(row["invalid_cells"]) for row in pair)
                fields.extend(errors)
                fields.extend(f"{row['minimum_scaled_jacobian']:.4g}" for row in pair)
                fields.extend(f"{row['maximum_cell_angle_deg']:.4g}" for row in pair)
                lines.append(" & ".join(fields) + r"\\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular*}", ""])


def draw(rows, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, (invalid, mse, jacobian) = plt.subplots(1, 3, figsize=(7.6, 2.64))
    for loss, _, color in LOSSES:
        for depth, marker, style in zip(DEPTHS, ("o", "s"), ("-", "--")):
            selection = [r for r in rows if r["training_cells"] == "40x40"
                         and r["loss"] == loss and r["depth"] == depth]
            x = [r["evaluation_cells_per_direction"] for r in selection]
            for ax, key in ((mse, "interior_mse"), (jacobian, "minimum_scaled_jacobian")):
                ax.plot(x, [r[key] for r in selection], linestyle=style, marker=marker,
                        lw=1.2, ms=3.6, color=color)
    for index, (loss, _, color) in enumerate(LOSSES):
        selection = [r for r in rows if r["training_cells"] == "60x20"
                     and r["loss"] == loss and r["depth"] == "1.55"]
        x = [i + (index - 0.5) * 0.34 for i in range(len(selection))]
        bars = invalid.bar(x, [r["invalid_cells"] for r in selection], width=0.32, color=color)
        invalid.bar_label(bars, padding=2, fontsize=8)
    invalid.set(xticks=(0, 1), xticklabels=("100", "200"), ylim=(0, 42),
                yticks=(0, 10, 20, 30, 40), ylabel="Invalid cells",
                title="(a) Cell validity at depth 1.55")
    mse.set(yscale="log", ylabel="Interior MSE", title="(b) Agreement with Winslow")
    jacobian.set(ylabel=r"Minimum scaled $J_s$", title="(c) Worst-cell shape")
    for ax in (mse, jacobian):
        ax.set(xticks=(100, 200, 400))
    for ax in (invalid, mse, jacobian):
        ax.set(xlabel="Cells per direction")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.title.set_fontsize(9)
        ax.xaxis.label.set_fontsize(8)
        ax.yaxis.label.set_fontsize(8)
    labels = [Line2D([], [], color=color, lw=1.4, label=loss) for loss, _, color in LOSSES]
    labels.extend(Line2D([], [], color="#465462", marker=marker, linestyle=style, lw=1.05,
                         ms=3.6, label=f"Depth {depth}")
                  for depth, marker, style in zip(DEPTHS, ("o", "s"), ("-", "--")))
    fig.legend(handles=labels, loc="upper center", ncol=4, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 0.995))
    fig.subplots_adjust(left=0.083, right=0.985, wspace=0.58, top=0.76, bottom=0.20)
    fig.savefig(destination, dpi=420, facecolor="white")
    plt.close(fig)


def main():
    rows = load_rows()
    for edition in ("IEEE", "ELSEVIER"):
        folder = ROOT / "paper" / edition
        (folder / "tables/ex10_normalization.tex").write_text(table_body(rows), encoding="utf-8")
        (folder / "tables/ex10_normalization_cases.tex").write_text(
            case_table_body(rows), encoding="utf-8",
        )
        with (folder / "supplement_data/ex10_run_cases.csv").open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    paper = ROOT / "paper"
    with TemporaryDirectory(prefix=".mpl_ex10_", dir=paper) as cache:
        os.environ["MPLCONFIGDIR"] = cache
        figure = "figures/figS3_ex10_normalization.png"
        draw(rows, paper / "IEEE" / figure)
        (paper / "ELSEVIER" / figure).write_bytes((paper / "IEEE" / figure).read_bytes())


if __name__ == "__main__":
    main()
