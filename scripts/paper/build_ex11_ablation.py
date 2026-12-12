"""Build the projection-coefficient ablation figure and table for both papers."""

import argparse
import json
import os
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "experiments/ex11/2D/eval"
CASES = (
    ("Case-1", "air_t_ext_1_500_41_41", ("0.62", "0.65")),
    ("Case-4", "run_ext_1_500_41_41", ("1.52", "1.55")),
)
VARIANTS = (
    ("Both factors", "baseline", "#254B71"),
    ("Geometry only", "e1", "#278477"),
    ("Location only", "e2", "#BC6D38"),
)
NODE_COUNTS = (101, 201)


def read_cases():
    for case, dataset, parameters in CASES:
        for nodes in NODE_COUNTS:
            for parameter in parameters:
                scores = []
                for _, variant, _ in VARIANTS:
                    path = (
                        ARCHIVE / dataset / "seed_20261030/v1" / variant
                        / f"{nodes}x{nodes}" / parameter / "results.json"
                    )
                    data = json.loads(path.read_text(encoding="utf-8-sig"))
                    if (data["case"], data["grid_shape"], data["value"], data["generation_only"]) != (
                        dataset, [nodes, nodes], float(parameter), False,
                    ):
                        raise ValueError(f"Unexpected evaluation identity at {path}")
                    metrics = data["metrics"]["HMONet"]
                    scores.append((
                        data["interior_mse_vs_pde"]["HMONet"],
                        metrics["scaled_jacobian"]["minimum"],
                        metrics["invalid_cells"]["count"],
                    ))
                yield case, nodes - 1, parameter, scores


def write_table(rows, destination):
    lines = []
    for case, size, parameter, scores in rows:
        first_in_case = size == NODE_COUNTS[0] - 1 and parameter == next(
            parameters[0] for label, _, parameters in CASES if label == case
        )
        if first_in_case and lines:
            lines.append(r"\midrule")
        best = max(range(len(scores)), key=lambda index: scores[index][1])
        values = []
        for index, (_, jacobian, invalid) in enumerate(scores):
            value = f"{jacobian:#.4g}"
            if invalid:
                value = rf"\({value}^{{\dagger}}\)"
            if index == best:
                value = r"\textbf{" + value + "}"
            values.append(value)
        fields = (case if first_in_case else "", rf"\({size}\times{size}\)", parameter, *values)
        lines.append(" & ".join(fields) + r" \\")
    lines.append(r"\bottomrule")
    (destination / "ex11_scaled_jacobian_rows.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def write_figure(rows, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.8,
    })
    fig, ax = plt.subplots(figsize=(3.47, 1.84))
    fig.subplots_adjust(left=0.23, right=0.985, top=0.815, bottom=0.17)
    labels = [case for case, _, _ in CASES]
    width = 0.21
    for index, (label, _, color) in enumerate(VARIANTS):
        averages = [
            mean(scores[index][0] for case, _, _, scores in rows if case == name)
            for name in labels
        ]
        ax.bar(
            [i + (index - 1) * width for i in range(len(labels))],
            averages, width=width, color=color, label=label,
        )
    ax.set(yscale="log", ylim=(1e-6, 1e-4), ylabel="Mean interior MSE",
           xticks=range(len(labels)), xticklabels=labels, xlim=(-0.5, 1.5))
    ax.set_yticks([1e-6, 1e-5, 1e-4])
    ax.tick_params(which="major", length=3, width=0.6, pad=2)
    ax.tick_params(which="minor", length=1.8, width=0.5)
    ax.set_axisbelow(True)
    ax.grid(axis="y", which="major", color="#D5D9DD", linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(0.6)
    handles, legend_labels = ax.get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=3, frameon=False,
               handlelength=1.25, handletextpad=0.45, columnspacing=0.9)
    fig.savefig(destination / "fig15_ex11_coefficient_mse.png", dpi=600, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/reports/2D/ex11_paper",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache = args.output_dir / ".mplconfig"
    os.environ.setdefault("MPLCONFIGDIR", str(cache.resolve()))
    rows = list(read_cases())
    write_table(rows, args.output_dir)
    write_figure(rows, args.output_dir)
    for case, _, _ in CASES:
        selected = [scores for name, _, _, scores in rows if name == case]
        print(case, [mean(scores[i][0] for scores in selected) for i in range(len(VARIANTS))])
        for name, size, parameter, scores in rows:
            if name == case:
                print(size, parameter, [(jacobian, count) for _, jacobian, count in scores])


if __name__ == "__main__":
    main()

