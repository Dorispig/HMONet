"""Plot the archived finite-difference step and sampling ablations."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "experiments/ex6/eval/air_t_ext_1_500_21_21"
VARIANTS = {0.008: "e1_6_fd0_008", 0.01: "baseline", 0.03: "e1_8_fd0_03", 0.05: "e1_4_fd0_05"}
SEEDS = (20260802, 20260917, 20261030)
GRIDS = (101, 201, 401)
VALUES = ("0.62", "0.65")
SAMPLING_UNIFORM = (0, 100, 200, 300, 400)
# Archived single-seed medians across six meshes per family.
SAMPLING_MEDIAN_MIN_SJ = {
    "Airfoil": (0.1892, 0.1952, 0.2086, 0.2005, 0.1919),
    "U-notch": (0.1393, 0.09987, 0.1402, 0.1237, 0.1511),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    stats = []
    for step, variant in VARIANTS.items():
        samples = []
        for seed in SEEDS:
            for n in GRIDS:
                for value in VALUES:
                    path = CASE / f"seed_{seed}" / "v1" / variant / f"{n}x{n}" / value / "results.json"
                    data = json.loads(path.read_text(encoding="utf-8-sig"))["metrics"]["HMONet"]
                    samples.append((data["scaled_jacobian"]["minimum"], data["max_angle"]["maximum"],
                                    data["invalid_cells"]["count"]))
        a = np.array(samples)
        stats.append(dict(step=step, cases=len(samples), invalid_meshes=int(np.count_nonzero(a[:, 2])),
                          median_min_sj=float(np.median(a[:, 0])), min_sj=float(min(a[:, 0])),
                          median_max_angle=float(np.median(a[:, 1])), max_angle=float(max(a[:, 1]))))
    with (args.output / "paper_fd_ablation.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=stats[0])
        writer.writeheader()
        writer.writerows(stats)
    fig, (jacobian, angle) = plt.subplots(1, 2, figsize=(3.5, 1.60), sharex=True)
    jacobian.plot(list(VARIANTS), [r["median_min_sj"] for r in stats],
                  "o-", color="#087e77", lw=1.2, ms=3, label="Median")
    jacobian.plot(list(VARIANTS), [r["min_sj"] for r in stats],
                  "s--", color="#a14e2c", lw=1, ms=3, label="Lowest")
    jacobian.legend(fontsize=6, loc="upper left", frameon=False, handlelength=1.7)
    angle.plot(list(VARIANTS), [r["median_max_angle"] for r in stats],
               "o-", color="#087e77", lw=1.2, ms=3)
    jacobian.set_ylabel(r"Min. scaled $J_s$", fontsize=7)
    angle.set_ylabel(r"Max. angle ($^\circ$)", fontsize=7)
    for ax in (jacobian, angle):
        ax.set(xscale="log", xticks=list(VARIANTS),
               xticklabels=[f"{step:.3f}" for step in VARIANTS], xlabel=r"Step $\Delta$")
        ax.tick_params(axis="x", labelrotation=45)
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.tick_params(labelsize=6, length=2)
        ax.grid(axis="y", alpha=.22)
    fig.tight_layout(pad=.4)
    fig.savefig(args.output / "fig18_fd_ablation.png", dpi=420)
    plt.close(fig)
    plot_sampling(args.output)


def plot_sampling(output):
    fig, ax = plt.subplots(figsize=(3.5, 1.54))
    for (label, values), style, color in zip(SAMPLING_MEDIAN_MIN_SJ.items(),
                                             ("o-", "s--"), ("#087e77", "#a14e2c")):
        ax.plot(SAMPLING_UNIFORM, values, style, color=color, label=label, lw=1.2, ms=3)
    ax.set_xticks(SAMPLING_UNIFORM)
    ax.set_xlabel("Uniform samples out of 400", fontsize=8)
    ax.set_ylabel(r"Median min. scaled $J_s$", fontsize=7)
    ax.set_ylim(0.085, 0.24)
    ax.tick_params(labelsize=7, length=2)
    ax.grid(axis="y", alpha=.22)
    ax.legend(fontsize=7, frameon=False, ncols=2, loc="upper left")
    fig.tight_layout(pad=.4)
    fig.savefig(output / "fig19_sampling_ablation.png", dpi=420)
    plt.close(fig)



if __name__ == "__main__":
    main()
