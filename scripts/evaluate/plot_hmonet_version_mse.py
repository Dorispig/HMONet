"""Compare formal 2-D HMONet v1, v2 and ex11 e2 by MSE."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.mesh.sampling import logical_grid
from src.evaluation.artifacts import file_digest
from src.evaluation.configuration import create_geometry
from src.evaluation.inference import load_network, predict
from src.utils.config import load_yaml_mapping
from src.utils.hmonet_runs import formal_hmonet_artifact
from src.utils.paths import resolve_project_path

RESULTS = ROOT / "outputs/results/2D"
TRAINING = ROOT / "outputs/training/2D"
EX11 = ROOT / "experiments/ex11/2D/e2_location_only"
DEFAULT_OUTPUT = ROOT / "outputs/reports/2D/hmonet_coefficient_mse"
FORMAL_TAGS = ("v1", "v2")
SERIES = (
    ("v1", "v1  Full coefficients", "#24618F"),
    ("v2", "v2  Geometry only", "#C37527"),
    ("e2", "e2  Location only", "#258577"),
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def interior_nodes(coords, shape, source):
    if coords.shape != (math.prod(shape), 2) or not np.isfinite(coords).all():
        raise ValueError(f"Expected a finite 2-D mesh of shape {shape}: {source}")
    return coords.astype(np.float64, copy=False).reshape(*shape, 2)[1:-1, 1:-1]


def read_interior(path, shape):
    return interior_nodes(np.load(path, allow_pickle=False), shape, path)


def evaluation_mse(dataset, spec, e2_checkpoint, device):
    """Give each configured parameter and resolution pair equal weight."""
    values = {tag: [] for tag, _, _ in SERIES}
    checkpoint_hashes = {tag: set() for tag in FORMAL_TAGS}
    network = None
    if e2_checkpoint is not None:
        network, input_shape, _ = load_network(
            e2_checkpoint, "HMONet", 2, "corner_corrected_affine", device,
        )
        if network.projection_coefficient_mode != "location_only":
            raise ValueError(f"Expected a location-only checkpoint: {e2_checkpoint}")
    options = {
        "query_batch_size": 50000,
        "inference_warmup_runs": 0,
        "inference_timing_repeats": 1,
        "curve_kernel_backend": "auto",
    }
    for shape in map(tuple, spec["grid_shapes"]):
        grid = "x".join(map(str, shape))
        queries = logical_grid(shape) if network is not None else None
        for parameter in spec["values"]:
            case = RESULTS / dataset / grid / f"{parameter:g}"
            reference = read_interior(case / "PDE/mesh.npy", shape)
            for tag in FORMAL_TAGS:
                record = read_json(formal_hmonet_artifact(case, "results.json", tag))
                if (record["case"], record["grid_shape"], record["value"]) != (
                    dataset, list(shape), parameter,
                ):
                    raise ValueError(f"Evaluation metadata disagrees with {case} ({tag})")
                checkpoint_hashes[tag].add(
                    record["evaluation_identity"]["checkpoint_sha256"]["HMONet"]
                )
                raw = formal_hmonet_artifact(case, "HMONet/CCAP/raw", tag)
                nodes = read_interior(raw / "mesh.npy", shape)
                mse = float(np.mean(np.square(nodes - reference)))
                saved = record.get("interior_mse_vs_pde", {}).get("HMONet")
                if saved is not None and not math.isclose(saved, mse, rel_tol=1e-9, abs_tol=1e-15):
                    raise ValueError(f"Archived MSE disagrees with the meshes in {raw}")
                values[tag].append(mse)
            if network is not None:
                geometry, _ = create_geometry(2, spec, parameter)
                coords, _ = predict(network, "HMONet", geometry, input_shape, queries, device, options)
                nodes = interior_nodes(coords, shape, e2_checkpoint)
                values["e2"].append(float(np.mean(np.square(nodes - reference))))
    if any(len(hashes) != 1 for hashes in checkpoint_hashes.values()):
        raise ValueError(f"Expected one checkpoint per version across all cases for {dataset}")
    return len(values["v1"]), {tag: mean(series) if series else None for tag, series in values.items()}, {
        tag: next(iter(hashes)) for tag, hashes in checkpoint_hashes.items()
    }


def formal_training_summary(dataset, tag, checkpoint_hash):
    """Find the training history for the checkpoint actually used in evaluation."""
    archive = TRAINING / dataset / "hmonet/CCAP" / tag
    matches = []
    for path in sorted(archive.glob("*/training_summary.json")):
        summary = read_json(path)
        if summary.get("dataset_name") != dataset:
            continue
        checkpoint = summary.get("best_checkpoint")
        if checkpoint and (checkpoint := resolve_project_path(checkpoint)).is_file():
            if file_digest(checkpoint) == checkpoint_hash:
                matches.append((path, summary))
    if len(matches) != 1:
        raise ValueError(f"Expected one matching training summary under {archive}")
    return matches[0]


def minimum_logged_mse(path, summary):
    history = summary["dataset_mse_history"]
    valid = [float(value) for value in history if value is not None and math.isfinite(value)]
    if not valid or min(valid) <= 0 or len(summary["dataset_mse_epochs"]) != len(history):
        raise ValueError(f"Invalid fixed-grid MSE history in {path}")
    return min(valid), (summary["seed"], summary["mse_scope"], summary["dataset_mse_scale"])


def collect_comparisons(device, seed):
    config = load_yaml_mapping(ROOT / "configs/2D/evaluate.yaml")
    rows = []
    for dataset in config["evaluation"]["default_cases"]:
        e2_root = EX11 / dataset / f"seed_{seed}" / "v1"
        e2_log = e2_root / "training/training_summary.json"
        e2_summary = read_json(e2_log) if e2_log.is_file() else None
        e2_checkpoint = None
        if e2_summary is not None:
            if e2_summary["dataset_name"] != dataset or e2_summary["seed"] != seed:
                raise ValueError(f"Unexpected dataset or seed in {e2_log}")
            checkpoint_path = e2_summary.get("best_checkpoint")
            if checkpoint_path and resolve_project_path(checkpoint_path).is_file():
                e2_checkpoint = resolve_project_path(checkpoint_path)
        count, evaluation, checkpoint_hashes = evaluation_mse(
            dataset, config["cases"][dataset], e2_checkpoint, device,
        )
        minima = {
            tag: minimum_logged_mse(*formal_training_summary(dataset, tag, digest))
            for tag, digest in checkpoint_hashes.items()
        }
        if e2_summary is not None:
            minima["e2"] = minimum_logged_mse(e2_log, e2_summary)
        if len({protocol for _, protocol in minima.values()}) != 1 or minima["v1"][1][0] != seed:
            raise ValueError(f"Training MSE protocols or seeds differ for {dataset}")
        rows.append({
            "family": dataset.split("_ext_", 1)[0].upper(),
            "cases": count,
            "evaluation": evaluation,
            "training": {tag: minima[tag][0] if tag in minima else None for tag, _, _ in SERIES},
        })
    return rows


def draw_bars(plt, rows, field, title, subtitle, ylabel, destination):
    x = np.arange(len(rows))
    width = 0.223
    values = [row[field][tag] for row in rows for tag, _, _ in SERIES if row[field][tag] is not None]
    lower = 10 ** math.floor(math.log10(min(values) / 1.6))
    upper = max(values) * 3
    fig, ax = plt.subplots(figsize=(16.8, 5.6))
    for offset, (tag, label, color) in zip((-0.30, 0, 0.30), SERIES):
        positions = x + offset
        observed = np.array([row[field][tag] is not None for row in rows])
        series = np.array([row[field][tag] for row in rows if row[field][tag] is not None])
        ax.bar(positions[observed], series - lower, bottom=lower, width=width,
               color=color, label=label, zorder=3)
        for position, value in zip(positions[observed], series):
            mantissa, exponent = f"{value:.2e}".split("e")
            ax.annotate(f"{mantissa}e{int(exponent)}", (position, value), xytext=(0, 5),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=7.1, color="#182C3D")
        for position in positions[~observed]:
            ax.text(position, 0.02, "n/a", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", color="#516675", fontsize=8)
    ax.set_yscale("log")
    ax.set_ylim(lower, upper)
    ax.set_xlim(-0.55, len(rows) - 0.45)
    ax.set_xticks(x, [row["family"] for row in rows])
    ax.set_ylabel(ylabel, labelpad=9)
    ax.set_xlabel("2-D boundary dataset", labelpad=9)
    ax.tick_params(axis="x", length=0, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="y", which="major", color="#DBE3EB", linewidth=0.75)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9BABBA")
    fig.text(0.08, 0.94, title, ha="left", fontsize=15, weight="bold", color="#182C3D")
    fig.text(0.08, 0.887, subtitle, ha="left", fontsize=10, color="#465E71")
    ax.legend(loc="upper right", bbox_to_anchor=(1, 1.106), ncols=3, frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.08, right=0.987, bottom=0.155, top=0.77)
    fig.savefig(destination, dpi=280, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cpu", help="Device for inference with saved e2 checkpoints.")
    parser.add_argument("--seed", type=int, default=20261030)
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    rows = collect_comparisons(torch.device(args.device), args.seed)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".mpl-", dir=output) as cache:
        os.environ["MPLCONFIGDIR"] = cache
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        draw_bars(
            plt, rows, "evaluation", "Evaluation MSE against the PDE reference",
            "Per-dataset mean over the configured test parameters and 101, 201 and 401 nodes per direction",
            "Interior coordinate MSE",
            output / "evaluation_mse.png",
        )
        draw_bars(
            plt, rows, "training", "Best fixed-grid MSE during training",
            "Minimum logged training MSE over all monitored epochs for each run",
            "Minimum logged training MSE",
            output / "best_training_mse.png",
        )
    print("dataset  cases  eval_v1  eval_v2  eval_e2  train_v1  train_v2  train_e2")
    for row in rows:
        values = []
        for field in ("evaluation", "training"):
            for tag, _, _ in SERIES:
                value = row[field][tag]
                values.append(f"{value:.7e}" if value is not None else "n/a")
        print(f"{row['family']:<8} {row['cases']:>4}  " + "  ".join(values))
    print(output)


if __name__ == "__main__":
    main()
