"""Redraw the ex11 comparison and quality fields from the six saved checkpoints."""

import argparse
from itertools import product
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle
import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from src.data.mesh.sampling import logical_grid
from src.evaluation.configuration import create_geometry
from src.evaluation.inference import load_network, predict
from src.evaluation.quality_output import compute_quad_quality, quality_plot_style

ROOT = PROJECT / "experiments" / "ex11" / "2D"
GROUPS = (
    ("baseline", "baseline", "Full"),
    ("e1", "e1_geometry_only", "Geometry only"),
    ("e2", "e2_location_only", "Location only"),
)
FAMILIES = (
    ("air_t_ext_1_500_41_41", "AIR", "circle_airfoil", "t", ("0.62", "0.65")),
    ("run_ext_1_500_41_41", "RUN", "rounded_u_notch", "depth", ("1.52", "1.55")),
)
METRICS = {
    "mesh": ("Original meshes", None),
    "max_angle": ("Maximum angle", "Maximum angle (deg)"),
    "scaled_jacobian": ("Scaled Jacobian", "Scaled Jacobian"),
}
ROI_COLORS = ("#114b70", "#795919", "#682a7a", "#1b755b", "#57504b", "#9a434b")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}


def regenerate(dataset, family, seed, tag, device, cases=None):
    models = []
    for _, folder, _ in GROUPS:
        checkpoint = ROOT / folder / dataset / f"seed_{seed}" / tag / "checkpoints" / "best.pt"
        model, input_shape, details = load_network(
            checkpoint, "HMONet", 2, "corner_corrected_affine", device
        )
        mode = {"baseline": "full", "e1_geometry_only": "geometry_only",
                "e2_location_only": "location_only"}[folder]
        if model.projection_coefficient_mode != mode:
            raise ValueError(f"Coefficient mode mismatch: {checkpoint}")
        models.append((model, input_shape, details["checkpoint_sha256"]))
    eval_root = ROOT / "eval" / dataset / f"seed_{seed}" / tag
    options = dict(query_batch_size=50000, inference_warmup_runs=0,
                   inference_timing_repeats=1, curve_kernel_backend="auto")
    _, _, shape_family, _, values = family
    for size, value in cases or product((51, 101, 201), values):
        shape = (size, size)
        path = Path(f"{size}x{size}") / value
        archived = [read_json(eval_root / short / path / "results.json") for short, _, _ in GROUPS]
        reference = next(record for record in archived if record)
        geometry, _ = create_geometry(
            2, {"boundary_type": shape_family, "fixed_parameters": reference["parameters"]}, None
        )
        outputs = []
        for (model, input_shape, checkpoint_hash), record in zip(models, archived):
            points, _ = predict(model, "HMONet", geometry, input_shape, logical_grid(shape),
                                device, options)
            quality = compute_quad_quality(points, *shape, metrics=reference["quality_evaluation"]["metrics"])
            quality["checkpoint_sha256"] = checkpoint_hash
            old = record.get("metrics", {}).get("HMONet")
            new = quality["summary"]
            quality["verification"] = (
                {
                    "archived_invalid": old["invalid_cells"]["count"],
                    "reproduced_invalid": new["invalid_cells"]["count"],
                    "max_angle_difference": new["max_angle"]["maximum"] - old["max_angle"]["maximum"],
                    "min_scaled_jacobian_difference": new["scaled_jacobian"]["minimum"] - old["scaled_jacobian"]["minimum"],
                } if old else {"archived": False}
            )
            outputs.append(quality)
        yield size, value, outputs


def local_windows(outputs, field, family, size):
    half = (0.115 if family == "AIR" else 0.155) * (1.15 if size == 51 else 1.0)
    bad = [np.array(bad["node_coordinates"]) for o in outputs for bad in o["invalid_cells"]]
    targets = []
    # Start with the exact locations of illegal cells in the raw and quality figures.
    for cell in bad:
        targets.append((cell.mean(axis=0), True))
    for output in outputs:
        mesh = output["mesh"]
        metrics = ("max_angle", "scaled_jacobian") if field == "mesh" and not bad else (field,)
        for metric in metrics:
            if metric == "mesh":
                continue
            data = output["fields"][metric]
            worst = np.nanargmax(data) if metric == "max_angle" else np.nanargmin(data)
            targets.append((mesh.vertices[mesh.faces[worst]].mean(axis=0), False))
    windows = []
    for center, invalid in targets:
        if any(np.max(np.abs(center - p)) <= 0.8 * half for p, _ in windows):
            continue
        windows.append((center, invalid))
    return [(point[0]-half, point[0]+half, point[1]-half, point[1]+half, invalid)
            for point, invalid in windows]


def plot_case(path, title, family, size, outputs, metric):
    windows = local_windows(outputs, metric, family, size)
    nrows = len(windows)+1
    fig, axes = plt.subplots(
        nrows, 3, figsize=(10.3, 2.95+2.25*len(windows)), squeeze=False,
        gridspec_kw={"height_ratios": [1.24]+[1]*len(windows)}, layout="constrained",
    )
    all_vertices = np.concatenate([o["mesh"].vertices for o in outputs])
    x0, y0 = all_vertices.min(axis=0)
    x1, y1 = all_vertices.max(axis=0)
    pad = .025*max(x1-x0, y1-y0)
    if metric != "mesh":
        values = np.concatenate([o["fields"][metric] for o in outputs])
        lo, hi = (90.0, 180.0) if metric == "max_angle" else (min(0, np.floor(values.min()*10)/10), 1)
        cmap, norm = quality_plot_style(metric, values, vmin=lo, vmax=hi)

    for column, (output, (_, _, method)) in enumerate(zip(outputs, GROUPS)):
        mesh = output["mesh"]
        cells = mesh.vertices[mesh.faces]
        invalid = [item["node_coordinates"] for item in output["invalid_cells"]]
        minima, maxima = cells.min(axis=1), cells.max(axis=1)
        for row, ax in enumerate(axes[:, column]):
            if row == 0:
                bounds = (x0-pad, x1+pad, y0-pad, y1+pad)
                selected = slice(None)
            else:
                bounds = windows[row-1][:4]
                lx, hx, ly, hy = bounds
                selected = ((maxima[:, 0] >= lx) & (minima[:, 0] <= hx) &
                            (maxima[:, 1] >= ly) & (minima[:, 1] <= hy))
            if metric == "mesh" and not row:
                grid = mesh.vertices.reshape(size, size, 2)
                stride = max(1, (size-1)//50)
                lines = np.concatenate([grid[::stride], grid.transpose(1, 0, 2)[::stride]])
                ax.add_collection(LineCollection(lines, linewidths=.34, colors="#354b5a"))
            elif metric == "mesh":
                ax.add_collection(PolyCollection(cells[selected], closed=True, facecolors="none",
                                                 edgecolors="#354b5a", linewidths=.39))
            else:
                collection = PolyCollection(
                    cells[selected], closed=True, edgecolors="#203647" if row else "none",
                    linewidths=.28 if row else 0, cmap=cmap, norm=norm,
                )
                collection.set_array(output["fields"][metric][selected])
                ax.add_collection(collection)
            if invalid:
                ax.add_collection(PolyCollection(invalid, closed=True, facecolors="none",
                                                 edgecolors="#d7103e", linewidths=1.15, zorder=5))
            ax.set(xlim=bounds[:2], ylim=bounds[2:], aspect="equal")
            ax.set_axis_off()
            if row == 0:
                summary = output["summary"]
                bad_count = summary["invalid_cells"]["count"]
                if metric == "max_angle":
                    stats = f"Worst {summary[metric]['maximum']:.2f}°"
                elif metric == "scaled_jacobian":
                    stats = f"Min. {summary[metric]['minimum']:.4f}"
                else:
                    stats = f"{bad_count} invalid cells"
                ax.set_title(f"{method}\n{stats}", fontsize=10)
                for (a, b, c, d, contains_invalid), color in zip(windows, ROI_COLORS):
                    label_color = "#d7103e" if contains_invalid else color
                    ax.add_patch(Rectangle((a, c), b-a, d-c, fill=False, linewidth=.9,
                                           edgecolor=label_color))
            else:
                contains_invalid = windows[row-1][4]
                if column == 1:
                    local_label = "Invalid-cell neighborhood" if contains_invalid else "Worst-cell neighborhood"
                    ax.set_title(f"Detail {row}  |  {local_label}", fontsize=9,
                                 color="#a61c36" if contains_invalid else ROI_COLORS[row-1])
                if metric in ("max_angle", "scaled_jacobian"):
                    values = output["fields"][metric]
                    worst = np.nanargmax(values) if metric == "max_angle" else np.nanargmin(values)
                    if selected[worst]:
                        ax.add_collection(PolyCollection(
                            [cells[worst]], closed=True, facecolors="none",
                            edgecolors="black", linewidths=1.05, zorder=4,
                        ))
    if metric != "mesh":
        colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axes.ravel(),
                                shrink=.80, pad=.018, aspect=28)
        colorbar.set_label(METRICS[metric][1])
    fig.suptitle(f"{title}\n{METRICS[metric][0]}", fontsize=14, fontweight="bold")
    fig.savefig(path, dpi=190, facecolor="white")
    plt.close(fig)


def draw_run_failure_detail(path, outputs):
    invalid = outputs[2]["invalid_cells"]
    if len(invalid) != 3:
        raise ValueError(f"Expected the three archived RUN failures, found {len(invalid)}")
    bad_cells = np.array([item["node_coordinates"] for item in invalid])
    x0, y0 = bad_cells.reshape(-1, 2).min(axis=0) - .018
    x1, y1 = bad_cells.reshape(-1, 2).max(axis=0) + (.018, .039)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.85), layout="constrained")
    for ax, (_, _, method), output in zip(axes, GROUPS, outputs):
        mesh = output["mesh"]
        cells = mesh.vertices[mesh.faces]
        lo, hi = cells.min(axis=1), cells.max(axis=1)
        visible = (hi[:, 0] >= x0) & (lo[:, 0] <= x1) & (hi[:, 1] >= y0) & (lo[:, 1] <= y1)
        ax.add_collection(PolyCollection(cells[visible], closed=True, facecolors="none",
                                         edgecolors="#465762", linewidths=.52))
        ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal")
        ax.set_axis_off()
        ax.set_title(f"{method}  |  {len(output['invalid_cells'])} invalid")
    ax = axes[-1]
    ax.add_collection(PolyCollection(bad_cells, closed=True, facecolors="#ef6577",
                                     edgecolors="#c30d33", linewidths=1.05, alpha=.84))
    for label, target, offset in zip("ABC", bad_cells.mean(axis=1), ((.56, .94), (.23, .94), (.87, .85))):
        ax.annotate(label, target, xytext=offset, textcoords="axes fraction",
                    color="#ab142e", fontsize=12, fontweight="bold", ha="center",
                    arrowprops={"arrowstyle":"->", "color":"#ab142e", "lw":1})
    fig.suptitle("RUN  |  depth = 1.55  |  101 × 101 nodes\nLeft notch fillet", fontweight="bold")
    fig.supxlabel("A / B: concave and flipped   ·   C: flipped, self-intersecting and intersecting another cell",
                  fontsize=10)
    fig.savefig(path, facecolor="white", dpi=235)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261030)
    parser.add_argument("--tag", default="v1")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    dest = ROOT / "mesh_comparisons" / f"seed_{args.seed}" / args.tag
    dest.mkdir(parents=True, exist_ok=True)
    index = ["# ex11 三种系数方案的网格和质量场", "",
             "完整模型、仅几何因子、仅位置因子按列排列。各组用保存的 best.pt 前向推理。",
             "每张质量图共用色标。局部图保留全部可见网格线，原网格总览抽稀绘线。",
             "红色描边表示检测到的非法单元。局部质量图用黑线标示该方法的最差单元。",
             "局部窗口取三种方案的最差单元及非法单元位置，来自重新计算的逐单元结果。",
             "51×51 也按同一套检查点补齐。复算日志及非法单元坐标见 [核对记录](verification.json)。",
             "", "| 数据集 | 参数 | 节点规模 | 原网格 | 最大角 | Scaled Jacobian |",
             "| --- | ---: | --- | --- | --- | --- |"]
    verification = []
    for family in FAMILIES:
        dataset, label, _, parameter, _ = family
        for size, value, outputs in regenerate(dataset, family, args.seed, args.tag, torch.device(args.device)):
            stem = f"{label.lower()}_{size}x{size}_{value.replace('.', 'p')}"
            title = f"{label}  |  {parameter} = {value}  |  {size} × {size} nodes"
            links = []
            for metric, (name, _) in METRICS.items():
                filename = f"{stem}_{metric}.png"
                plot_case(dest / filename, title, label, size, outputs, metric)
                links.append(f"[{name}]({filename})")
            index.append(f"| {label} | {value} | {size}×{size} | " + " | ".join(links) + " |")
            if (label, size, value) == ("RUN", 101, "1.55"):
                draw_run_failure_detail(dest / "run_101x101_1p55_invalid_detail.png", outputs)
            for group, output in zip(GROUPS, outputs):
                verification.append({
                    "family": label, "parameter": value, "nodes": size, "variant": group[0],
                    "checkpoint_sha256": output["checkpoint_sha256"],
                    **output["verification"], "invalid_cells": output["invalid_cells"],
                    "max_angle": output["summary"]["max_angle"]["maximum"],
                    "min_scaled_jacobian": output["summary"]["scaled_jacobian"]["minimum"],
                })
            print(stem, [o["verification"] for o in outputs], flush=True)
    (dest / "README.md").write_text("\n".join(index)+"\n\n[RUN 1.55、101×101 的三个非法单元特写](run_101x101_1p55_invalid_detail.png)\n", encoding="utf-8")
    (dest / "verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
