'''Summarize the AIR and RUN ex14 training-set size comparison.'''

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = {"air_t": ("0.62", "0.65"), "run": ("1.52", "1.55")}
COUNTS = (10, 50, 100)
GRIDS = (101, 201)
MODELS = {
    "HMONet": ("hmonet/CCAP", "HMONet/CCAP/raw", "#1a63a3"),
    "ResMetaMesh": ("ResMetaMesh", "ResMetaMesh/raw", "#c66b2f"),
}
CASE_MARKERS = ("o", "s", "^", "v")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def training_row(training_root, family, count, dataset, model, folder):
    summaries = sorted((training_root / dataset / folder).glob("*/training_summary.json"))
    if len(summaries) > 1:
        raise ValueError(f"Multiple training runs for {dataset}/{model}: {summaries}")
    summary = read_json(summaries[0]) if summaries else {}
    return {
        "family": family, "samples": count, "dataset": dataset, "method": model,
        "training_seconds": summary.get("training_time_seconds"),
        "epochs": summary.get("completed_epochs"),
        "optimizer_updates": summary.get("completed_optimizer_updates"),
        "checkpoint_epoch": (summary.get("best_epoch") if model == "HMONet"
                             else summary.get("completed_epochs")),
        "training_status": summary.get("stop_reason", "unavailable"),
    }


def stored_interior_mse(directory, method_directory, size):
    mesh_path = method_directory / "mesh.npy"
    reference_path = directory / ".cache" / "PDE" / "generation.npz"
    if not mesh_path.is_file() or not reference_path.is_file():
        return None
    with np.load(reference_path) as cached:
        reference = np.asarray(cached["points"], dtype=np.float64).reshape(size, size, 2)
    mesh = np.asarray(np.load(mesh_path), dtype=np.float64).reshape(size, size, 2)
    difference = mesh[1:-1, 1:-1] - reference[1:-1, 1:-1]
    mse = float(np.mean(difference ** 2))
    return mse if np.isfinite(mse) else None


def case_rows(evaluation_root, family, count, dataset, size, value):
    directory = evaluation_root / dataset / f"{size}x{size}" / value
    result = read_json(directory / "results.json")
    rows = []
    for model, (_, relative, _) in MODELS.items():
        method_directory = directory / relative
        failure = read_json(method_directory / "adaptation_failure.json")
        quality = result.get("metrics", {}).get(model, {})
        mse = result.get("interior_mse_vs_pde", {}).get(model)
        if failure:
            status, quality, mse = "adaptation_failed", {}, None
        else:
            if not quality and (method_directory / "mesh.npy").is_file():
                quality = read_json(method_directory / "grid_quality" / "quality_summary.json")
                if quality:
                    mse = stored_interior_mse(directory, method_directory, size)
            status = "evaluated" if quality else "missing_evaluation"
        invalid = quality.get("invalid_cells", {})
        fraction = invalid.get("fraction")
        rows.append({
            "family": family, "samples": count, "dataset": dataset, "grid": size, "parameter": value,
            "method": model, "status": status, "failure": failure.get("error", ""),
            "interior_mse": mse if quality else None,
            "invalid_cells": invalid.get("count"),
            "invalid_pct": fraction * 100 if fraction is not None else None,
            "min_scaled_jacobian": quality.get("scaled_jacobian", {}).get("minimum"),
            "case_directory": directory,
        })
    return rows


def get_mesh(row):
    _, folder, _ = MODELS[row["method"]]
    root = row["case_directory"] / folder
    path = root / "mesh.npy"
    if row["status"] == "adaptation_failed" or not path.is_file():
        return None, []
    grid = np.load(path).reshape(row["grid"], row["grid"], 2)
    path = root / "grid_quality" / "invalid_cells.csv"
    flags = []
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            flags = [json.loads(item["node_coordinates"]) for item in csv.DictReader(stream)]
    return grid, flags


def draw_meshes(destination, family, size, parameter, rows):
    panels = [(row, *get_mesh(row)) for row in rows]
    available = [mesh for _, mesh, _ in panels if mesh is not None]
    if not available:
        return False
    # Same physical extent for the six grids in one figure.
    lo = np.min([mesh.min(axis=(0, 1)) for mesh in available], axis=0)
    hi = np.max([mesh.max(axis=(0, 1)) for mesh in available], axis=0)
    pad = max(hi - lo) * 0.018
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5), layout="constrained")
    for row, mesh, flags in panels:
        x = COUNTS.index(row["samples"])
        y = list(MODELS).index(row["method"])
        ax = axes[y, x]
        ax.set_axis_off()
        ax.set_aspect("equal")
        ax.set(xlim=(lo[0]-pad, hi[0]+pad), ylim=(lo[1]-pad, hi[1]+pad))
        color = MODELS[row["method"]][2]
        ax.set_title(f"{row['method']}  |  {row['samples']} training shapes",
                     color=color, fontweight="bold")
        if mesh is None:
            label = "Adaptation failed" if row["status"] == "adaptation_failed" else "Missing mesh"
            ax.text(0.5, 0.5, label, transform=ax.transAxes, ha="center", color="#991b1b")
            continue
        stride = (size - 1) // 50
        ax.add_collection(PolyCollection(flags, facecolors="#d32f2f", edgecolors="none",
                                         alpha=0.78, zorder=3))
        ax.add_collection(LineCollection(
            np.concatenate((mesh[::stride], mesh.transpose(1,0,2)[::stride])),
            colors="#35516a", linewidths=0.36, alpha=0.9))
        for line in (mesh[0], mesh[-1], mesh[:,0], mesh[:,-1]):
            ax.plot(*line.T, color="#182431", lw=0.85)
        if 0 < len(flags) <= 50:
            ax.add_collection(PolyCollection(flags, facecolors="none", edgecolors="#d32f2f",
                                             linewidths=0.8, zorder=4))
        n = row["invalid_cells"]
        label = f"{n:,} invalid cells" if n is not None else "Partial output"
        ax.text(0.98, 0.03, label, transform=ax.transAxes, ha="right",
                bbox={"facecolor":"white", "edgecolor":"none", "alpha":0.9}, fontsize=9)
    name = f"{family}_{size}_{parameter.replace('.', 'p')}.png"
    fig.suptitle(f"{family.upper()} | Parameter {parameter} | {size} × {size} nodes\n"
                 "Red marks invalid cells; mesh lines are sampled for display", fontweight="bold")
    fig.savefig(destination / name, dpi=205)
    plt.close(fig)
    return True


def metric_plot(destination, family, training, cases):
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.8), layout="constrained")
    x = np.arange(len(COUNTS))
    keys = (("interior_mse", "Interior coordinate MSE vs. Winslow"),
            ("invalid_pct", "Invalid cells (%)"),
            ("min_scaled_jacobian", "Worst scaled Jacobian"))
    for index, (method, (_, _, color)) in enumerate(MODELS.items()):
        model_train = [r for r in training if r["method"] == method]
        times = [r["training_seconds"]/60 if r["training_seconds"] is not None else np.nan for r in model_train]
        axes[0,0].bar(x + (-.18 if index == 0 else .18), times, width=.35, color=color)
        for ax, (key, label) in zip(axes.ravel()[1:], keys):
            for marker, (size, param) in zip(CASE_MARKERS, ((n,p) for n in GRIDS for p in FAMILIES[family])):
                points = [r[key] if r[key] is not None else np.nan for r in cases
                          if (r["method"],r["grid"],r["parameter"]) == (method,size,param)]
                ax.plot(x + (-.075 if index == 0 else .075), points, marker=marker,
                        color=color, alpha=.8, linewidth=1.25)
            ax.set_title(label)
    axes[0,0].set_title("Training time (min)")
    axes[0,1].set_yscale("log")
    axes[1,0].set_yscale("symlog", linthresh=0.01)
    axes[1,1].axhline(0, color="#555555", linestyle=":", linewidth=.8)
    for ax in axes.ravel():
        ax.set_xticks(x, [str(n) for n in COUNTS])
        ax.set_xlabel("Training shapes")
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
    handles = [Line2D([], [], color=c, label=m, linewidth=2)
               for m, (_, _, c) in MODELS.items()]
    handles.extend(Line2D([], [], marker=shape, color="#5c6670", linestyle="none",
                         label=f"{n}² / {p}")
                   for shape,(n,p) in zip(CASE_MARKERS, ((n,p) for n in GRIDS for p in FAMILIES[family])))
    fig.legend(handles=handles, ncol=6, loc="outside lower center", frameon=False, fontsize=9)
    fig.suptitle(f"ex14 | {family.upper()} training-set size comparison", fontweight="bold")
    fig.savefig(destination / f"{family}_metrics.png", dpi=205)
    plt.close(fig)


def fmt(value, pattern=".4g"):
    return "—" if value is None else format(value, pattern)


def describe(cases):
    paragraphs = []
    for count in COUNTS:
        by_method = {m: {(r["grid"], r["parameter"]): r for r in cases
                       if r["samples"] == count and r["method"] == m and r["status"] == "evaluated"}
                     for m in MODELS}
        h, rm = (by_method[m] for m in MODELS)
        shared = set(h) & set(rm)
        if not shared:
            paragraphs.append(f"- {count} 样本组暂无双方均完成的联合工况。")
            continue
        ratios = [rm[k]["interior_mse"] / h[k]["interior_mse"] for k in shared
                  if rm[k]["interior_mse"] is not None and h[k]["interior_mse"]]
        h_bad = [h[k]["invalid_pct"] for k in shared if h[k]["invalid_pct"] is not None]
        rm_bad = [rm[k]["invalid_pct"] for k in shared if rm[k]["invalid_pct"] is not None]
        if ratios and h_bad and rm_bad:
            paragraphs.append(f"- {count} 样本组的 {len(shared)} 个配对工况中，"
                              f"ResMetaMesh/HMONet 内部 MSE 比值中位数为 {median(ratios):.4g}，"
                              f"两者非法单元比例中位数分别为 {median(rm_bad):.4g}% 和 {median(h_bad):.4g}%。")
    for model in MODELS:
        by_count = {
            count: {(r["grid"], r["parameter"]): r for r in cases
                    if r["samples"] == count and r["method"] == model and r["status"] == "evaluated"}
            for count in COUNTS
        }
        for low, high in zip(COUNTS, COUNTS[1:]):
            shared = set(by_count[low]) & set(by_count[high])
            if not shared:
                continue
            pairs = [(by_count[low][k], by_count[high][k]) for k in shared]
            ratios = [b["interior_mse"] / a["interior_mse"] for a, b in pairs
                      if a["interior_mse"] and b["interior_mse"] is not None]
            invalid_changes = [b["invalid_pct"] - a["invalid_pct"] for a, b in pairs
                               if a["invalid_pct"] is not None and b["invalid_pct"] is not None]
            jac_changes = [b["min_scaled_jacobian"] - a["min_scaled_jacobian"] for a, b in pairs
                           if a["min_scaled_jacobian"] is not None and b["min_scaled_jacobian"] is not None]
            if ratios and invalid_changes and jac_changes:
                paragraphs.append(
                    f"- {model} 从 {low} 增至 {high} 个训练形状，"
                    f"在 {len(shared)} 个相同工况上，内部 MSE 比值中位数为 {median(ratios):.4g}，"
                    f"非法单元比例变化的中位数为 {median(invalid_changes):+.4g} 个百分点，"
                    f"最差 Scaled Jacobian 变化的中位数为 {median(jac_changes):+.4g}。"
                )
    return paragraphs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261030)
    parser.add_argument("--tag", default="v1")
    args = parser.parse_args()
    root = ROOT / "experiments" / "ex14"
    scope = Path(f"seed_{args.seed}") / args.tag
    destination = root / "reports" / scope / "sample_size_report"
    destination.mkdir(parents=True, exist_ok=True)
    training, cases = [], []
    md = ["# ex14 样本量对照", "",
          "AIR 与 RUN 分别比较 10、50、100 个训练形状。RUN 10 样本复用已有实验。"
          "各模型保留自己的训练和适配协议。表中的空值表示该项结果缺失。联合评估失败时，从已保存的单方法质量和 PDE 网格提取可用结果。样本量前后的变化只用两档均有结果的相同工况计算，MSE 比值低于 1 代表误差降低。", "",
          "[训练 CSV](training.csv) · [逐工况 CSV](evaluation.csv)", ""]
    for family, parameters in FAMILIES.items():
        family_training, family_cases = [], []
        for count in COUNTS:
            name = f"{family}_ext_3_{count}_41_41"
            family_training.extend(training_row(root / "training" / scope / "2D", family, count, name, model, folder)
                                   for model, (folder, _, _) in MODELS.items())
            for size in GRIDS:
                for param in parameters:
                    family_cases.extend(case_rows(root / "eval" / scope / "2D", family, count, name, size, param))
        training.extend(family_training)
        cases.extend(family_cases)
        metric_plot(destination, family, family_training, family_cases)
        md.extend([f"## {family.upper()}", "", f"[指标对比图]({family}_metrics.png)", "",
                   "| 样本数 | 模型 | 训练时间（秒） | 训练轮数 | 停止原因 |",
                   "| ---: | --- | ---: | ---: | --- |"])
        for row in family_training:
            md.append(f"| {row['samples']} | {row['method']} | {fmt(row['training_seconds'])}"
                      f" | {fmt(row['epochs'], ',d')} | {row['training_status']} |")
        md.extend(["", *describe(family_cases), ""])
        for size in GRIDS:
            for param in parameters:
                selection = [row for row in family_cases if (row["grid"], row["parameter"]) == (size,param)]
                if draw_meshes(destination, family, size, param, selection):
                    md.append(f"- [{size}×{size}，参数 {param} 网格比较]({family}_{size}_{param.replace('.', 'p')}.png)")
        md.extend(["", "| 样本数 | 网格节点 | 参数 | 模型 | 内部 MSE | 非法单元数 | 最差 Scaled Jacobian | 状态 |",
                   "| ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |"])
        for r in family_cases:
            md.append(f"| {r['samples']} | {r['grid']}² | {r['parameter']} | {r['method']} | "
                      f"{fmt(r['interior_mse'])} | {fmt(r['invalid_cells'], ',d')} | "
                      f"{fmt(r['min_scaled_jacobian'])} | {r['status']} |")
        md.append("")
    write_csv(destination / "training.csv", training)
    write_csv(destination / "evaluation.csv", [{**r, "case_directory":str(r["case_directory"].relative_to(root))}
                                               for r in cases])
    (destination / "README.md").write_text("\n".join(md)+"\n", encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
