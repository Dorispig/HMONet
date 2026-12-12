"""Build manuscript-style tables and sections from saved 3-D Poisson results."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import median
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.downstream.run_poisson_3d import (
    ManufacturedSolution3D,
    METHOD_TITLES,
    PROTOCOLS,
    SOLUTIONS,
    sample_z_plane,
)
from src.evaluation.artifacts import read_json
from src.utils.paths import resolve_project_path

METHODS = ("TFI", "PDE_Winslow", "MeshONet", "PI-MeshONet", "ResMetaMesh", "HMONet")
GEOMETRIES = {
    "cah_t": "圆柱域翼型孔", "swb_a": "侧壁变形块体", "run_e": "圆角 U 槽拉伸体",
    "teb_b": "渐缩椭圆孔块体", "bad_a": "弯曲环形管道", "lad_a": "波瓣环形管道",
    "srt_r": "方圆过渡管道", "sad_c": "变截面 S 形管道", "tbp_a": "扭转叶片间流道",
}
COLUMN_TITLES = (
    "Exact field", "Mesh source", "Solved (common, raw)", "Rel. L₂",
    "Rel. H¹ seminorm", "Order L₂", "Order H¹", "FEM time (s)",
)
HEADERS = [
    "| " + " | ".join(COLUMN_TITLES) + " |",
    "|---|---|---:|---:|---:|---:|---:|---:|",
]
ANNOTATIONS = {
    "mesh_rejected": "Mesh rejected",
    "generation_failed": "Mesh generation failed",
    "missing_mesh": "Mesh unavailable",
    "solve_failed": "Solve failed",
}


def format_cell(value):
    return "—" if value is None else format(value, ".4g")


def result_table(records, shapes=None):
    lines = HEADERS.copy()
    for index, field in enumerate(SOLUTIONS, 1):
        for method in METHODS:
            columns = []
            for protocol in PROTOCOLS:
                candidate = [
                    row for row in records if row["manufactured_solution"] == field
                    and row["method"] == method and row["protocol"] == protocol
                ]
                success = [r for r in candidate if r["status"] == "success"]
                selected = [r for r in success if shapes is None or r["grid_shape"] in shapes]
                summary = [f"{len(success)}/{len(candidate)}"]
                for key in ("relative_l2_error", "relative_h1_seminorm_error", "total_seconds"):
                    summary.append(format_cell(median(float(r[key]) for r in selected) if selected else None))
                columns.append(summary)
            solved, l2, h1, timing = zip(*columns)
            field_label = rf"$u_{{\mathrm{{ex}}}}^{{({index})}}$" if method == METHODS[0] else ""
            cells = [
                field_label, METHOD_TITLES.get(method, method), ", ".join(solved),
                " / ".join(l2), " / ".join(h1), "— / —", "— / —", " / ".join(timing),
            ]
            lines.append("| " + " | ".join(cells) + " |")
    return lines


def plot_joint_section(case_file, image):
    case = read_json(case_file)
    z = case["section_z"]
    shape = tuple(map(int, case_file.parent.name.split("x")))
    by_field = {}
    bounds = []
    protocol = PROTOCOLS[0]
    for key in SOLUTIONS:
        field = ManufacturedSolution3D(key)
        items = {}
        for row in case["rows"]:
            if row["protocol"] != protocol or row["manufactured_solution"] != key:
                continue
            method = row["method"]
            if row["status"] != "success":
                items[method] = ANNOTATIONS.get(row["status"], row["status"])
                continue
            with np.load(case_file.parent / protocol / f"{key}_{method}.npz") as archive:
                section = sample_z_plane(archive["points"], archive["solution"], shape, z)
            if section is None:
                items[method] = "Section unavailable"
                continue
            coordinates, approximate = section
            exact = field.value(coordinates.reshape(-1, 3)).reshape(approximate.shape)
            error = np.abs(approximate - exact)
            items[method] = coordinates, approximate, error
            bounds.append(coordinates.reshape(-1, 3))
        by_field[key] = items
    bounds = np.vstack(bounds)
    xmin, ymin = bounds.min(axis=0)[:2]
    xmax, ymax = bounds.max(axis=0)[:2]
    dx, dy = (xmax - xmin) * .02, (ymax - ymin) * .02
    size = (xmax - xmin) / max(ymax - ymin, np.finfo(float).eps)
    height = min(13, max(7.4, 4 * 2.1 / size + 1.55))
    fig, axes = plt.subplots(4, len(METHODS), figsize=(15.5, height), layout="constrained")
    captions = ("(a) F1  |  Numerical solution", "(b) F1  |  Absolute error",
                "(c) F2  |  Numerical solution", "(d) F2  |  Absolute error")
    for index, key in enumerate(SOLUTIONS):
        items = by_field[key]
        available = [value for value in items.values() if isinstance(value, tuple)]
        umax = max(float(np.max(np.abs(item[1]))) for item in available)
        emax = max(float(np.max(item[2])) for item in available)
        for number, (cmap, limits) in enumerate((("coolwarm", (-umax, umax)), ("magma", (0, emax)))):
            row = 2 * index + number
            artist = None
            for axis, method in zip(axes[row], METHODS):
                entry = items[method]
                if isinstance(entry, str):
                    axis.text(.5, .5, entry, transform=axis.transAxes, ha="center",
                              va="center", fontsize=10, color="#5a6674")
                else:
                    coordinates, approximate, error = entry
                    artist = axis.pcolormesh(
                        coordinates[..., 0], coordinates[..., 1], (approximate, error)[number],
                        shading="gouraud", cmap=cmap, vmin=limits[0], vmax=limits[1],
                    )
                if row == 0:
                    axis.set_title(METHOD_TITLES.get(method, method), fontsize=13)
                axis.set(xlim=(xmin-dx, xmax+dx), ylim=(ymin-dy, ymax+dy),
                         aspect="equal", xticks=[], yticks=[])
                for spine in axis.spines.values():
                    spine.set_color("#d2dbe3")
            bar = fig.colorbar(artist, ax=axes[row], fraction=.022, pad=.025, shrink=.86)
            bar.ax.tick_params(labelsize=9)
            bar.set_label(captions[row], fontsize=10)
    fig.savefig(image, dpi=185, facecolor="white")
    plt.close(fig)



def plot_s_vi_preview(table, image, output, dataset, values, z):
    section = plt.imread(image)
    width = 14.2
    section_height = width * section.shape[0] / section.shape[1]
    figure, (axis, panels) = plt.subplots(
        2, 1, figsize=(width, section_height + 4.15), layout="constrained",
        gridspec_kw={"height_ratios": [4.15, section_height]},
    )
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.axis("off")
    axis.text(.5, .97, f"Manufactured Poisson results on {dataset}",
              ha="center", va="top", fontsize=17, family="serif")
    edges = np.r_[0, np.cumsum([.09, .13, .16, .147, .147, .086, .086, .154])]
    centers = (edges[:-1] + edges[1:]) / 2
    for col, (x, label) in enumerate(zip(centers, COLUMN_TITLES)):
        axis.text(x if col else .012, .849, label, va="center",
                  ha="center" if col else "left", fontsize=12, family="serif")
    rows = [line.strip("|").split("|") for line in table[2:]]
    step = .047
    for i, cells in enumerate(rows):
        for col, (x, cell) in enumerate(zip(centers[1:], cells[1:]), 1):
            axis.text(x if col != 1 else edges[1] + .012, .79 - i * step,
                      cell.strip(), va="center", ha="left" if col == 1 else "center",
                      fontsize=11, family="serif")
    for field in range(2):
        axis.text(centers[0], .79 - (6 * field + 2.5) * step,
                  rows[6 * field][0].strip(),
                  ha="center", va="center", fontsize=13)
    y_lines = (.88, .822, .79 - 5.5 * step, .79 - 11.5 * step)
    axis.hlines(y_lines, .006, .994, colors="#222222", linewidths=(1.1, .6, .6, 1.1))
    axis.text(
        .012, .217,
        "Common boundary / raw. Success counts cover both parameters and both resolutions. "
        "Errors and FEM times are medians over successful 80 × 80 × 10 cases.",
        va="top", fontsize=10, family="serif",
    )
    axis.text(
        .012, .170,
        "— denotes unavailable results. Orders are withheld because the third direction is not refined.",
        va="top", fontsize=10, family="serif",
    )
    params = ", ".join(format(value, "g") for value in values)
    axis.text(
        .5, .057,
        f"Parameters {params}  |  Below: {max(values):g}, 80 × 80 × 10, common boundary, z = {z:g}",
        ha="center", va="center", fontsize=12, family="serif",
    )
    panels.imshow(section)
    panels.axis("off")
    figure.savefig(output, dpi=185, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="outputs/downstream/poisson_3d/full_extrapolation")
    parser.add_argument("--reuse-sections", action="store_true", help="Reuse existing section PNGs.")
    args = parser.parse_args()
    root = resolve_project_path(args.root)
    with (root / "aggregate/metrics_by_case.csv").open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    report = root / "aggregate/manuscript_previews"
    report.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 三维 Poisson 下游数值结果",
        "",
        "每格按统一边界 / Raw 排列。总表成功数覆盖每个数据集的两个参数和两档网格，"
        "误差与 FEM 时间是 80×80×10 的成功工况中位数。FEM 时间为装配加单右端求解。"
        "每张图对应最大测试参数、80×80×10 网格和统一边界。两档网格仅在前两个方向加密，"
        "表中不报告三维收敛阶。后附每个数据集两个参数与两档网格的逐工况表。",
        "",
    ]
    for dataset in dict.fromkeys(row["dataset"] for row in records):
        name = dataset.split("_ext_")[0]
        geometry = GEOMETRIES.get(name, "")
        rows = [r for r in records if r["dataset"] == dataset]
        values = sorted({float(r["parameter_value"]) for r in rows})
        image = report / f"{name}_poisson_sections.png"
        case = root / dataset / f"{max(values):g}/81x81x11/case_summary.json"
        if not args.reuse_sections or not image.is_file():
            plot_joint_section(case, image)
        table = result_table(rows, {"81x81x11"})
        preview = report / f"{name}_table_s_vi_preview.png"
        plot_s_vi_preview(table, image, preview, name, values, read_json(case)["section_z"])
        lines.extend([f"## {name} {geometry}", "", f"外推参数 {'、'.join(format(v, 'g') for v in values)}。",
                      "", *table, "",
                      f"![{name} 两种制造解的数值场与绝对误差]({image.name})",
                      f"[表格与截面图同页预览]({preview.name})", ""])
        for value in values:
            for shape in ("41x41x11", "81x81x11"):
                group = [r for r in rows if float(r["parameter_value"]) == value and r["grid_shape"] == shape]
                cells = "×".join(str(int(n) - 1) for n in shape.split("x"))
                lines.extend([f"### 参数 {value:g}，{cells}", "", *result_table(group), ""])
    (report / "poisson_3d_by_dataset.md").write_text("\n".join(lines), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
