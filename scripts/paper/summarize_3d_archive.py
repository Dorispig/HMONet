"""Audit and visualize the archived 3-D evaluation for the manuscript."""
import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from mpl_toolkits.mplot3d import proj3d
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.hmonet_runs import formal_hmonet_artifact

RESULTS = ROOT / "outputs/results/3D"
KEYS = ("cah_t", "swb_a", "run_e", "teb_b", "srt_r", "lad_a", "bad_a", "sad_c", "tbp_a")
VIEWS = ((42, -57), (31, -55), (33, -57), (43, -52), (29, -52),
         (40, -57), (33, -60), (32, -57), (32, -58))
METHODS = {
    "TFI": "TFI", "PDE-Winslow": "PDE", "MeshONet": "MeshONet/direct",
    "PI-MeshONet": "PI-MeshONet/direct", "ResMetaMesh": "ResMetaMesh/raw", "HMONet": "HMONet/CCAP/raw",
}


def read_json(path):
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        print(f"Unreadable archive: {path}", flush=True)
        return {}


def available(path):
    return path.is_file() and path.stat().st_size > 0


def mesh_at(folder, shape):
    nx, ny, nz = shape
    return np.load(folder / "mesh.npy").reshape(nz, ny, nx, 3)


def faces(mesh):
    return (mesh[0], mesh[-1], mesh[:, 0], mesh[:, -1], mesh[:, :, 0], mesh[:, :, -1])


def draw_surface(ax, mesh, limits, view, *, geometry=False):
    for face in faces(mesh):
        arrays = tuple(face[..., k] for k in range(3))
        if geometry:
            ax.plot_surface(*arrays, rstride=4, cstride=4, color="#79add0",
                            edgecolor="#304e65", linewidth=.24, alpha=.76)
        else:
            ax.plot_wireframe(*arrays, rstride=5, cstride=5, linewidth=.30, color="#426d91")
    ax.view_init(*view)
    ax.set(xlim=limits[:, 0], ylim=limits[:, 1], zlim=limits[:, 2])
    ax.set_box_aspect(np.maximum(np.ptp(limits, axis=0), 1e-5))
    ax.set_axis_off()


def limits_for(*points):
    vertices = np.concatenate([point.reshape(-1, 3) for point in points])
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    pad = 0.045 * np.max(high - low)
    return np.stack((low - pad, high + pad))


def end_motion(index, low, high):
    """Pick corresponding outline points on the outlet that show the parameter change."""
    outlet_low, outlet_high = low[-1], high[-1]
    if index in (0, 3):  # Airfoil thickness and the elliptic bore's minor axis.
        rim_low, rim_high = outlet_low[:, 0], outlet_high[:, 0]
        selected = [np.argmin(rim_high[:, 1]), np.argmax(rim_high[:, 1])]
        return rim_low, rim_high, selected

    def rim(face):
        return np.concatenate((face[0, :], face[1:, -1], face[-1, -2::-1], face[-2:0:-1, 0]))

    rim_low, rim_high = rim(outlet_low), rim(outlet_high)
    magnitude = np.linalg.norm(rim_high - rim_low, axis=1)
    first = int(np.argmax(magnitude))
    spacing = .23 * np.ptp(rim_high, axis=0).max()
    second = np.where(np.linalg.norm(rim_high - rim_high[first], axis=1) > spacing, magnitude, 0)
    selected = [first] if index in (2, 4) or second.max() < .20 * magnitude[first] else [first, int(second.argmax())]
    return rim_low, rim_high, selected


def geometry_gallery(items, output):
    rows = (len(items) + 2) // 3
    fig = plt.figure(figsize=(7.15, 1.48 * rows))
    grid = fig.add_gridspec(rows, 3, left=.01, right=.99, bottom=.015, top=.99,
                           wspace=.025, hspace=.13)
    for cell, (index, name, lo, hi) in enumerate(items):
        pair = grid[cell // 3, cell % 3].subgridspec(2, 2, height_ratios=(.14, 1),
                                                     wspace=.025, hspace=0)
        heading = fig.add_subplot(pair[0, :])
        heading.set_axis_off()
        heading.text(.5, .55, f"({chr(97 + cell)}) {name}", ha="center", va="center",
                     fontsize=7.6, weight="semibold", color="#123854")
        limits = limits_for(lo, hi)
        axes = [fig.add_subplot(pair[1, k], projection="3d") for k in range(2)]
        for ax, mesh, color in zip(axes, (lo, hi), ("#7695a9", "#123854")):
            for face in faces(mesh):
                ax.plot_wireframe(*np.moveaxis(face, -1, 0),
                                  rstride=2 if face.shape[0] <= 11 else 3,
                                  cstride=3, linewidth=.32, color=color, alpha=.84)
            ax.view_init(*((67, -59) if index == 3 else VIEWS[index]))
            ax.set(xlim=limits[:, 0], ylim=limits[:, 1], zlim=limits[:, 2])
            ax.set_box_aspect(np.maximum(np.ptp(limits, axis=0), 1e-5), zoom=1.00)
            ax.set_axis_off()
        if KEYS[index] == "bad_a":
            # Bring the low-bend rendering closer to its counterpart on the page.
            position = axes[0].get_position(original=True)
            axes[0].set_position(position.translated(0.22 * position.width, 0))
        ax = axes[1]
        rim_lo, rim_hi, selected = end_motion(index, lo, hi)
        if index in (0, 3):
            ax.plot(*rim_lo.T, color="#7695a9", ls="--", lw=.80, zorder=9)
            ax.plot(*rim_hi.T, color="#123854", lw=.98, zorder=10)
        for j in selected:
            displacement = rim_hi[j] - rim_lo[j]
            length = np.linalg.norm(displacement)
            if length <= 1e-9:
                continue
            # Mark the measured direction near the outlet, with a readable arrow length.
            span = np.ptp(limits, axis=0).max()
            length_on_plot = np.clip(length, .065 * span, .14 * span)
            start = rim_hi[j] - (length_on_plot / length) * displacement
            tail = proj3d.proj_transform(*start, ax.get_proj())[:2]
            head = proj3d.proj_transform(*rim_hi[j], ax.get_proj())[:2]
            arrow = ax.annotate("", xy=head, xytext=tail, annotation_clip=False,
                        arrowprops={"arrowstyle": "-|>", "color": "#9c2d24",
                                    "lw": 1.05, "mutation_scale": 6,
                                    "shrinkA": 0, "shrinkB": 0}, zorder=20)
            arrow.arrow_patch.set_path_effects([patheffects.withStroke(linewidth=2.25, foreground="white")])
    fig.savefig(output, dpi=480)
    plt.close(fig)


def case_figure(case, shape, view, output, *, blank_missing=False, single_column=False):
    meshes = {}
    sections = {}
    missing = {}
    for model, subpath in METHODS.items():
        folder = formal_hmonet_artifact(case, subpath) if model == "HMONet" else case / subpath
        if not available(folder / "mesh.npy") and model in ("MeshONet", "PI-MeshONet"):
            folder = case / model / "raw"
            title = f"{model} (raw)"
        else:
            title = model
        if not available(folder / "mesh.npy"):
            meshes[title] = None
            failure = read_json(folder / "adaptation_failure.json")
            missing[title] = "Adaptation failed" if failure.get("stage") == "adaptation" else "Mesh unavailable"
            continue
        meshes[title] = mesh_at(folder, shape)
        slice_dir = folder / "boundary_faces/z_mid"
        if available(slice_dir / "quality_data.npz") and available(slice_dir / "mesh.npy"):
            sections[title] = np.load(slice_dir / "mesh.npy").reshape(-1, 3)
    if not sections:
        return
    reference = next(iter(sections.values()))
    origin = reference.mean(axis=0)
    if case.parent.parent.name.startswith("teb_b_"):
        # The elliptic-bore casing is axis-aligned in physical XY.
        axes = np.eye(3)[:, :2]
    else:
        axes = np.linalg.svd(reference - origin, full_matrices=False)[2][:2].T
        for k in range(2):
            axes[:, k] *= np.sign(axes[np.argmax(np.abs(axes[:, k])), k])
    limits = limits_for(*(m for m in meshes.values() if m is not None))
    columns = 2 if single_column else 3
    rows = 6 // columns
    figsize = (3.45, 3.08) if single_column else (7.1, 2.68)
    fig = plt.figure(figsize=figsize)
    grid = fig.add_gridspec(rows, columns, wspace=.12, hspace=.20)
    nx, ny, _ = shape
    yy, xx = np.indices((ny - 1, nx - 1))
    ids = (yy * nx + xx).ravel()
    faces_2d = np.stack((ids, ids + 1, ids + nx + 1, ids + nx), axis=1)
    section_angles = {}
    for name, physical_nodes in sections.items():
        vertices = physical_nodes[faces_2d]
        incoming = np.roll(vertices, 1, axis=1) - vertices
        outgoing = np.roll(vertices, -1, axis=1) - vertices
        lengths = np.linalg.norm(incoming, axis=2) * np.linalg.norm(outgoing, axis=2)
        cosine = np.sum(incoming * outgoing, axis=2) / np.maximum(lengths, 1e-12)
        # Match the 2-D figure convention: use the smaller angle between incident edges.
        section_angles[name] = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))).max(axis=1)
    angles = np.concatenate(list(section_angles.values()))
    lower, upper = np.nanmin(angles), np.nanmax(angles)
    norm = plt.Normalize(float(lower), float(max(upper, lower + 1e-6)))
    cmap = plt.get_cmap("jet")
    points = {name: (nodes - origin) @ axes for name, nodes in sections.items()}
    box = np.vstack(list(points.values()))
    pad = .02 * np.max(np.ptp(box, axis=0))
    for position, (name, mesh) in enumerate(meshes.items()):
        row, col = divmod(position, columns)
        panel = grid[row, col].subgridspec(2, 2, height_ratios=(.17, 1), wspace=.01, hspace=0)
        heading = fig.add_subplot(panel[0, :])
        heading.set_axis_off()
        heading.text(.5, .5, "PDE" if name == "PDE-Winslow" else name,
                     ha="center", va="center", fontsize=10)
        ax = fig.add_subplot(panel[1, 0], projection="3d")
        if mesh is None:
            ax.set_axis_off()
            if not blank_missing:
                ax.text2D(.5, .35, missing[name], transform=ax.transAxes,
                          ha="center", fontsize=9)
        else:
            draw_surface(ax, mesh, limits, view)
            ax.set_box_aspect(np.maximum(np.ptp(limits, axis=0), 1e-5), zoom=1.12)
        ax = fig.add_subplot(panel[1, 1])
        if name not in sections:
            if name in missing:
                ax.set_axis_off()
                continue
            if not blank_missing:
                ax.text(.5, .5, "Section unavailable", transform=ax.transAxes,
                        ha="center", va="center", fontsize=6)
            ax.set_axis_off()
            continue
        quads = PolyCollection(points[name][faces_2d], cmap=cmap, norm=norm,
                               array=np.ma.masked_invalid(section_angles[name]), edgecolors="none")
        ax.add_collection(quads)
        ax.set(xlim=(box[:, 0].min() - pad, box[:, 0].max() + pad),
               ylim=(box[:, 1].min() - pad, box[:, 1].max() + pad), aspect="equal")
        ax.set_axis_off()
    if single_column:
        fig.subplots_adjust(left=.009, right=.991, bottom=.12, top=.985)
        cax = fig.add_axes([.12, .046, .45, .020])
        fig.text(.61, .056, "Maximum cell angle", fontsize=8, va="center")
    else:
        fig.subplots_adjust(left=.009, right=.991, bottom=.14, top=.985)
        cax = fig.add_axes([.27, .059, .46, .023])
        fig.text(.75, .070, "Maximum cell angle", fontsize=8.5, va="center")
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                       orientation="horizontal")
    bar.set_ticks([norm.vmin, norm.vmax], labels=["Min.", "Max."])
    bar.ax.tick_params(labelsize=9.0, pad=1, length=2)
    fig.savefig(output, dpi=400)
    plt.close(fig)


def collect_case(folder, shape):
    results = read_json(folder / "results.json")
    direct_root = formal_hmonet_artifact(folder, "comparisons/CCAP/H_raw__M_direct__PI_direct")
    candidates = [direct_root / name for name in ("TFI_PDE_M_PI_H_RM", "TFI_PDE_M_PI_H")]
    mode_results = next((p for p in candidates if available(p / "paper_timing_table.csv")), candidates[0])
    direct_quality = read_json(mode_results / "grid_quality/quality_summary.json").get("methods", {})
    direct_section = read_json(mode_results / "boundary_faces/z_mid/quality_summary.json").get("methods", {})
    repair_times = {}
    if available(mode_results / "paper_timing_table.csv"):
        with (mode_results / "paper_timing_table.csv").open(encoding="utf-8-sig") as stream:
            repair_times = {r["Method"]: float(r["Boundary post-processing time (s)"])
                            for r in csv.DictReader(stream) if r["Boundary post-processing time (s)"]}
    rows = {}
    for method, subfolder in METHODS.items():
        target = formal_hmonet_artifact(folder, subfolder) if method == "HMONet" else folder / subfolder
        raw = target if method == "HMONet" else folder / subfolder.replace("/direct", "/raw")
        timing_key = "PDE_Winslow" if method == "PDE-Winslow" else method
        timing = results.get("timings", {}).get(timing_key, {})
        quality = read_json(target / "grid_quality/quality_summary.json")
        slice_quality = read_json(target / "boundary_faces/z_mid/quality_summary.json")
        boundary = read_json(raw / "boundary_error_summary.json")
        if not boundary:
            boundary = next((row for row in results.get("boundary_errors", [])
                             if row.get("method") == timing_key and row.get("stage") == "raw"), {})
        if method in ("MeshONet", "PI-MeshONet"):
            quality = quality or direct_quality.get(timing_key, {})
            slice_quality = slice_quality or direct_section.get(timing_key, {})
        else:
            quality = quality or results.get("raw_metrics", {}).get(timing_key, {}) or results.get("metrics", {}).get(timing_key, {})
        total = timing.get("total_seconds", timing.get("network_inference_seconds"))
        if method in ("MeshONet", "PI-MeshONet"):
            total = total + repair_times[method] if total is not None and method in repair_times else None
        missing = []
        modes = ("raw", "direct", "idw") if method in ("MeshONet", "PI-MeshONet") else (None,)
        for mode in modes:
            mode_dir = folder / method / mode if mode else target
            for filename in ("mesh.npy", "grid_quality/quality_summary.json",
                             "boundary_faces/z_mid/quality_summary.json"):
                if not available(mode_dir / filename):
                    missing.append(f"{mode or 'mesh'}:{filename}")
        archive = target / "grid_quality/quality_data.npz"
        aspect_max = None
        if available(archive):
            with np.load(archive) as values:
                aspect_max = float(np.nanmax(values["edge_aspect_ratio"]))
        interior_mse = None
        if available(target/"mesh.npy") and available(folder/"PDE/mesh.npy"):
            a = mesh_at(target, shape)[1:-1, 1:-1, 1:-1].astype(float)
            b = mesh_at(folder/"PDE", shape)[1:-1, 1:-1, 1:-1]
            interior_mse = float(np.mean((a - b) ** 2))
        failure = read_json(target / "adaptation_failure.json")
        rows[method] = dict(
            status="adaptation_failed" if failure.get("stage") == "adaptation" and interior_mse is None
            else ("complete" if interior_mse is not None else "mesh_unavailable"),
            failure=failure,
            quality=quality, section_quality=slice_quality, boundary=boundary, seconds=total,
            aspect_max=aspect_max, interior_mse=interior_mse, missing=missing,
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--geometry-only", action="store_true")
    parser.add_argument("--manuscript", action="store_true",
                        help="Use both upper extrapolations of Case-1 in the geometry gallery.")
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    cases = yaml.safe_load((ROOT / "configs/3D/evaluate.yaml").read_text(encoding="utf-8"))["cases"]
    items = []
    audit = {}
    for i, key in enumerate(KEYS):
        dataset = next(RESULTS.glob(key + "_ext_2_*"))
        spec = cases[dataset.name]
        if not args.geometry_only:
            results = {}
            for shape in spec["grid_shapes"]:
                tag = "x".join(map(str, shape))
                results[tag] = {}
                for value in spec["values"]:
                    folder = dataset / tag / f"{value:g}"
                    results[tag][f"{value:g}"] = collect_case(folder, shape)
            audit[dataset.name] = results
        shape = spec["grid_shapes"][0]
        tag = "x".join(map(str, shape))
        values = sorted(spec["values"])
        low, high = [dataset / tag / f"{v:g}" for v in (values[0], values[-1])]
        gallery_low = dataset / tag / "0.36" if args.manuscript and i == 0 else low
        if available(gallery_low/"TFI/mesh.npy") and available(high/"TFI/mesh.npy"):
            items.append((i, f"Case-{i + 1}", mesh_at(gallery_low/"TFI", shape),
                          mesh_at(high/"TFI", shape)))
        elif args.manuscript:
            raise FileNotFoundError(f"Incomplete geometry gallery for {dataset.name}")
        if args.geometry_only:
            continue
        case_figure(high, shape, VIEWS[i], output / f"{key}_six_methods.png")
        if key == "sad_c":
            case_figure(low, shape, VIEWS[i], output / "sad_c_low_parameter_failure.png")
        print(dataset.name, flush=True)
        (output/"3d_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    if not args.geometry_only:
        with (output / "3d_missing_files.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("dataset", "grid", "parameter", "method", "missing_single_method_asset"))
            for name, grids in audit.items():
                for grid, values in grids.items():
                    for value, methods in values.items():
                        for method, record in methods.items():
                            for missing in record["missing"]:
                                if record["status"] != "adaptation_failed":
                                    writer.writerow((name, grid, value, method, missing))
    geometry_gallery(items[:6], output / "3d_geometry_main.png")
    geometry_gallery(items[6:], output / "3d_geometry_other.png")


if __name__ == "__main__":
    main()
