
"""Export manuscript supplement data from archived results."""
import csv
from itertools import product
from math import prod
from pathlib import Path
import re

import numpy as np
import yaml

from build_3d_results import timings
from summarize_3d_archive import formal_hmonet_artifact, KEYS, RESULTS, ROOT, read_json

DATA = ROOT / "paper/IEEE/supplement_data"
FAMILIES = {
    2: ("air_t", "esa", "rse", "run", "vsc", "tri_p"),
    3: KEYS[:6],
}
METHODS = {
    "TFI": "TFI",
    "PDE_Winslow": "PDE",
    "MeshONet": "MeshONet",
    "PI-MeshONet": "PI-MeshONet",
    "ResMetaMesh": "ResMetaMesh/raw",
    "HMONet": "HMONet/CCAP/raw",
}
REPAIR = ("MeshONet", "PI-MeshONet")
ARCHIVE = ROOT / "outputs/reports/3D/paper_archive_current/main_six_cases.csv"


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def root_relative(path):
    return path.relative_to(ROOT).as_posix()


def checkpoint_path(value):
    normalized = value.replace("\\", "/")
    start = normalized.index("outputs/checkpoints/")
    return normalized[start:]


def case_specs(dimension):
    commands = ROOT / f"configs/{dimension}D/formal_external_commands.md"
    generation = ROOT / f"data/{dimension}D/generation_commands.md"
    command_lines = commands.read_text(encoding="utf-8").splitlines()
    generator_lines = generation.read_text(encoding="utf-8").splitlines()
    for family in FAMILIES[dimension]:
        command = next(line for line in command_lines if
                       f"--dataset {family}_ext_" in line and
                       "--models hmonet meshonet pimeshonet " in line)
        option = re.search(r"--dataset (\S+).*--grids (.*?) --values (.*?) --seed (\d+) --run-tag (\S+)", command)
        dataset, grids, values, seed, tag = option.groups()
        generation_line = next(line for line in generator_lines
                               if line.startswith("python ")
                               and f"--family {family} " in line
                               and "--split extrapolation " in line)
        train_range = re.search(r"--parameter-range ([^ ]+) ([^ ]+)", generation_line)
        shape = "x".join(dataset.split("_")[-dimension:])
        yield dict(dimension=dimension, family=family, dataset=dataset, training_nodes=shape,
                   output_nodes=" ".join(g if "x" in g else f"{g}x{g}" for g in grids.split()),
                   heldout_values=values, training_range=" ".join(train_range.groups()),
                   seed=seed, run_tag=tag, dataset_commands=root_relative(generation),
                   experiment_commands=root_relative(commands))


def split_errors(mesh, reference, mask):
    distances = np.linalg.norm(mesh[mask] - reference[mask], axis=-1)
    return float(distances.mean()), float(distances.max())


def case_rows(spec):
    checkpoints, rows = {}, []
    dim = spec["dimension"]
    for grid, val in product(spec["output_nodes"].split(), spec["heldout_values"].split()):
        shape = tuple(map(int, grid.split("x")))
        v = float(val)
        folder = ROOT / f"outputs/results/{dim}D" / spec["dataset"] / grid / f"{v:g}"
        shape_with_coord = (*reversed(shape), dim)
        ref = np.load(folder / "PDE/mesh.npy").astype(np.float64).reshape(shape_with_coord)
        trace = np.load(folder / "TFI/mesh.npy").astype(np.float64).reshape(shape_with_coord)
        interior = (slice(1, -1),) * dim
        mask = np.ones(ref.shape[:-1], dtype=bool)
        mask[interior] = False
        record = read_json(folder / "results.json")
        for method, path in record["checkpoints"].items():
            checkpoints.setdefault(method, set()).add(checkpoint_path(path))
        mode_times = {mode: timings(folder, mode) for mode in ("raw", "direct", "idw")}
        for method, subpath in METHODS.items():
            name = "PDE" if method == "PDE_Winslow" else method
            modes = ("raw", "direct", "idw") if method in REPAIR else ("raw",)
            for mode in modes:
                method_dir = formal_hmonet_artifact(folder, subpath) if method == "HMONet" else folder / subpath
                if method in REPAIR:
                    method_dir /= mode
                mesh = np.load(method_dir / "mesh.npy").astype(np.float64).reshape(shape_with_coord)
                quality_path = method_dir / "grid_quality/quality_summary.json"
                quality = read_json(quality_path)
                err = read_json(method_dir / "boundary_error_summary.json")
                fallback_error = split_errors(mesh, trace, mask)
                timing_mode = mode
                grid_time, repair_time = mode_times[timing_mode][method]
                rows.append(dict(dataset=spec["dataset"], family=spec["family"], grid=grid,
                                 parameter=v, method=name, boundary_mode=mode,
                                 main_protocol=int(mode == ("direct" if method in REPAIR else "raw")),
                                 interior_mse=float(np.square(mesh[interior] - ref[interior]).mean()),
                                 invalid_cells=quality["invalid_cells"]["count"],
                                 total_cells=prod(n - 1 for n in shape),
                                 min_scaled_jacobian=quality[
                                     "scaled_jacobian" if dim == 2 else "minimum_scaled_jacobian"]["minimum"],
                                 max_angle=quality["max_angle"]["maximum"],
                                 min_angle=quality["min_angle"]["minimum"],
                                 boundary_mean_error=err.get("boundary_mean_error", fallback_error[0]),
                                 boundary_max_error=err.get("boundary_max_error", fallback_error[1]),
                                 boundary_reference="prescribed_trace" if err else "saved_tfi_trace",
                                 generation_seconds=grid_time, repair_seconds=repair_time,
                                 total_seconds=grid_time+repair_time,
                                 quality_source=root_relative(quality_path)))
    for method in METHODS:
        if method not in ("TFI", "PDE_Winslow"):
            paths = checkpoints.get(method, set())
            assert paths, (spec["dataset"], method)
            spec[method+"_checkpoints"] = " | ".join(sorted(paths))
    return rows



def write_coverage_rows():
    """Count valid, invalid, and failed 3-D cases across all nine families."""
    configs = yaml.safe_load((ROOT / "configs/3D/evaluate.yaml").read_text(encoding="utf-8"))
    lines = []
    totals = np.zeros((len(METHODS), 3), dtype=int)
    for family in KEYS:
        dataset, = RESULTS.glob(f"{family}_ext_2_*")
        spec = configs["cases"][dataset.name]
        counts = np.zeros_like(totals)
        for grid, value in product(spec["grid_shapes"], spec["values"]):
            case = dataset / "x".join(map(str, grid)) / f"{value:g}"
            for index, (method, subpath) in enumerate(METHODS.items()):
                folder = formal_hmonet_artifact(case, subpath) if method == "HMONet" else case / subpath
                if method in REPAIR:
                    folder /= "direct"
                quality = read_json(folder / "grid_quality/quality_summary.json")
                if "invalid_cells" in quality:
                    assert (folder / "mesh.npy").is_file(), folder
                    category = int(quality["invalid_cells"]["count"] > 0)
                else:
                    failure = read_json(folder / "adaptation_failure.json")
                    if failure.get("stage") != "adaptation":
                        raise FileNotFoundError(f"Missing quality data or adaptation record: {folder}")
                    category = 2
                counts[index, category] += 1
        assert np.all(counts.sum(axis=1) == 4)
        totals += counts
        label = family.replace("_", r"\_")
        cells = ["/".join(map(str, row)) for row in counts]
        lines.append(" & ".join([label, *cells]) + r"\\")
    lines += [r"\midrule", " & ".join(
        ["Total", *["/".join(map(str, row)) for row in totals]]
    ) + r"\\", r"\bottomrule"]
    for edition in ("IEEE", "ELSEVIER"):
        target = ROOT / "paper" / edition / "tables/coverage_3d_rows.tex"
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    DATA.mkdir(exist_ok=True)
    write_coverage_rows()
    manifest = []
    archived_3d = read_rows(ARCHIVE)
    for dimension, count in ((2,48),(3,24)):
        rows = []
        for spec in case_specs(dimension):
            rows.extend(case_rows(spec))
            manifest.append(spec)
        cases={(r["dataset"],r["grid"],r["parameter"]) for r in rows}
        assert len(rows)==10*count and len(cases)==count
        if dimension==3:
            old = {(r["family"],r["grid"],float(r["parameter"]),r["method"]):r for r in archived_3d}
            for r in rows:
                if r["main_protocol"]:
                    source = old[(r["family"],r["grid"],r["parameter"],r["method"])]
                    assert r["invalid_cells"] == int(source["invalid"]),r
                    assert np.isclose(r["interior_mse"],float(source["interior_mse"]),rtol=1e-4,atol=1e-14),r
        save_rows(DATA / f"benchmark_{dimension}d_cases.csv",rows)
    save_rows(DATA / "reproduction_manifest.csv",manifest)
    poisson=ROOT / "outputs/reports/2D/downstream_poisson_six_family"
    assert len(read_rows(poisson/"all_1152_attempts.csv"))==1152
    for file in ("all_1152_attempts.csv","failed_attempts.csv","three_grid_orders.csv","paired_hmonet_winslow.csv"):
        rows = read_rows(poisson/file)
        for row in rows:
            if "mesh_archive" in row and row["mesh_archive"]:
                row["mesh_archive"]="outputs/"+row["mesh_archive"].replace("\\","/").split("/outputs/",1)[1]
        save_rows(DATA/file,rows)


if __name__ == "__main__":
    main()

