
"""Export manuscript supplement data from archived results."""
import argparse
import csv
from statistics import median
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
CAH = "cah_t_ext_2_500_21_21_11"
CAH_VALUE = "0.36"
GRIDS = ("41x41x11", "81x81x11")
ARCHIVE = ROOT / "outputs/reports/3D/paper_archive_current/main_six_cases.csv"
LOCAL_TIMINGS = ROOT / "outputs/tests/benchmarks/formal_3d_local_20261210/timings.json"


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


def checkpoint_path(value, method, run_tag):
    normalized = value.replace("\\", "/")
    start = normalized.index("outputs/checkpoints/")
    relative = Path(normalized[start:])
    if method == "HMONet" and not (ROOT / relative).is_file() and relative.parts[-2].replace("_", "").isdigit():
        relative = relative.parent.parent / run_tag / relative.parent.name / relative.name
    if not (ROOT / relative).is_file():
        raise FileNotFoundError(ROOT / relative)
    return relative.as_posix()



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
        if family in ("air_t", "cah_t"):
            upper = float(train_range.group(2))
            values = " ".join(value for value in values.split() if float(value) > upper)
            if family == "cah_t":
                values = f"{CAH_VALUE} 0.38"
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
        record = read_json(formal_hmonet_artifact(folder, "results.json"))
        for method, path in record["checkpoints"].items():
            if method in METHODS:
                checkpoints.setdefault(method, set()).add(checkpoint_path(path, method, spec["run_tag"]))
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
    """Count passing, flagged, and failed cases in the paper's 3-D suite."""
    configs = yaml.safe_load((ROOT / "configs/3D/evaluate.yaml").read_text(encoding="utf-8"))
    lines = []
    totals = np.zeros((len(METHODS), 3), dtype=int)
    for case_number, family in enumerate(FAMILIES[3], start=1):
        dataset, = RESULTS.glob(f"{family}_ext_2_*")
        spec = configs["cases"][dataset.name]
        values = (float(CAH_VALUE), 0.38) if family == "cah_t" else spec["values"]
        counts = np.zeros_like(totals)
        for grid, value in product(spec["grid_shapes"], values):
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
        label = f"Case-{case_number}"
        cells = ["/".join(map(str, row)) for row in counts]
        lines.append(" & ".join([label, *cells]) + r"\\")
    lines += [r"\midrule", " & ".join(
        ["Total", *["/".join(map(str, row)) for row in totals]]
    ) + r"\\", r"\bottomrule"]
    for edition in ("IEEE", "ELSEVIER"):
        target = ROOT / "paper" / edition / "tables/coverage_3d_rows.tex"
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def formal_dir(case, method, mode="raw"):
    path = METHODS[method]
    if method == "HMONet":
        return formal_hmonet_artifact(case, path)
    return case / path / mode if method in REPAIR else case / path


def comparison_timings(case, mode):
    branch = "H_raw__M_raw" if mode == "raw" else f"H_raw__M_{mode}__PI_{mode}"
    root = formal_hmonet_artifact(case, f"comparisons/CCAP/{branch}")
    for group in ("TFI_PDE_M_PI_H_RM", "TFI_PDE_M_PI_H"):
        timings = read_json(root / group / "generation_timings.json")
        if timings:
            return timings
    raise FileNotFoundError(f"No timing information for {case} ({mode})")


def case_timing(directory, quality_ok, timing):
    if quality_ok and timing:
        grid = timing.get("network_inference_seconds", timing.get("total_seconds"))
        repair = timing.get("boundary_projection_seconds", 0)
        return dict(generation_seconds=grid, repair_seconds=repair, total_seconds=grid + repair,
                    resmetamesh_base_seconds=timing.get("adaptation_base_seconds", ""),
                    resmetamesh_adaptation_seconds=timing.get("adaptation_seconds", ""),
                    resmetamesh_output_seconds=timing.get("output_grid_seconds", ""),
                    timing_source="local_laptop", timing_status="ok", timing_error="")
    failure = read_json(directory / "adaptation_failure.json")
    if not quality_ok and failure.get("stage") == "adaptation":
        return dict(generation_seconds="", repair_seconds="", total_seconds="",
                    resmetamesh_base_seconds="", resmetamesh_adaptation_seconds="",
                    resmetamesh_output_seconds="", timing_source="local_laptop",
                    timing_status="failed", timing_error=str(failure.get("reason", failure.get("error", failure))))
    raise FileNotFoundError(f"No quality and timing record, or adaptation failure, for {directory}")


def cah_rows():
    for grid in GRIDS:
        case = RESULTS / CAH / grid / CAH_VALUE
        shape = tuple(map(int, grid.split("x")))
        array_shape = (*reversed(shape), 3)
        reference = np.load(case / "PDE/mesh.npy").astype(float).reshape(array_shape)
        trace = np.load(case / "TFI/mesh.npy").astype(float).reshape(array_shape)
        boundary = np.ones(array_shape[:-1], dtype=bool)
        inside = (slice(1, -1),) * 3
        boundary[inside] = False
        mode_times = {mode: comparison_timings(case, mode) for mode in ("raw", "direct", "idw")}
        for method in METHODS:
            name = "PDE" if method == "PDE_Winslow" else method
            for mode in ("raw", "direct", "idw") if method in REPAIR else ("raw",):
                directory = formal_dir(case, method, mode)
                quality_path = directory / "grid_quality/quality_summary.json"
                quality = read_json(quality_path)
                row = dict(dataset=CAH, family="cah_t", grid=grid, parameter=CAH_VALUE, method=name,
                           boundary_mode=mode, main_protocol=str(int(mode == ("direct" if method in REPAIR else "raw"))),
                           interior_mse="", invalid_cells="", total_cells=prod(n - 1 for n in shape),
                           min_scaled_jacobian="", max_angle="", min_angle="", boundary_mean_error="",
                           boundary_max_error="", boundary_reference="", generation_seconds="", repair_seconds="",
                           total_seconds="", quality_source=quality_path.relative_to(ROOT).as_posix())
                row.update(case_timing(directory, bool(quality), mode_times[mode].get(method)))
                if quality:
                    mesh = np.load(directory / "mesh.npy").astype(float).reshape(array_shape)
                    err = read_json(directory / "boundary_error_summary.json")
                    error = np.linalg.norm(mesh[boundary] - trace[boundary], axis=-1)
                    row.update(interior_mse=float(np.square(mesh[inside] - reference[inside]).mean()),
                               invalid_cells=quality["invalid_cells"]["count"],
                               min_scaled_jacobian=quality["minimum_scaled_jacobian"]["minimum"],
                               max_angle=quality["max_angle"]["maximum"], min_angle=quality["min_angle"]["minimum"],
                               boundary_mean_error=err.get("boundary_mean_error", float(error.mean())),
                               boundary_max_error=err.get("boundary_max_error", float(error.max())),
                               boundary_reference="prescribed_trace" if err else "saved_tfi_trace")
                yield row


def local_timing_rows(rows, report):
    """Match local laptop measurements to the unchanged 3-D quality cases."""
    cases = report["cases"]
    results = []
    supplementary = {}
    for row in rows:
        identity = f'{row["dataset"]}/{float(row["parameter"]):g}/{row["grid"]}'
        method, mode = row["method"], row["boundary_mode"]
        entry_name = method if mode == "raw" else f"{method} {dict(direct='Direct', idw='IDW')[mode]}"
        if identity not in cases and row["dataset"] == CAH and float(row["parameter"]) == float(CAH_VALUE):
            if not supplementary:
                supplementary = {(r["grid"], r["method"], r["boundary_mode"]): r for r in cah_rows()}
            results.append(supplementary[(row["grid"], method, mode)])
            continue
        try:
            timing = cases[identity][entry_name]
        except KeyError as error:
            raise ValueError(f"Local timing missing: {identity} ({entry_name})") from error
        updated = dict(row, generation_seconds="", repair_seconds="", total_seconds="",
                       resmetamesh_base_seconds="", resmetamesh_adaptation_seconds="",
                       resmetamesh_output_seconds="", timing_source="local_laptop",
                       timing_status=timing["status"], timing_error=timing.get("error", ""))
        if timing["status"] == "ok":
            updated["total_seconds"] = timing["seconds"]
            updated["generation_seconds"] = timing.get("network_seconds", timing["seconds"])
            updated["repair_seconds"] = timing.get("postprocess_seconds", 0)
            if method == "ResMetaMesh":
                updated["resmetamesh_base_seconds"] = timing["adaptation_base_seconds"]
                updated["resmetamesh_adaptation_seconds"] = timing["adaptation_seconds"]
                updated["resmetamesh_output_seconds"] = timing["output_grid_seconds"]
        elif timing["status"] != "failed":
            raise ValueError(f"Unexpected timing status: {identity} ({entry_name})")
        results.append(updated)
    return results


def local_timing_macros(rows):
    """Use one set of medians in the article and both supplementary tables."""
    lines = []
    for method, name in (("TFI", "TFI"), ("PDE", "PDE"), ("HMONet", "H"), ("ResMetaMesh", "RM")):
        samples = [r for r in rows if r["method"] == method and r["timing_status"] == "ok"]
        lines.append(timing_macro("Three" + name, samples))
        if method != "TFI":
            for grid, label in (("41x41x11", "Coarse"), ("81x81x11", "Fine")):
                lines.append(timing_macro(label + name, [r for r in samples if r["grid"] == grid]))
        if method == "ResMetaMesh":
            for stage in ("Base", "Adaptation", "Output"):
                name = {"Base": "RMBase", "Adaptation": "RMAdapt", "Output": "RMDecode"}[stage]
                lines.append(timing_macro(name, samples, f"resmetamesh_{stage.lower()}_seconds"))
    for method, name in (("MeshONet", "Mesh"), ("PI-MeshONet", "PI")):
        for mode, label in (("raw", "Raw"), ("direct", "Direct"), ("idw", "IDW")):
            samples = [
                r for r in rows
                if r["method"] == method and r["boundary_mode"] == mode and r["timing_status"] == "ok"
            ]
            total = "IDW" + name if mode == "idw" else name + label
            lines.append(timing_macro(total, samples))
            if mode != "raw":
                lines.append(timing_macro(name + label + "Repair", samples, "repair_seconds"))
    failures = group_failed_timings(rows)
    counts = []
    for (method, mode), group in failures.items():
        attempted = sum(r["method"] == method and r["boundary_mode"] == mode for r in rows)
        label = method if mode == "raw" else f"{method} {mode.upper()}"
        counts.append(f"{attempted - len(group)}/{attempted} for {label}")
    note = " Local timing coverage was " + ", ".join(counts) + "." if counts else ""
    lines.append(r"\newcommand{\LocalThreeTimingNote}{" + note + "}")
    return "\n".join(lines) + "\n"


def timing_macro(name, rows, field="total_seconds"):
    values = [float(row[field]) for row in rows]
    value = f"{median(values):.4g}" if values else r"\textemdash"
    return r"\newcommand{\Local" + name + "}{" + value + "}"


def group_failed_timings(rows):
    failures = {}
    for row in rows:
        if row["timing_status"] == "failed":
            failures.setdefault((row["method"], row["boundary_mode"]), []).append(row)
    return failures


def publish_local_timings(rows, report):
    local = local_timing_rows(rows, report)
    assert len(local) == 240, "Expected ten rows per case across 24 3-D cases"
    manuscript = local_timing_macros(local)
    for edition in ("IEEE", "ELSEVIER"):
        folder = ROOT / "paper" / edition
        save_rows(folder / "supplement_data/benchmark_3d_cases.csv", local)
        (folder / "tables/local_3d_timing.tex").write_text(manuscript, encoding="utf-8")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-3d-timings", type=Path, default=LOCAL_TIMINGS)
    parser.add_argument("--timings-only", action="store_true",
                        help="Apply local timings to the existing case CSVs without reading meshes.")
    args = parser.parse_args()
    report = read_json(args.local_3d_timings)
    if not report:
        parser.error(f"No local 3-D timing report at {args.local_3d_timings}")
    if args.timings_only:
        publish_local_timings(read_rows(DATA / "benchmark_3d_cases.csv"), report)
        return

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
                    if r["dataset"] == CAH and r["parameter"] == float(CAH_VALUE):
                        continue  # This case was measured after the original archived sweep.
                    source = old[(r["family"],r["grid"],r["parameter"],r["method"])]
                    assert r["invalid_cells"] == int(source["invalid"]),r
                    assert np.isclose(r["interior_mse"],float(source["interior_mse"]),rtol=1e-4,atol=1e-14),r
        if dimension == 3:
            publish_local_timings(rows, report)
        else:
            save_rows(DATA / "benchmark_2d_cases.csv", rows)
    for edition in ("IEEE", "ELSEVIER"):
        save_rows(ROOT / "paper" / edition / "supplement_data/reproduction_manifest.csv", manifest)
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

