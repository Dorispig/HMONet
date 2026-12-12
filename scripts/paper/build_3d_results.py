"""Build the 3-D manuscript statistics, quality table and figure from saved meshes."""
import csv
import json
from decimal import Decimal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from summarize_3d_archive import formal_hmonet_artifact, KEYS, METHODS, RESULTS, ROOT, VIEWS, case_figure, mesh_at, read_json

REPORT = ROOT / "outputs/reports/3D/paper_archive_current"
NAMES = dict(zip(METHODS, ("TFI", "PDE", "MeshONet", "PI-MeshONet", "ResMetaMesh", "HMONet")))
REPAIR = ("MeshONet", "PI-MeshONet")


def fmt(value):
    return f"{value:#.4g}".rstrip(".") if value else "0"


def sci(value):
    if not value:
        return "0"
    mantissa, power = f"{value:.3e}".split("e")
    return "$" + rf"{mantissa}\times10^{{{int(power)}}}" + "$"


def border(mesh):
    return np.concatenate((mesh[0].reshape(-1, 3), mesh[-1].reshape(-1, 3),
                           mesh[1:-1, 0].reshape(-1, 3), mesh[1:-1, -1].reshape(-1, 3),
                           mesh[1:-1, 1:-1, 0].reshape(-1, 3), mesh[1:-1, 1:-1, -1].reshape(-1, 3)))


def timings(folder, mode):
    part = "H_raw__M_raw" if mode == "raw" else f"H_raw__M_{mode}__PI_{mode}"
    for group in ("TFI_PDE_M_PI_H_RM", "TFI_PDE_M_PI_H"):
        file = formal_hmonet_artifact(folder, f"comparisons/CCAP/{part}/{group}/paper_timing_table.csv")
        if file.is_file() and file.stat().st_size:
            with file.open(encoding="utf-8-sig", newline="") as stream:
                return {r["Method"]: (float(r["Grid generation time (s)"]),
                                      float(r["Boundary post-processing time (s)"]))
                        for r in csv.DictReader(stream) if r["Grid generation time (s)"]}
    raise FileNotFoundError(f"Missing joint timing table: {folder} / {mode}")


def csv_out(name, rows):
    with (REPORT/name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def format_quality(value):
    """Print at least three decimal places and four significant digits."""
    places = max(3, 3 - Decimal(str(abs(value))).adjusted()) if value else 3
    return f"{value:.{places}f}"


def winner_index(values, methods, *, higher_better=False):
    """Rank unrounded values and resolve exact ties deterministically."""
    priority = ("PDE", "TFI", "HMONet", "MeshONet", "PI-MeshONet", "ResMetaMesh")
    return min(range(len(values)), key=lambda i: (
        -values[i] if higher_better else values[i], priority.index(methods[i])
    ))


def format_shape_rows(methods, rows, higher_better):
    """Format paired statistics and mark one winner per statistic."""
    winners = []
    valid = [i for i, row in enumerate(rows) if row is not None]
    for index, higher in enumerate(higher_better):
        selected = [rows[i][index] for i in valid]
        winner = winner_index(selected, [methods[i] for i in valid], higher_better=higher)
        winners.append(valid[winner])
    return [
        [r"\textbf{" + format_quality(value) + "}" if winners[j] == i else format_quality(value)
         for j, value in enumerate(row)] if row is not None else None
        for i, row in enumerate(rows)
    ]


def main():
    archive = read_json(REPORT / "3d_audit.json")
    records, sensitivity, tex, selected_cases, supplemental = [], [], [], [], []
    target_grid = "81x81x11"
    with (ROOT / "paper/IEEE/supplement_data/table_v_local_timings.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        local_times = {
            (r["family"], r["grid"], float(r["parameter"])): r
            for r in csv.DictReader(stream)
        }
    for dataset, sizes in sorted(archive.items(), key=lambda item: KEYS.index(item[0].split("_ext_", 1)[0])):
        family = dataset.split("_ext_",1)[0]
        if family not in KEYS[:6]:
            for grid, values in sizes.items():
                for value, methods in values.items():
                    for method, record in methods.items():
                        status = record["status"]
                        if status == "complete" and record["quality"]["invalid_cells"]["count"]:
                            status = "invalid_mesh"
                        supplemental.append(dict(family=family, grid=grid, parameter=value,
                                                 method=NAMES[method], status=status,
                                                 invalid_cells=record["quality"].get("invalid_cells",{}).get("count"),
                                                 interior_mse=record["interior_mse"],
                                                 seconds=record["seconds"],
                                                 detail=record["failure"].get("error","")))
            continue
        candidates = [value for value, m in sizes[target_grid].items()
                      if m["HMONet"]["quality"]["invalid_cells"]["count"] == 0]
        selected_value = max(candidates, key=float)
        family_index = KEYS.index(family)
        case_table_rows = []
        figure = ROOT / "paper/IEEE/figures" / f"fig{8+family_index:02d}_{family}_six_methods.png"
        selected_shape = tuple(map(int, target_grid.split("x")))
        case_figure(RESULTS / dataset / target_grid / selected_value, selected_shape,
                    VIEWS[family_index], figure, single_column=True)
        for grid, values in sizes.items():
            shape = tuple(map(int, grid.split("x")))
            for value, methods in values.items():
                folder = RESULTS / dataset / grid / value
                ref = border(mesh_at(folder / "TFI", shape))
                times = {mode: timings(folder, mode) for mode in ("raw","direct","idw")}
                for index, (method, r) in enumerate(methods.items()):
                    assert not r["missing"], (dataset, grid, value, method, r["missing"])
                    path = formal_hmonet_artifact(folder, METHODS[method]) if method == "HMONet" else folder / METHODS[method]
                    raw = path.parent / "raw" if method in REPAIR else path
                    err = np.linalg.norm(border(mesh_at(raw, shape))-ref, axis=1)
                    name = NAMES[method]
                    timing_name = "PDE_Winslow" if name == "PDE" else name
                    mode = "direct" if method in REPAIR else "raw"
                    net, repair = times[mode][timing_name]
                    q = r["quality"]
                    invalid = q["invalid_cells"]["count"]
                    records.append(dict(family=family, grid=grid, parameter=float(value), method=name,
                                        invalid=invalid, mean_raw_boundary=float(err.mean()),
                                        max_raw_boundary=float(err.max()), interior_mse=r["interior_mse"],
                                        min_volume_sj=q["minimum_scaled_jacobian"]["minimum"],
                                        min_slice_sj=r["section_quality"]["scaled_jacobian"]["minimum"],
                                        seconds=net+repair))
                    if grid == target_grid and value == selected_value:
                        selected_cases.append(records[-1])
                        metrics = ((key, end) for key,end in zip(
                            ("max_angle","min_angle","skewness","edge_aspect_ratio"),
                            ("maximum","minimum","maximum","maximum")))
                        quality = [
                            value for k, end in metrics for value in
                            (r["aspect_max"] if k == "edge_aspect_ratio" else q[k][end], q[k]["mean"])
                        ] + [q["minimum_scaled_jacobian"]["minimum"]]
                        label = r"\multirow{6}{*}{Case-" + str(KEYS.index(family)+1) + "}" if not index else ""
                        invalid_percent = fmt(100 * q["invalid_cells"]["fraction"]) + r"\%"
                        case_table_rows.append(
                            (label, name, invalid_percent, quality if not invalid else None,
                             sci(err.mean()) + "/" + sci(err.max()),
                             fmt(float(local_times[family, grid, float(value)][name])))
                        )
                    if name not in ("TFI","PDE"):
                        for stage in ("raw","direct","idw") if method in REPAIR else ("raw",):
                            mesh_dir = path.parent/stage if method in REPAIR else path
                            e = np.linalg.norm(border(mesh_at(mesh_dir, shape))-ref, axis=1)
                            v = read_json(mesh_dir/"grid_quality/quality_summary.json")
                            a,b = times[stage][timing_name]
                            sensitivity.append(dict(method=name,mode=stage,mean_error=float(e.mean()),
                                                    max_error=float(e.max()),invalid=v["invalid_cells"]["count"]>0,
                                                    min_sj=v["minimum_scaled_jacobian"]["minimum"],
                                                    max_angle=v["max_angle"]["maximum"],grid_time=a,repair_time=b,total=a+b))
        fields = format_shape_rows(
            [row[1] for row in case_table_rows], [row[3] for row in case_table_rows],
            (False, False, True, True, False, False, False, False, True),
        )
        for (label, method, invalid, _, error, seconds), values in zip(case_table_rows, fields):
            shape = (
                ["/".join(values[i:i + 2]) for i in range(0, 8, 2)] + [values[-1]]
                if values else ["-"] * 5
            )
            tex.append(" & ".join([label, method, invalid, *shape, error, seconds]) + r"\\")
        tex.append(r"\midrule")
    assert len(records)==144
    assert len(sensitivity)==192
    (ROOT/"paper/IEEE/tables/quality_3d_rows.tex").write_text("\n".join(tex[:-1]+[r"\bottomrule"])+"\n")
    csv_out("main_six_cases.csv",records)
    assert len(selected_cases)==36
    assert len(supplemental)==72
    csv_out("selected_hmonet_valid_cases.csv",selected_cases)
    csv_out("supplemental_three_statuses.csv",supplemental)
    mode_summary=[]
    for method in ("MeshONet","PI-MeshONet","ResMetaMesh","HMONet"):
        for mode in ("raw","direct","idw") if method in REPAIR else ("raw",):
            g=[r for r in sensitivity if (r["method"],r["mode"])==(method,mode)]
            assert len(g)==24
            stats={k:float(np.median([r[k] for r in g])) for k in
                   ("mean_error","min_sj","max_angle","grid_time","repair_time","total")}
            mode_summary.append(dict(method=method,mode=mode,**stats,max_error=max(r["max_error"] for r in g),
                                     invalid=sum(r["invalid"] for r in g)))
    csv_out("boundary_repair_3d.csv",mode_summary)
    groups = [[r for r in selected_cases if r["method"]==name] for name in NAMES.values()]
    summary=[]
    for name,g in zip(NAMES.values(),groups):
        assert len(g)==6
        stats={k:float(np.median([r[k] for r in g])) for k in
               ("interior_mse","mean_raw_boundary","min_volume_sj","min_slice_sj","seconds")}
        summary.append(dict(method=name,**stats,max_mse=max(r["interior_mse"] for r in g),
                            max_boundary=max(r["max_raw_boundary"] for r in g),
                            valid_meshes=sum(r["invalid"]==0 for r in g),
                            invalid_cells=sum(r["invalid"] for r in g)))
    csv_out("selected_hmonet_valid_summary.csv",summary)
    print(json.dumps(summary,indent=2))
    fig,axes=plt.subplots(1,4,figsize=(7.1,1.88))
    x=np.arange(6)
    for ax,title,k in zip(axes[:2],("(a) Interior MSE","(b) Raw boundary error"),
                          ("interior_mse","mean_raw_boundary")):
        for i,g in enumerate(groups):
            v=[r[k] for r in g if r[k]>0]
            if v:
                ax.scatter([i]*len(v),v,s=6,color="#286982",alpha=.45)
                ax.scatter(i,np.median(v),marker="_",s=55,color="#102f44")
        ax.set_yscale("log")
        ax.set_title(title,fontsize=7.8)
    axes[2].set_title("(c) z-mid min. scaled Jacobian",fontsize=7.8)
    axes[2].plot(x,[r["min_slice_sj"] for r in summary],
                 "D",ms=3,color="#286982")
    axes[3].set_title("(d) Invalid meshes",fontsize=7.8)
    axes[3].bar(x,[6-r["valid_meshes"] for r in summary],color="#286982")
    axes[3].set_yticks([0,2,4,6])
    for ax in axes:
        ax.set_xticks(x,["TFI","PDE","M","PI","RM","H"],fontsize=6)
        ax.tick_params(axis="y",labelsize=6)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.22)
    fig.tight_layout(pad=.6)
    fig.savefig(REPORT/"selected_3d_case_diagnostics.png",dpi=430)
    plt.close(fig)


if __name__ == "__main__":
    main()
