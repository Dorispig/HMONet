"""Export paper-only case replacements, compact supplement tables, and RUN errors."""

from collections import defaultdict
from statistics import mean, median

from build_supplement import CAH, CAH_VALUE, FAMILIES, GRIDS, cah_rows, local_timing_macros, read_rows, save_rows
from summarize_3d_archive import ROOT

PAPER = ROOT / "paper"
DATA = PAPER / "IEEE/supplement_data"
NAMES = ("TFI", "PDE", "MeshONet", "PI-MeshONet", "ResMetaMesh", "HMONet")
SHORT = ("TFI", "PDE", "M", "PI", "RM", "H")


def numeric(value):
    return f"{float(value):.4g}" if str(value) else "--"


def scientific(value):
    if not str(value):
        return "--"
    if float(value) == 0:
        return "0"
    mantissa, exponent = f"{float(value):.3e}".split("e")
    return rf"\({mantissa}\times10^{{{int(exponent)}}}\)"


def asset(directory, name, rows):
    (directory / name).write_text("\n".join(rows) + "\n", encoding="utf-8")


def table_row(*values):
    return " & ".join(map(str, values)) + r" \\"


def is_valid(row):
    return str(row["invalid_cells"]) != "" and int(row["invalid_cells"]) == 0


def case_key(row):
    return row["dataset"], row["grid"], float(row["parameter"])


def direct_rows(rows, method, mode=None):
    return [r for r in rows if r["method"] == method and (
        r["boundary_mode"] == mode if mode else r["main_protocol"] == "1"
    )]


def paired(rows, other):
    h = {case_key(r): r for r in direct_rows(rows, "HMONet") if is_valid(r)}
    return [(h[case_key(r)], r) for r in direct_rows(rows, other) if is_valid(r) and case_key(r) in h]


def repair_table(rows2, rows3):
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrr@{}}\toprule",
        r"Method & Mode & Passing meshes (2-D / 3-D) & Max. boundary error (2-D / 3-D) & Time (s, 2-D / 3-D)\\\midrule",
    ]
    for name in NAMES[2:]:
        for i, mode in enumerate(("raw", "direct", "idw") if name in NAMES[2:4] else ("raw",)):
            subsets = [direct_rows(rows, name, mode) for rows in (rows2, rows3)]
            passed = " / ".join(f"{sum(map(is_valid, sub))}/{len(sub)}" for sub in subsets)
            boundary = " / ".join(scientific(max(float(r["boundary_max_error"]) for r in sub if str(r["boundary_max_error"]))) for sub in subsets)
            time = " / ".join(numeric(median(float(r["total_seconds"]) for r in sub if str(r["total_seconds"]))) for sub in subsets)
            lines.append(table_row(name if i == 0 else "", mode.upper() if mode == "idw" else mode.title(), passed, boundary, time))
    lines.extend((r"\bottomrule", r"\end{tabular*}"))
    return lines


def coverage_3d(rows3):
    coverage = {}
    selected = {name: direct_rows(rows3, name) for name in NAMES}
    for family in FAMILIES[3]:
        outcomes = []
        for name in NAMES:
            group = [r for r in selected[name] if r["family"] == family]
            assert len(group) == 4, (family, name, len(group))
            passing = sum(map(is_valid, group))
            flagged = sum(str(r["invalid_cells"]) != "" and not is_valid(r) for r in group)
            outcomes.append((passing, flagged, len(group) - passing - flagged))
        coverage[family] = outcomes
    totals = [
        tuple(sum(coverage[family][index][k] for family in FAMILIES[3]) for k in range(3))
        for index in range(len(NAMES))
    ]
    lines = [
        table_row(f"Case-{number}", *["/".join(map(str, row)) for row in coverage[family]])
        for number, family in enumerate(FAMILIES[3], start=1)
    ]
    lines.extend((r"\midrule", table_row("Total", *["/".join(map(str, row)) for row in totals]), r"\bottomrule"))
    return lines


def time_table(rows3):
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrr@{}}\toprule",
        r"Method & Passed & Local time (s) & Timed\\\midrule",
    ]
    for name in NAMES:
        group = direct_rows(rows3, name)
        timed = [float(r["total_seconds"]) for r in group if str(r["total_seconds"])]
        lines.append(table_row(name, f"{sum(map(is_valid, group))}/{len(group)}", numeric(median(timed)), f"{len(timed)}/{len(group)}"))
    lines.extend((r"\bottomrule", r"\end{tabular*}"))
    return lines


def poisson_tables():
    attempts = read_rows(DATA / "all_1152_attempts.csv")
    orders = read_rows(DATA / "three_grid_orders.csv")
    methods = dict(zip(NAMES, ("TFI", "PDE_Winslow", "MeshONet", "PI-MeshONet", "ResMetaMesh", "HMONet")))
    fields = ("sine_product", "exponential_sine")
    errors = ("relative_l2_error", "relative_h1_seminorm_error")
    key = lambda r: (r["dataset"], r["parameter_value"], r["grid_shape"], r["manufactured_solution"])
    common = "exact_boundary_control"
    matched = {key(r): r for r in attempts if r["method"] == "HMONet" and r["protocol"] == common and r["status"] == "success"}
    run = [
        r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrr@{}}\toprule",
        r"& \multicolumn{2}{c}{$u_{\rm ex}^{(1)}$} & \multicolumn{2}{c}{$u_{\rm ex}^{(2)}$}\\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Mesh source & Rel. $L_2$ & Rel. $H^1$ & Rel. $L_2$ & Rel. $H^1$\\\midrule",
    ]
    summary = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccccc@{}}\toprule",
        r"Mesh source & Solved (common / raw) & Pairs & HMONet lower $L_2$ / $H^1$ & Mean order $L_2$ & Mean order $H^1$\\\midrule",
    ]
    counts = {}
    for name, method in methods.items():
        here = [r for r in attempts if r["method"] == method]
        aligned = [r for r in here if r["protocol"] == common and r["status"] == "success"]
        raw = [r for r in here if r["protocol"] == "raw" and r["status"] == "success"]
        pairs = [(matched[key(r)], r) for r in aligned if key(r) in matched]
        wins = [sum(float(h[e]) < float(b[e]) for h,b in pairs) for e in errors]
        counts[name] = (len(aligned), len(raw), len(pairs), *wins)
        text = f"{wins[0]} / {wins[1]}" if name != "HMONet" else "--"
        solutions = [r for r in orders if r["method"] == method]
        order = [" / ".join(numeric(mean(float(r[e]) for r in solutions if r["protocol"] == protocol))
                 for protocol in (common, "raw")) for e in ("order_l2","order_h1")]
        summary.append(table_row(name, f"{len(aligned)}/96 / {len(raw)}/96",
                                 len(pairs) if name != "HMONet" else "--", text, *order))
        errors_run = []
        for field in fields:
            chosen, = [r for r in here if r["dataset"] == "run_ext_1_500_41_41"
                       and r["parameter_value"] == "1.55" and r["grid_shape"] == "201x201"
                       and r["protocol"] == common and r["manufactured_solution"] == field]
            errors_run.extend(scientific(chosen[e]) for e in errors)
        run.append(table_row(name, *errors_run))
    for table in (run, summary):
        table.extend((r"\bottomrule", r"\end{tabular*}"))
    return run, summary, counts


def summary_macros(rows2, rows3, poisson):
    macros = {}
    for rows, prefix in ((rows2, "Two"), (rows3, "Three")):
        for name, short in zip(NAMES, SHORT):
            macros[prefix + "Pass" + short] = sum(map(is_valid, direct_rows(rows, name)))
    for name, short in zip(NAMES[2:4], SHORT[2:4]):
        for mode in ("raw", "direct", "idw"):
            macros[f"Three{short}{mode.title()}Pass"] = sum(map(is_valid, direct_rows(rows3, name, mode)))
    for name, short in zip(NAMES, SHORT):
        group = [r for r in direct_rows(rows3, name) if r["family"] == "cah_t" and float(r["parameter"]) == float(CAH_VALUE)]
        macros[f"Cah{short}Pass"] = sum(map(is_valid, group))
    for grid, prefix in zip(GRIDS, ("Coarse", "Fine")):
        h, = [r for r in direct_rows(rows3, "HMONet") if
              r["family"] == "cah_t" and float(r["parameter"]) == float(CAH_VALUE) and r["grid"] == grid]
        macros[f"Cah{prefix}Jacobian"] = numeric(h["min_scaled_jacobian"])
        for name,short in (("PDE","PDE"),("HMONet","H")):
            macros[f"Three{prefix}{short}Pass"] = sum(is_valid(r) for r in direct_rows(rows3,name) if r["grid"]==grid)
    for rows, dim, baselines in ((rows2,"Two",("MeshONet","PI-MeshONet")), (rows3,"Three",("TFI","ResMetaMesh"))):
        for baseline in baselines:
            short = SHORT[NAMES.index(baseline)]
            group = paired(rows, baseline)
            macros[f"{dim}{short}Pairs"] = len(group)
            macros[f"{dim}{short}Wins"] = sum(float(h["interior_mse"]) < float(b["interior_mse"]) for h,b in group)
    h_pde = paired(rows3,"PDE")
    diffs = [float(h["min_scaled_jacobian"]) - float(b["min_scaled_jacobian"]) for h,b in h_pde]
    macros.update(ThreePdePairs=len(diffs), ThreePdeSJWins=sum(x > 0 for x in diffs),
                  ThreePdeSJMaxDiff=numeric(max(map(abs,diffs))))
    _,_,n,l2,h1 = poisson["PDE"]
    macros.update(PoissonPdePairs=n, PoissonPdeLTwoWins=l2, PoissonPdeHOneWins=h1)
    return [r"\newcommand{\Study" + key + "}{" + str(value) + "}" for key,value in macros.items()]


def main():
    rows2 = read_rows(DATA / "benchmark_2d_cases.csv")
    rows3 = [r for r in read_rows(DATA / "benchmark_3d_cases.csv") if r["dataset"] != CAH or float(r["parameter"]) == .38]
    rows3 += list(cah_rows())
    for dimension, rows, count in ((2, rows2, 48), (3, rows3, 24)):
        assert len(rows) == 10 * count and len({case_key(r) for r in rows}) == count
        assert {r["family"] for r in rows} == set(FAMILIES[dimension])
    assert {float(r["parameter"]) for r in rows2 if r["family"] == "air_t"} == {0.62, 0.65}
    assert {float(r["parameter"]) for r in rows3 if r["family"] == "cah_t"} == {0.36, 0.38}
    assert all(r["timing_source"]=="local_laptop" for r in rows3)
    coverage = coverage_3d(rows3)
    run, downstream, poisson = poisson_tables()
    macros = summary_macros(rows2, rows3, poisson)
    scores = repair_table(rows2, rows3)
    time = time_table(rows3)
    for edition in ("IEEE","ELSEVIER"):
        folder = PAPER/edition
        directory = folder/"tables"
        asset(directory, "benchmark_study_macros.tex", macros)
        asset(directory, "repair_comparison_rows.tex", scores)
        asset(directory, "volume_timing_rows.tex", time)
        asset(directory, "coverage_3d_rows.tex", coverage)
        asset(directory, "poisson_comparison_rows.tex", downstream)
        asset(directory, "poisson_run_rows.tex", run)
        (directory/"local_3d_timing.tex").write_text(local_timing_macros(rows3),encoding="utf-8")
        save_rows(folder/"supplement_data/benchmark_2d_cases.csv", rows2)
        save_rows(folder/"supplement_data/benchmark_3d_cases.csv", rows3)
        path = folder/"supplement_data/reproduction_manifest.csv"
        manifest = read_rows(path)
        next(r for r in manifest if r["dataset"]==CAH)["heldout_values"] = "0.36 0.38"
        save_rows(path, manifest)
    for grid in GRIDS:
        print(grid)
        for row in rows3:
            if row["dataset"]==CAH and float(row["parameter"])==float(CAH_VALUE) and row["grid"]==grid and row["main_protocol"]=="1":
                print(row["method"],row["invalid_cells"],row["min_scaled_jacobian"],row["interior_mse"],row["total_seconds"])
    print("\n".join(macros))


if __name__ == "__main__":
    main()

