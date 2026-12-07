"""Export manuscript stress-test counts from saved cell diagnostics."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.hmonet_runs import formal_hmonet_artifact

METHODS = {
    "TFI": "TFI",
    "PDE": "PDE",
    "M": "MeshONet/direct",
    "PI": "PI-MeshONet/direct",
    "RM": "ResMetaMesh/raw",
    "H": "HMONet/CCAP/raw",
}
CROSSING = {"self_intersection", "intersection_with_another_cell"}
FAMILIES = {
    "gsp_a": ("Gear spline", ("0.19", "0.2")),
    "fca_a": ("Four arcs", ("125", "130")),
}


def classify(path):
    reasons_by_cell = {}
    for record in json.loads(path.read_text(encoding="utf-8-sig")):
        reasons_by_cell.setdefault(record["cell_index"], set()).update(record["reasons"])
    intersection = sum(bool(reasons & CROSSING) for reasons in reasons_by_cell.values())
    concave = sum("concave_cell" in reasons and not reasons & CROSSING
                  for reasons in reasons_by_cell.values())
    return intersection, concave, len(reasons_by_cell) - intersection - concave


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tex", type=Path, default=ROOT / "paper/IEEE/tables/stress_invalid_rows.tex")
    parser.add_argument("--csv", type=Path, default=ROOT / "outputs/reports/2D/paper_stress/invalid_cells.csv")
    args = parser.parse_args()
    records, latex = [], []
    row_end = r"\\"
    for key, (name, values) in FAMILIES.items():
        for value in values:
            display_value = value + r"$^\circ$" if key == "fca_a" else value
            for n in (101, 201, 401):
                base = ROOT / "outputs/results/2D" / f"{key}_ext_1_500_41_41" / f"{n}x{n}" / value
                cells = []
                for method, subdir in METHODS.items():
                    method_dir = formal_hmonet_artifact(base, subdir) if subdir.startswith("HMONet/") else base / subdir
                    intersection, concave, other = classify(method_dir / "grid_quality/invalid_cells.json")
                    total = intersection + concave + other
                    records.append((key, value, n, method, intersection, concave, other, total))
                    cells.append(f"{intersection:,}/{concave:,}/{other:,}" if total else "0")
                label = name if (value, n) == (values[0], 101) else ""
                latex.append(" & ".join([label, display_value, str(n - 1), *cells]) + row_end)
        latex.append(r"\midrule")
    args.tex.parent.mkdir(parents=True, exist_ok=True)
    args.tex.write_text("\n".join([*latex[:-1], r"\bottomrule"]) + "\n", encoding="utf-8")
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("family", "parameter", "nodes", "method", "intersecting",
                         "concave_without_intersection", "other_invalid", "invalid_total"))
        writer.writerows(records)


if __name__ == "__main__":
    main()
