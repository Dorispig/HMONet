"""Compare the gsp offline variants against the saved CCAP mesh and Winslow reference."""
import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from src.utils.hmonet_runs import formal_hmonet_artifact
from src.losses.physics import elliptic_grid_scale_invariant_pde_loss

DATASET = "gsp_a_ext_1_500_41_41"
SAVED = PROJECT / "outputs/results/2D" / DATASET
FIELDS = (
    ("scaled_jacobian", "minimum"),
    ("max_angle", "maximum"),
    ("min_angle", "minimum"),
    ("skewness", "maximum"),
    ("aspect_ratio", "maximum"),
    ("orthogonality", "minimum"),
)

def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def normalized_pde(grid, n):
    stride = (n - 1) // 100
    y, x = np.mgrid[stride:n-stride,stride:n-stride]
    offsets = ((0,0), (0,1), (0,-1), (1,0), (-1,0),
               (1,1), (-1,1), (1,-1), (-1,-1))
    stencil = np.stack([grid[y+dy*stride,x+dx*stride] for dy,dx in offsets], axis=-2)
    return float(elliptic_grid_scale_invariant_pde_loss(torch.from_numpy(stencil), (0.01,0.01)))

def read_case(label, root, mapping, n, value, ref):
    case = root / f"{n}x{n}" / value
    base = formal_hmonet_artifact(case, f"HMONet/{mapping}/raw")
    mesh = base / "mesh.npy"
    if not mesh.is_file() or not (case/"results.json").is_file():
        return None
    result = load_json(case/"results.json")
    quality = result["metrics"]["HMONet"]
    grid = np.load(mesh).astype(np.float64).reshape(n,n,2)
    invalid = quality["invalid_cells"]
    boundary = load_json(base/"boundary_error_summary.json")
    record = {
        "variant":label, "amplitude":value, "nodes_per_axis":n,
        "epoch":result["timings"]["HMONet"].get("epoch"),
        "training_seconds":result["timings"]["HMONet"].get("training_seconds"),
        "normalized_pde": normalized_pde(grid,n),
        "interior_mse": float(np.square(grid[1:-1,1:-1]-ref[1:-1,1:-1]).mean()),
        "invalid_cells":invalid["count"], "invalid_fraction":invalid["fraction"],
        "boundary_mean_error":boundary["boundary_mean_error"],
        "boundary_max_error":boundary["boundary_max_error"],
    }
    for metric,worst in FIELDS:
        record[metric+"_worst"] = quality[metric][worst]
        record[metric+"_mean"] = quality[metric]["mean"]
    return record,grid

def draw(cases, ref, output, n, value, partial):
    fig, axes = plt.subplots(2,len(cases),figsize=(3.6*len(cases),6.5),squeeze=False,
                             layout="constrained")
    pad = 0.04
    xmin,ymin = ref.min(axis=(0,1))
    xmax,ymax = ref.max(axis=(0,1))
    width = xmax-xmin
    height = ymax-ymin
    xmid = (xmin+xmax)/2
    window = (xmid-0.22*width,xmid+0.22*width,ymin-0.03*height,ymin+0.31*height)
    boundary = [ref[0],ref[-1],ref[:,0],ref[:,-1]]
    for col,(result,grid) in enumerate(cases):
        for row in range(2):
            ax = axes[row,col]
            if row == 0:
                ax.set_xlim(xmin-pad,xmax+pad); ax.set_ylim(ymin-pad,ymax+pad)
                ax.set_title(f"{result['variant']}\nInvalid cells: {result['invalid_cells']:,}",
                             fontsize=10)
            else:
                ax.set_xlim(window[:2]); ax.set_ylim(window[2:])
            curves = list(grid)+list(grid.transpose(1,0,2))
            ax.add_collection(LineCollection(curves,colors="#254963",
                                             linewidths=0.37 if row else 0.27,alpha=0.88))
            ax.add_collection(LineCollection(boundary,colors="#b32235",linewidths=1.0))
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(("Full domain","Boundary detail")[row])
    suffix = " — interim checkpoint" if partial else ""
    fig.suptitle(f"Gear spline | amplitude {value} | {n} × {n} nodes{suffix}",fontsize=12)
    fig.savefig(output, dpi=230)
    plt.close(fig)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--interim", action="store_true")
    args=parser.parse_args()
    run = args.run_dir.resolve()
    if not run.is_dir():
        parser.error(f"Run directory does not exist: {run}")
    variants = (
        ("CCAP (existing)", SAVED, "CCAP"),
        ("TFI + residual", run / "tfi_residual/eval/2D" / DATASET, "CR"),
        ("CCAP + Jacobian", run / "ccap_jac100/eval/2D" / DATASET, "CCAP"),
    )
    baseline_label = variants[0][0]
    torch.set_num_threads(2)
    output=run/("interim_comparison" if args.interim else "comparison")
    output.mkdir(exist_ok=True)
    if args.interim:
        variants=(variants[0],
                  ("TFI + residual (interim)",run/"early/eval/2D"/DATASET,"CR"),
                  ("CCAP + Jacobian (interim)",run/"early_jac/eval/2D"/DATASET,"CCAP"))
    records=[]
    missing=[]
    for n in ([101] if args.interim else [101,201,401]):
        for value in (["0.2"] if args.interim else ["0.19","0.2"]):
            ref=np.load(SAVED/f"{n}x{n}"/value/"PDE/mesh.npy").astype(np.float64).reshape(n,n,2)
            cases=[]
            for label,root,mapping in variants:
                item=read_case(label,root,mapping,n,value,ref)
                if item is None:
                    missing.append(f"{label}, {value}, {n}×{n}")
                else:
                    records.append(item[0])
                    cases.append(item)
            if cases:
                draw(cases,ref,output/f"mesh_{n}_{value}.png",n,value,args.interim or len(cases)!=len(variants))
    if not records:
        raise SystemExit("No completed cases.")
    with (output/"quality_comparison.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    md=["# gsp_a 网格质量对比", "",
        "以已有 Winslow 网格为内部点 MSE 的参考。归一化 PDE 用保存的网格坐标以 float64 重算，中心差分步长为 0.01。最差 Scaled Jacobian 越大越好。非法单元数取各非法类型的并集。",
        "", "| 振幅 | 节点规模 | 方法 | 检查点轮次 | 归一化 PDE | 内部点 MSE | 非法单元 | 最差 / 平均 Scaled Jacobian | 最大边界误差 |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in records:
        md.append(f"| {r['amplitude']} | {r['nodes_per_axis']}² | {r['variant']} | {r['epoch']} | "
                  f"{r['normalized_pde']:.4g} | {r['interior_mse']:.4g} | {r['invalid_cells']:,} | "
                  f"{r['scaled_jacobian_worst']:.4g} / {r['scaled_jacobian_mean']:.4g} | {r['boundary_max_error']:.4e} |")
    if missing:
        md.extend(["", "尚缺工况", "",*["- "+m for m in missing]])
    if args.interim:
        md.extend(["", "这张表使用训练早期检查点，不能代表两组 10000 轮上限实验的最终结果。"])
    if not args.interim:
        baseline = {(r["amplitude"],r["nodes_per_axis"]):r for r in records
                    if r["variant"] == baseline_label}
        md.extend(["", "## 结果分析", "",
                   "以正式训练规则选择 best.pt。加屏障组按含屏障的总训练损失选模，各组总损失不可直接横比。"
                   "表中归一化 PDE 采用相同的评价公式和步长。原正式基线实际完成 10577 轮。"])
        for label, folder in (("TFI + residual","tfi_residual"),("CCAP + Jacobian","ccap_jac100")):
            pairs = [(r,baseline[(r["amplitude"],r["nodes_per_axis"])]) for r in records
                     if r["variant"]==label and (r["amplitude"],r["nodes_per_axis"]) in baseline]
            if not pairs:
                continue
            improved_mse = sum(a["interior_mse"] < b["interior_mse"] for a,b in pairs)
            improved_cells = sum(a["invalid_cells"] < b["invalid_cells"] for a,b in pairs)
            valid = sum(a["invalid_cells"]==0 for a,b in pairs)
            md.append(f"- {label} 在 {len(pairs)} 个匹配工况中降低内部点 MSE {improved_mse} 次，"
                      f"减少非法单元 {improved_cells} 次，得到零非法工况 {valid} 个。")
            summary=run/folder/"training/training_summary.json"
            if summary.is_file():
                t=load_json(summary)
                md.append(f"  实际训练 {t['completed_epochs']} 轮，最佳轮次 {t['best_epoch']}，"
                          f"训练时间 {t['training_time_seconds']/3600:.3f} 小时，结束原因 {t['stop_reason']}。")
        md.extend(["", "仅凭 PDE 残差下降无法确认复现了参考解或排除了折叠。"
                        "如仍有非法单元，应将 MSE 和 Scaled Jacobian 视为诊断量。"])
    (output/"quality_comparison.md").write_text("\n".join(md)+"\n",encoding="utf-8")
    print(output)

if __name__=="__main__":
    main()



