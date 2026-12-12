# 三维制造解 Poisson 下游实验

本实验读取正式评估保存的结构化六面体网格，比较六种网格生成方法在同一物理方程上的求解成功率、误差和成本。在项目根目录运行。

```bash
python scripts/downstream/run_poisson_3d.py
python scripts/downstream/run_poisson_3d.py --dataset swb_a_ext_2_500_21_21_11 --values 0.34 --grids 41x41x11 --solver direct
```

两条命令默认均运行侧壁变形块体的一个外推参数 0.34、六种方法、两个制造场和两种边界协议。命令中的网格规模按节点数，41×41×11 对应 40×40×10 个单元。通过 `--dataset`、`--values`、`--grids` 指定其他已评估工况。

| 参数 | 作用 |
| --- | --- |
| `--config` | 指定 YAML 配置，默认 `configs/downstream/poisson_3d.yaml` |
| `--dataset` | 选择数据集，可重复使用 |
| `--values`、`--grids` | 指定几何参数及节点规模，均接受多个值 |
| `--methods` | 指定方法，接受 TFI、PDE、MeshONet、PI-MeshONet、ResMetaMesh、HMONet |
| `--protocols` | 选择 `exact_boundary_control` 或 `raw`，也可同时选择 |
| `--solutions` | 选择 `sine_product` 或 `exponential_sine`，也可同时选择 |
| `--solver` | `direct` 使用稀疏直接求解，`cg` 使用 Jacobi 预条件共轭梯度 |
| `--evaluation-root`、`--output-root` | 指定正式网格归档和下游结果目录 |
| `--plots`、`--no-plots` | 开关物理中截面的解和误差图 |

读取工况目录的 `generated_meshes.npz` 与原始模型网格归档，核对 TFI 和 PDE 网格的公共边界。统一边界协议将各方法的边界节点置为同一精确参数面采样坐标，内部坐标保持原样。Raw 协议采用各方法保存的原始坐标。周期切缝的两侧若为同序重合的节点则共享自由度，几何不闭合的网格计为失败。

方程为 `-Δu=f`，在物理域上施加由解析解给定的 Dirichlet 边界值。制造解分别是 `sin(πx) sin(πy) sin(πz)` 和 `exp(x/2) sin(2πy) sin(πz)`。每个六面体使用三线性等参 Q1 形函数，装配采用 2×2×2 Gauss 积分，误差采用 3×3×3 Gauss 积分。体网格和单元映射检查未通过的工况计为网格失败。解的相对线性残差超过 1e-10 时记为求解失败。

默认输出至 `outputs/downstream/poisson_3d`。工况目录保存结点数值解、解析值、截面图和 `case_summary.json`，`aggregate/metrics_by_case.csv` 汇总成功状态、相对 L2 和 H1 半范数误差、矩阵装配时间和单右端求解时间。两个制造解共用同一次装配，CSV 的两条记录会各自显示该装配时间，统计实际总运行时间时只计一次。每个工况的截面图沿逻辑 z 边与固定物理 z 平面的交点绘制。Raw 协议的误差在各方法各自的离散域上积分。单档网格无法计算收敛阶。


九类三维外推数据集的完整批跑采用两个外推参数、两档网格和 CG，结果单独保存在 `outputs/downstream/poisson_3d/full_extrapolation/`。

```bash
python scripts/downstream/run_poisson_3d.py --config configs/downstream/poisson_3d_full_extrapolation.yaml
```

在带周期切缝的几何上，Raw 结果的接缝节点差采用原始归档浮点精度对应的舍入容差。通过检查的切缝在装配时共享自由度，物理坐标保持原样。超过容差的开缝保留为失败，并在逐工况表中记录接缝差和阈值。


## 论文六类几何

```bash
python scripts/downstream/run_poisson_3d.py --config configs/downstream/poisson_3d_paper.yaml
python scripts/downstream/summarize_poisson_3d.py --root outputs/downstream/poisson_3d/paper_six_families
```

该配置读入论文六类几何的 24 个网格工况。Case-1 仅使用训练上界以上的 0.36、0.38。每个工况运行六种方法、两个制造解和两种边界协议，共 576 条求解记录。加 `--dry-run` 可先检查归档，使用 `--dataset` 可从该配置中选单个数据集。默认使用 CG，结果保存在 `outputs/downstream/poisson_3d/paper_six_families`。
