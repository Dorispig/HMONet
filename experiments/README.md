# 消融实验套件

ex1–ex10、ex12 和 ex14 为二维实验，ex13 为三维实验，ex11 同时支持二维和三维。IEEE 正文消融对应 ex1、ex10、ex11，附录包含 ex6 的归档步长结果及 ex12 的采样数量方案。ex2 的采样比例和 ex8 的屏障组成结果保留为项目历史记录。ex3、ex4、ex5、ex7、ex9 可用于架构、数值求导和训练失败的诊断。旧实验及报告中的编号保持有效，历史结论见 [reports](reports/) 。

| 套件 | 研究问题 | 主要实验 |
| --- | --- | --- |
| [`ex1`](ex1/README.md) | 精确硬边界约束 | CCAP基线、RAP、Coons残差 |
| [`ex2`](ex2/README.md) | 固定预算下的采样比例 | 400 点的均匀与自适应分配，归档包含 200/200 基线 |
| [`ex3`](ex3/README.md) | 网络架构 | ModifiedMLP、交叉注意力、边界层解码器、解耦权重、QG-HMONet及组合 |
| [`ex4`](ex4/README.md) | PDE求导方式 | 安全中心差分、全开域差分、自动微分、边界单边差分 |
| [`ex5`](ex5/README.md) | 屏障权重与阈值 | 归一化Jacobian/SVD的权重和阈值扫描 |
| [`ex6`](ex6/README.md) | 有限差分步长 | PDE与Jacobian共用差分步长扫描 |
| [`ex7`](ex7/README.md) | 坐标增强 | power–Fourier 阶数与 12、18 维 legacy 的同维对照 |
| [`ex8`](ex8/README.md) | 损失项组成 | 归一化PDE、PDE+Jacobian、PDE+SVD、完整目标 |
| [`ex9`](ex9/README.md) | 齿形网格的 Jacobian 屏障权重 | 仅归一化 PDE 基线，以及 0.001 至 10000 的八种权重 |
| [`ex10`](ex10/README.md) | PDE 残差归一化 | 当前协议下仅比较原始残差和归一化残差 |
| [`ex11`](ex11/README.md) | 二维和三维投影系数分解 | 完整系数乘积、仅几何系数、仅位置系数 |
| [`ex12`](ex12/README.md) | 均匀采样点数量 | 每条几何使用 100、200、400、600、800、1000、1200、1500 个全局均匀采样中心 |
| [`ex13`](ex13/README.md) | 三维精确硬边界约束 | CCAP 与三维 TFI 加零边界残差 |
| [`ex14`](ex14/README.md) | 10 个训练形状下的外推 | 二维 RUN 上的 HMONet 与 ResMetaMesh |

`ex1`、`ex2`、`ex4`、`ex9`、`ex10`、`ex11` 和 `ex12` 的基线直接继承当前二维正式 HMONet 配置。`ex3`、`ex5`、`ex6`、`ex7` 和 `ex8` 使用各自 README 中定义的受控基线。

切换正式 HMONet 到仅几何系数后，见 [geom_v1 消融配置与补跑顺序](geom_v1_commands.md)。

## 统一命令

```bash
python scripts/experiments/run.py <suite> [baseline] <experiment|all> [options]
```

二维套件的 `all` 只运行变体，显式加 `baseline` 可同时运行基线。ex13 的 `all` 运行两个三维对照组。统一入口加 `--help` 可查看参数。各套件的短别名、完整变体名和只训练、只评估示例见上表。常用参数：

- `--dataset NAME`：覆盖数据集；
- `--seed S...`：一个或多个随机种子；
- `--grids N...`：评估网格规模；
- `--values V...`：评估参数；
- `--tag TAG`：输出标签（仅限字母、数字、`.`、`_`、`-`；超出预留路径空间时仅提示警告）；
- `--gpus 0 1 2 3`：动态多 GPU 任务队列。三维 [ex13](ex13/README.md) 同样支持，也可用 `--gpus 3` 指定单卡；
- `--dry-run`：查看所选变体的运行计划；
- `--train-only`或`--evaluate-only`：只执行一个阶段；
- `--force`：替换所选训练与评估；
- `--no-plots`：不生成任何新评估图片；
- `--quality-plots all`：额外生成全部质量指标图与对应比较图；
- `--quality-plots scaled_jacobian max_angle`：只生成指定指标的单方法图和多方法对比图。默认不生成质量图片，完整数值汇总仍会保留。

正式三维评估的独立入口见[三维评估文档](../configs/3D/evaluate_cli.md)。其中`--quality-plots` 会按指标适用维度分别输出：`max_angle`、`min_angle`、`skewness`、`orthogonality`、`degenerate_cell` 等公共指标同时生成体网格和中间切片图；`minimum_scaled_jacobian`、`center_jacobian`、`center_condition_number`、`edge_aspect_ratio`、`cell_volume`、`flipped_cell` 仅生成体网格图；`jacobian`、`scaled_jacobian`、`aspect_ratio`、`concave_vertex_count`、`self_intersection`、`intersecting_cell`、`flipping_cell` 仅生成切片图。`all` 会生成两类网格上全部当前启用的质量图。

单模型消融（含 ex13）的完整评估结果写入：

```text
experiments/<exN>/eval/<dataset>/seed_<seed>/<run-tag>/<experiment>/<grid>/<value>/
```

ex11 在套件根下先区分 `2D` 和 `3D`；批量命令和旧结果迁移见 [ex11 说明](ex11/README.md)。ex14 复用二维正式评估入口，同一工况保存两种模型及公共参考网格，路径见 [ex14 说明](ex14/README.md)。

通用二维消融的图片写入可读的 `plots/` 子目录：默认保留各方法的原始/后处理网格图，以及 `plots/comparison/<方法组合>/mesh_comparison.png`。显式传入 `--quality-plots` 后，质量图写入对应的 `quality/` 目录，例如 `plots/comparison/TFI_PDE_Winslow_HMONet/quality/` 或 `plots/HMONet/processed/quality/`。方法名称和完整指标名称同时保留在同层 `results.json` 中。

多GPU日志写入：

```text
experiments/<exN>/queue_logs/<dataset>/<experiment>/seed_<seed>/<run-tag>/
```

每个套件的实验名和命令见对应目录README；旧实验的研究结论见：

- [旧监督式、分阶段训练与容量数据量实验汇总](reports/legacy_supervised_and_staged_ablation_summary.md)
- [自监督物理损失探索与失败模式汇总](reports/self_supervised_loss_exploration_summary.md)
- [硬边界约束公式对比](reports/hard_boundary_mapping_comparison.md)
- [旧架构变体质量对比](reports/legacy_architecture_variants_quality_comparison.md)
