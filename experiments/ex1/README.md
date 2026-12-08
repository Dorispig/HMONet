# 硬边界约束消融

标签 `v1_1` 继承当前二维正式 `v1` 的训练配置，固定使用完整的几何与位置系数、归一化 PDE 损失和 400 个均匀采样点。CCAP 与 Coons 两组唯一的配置差异是硬边界映射。该标签默认采用正式翼型数据集 `air_t_ext_1_500_41_41`，在厚度 `0.62`、`0.65` 和 101、201、401 三档节点规模下评估。历史的 21×21 数据集仍可用 `--dataset air_t_ext_1_500_21_21` 显式指定。

| 名称 | 内容 |
| --- | --- |
| `baseline` | CCAP 角点校正仿射投影（正式默认） |
| `e1_1` | RAP 有理仿射投影 |
| `e1_2` | Coons 基函数与网络残差 |

## 命令

训练并评估 CCAP 与 Coons：

```bash
python scripts/experiments/run.py ex1 baseline coons_residual --dataset air_t_ext_1_500_41_41 --seed 20261030 --grids 101 201 401 --values 0.62 0.65 --tag v1_1 --device cuda:0
```

加 `--train-only` 只训练，加 `--evaluate-only` 使用兼容的检查点评估，加 `--dry-run` 查看将训练、补评估或复用的项目。`coons_residual` 与 `e1_2` 是同一变体。新结果按 `v1_1` 保存。

`baseline all` 表示基线加全部变体；只写 `all` 表示仅全部变体，不重复运行基线。

## 质量图评估

二维 `--quality-plots` 可选项为：`all`、`max_angle`、`min_angle`、`jacobian`、`scaled_jacobian`、`skewness`、`aspect_ratio`、`orthogonality`、`concave_vertex_count`、`self_intersection`、`intersecting_cell`、`flipping_cell`、`degenerate_cell`。`all` 表示当前启用的全部指标；`cell_area` 已从统一评估中移除，不能作为质量图选项。

默认评估仅保存完整质量汇总、各方法网格图和网格对比图，不生成质量热图。对已有模型仅补充指定质量图：

```bash
python scripts/experiments/run.py ex1 baseline coons_residual --dataset air_t_ext_1_500_41_41 --seed 20261030 --grids 101 201 401 --values 0.62 0.65 --tag v1_1 --device cuda:0 --evaluate-only --quality-plots scaled_jacobian max_angle
```

生成当前启用的全部质量图及对应多方法对比图：将末尾替换为 `--quality-plots all`。质量图选择不影响所有质量指标的数值汇总。

