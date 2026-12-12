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


## 三维 Case-3

在项目根目录执行。仅训练 TFI 加残差，读取正式 v1 的 CCAP 检查点和评估结果作为基线。同一工况的 PDE 参考网格也从正式归档读取。结果保存到 `experiments/ex1/3D`。

```bash
python scripts/experiments/run.py ex1 coons_residual --dimension 3 --dataset run_e_ext_2_500_41_41_11 --seed 20261030 --tag v1_1 --gpus 3
```

默认评估 1.52、1.55，以及 41×41×11、81×81×11 两档节点规模。生成的 `comparisons/<dataset>/<tag>/comparison.csv` 给出内部 MSE、非法单元数、最差 Scaled Jacobian 和生成时间。基线计时采用正式归档的测量结果。如需比较速度，须在同一设备上按同一协议重新计时。加 `--dry-run` 可预演，加 `--evaluate-only` 可用完成训练的 TFI 加残差权重补评估。

三维 TFI 加残差按原公式在关联面上直接计算棱和角点，继续使用相同的参数面、采样与差分配置。已有权重仍可评估。若同一标签下只有已记录的训练失败且没有权重或完成记录，再执行同一条命令会归档这次未完成的输出，然后沿用原标签重跑。
