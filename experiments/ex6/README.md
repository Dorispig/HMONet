# PDE/Jacobian 有限差分步长消融

## 双因子正式配置 `v1_1`

`v1_1` 使用正式 AIR 41×41 训练集，以及完整几何与位置系数、仅归一化 PDE 损失和 400 点均匀采样。基线为 0.01，变体只修改 PDE 差分步长。e1_1、e1_2、e1_3 分别对应 0.0005、0.001、0.005，e1_6、e1_8、e1_4 分别对应 0.008、0.03、0.05。评估参数为 0.62、0.65，查询网格为 101×101、201×201、401×401 节点。

以下命令核验并登记正式 `v1` 的 0.01 基线，然后将三个新步长分别提交给 GPU 0、1、2。导入需要已经保存的正式检查点、训练摘要和六个评估工况。程序按评估归档中的检查点 SHA-256 匹配训练记录。新增组的 TFI 和 PDE 优先从正式结果读取。

```bash
python scripts/experiments/reuse_ex6_formal_baseline.py && python scripts/experiments/run.py ex6 e1_6 e1_8 e1_4 --tag v1_1 --seed 20261030 --grids 101 201 401 --values 0.62 0.65 --gpus 0 1 2
```

已有 v1_1 基线时，三个较小步长可并行训练和评估。

```bash
python scripts/experiments/run.py ex6 e1_1 e1_2 e1_3 --dataset air_t_ext_1_500_41_41 --tag v1_1 --seed 20261030 --grids 101 201 401 --values 0.62 0.65 --gpus 0 1 2 --continue-on-error
```

若服务器还需训练 0.01 基线，在 ex6 后加 baseline。

## 历史复合损失对照

基线中 PDE 与归一化 Jacobian 的有限差分步长均为 `0.01`；每个变体同步修改两者。

本套件使用与 `ex5` 相同的受控复合损失基线，而不是当前正式 PDE-only 目标。默认数据集为 `air_t_ext_1_500_21_21`，默认评估参数为 `0.62 0.65`。

| 名称 | 步长 |
| --- | --- |
| `baseline` | `0.01` |
| `e1_1`--`e1_5` | `0.0005, 0.001, 0.005, 0.05, 0.1` |
| `e1_6` | `0.008` |
| `e1_7` | `0.02` |
| `e1_8` | `0.03` |

## 命令

完整训练并评估：

```bash
python scripts/experiments/run.py ex6 baseline all --dataset air_t_ext_1_500_21_21 --seed 20261030 --grids 101 201 401 --values 0.62 0.65 --tag v1
```

只训练新增的中间步长：

```bash
python scripts/experiments/run.py ex6 e1_6 e1_7 e1_8 --dataset air_t_ext_1_500_21_21 --seed 20261030 --tag v1 --train-only
```

只评估新增的中间步长：

```bash
python scripts/experiments/run.py ex6 e1_6 e1_7 e1_8 --dataset air_t_ext_1_500_21_21 --seed 20261030 --grids 101 201 401 --values 0.62 0.65 --tag v1 --evaluate-only
```

## 质量图评估

二维 `--quality-plots` 可选项为：`all`、`max_angle`、`min_angle`、`jacobian`、`scaled_jacobian`、`skewness`、`aspect_ratio`、`orthogonality`、`concave_vertex_count`、`self_intersection`、`intersecting_cell`、`flipping_cell`、`degenerate_cell`。`all` 表示当前启用的全部指标；`cell_area` 已从统一评估中移除，不能作为质量图选项。

默认只保留完整质量汇总、各方法网格图和网格对比图。为已有步长变体生成指定质量图：

```bash
python scripts/experiments/run.py ex6 baseline all --dataset air_t_ext_1_500_21_21 --seed 20261030 --grids 101 201 401 --values 0.62 0.65 --tag v1 --evaluate-only --quality-plots scaled_jacobian max_angle
```

使用 `--quality-plots all` 可输出当前启用的全部质量图与多方法对比图；该选项只控制图片，不会删减质量数值汇总。
