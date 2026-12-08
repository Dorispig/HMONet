# 均匀采样点数量消融

基线继承当前二维正式 HMONet 配置。每条训练几何的 PDE 损失使用 400 个全局均匀采样中心。其他七组只同时修改总采样数与全局均匀采样数，分别设为 100、200、600、800、1000、1200、1500。CCAP、仅归一化 PDE 损失、0.01 中心差分步长、批大小、优化器和停止规则均继承正式配置。各组实际训练轮数可能不同，所以同时报告总用时和平均每轮用时。

默认数据集为 `air_t_ext_1_500_41_41` 和 `run_ext_1_500_41_41`，种子为 20261030。评估采用正式参数（翼型 0.62、0.65，圆角 U 形槽 1.52、1.55）与 101×101、201×201 节点网格。

| 短序号 | 每条几何的均匀采样中心数 |
| --- | ---: |
| `e1` | 100 |
| `e2` | 200 |
| `baseline` | 400 |
| `e3` | 600 |
| `e4` | 800 |
| `e5` | 1000 |
| `e6` | 1200 |
| `e7` | 1500 |

## 命令

```bash
python scripts/experiments/run.py ex12 baseline all --tag v1 --dry-run
python scripts/experiments/run.py ex12 baseline all --tag v1 --gpus 0 1
python scripts/experiments/run.py ex12 baseline all --tag v1 --train-only
python scripts/experiments/run.py ex12 baseline all --tag v1 --evaluate-only
```

补齐新增三档时，可沿用原来的标签。以下命令在已有 400 点基线可用时复用它。使用完整系数时，将 `--tag geom_v1` 改为原来的完整系数标签。

```bash
python scripts/experiments/run.py ex12 baseline e5 e6 e7 --tag geom_v1 --device cuda:0
```

单卡和多卡均按数据集分批。默认先运行翼型的全部所选组并生成汇总，再运行圆角 U 形槽。多卡在当前数据集内并行，当前数据集汇总后再派发下一个。续跑时沿用原数据集、种子、`--tag` 和评估配置，省略 `--force`。匹配的训练和评估分别复用，只补缺失项。可用 `--grids` 显式覆盖默认评估规模。

## 评估输出

逐工况的 `results.json` 与套件汇总的 `per_case_metrics.csv` 记录各项网格质量、非法单元数和比例、与 PDE 参考的内部点 MSE，以及训练总时间、完成轮数和平均每轮时间。同一训练在不同评估工况的用时会重复出现，统计成本时按数据集、变体和种子去重。默认生成网格对比图。用 `--quality-plots all` 或 `--quality-plots scaled_jacobian max_angle` 追加质量图。公共参数和结果目录见[消融总说明](../README.md)。
