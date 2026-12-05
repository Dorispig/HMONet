# 投影系数分解消融

基线将几何因子和位置因子相乘。e1 只使用几何因子，位置因子固定为 1。e2 只使用位置因子，几何因子固定为 1。省略的系数头仍保留在模型定义中，其输出不参与计算。坐标解码器、CCAP 公式及其精确边界、归一化 PDE 目标与其余训练条件均沿用二维正式配置。

默认运行正式版 `air_t_ext_1_500_41_41` 和 `run_ext_1_500_41_41`，种子为 20261030。每个几何使用正式评估参数（翼型 0.62、0.65，圆角 U 形槽 1.52、1.55），网格规模为 101×101、201×201 个节点。

| 短序号 | 变体 |
| --- | --- |
| `baseline` | 正式配置 |
| `e1` | `e1_geometry_only` |
| `e2` | `e2_location_only` |

## 命令

```bash
python scripts/experiments/run.py ex11 baseline all --tag v1 --dry-run
python scripts/experiments/run.py ex11 baseline all --tag v1 --gpus 0 1
python scripts/experiments/run.py ex11 baseline all --tag v1 --train-only
python scripts/experiments/run.py ex11 baseline all --tag v1 --evaluate-only
python scripts/experiments/run.py ex11 baseline e1 --dataset air_t_ext_1_500_41_41 --tag v1
```

单卡和多卡均按数据集分批。默认先运行翼型的全部所选组并生成汇总，再运行圆角 U 形槽。多卡在当前数据集内并行，当前数据集汇总后再派发下一个。续跑时沿用原数据集、种子、`--tag` 和评估配置，省略 `--force`。匹配的训练和评估分别复用，只补缺失项。意外中断的基线会先归档到同级的 `experiments/.interrupted`，再用原标签重新开始该组训练。已完成的基线受到保留保护。可用 `--grids` 显式覆盖默认评估规模。

## 评估输出

默认保存网格图和完整数值汇总。消融汇总中的 `interior_mse_vs_pde` 是与同工况 Winslow PDE 网格相比的内部节点坐标 MSE。非法单元比例及最差 Scaled Jacobian 使用同一组评估网格。可用 `--quality-plots all` 或 `--quality-plots scaled_jacobian max_angle` 追加质量图。其他指标、公共参数和输出路径见[消融实验套件说明](../README.md)。

