# PDE 残差归一化消融

基线只使用归一化 Winslow PDE 残差。e1 仅关闭残差归一化。两组继承当前二维正式 HMONet 的 CCAP、模型结构、初始化种子、400 点均匀采样、0.01 差分步长、优化器和训练上限。Jacobian 和 SVD 屏障权重均为 0。两组沿用相同的选模和平台停止规则，各自的最佳轮次和实际训练轮数可能不同。比较网格指标时不直接比较不同量纲的训练损失数值。

默认运行正式版 `air_t_ext_1_500_41_41` 和 `run_ext_1_500_41_41`，种子为 20261030。每个几何使用正式评估参数（翼型 0.62、0.65，圆角 U 形槽 1.52、1.55），网格规模为 101×101、201×201、401×401 个节点。

| 短序号 | 变体 |
| --- | --- |
| `baseline` | 正式配置 |
| `e1` | `e1_raw_pde` |

## 命令

```bash
python scripts/experiments/run.py ex10 baseline all --tag v1 --dry-run
python scripts/experiments/run.py ex10 baseline all --tag v1 --gpus 0 1
python scripts/experiments/run.py ex10 baseline all --tag v1 --train-only
python scripts/experiments/run.py ex10 baseline all --tag v1 --evaluate-only
python scripts/experiments/run.py ex10 baseline e1 --dataset air_t_ext_1_500_41_41 --tag v1
```

## 评估输出

默认保存网格图和完整数值汇总。消融汇总中的 `interior_mse_vs_pde` 是与同工况 Winslow PDE 网格相比的内部节点坐标 MSE。非法单元比例及最差 Scaled Jacobian 使用同一组评估网格。可用 `--quality-plots all` 或 `--quality-plots scaled_jacobian max_angle` 追加质量图。其他指标、公共参数和输出路径见[消融实验套件说明](../README.md)。

## 圆角 U 形槽尺度消融

`run_scale_ext_1_200_41_41` 在基准槽深 0.55–1.50 上取 66 个均匀槽深，每个槽深配对尺度 0.5、1、2。另在槽深 1.025 补充尺度 0.5 和 2 的两个样本，共 200 条训练网格。尺度统一作用于所有物理长度，训练网格为 41×41 个节点。

```bash
python scripts/data/generate_run_scale_dataset.py
python scripts/experiments/run.py ex10 baseline e1 --dataset run_scale_ext_1_200_41_41 --seed 20261030 --tag scale_v1 --grids 101 201 --device cuda:0
```

评估槽深为 1.52、1.55，各配尺度 0.25、0.75、1、1.5、4。每组有 10 个几何，按 101×101 和 201×201 评估，共 20 个工况。评估目录用数字工况编号区分深度和尺度。编号 6–10 对应槽深 1.52，11–15 对应槽深 1.55，每组五个编号按尺度升序排列。具体槽深和尺度保存在各工况的 `results.json` 的 `parameters` 中。

本次逐样本检查中，200 条训练网格的 PDE 求解均收敛。7 个中间槽深（约 1.2954–1.3831）在三个训练尺度下均各有 2 个单元被判为非法，共 21 条样本。保留这些样本以维持尺度配对；生成器自带的质量审查文件记录的是训练区间的端点检查。
