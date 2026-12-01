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

