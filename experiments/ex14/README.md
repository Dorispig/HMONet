# ex14 少样本 HMONet 与 ResMetaMesh 对照

两种模型使用同一组 10 个二维圆角 U 形槽训练几何。可变参数为凹槽深度，在 [0.55, 1.50] 内含端点均匀取样，每个参考网格为 41×41 个节点。默认对深度 1.52 和 1.55 各评估 101×101 和 201×201 两档，共四个外推工况。TFI 和 PDE 作为参考方法一同评估。

各模型继承二维正式配置。HMONet 使用 CCAP 与归一化 PDE 损失，评估加载 best.pt。ResMetaMesh 预训练 5000 次 Adam 更新，评估加载 final.pt 并逐形状适配潜码和 LoRA，默认 150 步。两种模型比较的是同一训练数据量下各自的完整流程，模型训练预算与测试阶段的优化策略保留各自配置。

在项目根目录运行：

```bash
python src/data/generation/make_dataset_parametric_2d.py --family run --split extrapolation --version 3 --size 10 --grid-shape 41x41 --parameter-range 0.55 1.5 --workers 1 --timing-samples 2
python scripts/experiments/run.py ex14 all --device cuda:0 --tag v1
```

可追加 `--dry-run` 预检数据和路径，或用 `--gpus 0 1` 替换 `--device cuda:0`，按模型并行派发。使用 `--seed` 指定随机种子，`--grids` 和 `--values` 可覆盖默认评估工况。需要重训时加 `--force-train`，需要重新生成评估时加 `--force`。

训练日志、检查点及 TensorBoard 分别保存在 `experiments/ex14/{training,checkpoints,tensorboard}/seed_<seed>/<tag>/2D/<dataset>/`。评估位于 `experiments/ex14/eval/seed_<seed>/<tag>/2D/<dataset>/<grid>/<value>/`，工况内共享参考网格并保存联合比较、内部坐标 MSE（相对 PDE 参考解）、网格质量和耗时。报告写入 `experiments/ex14/reports/seed_<seed>/<tag>/`，队列日志写入 `experiments/ex14/queue_logs/seed_<seed>/<tag>/`。ResMetaMesh 的生成总时间包含逐形状适配，耗时文件同时记录阶段信息。若某个几何的适配失败，对应分辨率的错误会写入该工况的 `ResMetaMesh/raw/adaptation_failure.json`，其余评估工况继续运行，最后统一报告失败。

## 批量运行五个补充数据集

在项目根目录运行下面一条命令。依次完成 AIR 的 10、50、100 样本组，以及 RUN 的 50、100 样本组。原 RUN 10 样本结果可作为比较基准。

```bash
python scripts/experiments/run.py ex14 all --batch --device cuda:0 --tag v1
```

| 几何 | 训练样本数 | 训练参数区间 | 外推评估参数 |
| --- | --- | --- | --- |
| AIR | 10、50、100 | 厚度 0.055–0.60 | 0.62、0.65 |
| RUN | 50、100 | 槽深 0.55–1.50 | 1.52、1.55 |

所有训练网格均为 41×41 节点。评估为 101×101 和 201×201 节点，每个数据集分别生成 TFI、PDE、HMONet、ResMetaMesh 对比。各结果按数据集名称独立保存。某个数据集失败时继续下一个，批量结束后列出失败数据集。使用 `--dataset 数据集名` 可只运行一个数据集，`--dry-run` 可检查批量配置。

查看 ex14 的 TensorBoard 时，`--logdir` 指向运行目录下的 `tensorboard` 子目录：

```bash
tensorboard --logdir experiments/ex14/tensorboard/seed_20261030/v1 --port 6006
```

该目录下的 `2D/` 保存事件文件，训练目录保存 CSV、汇总及指标图。
