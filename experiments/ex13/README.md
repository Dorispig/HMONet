# ex13 三维精确边界约束对照

比较三维 HMONet 的 CCAP（`baseline`）与三维 TFI 加零边界残差（`e1`）。两组从头训练，使用相同的网络宽度、数据、随机种子、采样、优化器、归一化 PDE 损失和检查点选择规则。两者共享相同的精确参数面。

默认使用 `run_e_ext_2_500_41_41_11`，评估参数为 1.52 和 1.55。项目中两档查询规模是 41×41×11 和 81×81×11 个节点，对应论文中的 40×40×10 和 80×80×10 个单元。

在项目根目录运行。

```bash
python scripts/experiments/run.py ex13 all --dataset cah_t_ext_2_500_21_21_11 --gpus 3 --tag v1 --dry-run
python scripts/experiments/run.py ex13 all --dataset cah_t_ext_2_500_21_21_11 --gpus 3 --tag v1
python scripts/experiments/run.py ex13 all --gpus 0 3 --tag seeds3 --seeds 20261030 20261031 20261101
```

`all` 包含两组，也可指定 `baseline` 或 `e1`。默认种子为 20261030。`--train-only` 仅训练。`--evaluate-only` 读取本实验相同参数的训练产物。`--epochs` 可设置两组共用的训练上限，短跑建议使用独立标签。`--dataset` 接受三维正式配置中已有的 v2 外推数据集，参数和规模取该数据集的评估配置。

`--gpus 3` 将任务依次派到 GPU 3。`--gpus 0 3` 或 `--gpus 0,3` 会按种子和变体动态派发，每张卡同一时间执行一组训练及评估。串行直跑仍可使用 `--device cuda:3`，它和 `--gpus` 互斥。队列默认把任务日志和 `queue_summary.json` 写入 `experiments/ex13/queue_logs/`，可通过 `--queue-log-root` 指定位置。`--queue-terminal-interval` 控制终端每隔多少轮打印进度，默认 500。某组失败后，队列继续运行余下各组，最后统一汇总。

训练日志与检查点位于 `experiments/ex13/<variant>/<dataset>/seed_<seed>/<tag>/`。评估写入 `experiments/ex13/eval/<dataset>/seed_<seed>/<tag>/<variant>/<grid>/<value>/`。跨变体和种子的汇总写入 `experiments/ex13/comparisons/<dataset>/<tag>/`。`comparison.csv` 汇总相对 Winslow 参考解的内部点 MSE、非法体单元数与占比、PDE 参考网格的非法体单元数、最差 Scaled Jacobian、最大边界误差、生成时间及训练时间。运行中的失败将汇总到 `failures.json`。
