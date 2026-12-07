# 正式 HMONet 配置与输出

二维、三维使用相同的标签规则。两份训练 YAML 的 `hmonet_run_profiles` 将 `v1` 对应到完整系数，将 `v2` 对应到仅几何系数。其他标签使用训练 YAML 的模型配置，也可以用 `--projection-coefficient-mode` 选择架构。建议为每套需要单独保留的有效配置、检查点选择或随机种子分配一个标签。

| 产物 | 标签位置 |
| --- | --- |
| 训练日志 | `outputs/training/<维度>/<数据集>/hmonet/<映射>/<run-tag>/<运行时间>/` |
| 检查点 | `outputs/checkpoints/<维度>/<数据集>/HMONet/<映射>/<run-tag>/<运行时间>/{best,final}.pt` |
| 训练对比 | `outputs/training/<维度>/<数据集>/comparison/<run-tag>/` |
| TensorBoard | `outputs/tensorboard/<维度>/<数据集>/hmonet/<映射>/<run-tag>/<运行时间>/` |
| 有效训练配置 | `configs/<维度>/<数据集>/HMONet/<映射>/<run-tag>/<运行时间>/train.yaml` |
| HMONet 网格与质量 | `outputs/results/<维度>/<数据集>/<节点规模>/<参数>/HMONet/<run-tag>/<映射>/raw/` |
| 方法对比 | `outputs/results/<维度>/<数据集>/<节点规模>/<参数>/comparisons/<run-tag>/<映射>/<后处理组合>/<方法组合>/` |
| 逐工况汇总 | `outputs/results/<维度>/<数据集>/<节点规模>/<参数>/<run-tag>/results.json` |
| 共用评估 | `outputs/results/<维度>/<数据集>/<节点规模>/<参数>/{TFI,PDE,MeshONet,PI-MeshONet,ResMetaMesh}/` |

## 将已有结果迁移到服务器的新结构

上传当前代码、配置和本文档后，在**服务器上的项目根目录**运行：

```bash
python scripts/train/migrate_hmonet_runs.py --dimension 3
```

本地二维与三维同时迁移可省略 `--dimension 3`。该命令也支持把此前的 `<参数>/<run-tag>/HMONet/` 移到 `<参数>/HMONet/<run-tag>/`，也会把 `<参数>/<run-tag>/comparisons/` 移到 `<参数>/comparisons/<run-tag>/`。工况摘要继续使用 `<参数>/<run-tag>/results.json`，并更新其中的对比路径。迁移脚本将无标签的 HMONet 网格、联合对比、生成缓存、检查点、训练日志和 TensorBoard 归到 `v1`，逐文件核验后清理重复副本。存在内容差异的历史文件保存在 `v1/history`。传统方法及其他模型的单方法目录和工况级共用摘要保留在参数目录。训练和 TensorBoard 时间采用 `YYYYMMDDHHMM`，同分钟出现多次训练时附加 `-02` 等序号。

上传代码本身不会移动服务器上的 `outputs`，也不会同步本地已生成的 `v2` 权重与评估。代码迁移后，`--evaluate-only --run-tag v1` 只使用 `v1` 的 HMONet 检查点。二维 ex11 e1 本地归档可另外用 `--import-ex11-e1 --seed 20261030` 导入，再用 `--hmonet-only --evaluate-only --run-tag v2` 补齐评估。

同一工况下，Raw、Direct、IDW 的联合对比通过后处理组合继续区分。只运行 HMONet 时，匹配的对照网格、质量和计时均从共用目录读取。若共用网格存在但指定的后处理或检查点不匹配，先单独对对应模型补做该评估。

正式配置采用 `v2` 时，可按 [geom_v1 消融补跑顺序](../experiments/geom_v1_commands.md) 更新论文所需的对照。

## 从已评估结果绘制柱状图

在已保存对照方法的 Raw、Direct、IDW 结果后，可以为指定标签生成二维六方法质量和耗时对比。柱状图保存在相应标签的 `summary_comparisons/six_methods`。

```bash
python scripts/evaluate/generate_dataset_comparison_figures.py --dimension 2 --dataset air_t_ext_1_500_41_41 --run-tag v2 --include-resmetamesh
```

如果某个已归档的对照方法适配失败，标签目录中的联合结果会记录缺项。现有三维 SAD 在参数 `0.5` 的两个规模保留已有 ResMetaMesh 适配失败记录。
