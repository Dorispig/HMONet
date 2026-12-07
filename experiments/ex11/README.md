# ex11 投影系数消融（二维与三维）

| 组别 | CCAP 系数 |
| --- | --- |
| `baseline` | 几何因子乘以位置因子 |
| `e1` | 仅几何因子，位置因子固定为 1 |
| `e2` | 仅位置因子，几何因子固定为 1 |

两种维度均保留原来的 CCAP 公式、坐标解码器和各维度正式训练协议。省略的系数头仍保留在模型中，其输出不参与前向计算。三维评估固定使用该组训练得到的 `best.pt`，按正式评估配置输出体网格和 `z_mid` 截面质量，以及同工况下相对 Winslow PDE 的内部坐标 MSE。二维、三维均单独保存产物。

## 补齐九个正式数据集的仅几何因子结果

在项目根目录运行。命令只选中 `e1`。默认使用各数据集的正式外推参数。二维默认评估 101×101、201×201、401×401 个节点。

```bash
python scripts/experiments/run.py ex11 e1 --dimension 2 --all-datasets --grids 101 201 401 --seed 20261030 --tag v1 --device cuda:0 --standalone --continue-on-error
python scripts/experiments/run.py ex11 e1 --dimension 3 --all-datasets --seed 20261030 --tag v1 --gpus 0 1 2 3 --continue-on-error
```

二维可将 `--device cuda:0` 换成 `--gpus 0 1 2 3 --parallel-datasets`。二维的 `--standalone` 允许在没有同数据集完整模型基线的情况下训练和评估所选变体。二维 `v1` 已有匹配的检查点和评估会直接复用。三维默认评估 41×41×11 和 81×81×11 个节点，训练复用同标签下通过协议校验的检查点。

## e1 评估怎样复用正式参考网格

上述两个维度的 e1 命令会先只读检查 `outputs/results` 下同数据集、参数和网格规模的正式参考网格。Winslow 网格必须符合当前边界和求解设置。符合时直接用于内部 MSE 及对比，已有匹配的参考质量数据也会读取。e1 的必需 PDE/TFI 参考网格缺失或不兼容时记录该工况失败，避免重新求解传统方法。评估日志的 `reuse formal reference PDE_Winslow` 及新结果 `results.json` 的 `timings.PDE_Winslow.reference_mesh_source` 记录复用情况。

二维旧版 ex11 的部分评估只保留了图和摘要。缺少网格文件时，现有权重用于补评估。新 e1 保留完整的单方法数据和评估汇总，并自动生成：
 
- 每个数据集 e1 运行目录的 `comparison/`，含正式协议下 MeshONet、PI-MeshONet 和 HMONet e1 的 MSE 曲线、训练耗时和 CSV。其它模型的训练记录从正式归档读取。
- 每个 e1 评估工况的 `comparisons/CCAP/H_raw__M_raw/TFI_PDE_M_PI_H_RM/`，含联合网格、质量表、误差、耗时和比较图。MeshONet 和 PI-MeshONet 使用正式归档的 raw 结果。若某个归档方法失败或结果缺失，联合 `evaluation_result.json` 标记 `incomplete`，并记录缺项或原适配失败信息。
 
已有完整 e1 工况直接跳过模型评估，若仅缺联合图表，直接读取已有文件补图表。所有新产物写入 ex11。

## 选择数据集和执行方式

用多个 `--dataset` 指定数据集及提交顺序，用 `--all-datasets` 选择对应维度正式评估配置中的九个默认数据集。串行执行按提交顺序逐个完成。二维现有的多卡默认模式逐数据集完成，追加 `--parallel-datasets` 后空闲卡可领取队列中的下一个数据集任务。三维多卡直接跨数据集派发。每个任务对应一个数据集、变体和种子，绑定一张卡直到任务结束。各数据集的完成顺序由实际用时决定。

```bash
python scripts/experiments/run.py ex11 e1 --dimension 2 --dataset air_t_ext_1_500_41_41 --dataset run_ext_1_500_41_41 --tag v1 --device cuda:0 --standalone --dry-run
python scripts/experiments/run.py ex11 baseline all --dimension 3 --dataset cah_t_ext_2_500_21_21_11 --dataset run_e_ext_2_500_41_41_11 --tag v1 --gpus 0 1 --dry-run
```

`--dimension` 省略时为 2，兼容原命令。`all` 选择 e1 和 e2，另加 `baseline` 才包含完整模型。`--train-only` 只训练，`--evaluate-only` 只评估已有检查点。三维 `--grids` 用 `41x41x11 81x81x11` 形式覆盖规模，`--values` 仅用于单个数据集。`--dry-run` 预览任务。`--continue-on-error` 在某个任务失败后继续提交其余任务。三维已存在但不完整或协议不匹配的训练目录受到保护，可用不同标签重跑对应任务。三维 `--force` 只强制重做质量分析。

## 保存位置与旧结果迁移

- 训练和检查点保存到 `experiments/ex11/<2D|3D>/<baseline|e1_geometry_only|e2_location_only>/<dataset>/seed_<seed>/<tag>/`。
- 评估保存到 `experiments/ex11/<2D|3D>/eval/<dataset>/seed_<seed>/<tag>/<baseline|e1|e2>/<grid>/<value>/`。
- 三维比较 CSV 与失败报告保存到 `experiments/ex11/3D/comparisons/<dataset>/<tag>/`。并行日志保存到对应维度的 `queue_logs/`。

已有旧布局的机器在更新代码后执行一次迁移。先用 `--dry-run` 预览，移除该选项后执行迁移。脚本保留检查点和评估文件，修正元数据引用，同名文件内容冲突时停止。

```bash
python scripts/experiments/migrate_ex11_2d.py --dry-run
python scripts/experiments/migrate_ex11_2d.py
```
