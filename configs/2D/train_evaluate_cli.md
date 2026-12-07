# 二维正式训练—评估命令行

本页描述单数据集联合入口和参数覆盖。九个默认数据集批量运行见[逐数据集命令](formal_external_commands.md)，其中的网格与参数以本目录的 `evaluate.yaml` 为准。


统一入口为 `scripts/train/train_evaluate.py`。它将训练、checkpoint 固定和评估组合为一个完整任务，推荐用于正式实验。

## 基本规则

| 参数 | 二维含义 |
|---|---|
| `--dataset` | 直接写数据集名称，如 `air_t_ext_1_500_41_41`；也兼容相对路径和绝对路径。 |
| `--models` | 空格分隔模型名，如 `hmonet meshonet pimeshonet`。 |
| `--grids` | 评估边长列表。`101 201 401` 自动展开为 `101×101`、`201×201`、`401×401`。 |
| `--values` | 空格分隔的物理参数值，如 `0.62 0.65`。 |
| `--run-tag` | HMONet 正式检查点和评估目录的标签，默认 `v1`（完整系数），`v2` 为仅几何系数。 |

模型为 `hmonet`、`meshonet`、`pimeshonet`、`qghmonet`。别名 `both` 为 HMONet + MeshONet，`pi` 为 PI-MeshONet，`all` 为全部四个模型。

## 九类规范外推流程

九类二维外推训练集及其默认测试参数为：

| 数据集 | 测试参数 |
| --- | --- |
| `air_t_ext_1_500_41_41` | `0.62 0.65` |
| `esa_ext_1_500_41_41` | `0.72 0.75` |
| `rse_ext_1_500_41_41` | `0.42 0.46 0.50 0.55 0.60` |
| `run_ext_1_500_41_41` | `1.52 1.55` |
| `scc_ext_1_500_41_41` | `0.42 0.45 0.47` |
| `vsc_ext_1_500_41_41` | `0.85 0.90 0.95` |
| `tri_p_ext_1_500_41_41` | `0.42 0.48` |
| `gsp_a_ext_1_500_41_41` | `0.19 0.20` |
| `fca_a_ext_1_500_41_41` | `125 130` |

从无数据开始的 18 条完整生成命令统一维护在 [data/2D/generation_commands.md](../../data/2D/generation_commands.md)；本文件仅说明二维正式入口的通用参数与运行规则。

九类外推集可直接复制执行的正式训练—评估命令另见 [formal_external_commands.md](formal_external_commands.md)。

## 一键运行正式对比

~~~powershell
python scripts/train/train_evaluate.py --dimension 2 --dataset air_t_ext_1_500_41_41 --models hmonet meshonet pimeshonet --grids 101 201 401 --values 0.62 0.65 --seed 20261030 --run-tag v1
~~~

## 仅运行一个模型或预检查

~~~powershell
# HMONet
python scripts/train/train_evaluate.py --dimension 2 --dataset air_t_ext_1_500_41_41 --models hmonet --grids 101 201 401 --values 0.62 0.65 --seed 20261030 --run-tag v1

# 仅检查数据、网格和评估 case
python scripts/train/train_evaluate.py --dimension 2 --dataset air_t_ext_1_500_41_41 --models hmonet meshonet pimeshonet --grids 101 201 401 --values 0.62 0.65 --seed 20261030 --run-tag v1 --check-only
~~~

## 仅评估已有 checkpoint

`--evaluate-only` 不训练模型，而是自动定位所选数据集、模型和硬约束方式对应的既有 checkpoint，并固定使用对应检查点。ResMetaMesh 默认读取 `final.pt`，其余模型默认读取 `best.pt`。显式指定 `--checkpoint best` 或 `--checkpoint final` 可覆盖所选模型的默认规则。该模式会保留完整网格与质量产物，便于之后直接复用。

若完整网格或匹配缓存已经存在，只想补充图片或重新整理分析结果，可在 `--evaluate-only` 后直接添加 `--analysis-only`。该模式不会重新推理网络或求解 PDE，且不能与 `--force` 同时使用。

~~~powershell
# 重新评估三个既有正式模型及 TFI/PDE；不重新训练
python scripts/train/train_evaluate.py --dimension 2 --dataset air_t_ext_1_500_41_41 --models hmonet meshonet pimeshonet --evaluate-only --grids 101 201 401 --values 0.62 0.65 --seed 20261030 --run-tag v1

# 使用既有 final.pt，而不是 best.pt
python scripts/train/train_evaluate.py --dimension 2 --dataset air_t_ext_1_500_41_41 --models hmonet meshonet pimeshonet --evaluate-only --checkpoint final --grids 101 201 401 --values 0.62 0.65 --seed 20261030 --run-tag v1
~~~

若不存在所需模型的兼容 checkpoint，命令会明确报错，不会静默改用其他模型或 checkpoint。评估可使用单卡 `--device cuda:0`，也可附加 `--gpus 0 1 2`：后者会将各模型的既有 checkpoint 分配到不同 GPU 生成网格与单方法质量结果，全部完成后仅执行一次联合对比汇总，不会重新训练。

```powershell
python scripts/train/train_evaluate.py --dimension 2 --dataset air_t_ext_1_500_41_41 --models hmonet meshonet pimeshonet --evaluate-only --grids 101 201 401 --values 0.62 0.65 --seed 20261030 --run-tag v1 --gpus 0 1 2
```

## 常用覆盖

| 需求 | 追加参数 |
|---|---|
| 修改最大轮数 | `--epochs 50000` |
| 修改批大小 | `--batch-size 32` |
| 修改初始学习率 | `--lr 0.0004` |
| 指定设备 | `--device cuda:0` |
| 改用最终模型评估 | `--checkpoint final` |
| 强制重新评估 | `--force` |
| 强制重新训练 | `--force-train` |
| 生成指定质量图 | `--quality-plots scaled_jacobian max_angle` |
| 生成全部质量图 | `--quality-plots all` |
| 精确边界叠加图 | 默认开启；`--no-exact-boundary-overlay` 关闭。开启时普通图仍保留，并额外生成 `mesh_comparison_with_exact_boundary.png`。 |
| 仅补分析图片 | `--evaluate-only --analysis-only`；要求已有匹配的 `mesh.npy` 或生成缓存，不要添加 `--force`。 |

默认保存网格图和数值汇总，不生成逐质量指标图。旧式 `--grid-shapes 101x101,201x201` 和逗号参数值仍兼容。

## 训练阶段自动对比

当同一数据集的 HMONet、MeshONet 与 PI-MeshONet 都具有完整训练记录时，训练结束后会在 `outputs/training/2D/<dataset>/comparison/` 自动生成：`mse_comparison.png`、相对 MSE 收敛图、训练时长/轮次图及 CSV/JSON 汇总。训练记录未变且这些文件齐全时会直接复用；若图或汇总缺失，下一次非强制训练命令会补齐，不会因补图重训已完成模型。

## 多 GPU 队列

~~~bash
python scripts/train/train_evaluate.py \
  --dimension 2 \
  --dataset-mode both \
  --models hmonet meshonet pimeshonet \
  --grids 101 201 401 \
  --seed 20261030 \
  --run-tag v1 \
  --gpus 0 1 2 3
~~~

队列按“数据集 × 模型”分配任务。比如一个数据集同时选择 HMONet、MeshONet、PI-MeshONet，会形成三个独立的“训练 → 单模型评估”任务，可同时占用三张 GPU；每个任务训练后立即保存自身以及 TFI、PDE 的完整网格、质量和计时结果。全部模型任务结束后，这些生成缓存会被汇入标准 `outputs/results/2D/`；联合阶段直接读取已保存网格，只计算跨方法质量汇总和对比图，不会重复网络推理、TFI 或 PDE 求解。除非显式传入 `--force-regenerate` 或 `--force`。

## 正式流程与输出

1. 解析短数据集名并检查二维评估 case；
2. 加载 YAML 和命令行覆盖项；
3. 训练所选模型并保存 best/final checkpoint；
4. 将本次 best checkpoint 显式交给评估器；
5. 遍历全部 `--grids × --values` 组合，输出 TFI、PDE 和模型的质量、边界误差、推理时间及网格图。

~~~text
outputs/
├── training/2D/
├── checkpoints/2D/
├── tensorboard/2D/
├── results/2D/
└── gpu_queue/formal/        # 仅多 GPU 队列
~~~

只重新评估已有模型时，使用 [二维评估命令](evaluate_cli.md)。只训练时，使用 [二维训练命令](train_cli.md)。

### 可选加入 ResMetaMesh

正式联合入口默认使用 HMONet、MeshONet、PI-MeshONet。`--models formal-four` 等价于 `--models hmonet meshonet pimeshonet resmetamesh`。联合评估还会包含 TFI 和 PDE-Winslow。只跑 ResMetaMesh 时用 `--models resmetamesh`，仅训练可用 `python scripts/train/train_2d.py --dataset air_t_ext_1_500_41_41 --model resmetamesh`，或加 `--evaluate-only` 使用已有检查点。训练曲线的联合汇总仅比较原来的三个模型。

```powershell
python scripts/train/train_evaluate.py --dimension 2 --dataset air_t_ext_1_500_41_41 --models formal-four --grids 101 201 401 --values 0.62 0.65 --seed 20261030 --run-tag v1
```

ResMetaMesh 直接使用现有参数边界。训练用 Adam 学习主干和逐几何潜码，评估冻结主干并为每个新几何用 L-BFGS 适配潜码和最后一层 LoRA。同一次评估在不同输出分辨率间共用适配结果。适配的固定逻辑点阵与输出网格尺寸独立。它的总生成时间包括适配用初始网格、潜码与 LoRA 优化，以及输出网格构造与前向。配置位于 `train.yaml` 的 `model.resmetamesh` 和 `resmetamesh_training`。预训练与其他正式模型共用 `training.batch_size`，默认每批 64 个几何，可用 `--batch-size` 覆盖。每轮打乱训练集，每批执行一次 Adam 更新，保留最后一个小批。沿用论文 Algorithm 1 的 5000 次 Adam 更新预算及恒定学习率 0.0001。在 500 条数据上，默认每轮 8 批，共训练 625 轮。`--epochs` 可额外限制训练轮数。固定网格 MSE 用于监测，预训练不按 MSE 或损失平台提前停止。训练和适配均使用未归一化、零源项逆形式 PDE 残差，并保留潜码 L2 正则。TFI 基础网格使用域内中心差分，步长取 `hmonet_training.pde_fd_step`，默认各轴 0.01。网络修正项的一阶、二阶及混合坐标导数使用自动微分，与原论文的求导分工一致。论文对比使用完成预训练预算后的 `final.pt`。逐几何适配次数由 `adaptation_steps` 单独控制。

默认主干使用 3 个宽度为 50 的 Tanh 隐藏层和 1 个输出层，参考原论文 Table 3 的偏置参数量反推。按论文 Table C.1，二维逻辑网格为 60×60，使用末层秩 4 的 LoRA 和 8 维新潜码，以 L-BFGS 适配 150 步。潜码 L2 权重为 1e-4，每个新几何共优化 216 个参数。

### 全数据集批量入口与 ResMetaMesh 精度

`python scripts/train/run_formal_batch.py --dimension 2` 一次处理各自配置的九个默认外推数据集。追加 `--gpus 0 1 2 3` 按完整数据集动态调度。详见[临时命令](formal_external_commands.md#一次性训练并评估全部九个数据集)。

当前 ResMetaMesh 的 TFI 基底、差分、网络修正、损失、适配和网格输出均采用 float32，网络修正项的坐标导数使用自动微分。传统 TFI 与 PDE-Winslow 参考计算独立。默认逐几何 L-BFGS 适配 150 步，LoRA rank 为 4，学习率 1，无线搜索。旧预训练 checkpoint 可用于仅评估，报告时应注明预训练版本与适配精度。


## HMONet 多配置正式实验

`v1` 使用完整系数，`v2` 使用仅几何系数，映射在本维度的 `train.yaml` 中配置。新标签可用 `--projection-coefficient-mode full|geometry_only|location_only` 指定训练架构。已完成且训练配置匹配的同标签权重直接复用。每套需要保留的配置或随机种子使用独立标签，同一标签、工况和方法组合的评估对应同一个输出位置。

默认九个数据集只训练或复用 HMONet，并生成六方法联合对比：

```bash
python scripts/train/run_formal_batch.py --dimension 2 --hmonet-only --run-tag v2 --seed 20261030 --device cuda:0
```

仅补某一个数据集的评估：

```bash
python scripts/train/run_formal_batch.py --dimension 2 --hmonet-only --run-tag v2 --seed 20261030 --device cuda:0 --evaluate-only --dataset air_t_ext_1_500_41_41
```

对照方法沿用工况目录下的 `TFI`、`PDE` 和模型目录。HMONet 单方法网格与质量写入该工况的 `HMONet/<run-tag>/`，联合对比写入该工况的 `comparisons/<run-tag>/`，工况摘要写入 `<run-tag>/results.json`。六方法对比复用匹配的单方法网格与质量，已有工况缺少指定边界后处理结果时，应先给对应方法单独补评。批量命令使用配置中的默认规模和参数，`--dataset` 可重复传入，`--dry-run` 可预览任务。
