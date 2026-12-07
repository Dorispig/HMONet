# 3D 九类外推正式实验：临时命令清单

在项目根目录运行，先生成数据集，再训练三个模型、补全训练对比图并进行五方法评估。默认不进行外部边界后处理。以下逐项示例保留三个默认模型，文件末尾提供含 ResMetaMesh 的四模型全数据集批量命令。

当前九类默认评估节点规模统一为 `41x41x11` 和 `81x81x11`；不填写 `--grids` 时读取 case 的 `grid_shapes`。固定 z 方向为11点适合横截面加密比较，不代表三方向同步加密的三维收敛研究。训练网格改变后，边界输入维度也改变，需生成新规模数据并重新训练，不能重命名旧 checkpoint。

补充核验：run_e在81×81×11下，1.52与1.55的端面及PDE体网格均通过本次局部合法性检查，翻转单元数均为0；41×41×11的已知凹单元仍如实保留。详见[规模和耗时报告](../../reports/validation/pde_caps_3d/grid_scale_review.md)。

九类三维边界的两个端面分别采用201×201节点二维Winslow求解，再以精确Coons边界加三次样条位移定义连续参数面。四侧面在原参数域使用TFI，保留原解析几何；不做参数重分布、不复用上下端面求值。体内仍求解三维PDE。run_e默认41×41×11，其余八类默认21×21×11。三维新数据集名称版本为2，内部几何修订号为3。旧参数面数据与旧模型不能仅改名后复用。

默认评估体网格和z_mid；仅截面追加`--no-volume-evaluation --middle-sections z_mid`，全部截面追加`--middle-sections all`。run_e示例采用当前默认41×41×11；该规模在深凹评估参数下有已知非法单元，详见下方说明。

## 先生成数据集

九类外推数据集使用四张 GPU 动态生成，一张 GPU 完整生成一个数据集，完成校验与保存后才领取下一个；已有完整数据集跳过：

```powershell
python scripts/data/generate_datasets.py --dimension 3 --families all --split ext --size 500 --version 2 --solver-backend cuda --gpus 0 1 2 3 --winslow-max-iter 1000 --winslow-tolerance 1e-6 --timing-samples 3 --output-root data/raw --queue-log-root outputs/gpu_queue/generation
```

CPU 生成仍可使用：

```powershell
python scripts/data/generate_datasets.py --dimension 3 --families all --split ext --size 500 --version 2 --solver-backend cpu --workers 4 --winslow-max-iter 1000 --winslow-tolerance 1e-6 --timing-samples 3 --output-root data/raw
```

GPU 进度写入 `outputs/gpu_queue/generation/3D/<数据集名称>/generation.log`：默认仅前三个样本记录耗时，之后每跨过 10% 记录总体进度，终端显示任务开始、完成、跳过及异常。单类生成、指定参数范围、内插和部分数据集批量命令见[三维生成命令](../../data/3D/generation_commands.md)。

## 训练与评估

下面命令按数据集训练和评估三个模型；训练的 `--gpus` 调度与上面的数据集生成队列相互独立。

```powershell
# cylindrical_domain_with_airfoil_hole (cah_t)
python scripts/train/train_evaluate.py --dimension 3 --dataset cah_t_ext_2_500_21_21_11 --models hmonet meshonet pimeshonet --grids 41x41x11 81x81x11 --values 0.06 0.38 --seed 20261030 --run-tag v1

# sidewall_deformed_block (swb_a)
python scripts/train/train_evaluate.py --dimension 3 --dataset swb_a_ext_2_500_21_21_11 --models hmonet meshonet pimeshonet --grids 41x41x11 81x81x11 --values 0.02 0.34 --seed 20261030 --run-tag v1

# rounded_u_notch_extrusion (run_e)
python scripts/train/train_evaluate.py --dimension 3 --dataset run_e_ext_2_500_41_41_11 --models hmonet meshonet pimeshonet --grids 41x41x11 81x81x11 --values 1.52 1.55 --seed 20261030 --run-tag v1

# tapered_elliptic_bore_block (teb_b)
python scripts/train/train_evaluate.py --dimension 3 --dataset teb_b_ext_2_500_21_21_11 --models hmonet meshonet pimeshonet --grids 41x41x11 81x81x11 --values 0.08 0.36 --seed 20261030 --run-tag v1

# bent_annular_duct (bad_a)
python scripts/train/train_evaluate.py --dimension 3 --dataset bad_a_ext_2_500_21_21_11 --models hmonet meshonet pimeshonet --grids 41x41x11 81x81x11 --values 20 90 --seed 20261030 --run-tag v1

# lobed_annular_duct (lad_a)
python scripts/train/train_evaluate.py --dimension 3 --dataset lad_a_ext_2_500_21_21_11 --models hmonet meshonet pimeshonet --grids 41x41x11 81x81x11 --values 0 0.2 --seed 20261030 --run-tag v1

# square_to_round_transition (srt_r)
python scripts/train/train_evaluate.py --dimension 3 --dataset srt_r_ext_2_500_21_21_11 --models hmonet meshonet pimeshonet --grids 41x41x11 81x81x11 --values 0.52 0.96 --seed 20261030 --run-tag v1

# variable_area_s_duct (sad_c)
python scripts/train/train_evaluate.py --dimension 3 --dataset sad_c_ext_2_500_21_21_11 --models hmonet meshonet pimeshonet --grids 41x41x11 81x81x11 --values 0.5 1.42 --seed 20261030 --run-tag v1

# twisted_blade_passage (tbp_a)
python scripts/train/train_evaluate.py --dimension 3 --dataset tbp_a_ext_2_500_21_21_11 --models hmonet meshonet pimeshonet --grids 41x41x11 81x81x11 --values 0 100 --seed 20261030 --run-tag v1

```

仅评估：在上述命令追加`--evaluate-only`；多GPU：追加`--gpus 0 1 2`。只训练：使用`python scripts/train/train_3d.py --dataset <数据集名称> --model hmonet,meshonet,pimeshonet --seed 20261030`。`--check-only`仅核验配置，不是仅训练。全部三个模型训练完或跳过后会检查并补充训练对比图。

质量图片默认不生成；`--quality-plots all`生成完整质量图，也可指定指标。普通网格图及精确边界叠加图默认同时生成；`--no-exact-boundary-overlay`关闭叠加图。其余选项见本目录train_cli.md、evaluate_cli.md和train_evaluate_cli.md。

新训练记录会保存参数面方案及几何修订号；同名旧参数面模型不会自动复用，新参数面需要重新训练。旧模型文件保留。

run_e默认规模按要求改为41×41×11。实测槽深0.55、1.50的端面及体网格通过；评估参数1.52、1.55的PDE体网格分别存在16、20个翻转单元，1.55的两个端面各有2个内凹四边形。数据集生成会拦截非法端面；评估会正常记录网格质量，不能把求解收敛或评估结束当作网格合法。61×21×11的通过记录保留在核验报告中。

三维数据生成默认使用CPU，也可通过 `--solver-backend cuda --gpus 0 1` 启用数据集级多GPU生成；完整参数和示例见[三维生成说明](../../data/3D/generation_commands.md)。训练GPU参数与数据生成GPU参数分别设置。

三维 GPU 数据生成采用可选 cuDSS float64 稀疏直接求解，与 CPU 共用矩阵组装和外层迭代。cuDSS 已纳入总依赖，统一安装 `python -m pip install -r requirements.txt`；CPU 仍为默认，运行时不调用 cuDSS。完整 CPU/多 GPU 命令见 [生成命令](../../data/3D/generation_commands.md)。原 `--linear-tolerance`、`--linear-max-iter` 已移除。

GPU 以完整数据集分配任务；详细进度按前几个样本耗时和每 10% 完成度写入 `outputs/gpu_queue/generation/3D/<数据集名称>/generation.log`。可用 `--queue-log-root` 修改日志根目录，终端仅显示任务概况和错误。

## 四 GPU 批量训练并评估九个 ResMetaMesh 数据集

在 Linux 服务器的项目根目录运行。每张 GPU 处理完一个数据集的 ResMetaMesh 训练、单方法评估和六方法对比后，再从共享队列领取下一个数据集。网格和参数读取三维评估配置。匹配的 ResMetaMesh 训练可复用，使用其最终检查点。

```bash
python scripts/train/run_formal_batch.py --dimension 3 --resmetamesh-only --seed 20261030 --run-tag v1 --gpus 0 1 2 3
```

联合评估使用 `--analysis-only`，需要同一参数、网格规模及评估设置下的 TFI、PDE-Winslow、MeshONet、PI-MeshONet、HMONet 的已有网格和生成元数据，以及三个模型匹配的 `best.pt`。缺失或不匹配的工况会记录失败。可附加 `--dry-run` 查看任务计划。

每个数据集的日志位于 `outputs/gpu_queue/formal/3D/resmetamesh/seed_20261030/v1/<数据集>/run.log`，完成状态汇总在同一批次的 `queue_summary.json`。全部任务尝试结束后，只要有失败项，整条命令就返回非零退出码。联合评估结果保存在 `outputs/results/3D` 的对应工况目录。

## 一次性训练并评估全部九个数据集

数据集生成后从项目根目录运行。该命令按 `evaluate.yaml` 的 `evaluation.default_cases` 读取九个外推数据集，并使用各自配置的网格规模和评估参数。每个数据集运行 HMONet、MeshONet、PI-MeshONet、ResMetaMesh，再与 TFI、PDE-Winslow 生成六方法对比。

```bash
python scripts/train/run_formal_batch.py --dimension 3
```

可追加 `--gpus 0 1 2 3`，每张卡完成一个数据集的全部训练和评估后领取下一项。单卡可指定 `--device cuda:0`。默认种子为 `20261030`，run-tag 为 `v1`。失败的数据集会记录并跳过，全部任务结束后汇总。加 `--dry-run` 可查看命令和调度计划。匹配配置的已完成训练会复用。

## 四 GPU 续评九个三维 ResMetaMesh 数据集

在服务器的项目根目录运行。每张卡处理完一个数据集后领取下一个。

```bash
python scripts/train/run_formal_batch.py --dimension 3 --resmetamesh-only --evaluate-only --seed 20261030 --run-tag v1 --gpus 0 1 2 3
```

续评优先用已保存网格记录的 SHA-256 定位原来的 `final.pt`。没有可核验的网格记录时，只有一个候选才会自动使用。先核验已保存的 ResMetaMesh 网格，再适配和评估缺失、无法复用或已记录失败的工况。其他五种方法从现有网格读取，成功工况生成或复用六方法对比。结果仍写入 `outputs/results/3D`。每个数据集的日志和批次汇总位于 `outputs/gpu_queue/formal/3D/resmetamesh/seed_20261030/v1/resume/`。所有任务处理完后汇总失败，存在失败时返回非零退出码。可附加 `--dry-run` 仅查看任务计划。

续评的 `--seed` 和 `--run-tag` 只区分日志。若同一数据集有多个候选且无从确认原权重，可追加 `--resmetamesh-checkpoints checkpoints.json`。JSON 的键为数据集名称，值为现有 `final.pt` 的绝对路径或相对仓库根目录的路径。可以只指定有歧义的数据集。指定的权重若与已有网格记录不一致，该数据集会报错并保留已有结果。

```json
{
  "cah_t_ext_2_500_21_21_11": "outputs/checkpoints/3D/cah_t_ext_2_500_21_21_11/ResMetaMesh/<实际训练时间目录>/final.pt"
}
```

### 启动前预检续评工况

```bash
python scripts/train/run_formal_batch.py --dimension 3 --resmetamesh-only --evaluate-only --seed 20261030 --run-tag v1 --gpus 0 1 2 3 --dry-run
```

预检逐数据集打印实际选择的 `final.pt`、选择依据以及每个参数和规模的处理计划。存在歧义、缺失检查点或不兼容的受保护结果时，先继续检查其他数据集，再返回非零。预检核对已保存网格文件和输入签名，不运行训练、适配或评估分析，也不写评估结果。核验有归档的三维工况时可能会在 CPU 上构造边界端面。正式评估还需要核验五个对比方法的归档。

## 单独评估 bad_a 并生成六方法对比

以下命令在服务器项目根目录运行，使用 GPU 0，对 20° 和 90° 各评估 41×41×11、81×81×11。按需运行 Raw、Direct 或 IDW。后处理参数仅作用于 MeshONet 和 PI-MeshONet。各方式的联合对比保存在各工况的 `comparisons/` 下。

```bash
# Raw
python scripts/train/train_evaluate.py --dimension 3 --dataset bad_a_ext_2_500_21_21_11 --models formal-four --evaluate-only --evaluate-methods tfi,pde,meshonet,pimeshonet,hmonet,resmetamesh --grids 41x41x11 81x81x11 --values 20 90 --seed 20261030 --run-tag v1 --device cuda:0 --evaluate-args="--meshonet-boundary-projection none --pimeshonet-boundary-projection none"

# Direct
python scripts/train/train_evaluate.py --dimension 3 --dataset bad_a_ext_2_500_21_21_11 --models formal-four --evaluate-only --evaluate-methods tfi,pde,meshonet,pimeshonet,hmonet,resmetamesh --grids 41x41x11 81x81x11 --values 20 90 --seed 20261030 --run-tag v1 --device cuda:0 --evaluate-args="--meshonet-boundary-projection direct --pimeshonet-boundary-projection direct"

# IDW
python scripts/train/train_evaluate.py --dimension 3 --dataset bad_a_ext_2_500_21_21_11 --models formal-four --evaluate-only --evaluate-methods tfi,pde,meshonet,pimeshonet,hmonet,resmetamesh --grids 41x41x11 81x81x11 --values 20 90 --seed 20261030 --run-tag v1 --device cuda:0 --evaluate-args="--meshonet-boundary-projection idw --pimeshonet-boundary-projection idw"
```

单卡 `--evaluate-only` 复用已有检查点。ResMetaMesh 默认使用 `final.pt`，其余模型使用 `best.pt`。若存在多个兼容检查点，当前入口按检查点父目录名、文件修改时间选择最新候选。这里的 `--seed` 和 `--run-tag` 不用于筛选检查点。


## HMONet 多配置正式实验

`v1` 使用完整系数，`v2` 使用仅几何系数，映射在本维度的 `train.yaml` 中配置。新标签可用 `--projection-coefficient-mode full|geometry_only|location_only` 指定训练架构。已完成且训练配置匹配的同标签权重直接复用。每套需要保留的配置或随机种子使用独立标签，同一标签、工况和方法组合的评估对应同一个输出位置。

默认九个数据集只训练或复用 HMONet，并生成六方法联合对比：

```bash
python scripts/train/run_formal_batch.py --dimension 3 --hmonet-only --run-tag v2 --seed 20261030 --gpus 0 1 2 3
```

仅补某一个数据集的评估：

```bash
python scripts/train/run_formal_batch.py --dimension 3 --hmonet-only --run-tag v2 --seed 20261030 --gpus 0 1 2 3 --evaluate-only --dataset cah_t_ext_2_500_21_21_11
```

对照方法沿用工况目录下的 `TFI`、`PDE` 和模型目录。HMONet 单方法网格写入该工况的 `HMONet/<run-tag>/`，联合对比写入 `comparisons/<run-tag>/`，工况摘要写入 `<run-tag>/results.json`。六方法对比复用匹配的单方法网格与质量，已有工况缺少指定边界后处理结果时，应先给对应方法单独补评。批量命令使用配置中的默认规模和参数，`--dataset` 可重复传入，`--dry-run` 可预览任务。
