# HMONet

HMONet 是面向二维和三维结构化网格生成的研究项目。正式对比使用 HMONet、MeshONet、PI-MeshONet、ResMetaMesh，以及 TFI 和 Winslow PDE。QG-HMONet 的变体实验见 [ex3](experiments/ex3/README.md)。

## 安装环境

在仓库根目录运行。GPU 环境使用与驱动兼容的 PyTorch，三维 GPU 数据生成的配置见[环境说明](docs/environment.md)。

```bash
conda create -n HMONet python=3.10
conda activate HMONet
python -m pip install -r requirements.txt
```

## 从零复现：九类外推数据集与正式实验

### 1. 生成训练数据

每条命令生成相应维度的九类外推数据集，每类 500 条。二维数据为版本 1，三维为版本 2。结果分别写入 `data/raw/2D` 和 `data/raw/3D`；已存在的目标默认跳过。自定义参数区间、边界采样点、内插数据和三维 GPU 求解器示例见[二维生成命令](data/2D/generation_commands.md)和[三维生成命令](data/3D/generation_commands.md)。

```bash
python scripts/data/generate_datasets.py --dimension 2 --families all --split ext --size 500 --version 1 --workers 4
python scripts/data/generate_datasets.py --dimension 3 --families all --split ext --size 500 --version 2 --solver-backend cpu --workers 4
```

### 2. 训练并生成正式对比

批量入口从对应维度的 `evaluate.yaml` 读取九个数据集、网格节点数和评估参数，训练四个网络并生成六方法对比。指定 `--gpus` 时每张卡完成一个数据集后领取下一项；单卡可使用 `--device cuda:0`。

```bash
python scripts/train/run_formal_batch.py --dimension 2 --seed 20261030 --run-tag v1
python scripts/train/run_formal_batch.py --dimension 3 --seed 20261030 --run-tag v1 --gpus 0 1 2 3
```

先复现一个数据集时，用以下单数据集命令。这里示例选择三个常用网络，与 TFI、PDE 做五方法对比；四网络对比可使用 `--models formal-four`。命令中的网格规模指节点数。

```bash
python scripts/train/train_evaluate.py --dimension 2 --dataset air_t_ext_1_500_41_41 --models hmonet meshonet pimeshonet --grids 101 201 401 --values 0.62 0.65 --seed 20261030 --run-tag v1
python scripts/train/train_evaluate.py --dimension 3 --dataset cah_t_ext_2_500_21_21_11 --models hmonet meshonet pimeshonet --grids 41x41x11 81x81x11 --values 0.06 0.38 --seed 20261030 --run-tag v1
```

### 3. 单独训练、重新评估和续评

```bash
# 仅训练二维 HMONet
python scripts/train/train_2d.py --dataset air_t_ext_1_500_41_41 --model hmonet --seed 20261030

# 使用三个已训练模型与传统方法重新评估
python scripts/train/train_evaluate.py --dimension 3 --dataset cah_t_ext_2_500_21_21_11 --models hmonet meshonet pimeshonet --evaluate-only --grids 41x41x11 81x81x11 --values 0.06 0.38 --device cuda:0

# 预检九个三维 ResMetaMesh 数据集，核对检查点与逐工况复用计划
python scripts/train/run_formal_batch.py --dimension 3 --resmetamesh-only --evaluate-only --seed 20261030 --run-tag v1 --gpus 0 1 2 3 --dry-run
```

预检通过后，删除最后一条命令的 `--dry-run` 执行续评。检查点有歧义时，参考[三维续评说明](configs/3D/formal_external_commands.md#四-gpu-续评九个三维-resmetamesh-数据集)。单数据集 `train_evaluate.py --gpus` 按模型并行，批量 `run_formal_batch.py --gpus` 按数据集并行。只用保存的匹配网格补分析或对比，使用 `--evaluate-only --analysis-only`。三维体网格及截面的质量开关和边界后处理选项见下表。

训练记录、检查点、评估结果分别位于 `outputs/training`、`outputs/checkpoints` 和 `outputs/results`；队列日志位于 `outputs/gpu_queue`。归档论文结果时一并保留代码版本、有效配置、检查点和评估参数，详见[复现记录规范](docs/reproducibility.md)。

正式 HMONet 可用 `--run-tag v1` 保留完整架构，或用 `--run-tag v2` 运行仅几何系数。只跑该模型时给批量入口加 `--hmonet-only`。HMONet 单方法结果按工况归档到 `HMONet/<run-tag>/`，联合对比写入 `comparisons/<run-tag>/`，工况摘要写入 `<run-tag>/results.json`。其他方法共用单方法归档。已有旧版输出可在存放结果的机器上运行 `python scripts/train/migrate_hmonet_runs.py` 归档到 v1 并清理已核验的重复副本。仅上传代码不会迁移服务器已有产物。详见[正式实验归档](docs/formal_hmonet_runs.md)。


## 按任务找命令

| 任务 | 二维 | 三维 |
| --- | --- | --- |
| 数据集生成、参数区间与样本规模 | [生成命令](data/2D/generation_commands.md) | [生成命令](data/3D/generation_commands.md) |
| 正式训练与评估入口、模型选择和多卡规则 | [联合入口](configs/2D/train_evaluate_cli.md) | [联合入口](configs/3D/train_evaluate_cli.md) |
| 仅训练、权重选择与补训练对比图 | [训练命令](configs/2D/train_cli.md) | [训练命令](configs/3D/train_cli.md) |
| 仅评估、质量指标、绘图和输出结构 | [评估命令](configs/2D/evaluate_cli.md) | [评估命令](configs/3D/evaluate_cli.md) |
| 九类数据集逐条执行、ResMetaMesh 批处理 | [逐数据集命令](configs/2D/formal_external_commands.md) | [逐数据集命令](configs/3D/formal_external_commands.md) |
| 制造解 Poisson 下游验证 | [二维实验](docs/downstream_poisson_2d.md) | [三维实验](docs/downstream_poisson_3d.md) |

## 消融实验

[消融入口](experiments/README.md)列出 ex1–ex14、共用参数和输出目录，各实验目录提供自己的配置和命令。示例的数据集、评估参数和网格与 ex1 说明一致。如果还没有正式翼型数据集，可先用下面第一条命令生成。三维 Case-3 的 CCAP 与 TFI 加残差对照见 [ex1](experiments/ex1/README.md)，复用正式 CCAP 基线。独立三维对照见 [ex13](experiments/ex13/README.md)。

```bash
python src/data/generation/make_dataset_parametric_2d.py --family air_t --split ext --size 500 --version 1 --nx 41 --ny 41
python scripts/experiments/run.py ex1 baseline coons_residual --dataset air_t_ext_1_500_41_41 --seed 20261030 --grids 101 201 401 --values 0.62 0.65 --tag v1_1 --device cuda:0
```

`all` 选择套件内变体，`baseline` 单独指定。可加 `--train-only` 或 `--evaluate-only` 执行单阶段。消融实验数据集与正式实验可能使用不同的边界离散点数，按该套件 README 中的完整数据集名准备数据。

## 测试、引用与维护

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

[测试说明](tests/README.md) · [完整说明文档清单](docs/README.md) · [引用](CITATION.cff) · [贡献指南](CONTRIBUTING.md) · [变更记录](CHANGELOG.md) · [许可证](LICENSE)
