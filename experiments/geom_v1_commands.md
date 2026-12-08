# 仅几何系数版 HMONet 消融补跑

正式实验的 `v2` 和本说明的 `geom_v1` 都使用 `geometry_only`。在项目根目录运行命令。二维示例使用本地 GPU 0，三维示例使用服务器 GPU。所有命令使用种子 20261030。追加 `--dry-run` 可先查看计划，日常补跑省略 `--force`。新结果按标签保存在对应的 `experiments/exN`，已有 `v1` 结果继续保留。

## 按论文顺序补跑

### 1. ex11 投影系数

ex11 原有的 `baseline`、`e1`、`e2` 已分别对应完整系数、仅几何系数、仅位置系数。已有对照继续使用原来的 `v1` 标签。以下命令供还需要补齐九类数据集的 e1 时使用。

```bash
python scripts/experiments/run.py ex11 e1 --dimension 2 --all-datasets --grids 101 201 401 --seed 20261030 --tag v1 --device cuda:0 --standalone --continue-on-error
python scripts/experiments/run.py ex11 e1 --dimension 3 --all-datasets --seed 20261030 --tag v1 --gpus 0 1 2 3 --continue-on-error
```

### 2. ex10 PDE 残差归一化

对 AIR 和 RUN 比较归一化 Winslow 残差与原始残差。两组的 Jacobian、SVD 屏障权重均为零。每个几何取正式外推参数，评估节点规模为 101、201、401。

```bash
python scripts/experiments/run.py ex10 baseline e1 --seed 20261030 --tag geom_v1 --device cuda:0 --continue-on-error
```

### 3. ex1 二维硬边界约束

沿用原对照的 AIR 21×21 训练数据，在厚度 0.62、0.65 和 101、201、401 三档评估。比较仅几何 CCAP 与 Coons/TFI 加零边界残差（`e1_2`）。残差组的映射公式会绕过 CCAP 系数。

```bash
python scripts/experiments/run.py ex1 baseline e1_2 --seed 20261030 --tag geom_v1 --device cuda:0 --continue-on-error
```

### 4. ex13 三维硬边界约束

在服务器上比较 RUN 挤出体的仅几何 CCAP 和三维 TFI 加零边界残差。默认深度 1.52、1.55，评估为 41×41×11、81×81×11 节点。若服务器已有同训练协议的 ex11 e1 检查点，会直接复用作 CCAP 基线。备用参考网格按正式设置求解。

```bash
python scripts/experiments/run.py ex13 all --seed 20261030 --tag geom_v1 --gpus 3
```

### 5. ex12 均匀采样点数

在 AIR 和 RUN 上依次比较 400 点基线及 100、200、600、800、1000、1200、1500 点七组。每个数据集跑完全部所选组再处理下一个。评估使用各自的两个外推参数及 101、201 两档节点规模。

```bash
python scripts/experiments/run.py ex12 baseline all --seed 20261030 --tag geom_v1 --device cuda:0 --continue-on-error
```

## 可选补充

- **ex6 差分步长。** 论文当前为复合损失下的历史结果。若需要报告仅几何版正式目标的步长敏感性，用同一批 AIR 41×41 数据、均匀 400 点和仅归一化 PDE 比较全部现有步长。基线为 0.01，评估为 101、201 节点。
- **ex10 尺度外推。** 检查归一化在尺度变化下的效果。复用已生成的 `run_scale_ext_1_200_41_41`，两个槽深各五个尺度。每组评估 20 个工况。
- **ex14 少样本对照。** 当前论文未引用这项结果。若以后加入少样本比较，只需更新 HMONet 一侧，ResMetaMesh 继续沿用原训练配置。

```bash
python scripts/experiments/run.py ex6 baseline all --seed 20261030 --tag geom_v1 --device cuda:0 --continue-on-error
python scripts/experiments/run.py ex10 baseline e1 --dataset run_scale_ext_1_200_41_41 --grids 101 201 --seed 20261030 --tag geom_v1 --device cuda:0 --continue-on-error
```

各二维套件会按数据文件、种子和有效训练配置核查可复用的权重。一致时沿用训练，随后按本套件的评估设置补缺。已有匹配的正式 TFI、PDE 网格供读取，缺少兼容参考时只在实验目录补算。各套件的质量和时间均以新标签下的报告为准。
