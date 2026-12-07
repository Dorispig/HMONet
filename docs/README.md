# HMONet 文档索引

第一次运行从[根目录 README](../README.md#从零复现九类外推数据集与正式实验)开始。下面索引主要复现文档、历史规划、贡献模板和边界定义。实验生成的报告、日志和结果文件属于产物，不列入使用说明。

## 内容重叠与维护位置

- 根 README、命令速查、各维度联合入口和逐数据集命令均涵盖基本运行示例。根 README 负责最短流程，逐数据集命令负责复制执行，参数释义维护在各维度 CLI 文档。
- `data/2D/README.md` 和 `data/3D/README.md` 提供边界索引；各自的 `generation_commands.md` 保存默认值和生成命令；独立边界说明记录公式和几何。
- 各消融 README 与套件总表重复公共选项。总表说明公共规则，各套件 README 保留变体名、基线和可复制的命令。
- `2D_PAPER_EXPERIMENT_PLAN.md` 是研究规划。实际复现使用根 README 和当前 YAML。

## 总览和科研说明

| 文件 | 内容 |
| --- | --- |
| [2D_PAPER_EXPERIMENT_PLAN.md](../2D_PAPER_EXPERIMENT_PLAN.md) | 论文实验的早期研究规划与评价问题 |
| [AGENTS.md](../AGENTS.md) | 项目自动化与服务器归档指引 |
| [CHANGELOG.md](../CHANGELOG.md) | 版本变更记录 |
| [CONTRIBUTING.md](../CONTRIBUTING.md) | 开发、测试和科研变更的提交约定 |
| [HMONET_TRAINING_ARCHITECTURE.md](../HMONET_TRAINING_ARCHITECTURE.md) | HMONet 结构、映射和训练实现 |
| [README.md](../README.md) | 从零安装、生成数据、训练与评估的最短流程 |
| [docs/README.md](../docs/README.md) | 本文档清单及复现导航 |
| [docs/command_reference.md](../docs/command_reference.md) | 跨模块命令速查、队列和启动模式 |
| [docs/dataset_generation.md](../docs/dataset_generation.md) | 生成机制、数据格式、版本和几何表示 |
| [docs/downstream_poisson_2d.md](../docs/downstream_poisson_2d.md) | 制造解 Poisson 下游验证命令和输出 |
| [docs/environment.md](../docs/environment.md) | 依赖、平台、GPU 与仓库同步 |
| [docs/formal_hmonet_runs.md](formal_hmonet_runs.md) | 正式 HMONet 标签、目录结构和服务器迁移 |
| [docs/downstream_poisson_3d.md](downstream_poisson_3d.md) | 三维制造解 Poisson 验证 |
| [docs/evaluation_system.md](../docs/evaluation_system.md) | 评估流程、指标、质量图与输出结构 |
| [docs/known_limitations.md](../docs/known_limitations.md) | 几何、模型和评估限制 |
| [docs/reproducibility.md](../docs/reproducibility.md) | 科研归档、指纹、检查点与评估身份 |

## 正式实验与数据命令

| 文件 | 内容 |
| --- | --- |
| [configs/2D/evaluate_cli.md](../configs/2D/evaluate_cli.md) | 二维仅评估、质量指标、绘图和产物 |
| [configs/2D/formal_external_commands.md](../configs/2D/formal_external_commands.md) | 二维可复制的逐数据集命令及批处理 |
| [configs/2D/train_cli.md](../configs/2D/train_cli.md) | 二维仅训练、训练选项和补训练对比 |
| [configs/2D/train_evaluate_cli.md](../configs/2D/train_evaluate_cli.md) | 二维单数据集训练与评估、模型选择、覆盖参数及多卡 |
| [configs/3D/evaluate_cli.md](../configs/3D/evaluate_cli.md) | 三维仅评估、质量指标、绘图和产物 |
| [configs/3D/formal_external_commands.md](../configs/3D/formal_external_commands.md) | 三维可复制的逐数据集命令及批处理 |
| [configs/3D/train_cli.md](../configs/3D/train_cli.md) | 三维仅训练、训练选项和补训练对比 |
| [configs/3D/train_evaluate_cli.md](../configs/3D/train_evaluate_cli.md) | 三维单数据集训练与评估、模型选择、覆盖参数及多卡 |
| [data/2D/README.md](../data/2D/README.md) | 2D 边界族索引、数据命名和生成说明 |
| [data/2D/generation_commands.md](../data/2D/generation_commands.md) | 二维各族默认参数、内插/外推生成命令 |
| [data/3D/README.md](../data/3D/README.md) | 3D 边界族索引、数据命名和生成说明 |
| [data/3D/generation_commands.md](../data/3D/generation_commands.md) | 三维各族默认参数、内插/外推生成命令 |

## 消融、开发与绘图

| 文件 | 内容 |
| --- | --- |
| [.github/PULL_REQUEST_TEMPLATE.md](../.github/PULL_REQUEST_TEMPLATE.md) | 提交 PR 时的变更和核验模板 |
| [experiments/README.md](../experiments/README.md) | 消融套件导航、公共命令与输出路径 |
| [experiments/ex1/README.md](../experiments/ex1/README.md) | 硬边界约束消融 |
| [experiments/ex2/README.md](../experiments/ex2/README.md) | 物理采样策略消融 |
| [experiments/ex3/README.md](../experiments/ex3/README.md) | HMONet 网络架构消融 |
| [experiments/ex4/README.md](../experiments/ex4/README.md) | PDE 求导区域与求导方式消融 |
| [experiments/ex5/README.md](../experiments/ex5/README.md) | Jacobian/SVD 屏障超参数消融 |
| [experiments/ex6/README.md](../experiments/ex6/README.md) | PDE/Jacobian 有限差分步长消融 |
| [experiments/ex7/README.md](../experiments/ex7/README.md) | 坐标增强消融 |
| [experiments/ex8/README.md](../experiments/ex8/README.md) | 自监督损失函数消融 |
| [experiments/ex9/README.md](../experiments/ex9/README.md) | 有向归一化 Jacobian 屏障权重消融 |
| [experiments/ex10/README.md](../experiments/ex10/README.md) | 原始与归一化 PDE 残差消融 |
| [experiments/ex11/README.md](../experiments/ex11/README.md) | CCAP 几何与位置系数分解消融 |
| [experiments/ex12/README.md](../experiments/ex12/README.md) | 均匀采样点数量与训练成本消融 |
| [experiments/ex13/README.md](../experiments/ex13/README.md) | 三维 CCAP 与 TFI 加残差对照 |
| [experiments/ex14/README.md](../experiments/ex14/README.md) | 少样本 HMONet 与 ResMetaMesh 对照 |
| [scripts/paper/README.md](../scripts/paper/README.md) | 论文图片生成与齿形失败案例对照 |
| [scripts/visualize/README.md](../scripts/visualize/README.md) | 网格、局部图及论文对比绘图工具 |
| [src/numerics/traditional/README.md](../src/numerics/traditional/README.md) | TFI、Winslow 等传统数值实现 |
| [tests/README.md](../tests/README.md) | pytest 测试环境与运行方式 |

## 二维边界定义

| 文件 | 内容 |
| --- | --- |
| [data/2D/boundaries/air_t.md](../data/2D/boundaries/air_t.md) | air_t：circle_airfoil_t |
| [data/2D/boundaries/esa.md](../data/2D/boundaries/esa.md) | esa：eccentric_semiannulus |
| [data/2D/boundaries/fca_a.md](../data/2D/boundaries/fca_a.md) | fca_a：four_convex_arcs |
| [data/2D/boundaries/gsp_a.md](../data/2D/boundaries/gsp_a.md) | gsp_a：gear_spline |
| [data/2D/boundaries/rse.md](../data/2D/boundaries/rse.md) | rse：rect_top_semiellipse |
| [data/2D/boundaries/run.md](../data/2D/boundaries/run.md) | run：rounded_u_notch_compact |
| [data/2D/boundaries/scc.md](../data/2D/boundaries/scc.md) | scc：smooth_constricted_channel |
| [data/2D/boundaries/tri_p.md](../data/2D/boundaries/tri_p.md) | tri_p：symmetric_convex_tri |
| [data/2D/boundaries/vsc.md](../data/2D/boundaries/vsc.md) | vsc：variable_width_s_channel |

## 三维边界定义

| 文件 | 内容 |
| --- | --- |
| [data/3D/boundaries/bad_a.md](../data/3D/boundaries/bad_a.md) | bad_a：bent_annular_duct |
| [data/3D/boundaries/cah_t.md](../data/3D/boundaries/cah_t.md) | cah_t：cylindrical_domain_with_airfoil_hole |
| [data/3D/boundaries/lad_a.md](../data/3D/boundaries/lad_a.md) | lad_a：lobed_annular_duct |
| [data/3D/boundaries/run_e.md](../data/3D/boundaries/run_e.md) | run_e：rounded_u_notch_extrusion |
| [data/3D/boundaries/sad_c.md](../data/3D/boundaries/sad_c.md) | sad_c：variable_area_s_duct |
| [data/3D/boundaries/srt_r.md](../data/3D/boundaries/srt_r.md) | srt_r：square_to_round_transition |
| [data/3D/boundaries/swb_a.md](../data/3D/boundaries/swb_a.md) | swb_a：sidewall_deformed_block |
| [data/3D/boundaries/tbp_a.md](../data/3D/boundaries/tbp_a.md) | tbp_a：twisted_blade_passage |
| [data/3D/boundaries/teb_b.md](../data/3D/boundaries/teb_b.md) | teb_b：tapered_elliptic_bore_block |
