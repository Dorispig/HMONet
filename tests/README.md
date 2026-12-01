# 测试说明

项目使用 pytest 做代码回归验证。测试会检查几何公式、训练和评估流程及文件输出，多数用小规模生成数据或临时目录，运行前无需生成正式数据集或训练检查点。论文结果复现的入口是[项目 README](../README.md)中的数据生成、训练和评估命令，测试可以用于复现前检查环境及定位实现问题。

## 安装和运行

在项目根目录下激活项目环境，再执行：

```console
python -m pip install -r requirements-dev.txt
python -m pytest tests --collect-only -q
python -m pytest tests -q
```

常用的筛选和诊断命令：

```console
python -m pytest tests -m "not slow" -q
python -m pytest tests -m slow -q
python -m pytest tests/test_progress_output.py::test_training_progress_keeps_all_losses_with_short_names -q
python -m pytest tests -k "projection and boundary" -q
python -m pytest tests -q --durations=15
```

`not slow` 只排除显式标了 `slow` 的用例。三维 PDE 和几何类回归仍可能用时较长。CPU 可以运行默认测试套件，依赖 CUDA 或 cuDSS 的部分用例会在缺少对应环境时跳过。收集命令可以查看实际用例名和参数组合。

Windows 如果遇到 pytest 临时目录过深，可以在 PowerShell 中给本次运行指定一个短的专用目录。pytest 会清空已有的 `--basetemp` 目录，应使用新目录。

```powershell
$testRoot = Join-Path $env:USERPROFILE ("hm-pt-" + [Guid]::NewGuid().ToString("N").Substring(0,8))
python -m pytest tests -q --basetemp $testRoot
```

## 测试文件清单

下表按文件名排序，命令均从项目根目录运行。

| 测试脚本文件 | 测试内容 | 运行测试的命令行 |
| --- | --- | --- |
| [`tests/test_ablation_state.py`](test_ablation_state.py) | 消融实验的训练复用、评估网格隔离与失败汇总 | `python -m pytest tests/test_ablation_state.py -q` |
| [`tests/test_adaptive_sampling.py`](test_adaptive_sampling.py) | 二维、三维自适应采样及边界缓冲区 | `python -m pytest tests/test_adaptive_sampling.py -q` |
| [`tests/test_boundary_orientation.py`](test_boundary_orientation.py) | 边界方向、闭合与 TFI 边线一致性 | `python -m pytest tests/test_boundary_orientation.py -q` |
| [`tests/test_circle_airfoil_dataset.py`](test_circle_airfoil_dataset.py) | 翼型边界、参数采样、数据集保存及复用 | `python -m pytest tests/test_circle_airfoil_dataset.py -q` |
| [`tests/test_comparison_directory.py`](test_comparison_directory.py) | 对比目录及 ResMetaMesh 单方法评估归档 | `python -m pytest tests/test_comparison_directory.py -q` |
| [`tests/test_compose_paper_figure.py`](test_compose_paper_figure.py) | 论文拼图、共享色标与局部窗口 | `python -m pytest tests/test_compose_paper_figure.py -q` |
| [`tests/test_convergence.py`](test_convergence.py) | 训练收敛及停止判据 | `python -m pytest tests/test_convergence.py -q` |
| [`tests/test_convex_projection_weights.py`](test_convex_projection_weights.py) | HMONet 投影权重与精确边界 | `python -m pytest tests/test_convex_projection_weights.py -q` |
| [`tests/test_coordinate_lifting.py`](test_coordinate_lifting.py) | 坐标增强公式及输出维数 | `python -m pytest tests/test_coordinate_lifting.py -q` |
| [`tests/test_core_pipeline.py`](test_core_pipeline.py) | 数据模块、命令行、二维和三维模型前向及反向 | `python -m pytest tests/test_core_pipeline.py -q` |
| [`tests/test_current_3d_dataset_generation.py`](test_current_3d_dataset_generation.py) | 三维默认数据集配置和内插数据生成 | `python -m pytest tests/test_current_3d_dataset_generation.py -q` |
| [`tests/test_current_experiment_runner.py`](test_current_experiment_runner.py) | 消融实验选择、别名与配置覆盖 | `python -m pytest tests/test_current_experiment_runner.py -q` |
| [`tests/test_curve_kernels.py`](test_curve_kernels.py) | 曲线求值、回退实现及梯度 | `python -m pytest tests/test_curve_kernels.py -q` |
| [`tests/test_curved_boundary_interpolation.py`](test_curved_boundary_interpolation.py) | IDW 插值及其对内部点的作用 | `python -m pytest tests/test_curved_boundary_interpolation.py -q` |
| [`tests/test_dataset_batch_command.py`](test_dataset_batch_command.py) | 批量生成命令与 CPU/GPU 调度 | `python -m pytest tests/test_dataset_batch_command.py -q` |
| [`tests/test_dataset_catalog.py`](test_dataset_catalog.py) | 数据集命名、几何族注册与极端参数 | `python -m pytest tests/test_dataset_catalog.py -q` |
| [`tests/test_dataset_comparison_figures.py`](test_dataset_comparison_figures.py) | 网格质量与耗时的统计及绘图 | `python -m pytest tests/test_dataset_comparison_figures.py -q` |
| [`tests/test_dataset_generation_validation.py`](test_dataset_generation_validation.py) | 数据生成合法性、异常处理和发布 | `python -m pytest tests/test_dataset_generation_validation.py -q` |
| [`tests/test_dataset_selection.py`](test_dataset_selection.py) | 数据集选择规则和参数范围 | `python -m pytest tests/test_dataset_selection.py -q` |
| [`tests/test_downstream_pipeline.py`](test_downstream_pipeline.py) | Q1 有限元、制造解、误差、收敛阶与下游结果归档 | `python -m pytest tests/test_downstream_pipeline.py -q` |
| [`tests/test_evaluation_optimization.py`](test_evaluation_optimization.py) | 批量推理与单次推理一致性、预热和无绘图路径 | `python -m pytest tests/test_evaluation_optimization.py -q` |
| [`tests/test_evaluation_paths.py`](test_evaluation_paths.py) | 评估路径、平台长度限制和旧目录迁移 | `python -m pytest tests/test_evaluation_paths.py -q` |
| [`tests/test_evaluation_pipeline.py`](test_evaluation_pipeline.py) | 小网格评估、方法选取、缓存及边界一致性 | `python -m pytest tests/test_evaluation_pipeline.py -q` |
| [`tests/test_evaluation_plot_order.py`](test_evaluation_plot_order.py) | 评估绘图方法顺序以及体网格与切片排版 | `python -m pytest tests/test_evaluation_plot_order.py -q` |
| [`tests/test_evaluation_quality_selection.py`](test_evaluation_quality_selection.py) | 质量指标与出图选项、体网格和切片评估范围 | `python -m pytest tests/test_evaluation_quality_selection.py -q` |
| [`tests/test_formal_cli_shortcuts.py`](test_formal_cli_shortcuts.py) | 正式实验命令行、模型选择和网格大小解析 | `python -m pytest tests/test_formal_cli_shortcuts.py -q` |
| [`tests/test_formal_evaluation_retention.py`](test_formal_evaluation_retention.py) | 正式评估产物归档与保留规则 | `python -m pytest tests/test_formal_evaluation_retention.py -q` |
| [`tests/test_formal_training_config.py`](test_formal_training_config.py) | 正式训练默认配置、归一化 PDE 与采样 | `python -m pytest tests/test_formal_training_config.py -q` |
| [`tests/test_forward_optimization_routes.py`](test_forward_optimization_routes.py) | 优化前向路径与通用路径的数值和梯度一致性 | `python -m pytest tests/test_forward_optimization_routes.py -q` |
| [`tests/test_geometry_dataset_consistency.py`](test_geometry_dataset_consistency.py) | 几何序列化、精确边界一致性及旧格式校验 | `python -m pytest tests/test_geometry_dataset_consistency.py -q` |
| [`tests/test_gpu_dataset_generation.py`](test_gpu_dataset_generation.py) | 三维 GPU 生成调度及 CPU/GPU 求解一致性 | `python -m pytest tests/test_gpu_dataset_generation.py -q` |
| [`tests/test_gpu_queue.py`](test_gpu_queue.py) | GPU 任务分配、日志和队列控制 | `python -m pytest tests/test_gpu_queue.py -q` |
| [`tests/test_inference_geometry.py`](test_inference_geometry.py) | 批量推理中几何和张量维度的传递 | `python -m pytest tests/test_inference_geometry.py -q` |
| [`tests/test_jacobian_finite_difference.py`](test_jacobian_finite_difference.py) | Jacobian 差分值、梯度和步长配置 | `python -m pytest tests/test_jacobian_finite_difference.py -q` |
| [`tests/test_legacy_parametric_boundaries_3d.py`](test_legacy_parametric_boundaries_3d.py) | 历史三维几何与序列化兼容 | `python -m pytest tests/test_legacy_parametric_boundaries_3d.py -q` |
| [`tests/test_mapping_modes.py`](test_mapping_modes.py) | CCAP、RAP、Coons 模式别名与配置识别 | `python -m pytest tests/test_mapping_modes.py -q` |
| [`tests/test_mesh_validity.py`](test_mesh_validity.py) | 二维接缝、共享边、非法单元和向量化质量 | `python -m pytest tests/test_mesh_validity.py -q` |
| [`tests/test_model_capacity_ablation.py`](test_model_capacity_ablation.py) | 模型参数规模及消融配置 | `python -m pytest tests/test_model_capacity_ablation.py -q` |
| [`tests/test_normal_alignment.py`](test_normal_alignment.py) | 法向一致性和退化处理 | `python -m pytest tests/test_normal_alignment.py -q` |
| [`tests/test_operator_architectures.py`](test_operator_architectures.py) | 二维和三维 MeshONet、PI-MeshONet 架构与梯度 | `python -m pytest tests/test_operator_architectures.py -q` |
| [`tests/test_paired_dataset_training.py`](test_paired_dataset_training.py) | 成对数据的小规模训练、MSE 和检查点输出 | `python -m pytest tests/test_paired_dataset_training.py -q` |
| [`tests/test_paper_boundaries_3d.py`](test_paper_boundaries_3d.py) | 论文三维边界、TFI 合法性及几何导数 | `python -m pytest tests/test_paper_boundaries_3d.py -q` |
| [`tests/test_parametric_torch.py`](test_parametric_torch.py) | 参数化几何的数值、梯度及设备行为 | `python -m pytest tests/test_parametric_torch.py -q` |
| [`tests/test_pimeshonet.py`](test_pimeshonet.py) | PI-MeshONet 的 PDE、混合导数和训练流程 | `python -m pytest tests/test_pimeshonet.py -q` |
| [`tests/test_planar_pde_surfaces.py`](test_planar_pde_surfaces.py) | 九类三维几何的 PDE 端面、共享边及序列化 | `python -m pytest tests/test_planar_pde_surfaces.py -q` |
| [`tests/test_progress_output.py`](test_progress_output.py) | 终端进度条、换行和损失字段 | `python -m pytest tests/test_progress_output.py -q` |
| [`tests/test_projection_jacobian.py`](test_projection_jacobian.py) | 投影导数、参数梯度与差分对照 | `python -m pytest tests/test_projection_jacobian.py -q` |
| [`tests/test_qg_hmonet.py`](test_qg_hmonet.py) | QG-HMONet 的架构组合、几何输入与输出形状 | `python -m pytest tests/test_qg_hmonet.py -q` |
| [`tests/test_random_loss_derivative_domain.py`](test_random_loss_derivative_domain.py) | 中心与单边差分模板及边界附近的采样规则 | `python -m pytest tests/test_random_loss_derivative_domain.py -q` |
| [`tests/test_representative_surface_validation.py`](test_representative_surface_validation.py) | 三维代表参数的端面检查和选择规则 | `python -m pytest tests/test_representative_surface_validation.py -q` |
| [`tests/test_resmetamesh_evaluation_failures.py`](test_resmetamesh_evaluation_failures.py) | ResMetaMesh 微调失败处理、续评及检查点选择 | `python -m pytest tests/test_resmetamesh_evaluation_failures.py -q` |
| [`tests/test_run_pde_caps.py`](test_run_pde_caps.py) | 圆角 U 形槽端面求解、批量插值、导数和模型集成 | `python -m pytest tests/test_run_pde_caps.py -q` |
| [`tests/test_scale_invariant_mesh_regularization.py`](test_scale_invariant_mesh_regularization.py) | 归一化 PDE 残差与 Jacobian、SVD 屏障 | `python -m pytest tests/test_scale_invariant_mesh_regularization.py -q` |
| [`tests/test_selected_surface_projection.py`](test_selected_surface_projection.py) | 指定曲面投影及其梯度 | `python -m pytest tests/test_selected_surface_projection.py -q` |
| [`tests/test_stress_boundaries.py`](test_stress_boundaries.py) | 高曲率几何构造和边界导数 | `python -m pytest tests/test_stress_boundaries.py -q` |
| [`tests/test_tensor_curve_batch.py`](test_tensor_curve_batch.py) | 批量曲线求值、法向及 CPU/GPU 一致性 | `python -m pytest tests/test_tensor_curve_batch.py -q` |
| [`tests/test_train_evaluate.py`](test_train_evaluate.py) | 正式训练评估编排、跳过和复用 | `python -m pytest tests/test_train_evaluate.py -q` |
| [`tests/test_training_alignment.py`](test_training_alignment.py) | 训练采样、批大小、MSE 及标记为 slow 的完整训练检查 | `python -m pytest tests/test_training_alignment.py -q` |
| [`tests/test_training_artifacts.py`](test_training_artifacts.py) | 训练检查点、TensorBoard 和训练汇总对比图 | `python -m pytest tests/test_training_artifacts.py -q` |
| [`tests/test_vectorized_winslow_2d.py`](test_vectorized_winslow_2d.py) | 二维向量化 Winslow 求解与参考实现对照 | `python -m pytest tests/test_vectorized_winslow_2d.py -q` |
| [`tests/test_weight_head_mlp.py`](test_weight_head_mlp.py) | 投影权重网络和历史线性层兼容 | `python -m pytest tests/test_weight_head_mlp.py -q` |

## 单独运行的诊断与历史脚本

以下命令从项目根目录运行。真实性能对照建议在空闲 GPU 上执行。

| 测试脚本文件 | 测试内容 | 运行测试的命令行 |
| --- | --- | --- |
| [`scripts/data/check_run_e_grids.py`](../scripts/data/check_run_e_grids.py) | 对指定参数和规模求解圆角 U 形槽三维网格，审计端面和体网格合法性 | `python scripts/data/check_run_e_grids.py --grids 41x41x11 81x81x11 --values 1.52 1.55` |
| [`scripts/data/audit_datasets_2d.py`](../scripts/data/audit_datasets_2d.py) | 检查二维数据集，包括极端参数下的网格质量 | `python scripts/data/audit_datasets_2d.py --workers 4` |
| [`scripts/data/check_pde_cap_families.py`](../scripts/data/check_pde_cap_families.py) | 审计三维边界族在代表性参数下的 PDE 端面 | `python scripts/data/check_pde_cap_families.py --families all --split ext` |
| [`scripts/visualize/audit_3d_boundary_surfaces.py`](../scripts/visualize/audit_3d_boundary_surfaces.py) | 检查三维边界面和加密面网格 | `python scripts/visualize/audit_3d_boundary_surfaces.py --grid-shape 21x21x11 --dense-grid-shape 81x81x11` |
| [`scripts/benchmark/benchmark_3d_physics_iteration.py`](../scripts/benchmark/benchmark_3d_physics_iteration.py) | 三维物理训练单次迭代耗时。需先生成指定数据集 | `python scripts/benchmark/benchmark_3d_physics_iteration.py --dataset swb_a_ext_2_500_21_21_11 --device cuda:0` |
| [`scripts/benchmark/benchmark_curve_kernels.py`](../scripts/benchmark/benchmark_curve_kernels.py) | CUDA 曲线求值内核的性能对照 | `python scripts/benchmark/benchmark_curve_kernels.py` |
| [`scripts/benchmark/benchmark_evaluation.py`](../scripts/benchmark/benchmark_evaluation.py) | 二维、三维评估推理路径计时 | `python scripts/benchmark/benchmark_evaluation.py --device cuda:0` |
| [`scripts/benchmark/benchmark_hmonet.py`](../scripts/benchmark/benchmark_hmonet.py) | HMONet 不同版本的数值与耗时对照。需准备旧版检出目录 | `python scripts/benchmark/benchmark_hmonet.py --legacy-root PATH_TO_OLD_CHECKOUT --device cuda:0` |
| [`scripts/benchmark/diagnose_hmonet_gradient_norms.py`](../scripts/benchmark/diagnose_hmonet_gradient_norms.py) | 统计梯度范数及裁剪比例。需先生成指定二维数据集 | `python scripts/benchmark/diagnose_hmonet_gradient_norms.py --dataset air_t_ext_1_500_21_21 --steps 1000 --device cuda:0` |
| [`reports/boundary_feasibility/cap_reuse_benchmark/offline/check_cap_reuse_paths.py`](../reports/boundary_feasibility/cap_reuse_benchmark/offline/check_cap_reuse_paths.py) | 历史 CUDA 基准的求值次数和密集端面检查 | 在归档脚本目录运行 `python test_cap_reuse.py` 后运行 `python check_cap_reuse_paths.py` |
| [`scripts/benchmark/benchmark_run_cap_batch.py`](../scripts/benchmark/benchmark_run_cap_batch.py) | 用相同几何、权重和查询点检验端面批量插值的结果和梯度，再计时 | `python scripts/benchmark/benchmark_run_cap_batch.py --device cuda:0 --repeats 20 --train-repeats 10 --warmup 3` |
| [`reports/boundary_feasibility/cap_reuse_benchmark/offline/test_cap_reuse.py`](../reports/boundary_feasibility/cap_reuse_benchmark/offline/test_cap_reuse.py) | 历史 CUDA 基准。脚本依赖原机器的绝对路径，具体条件见[归档说明](../reports/boundary_feasibility/cap_reuse_benchmark/README.md) | 在该脚本目录使用 `python test_cap_reuse.py` |

新回归测试应使用 `test_*.py` 文件名，加入对应功能的测试文件，优先用小型数据和 pytest 的临时目录。耗时较长的测试可加 `@pytest.mark.slow`。正式训练、论文绘图和性能扫描的入口应放在各自的复现说明里。

## 离线测试输出

离线试验和诊断的归档统一放在 `outputs/tests/`。各脚本的
`--output-root`、`--output-dir` 或 `--output` 仍可覆盖对应默认路径。

| 默认目录 | 内容 |
| --- | --- |
| `outputs/tests/rm_adapt/` | ResMetaMesh 适配步数试验 |
| `outputs/tests/rm_budget/` | ResMetaMesh 预训练预算试验 |
| `outputs/tests/rm_capacity/` | ResMetaMesh 容量试验 |
| `outputs/tests/rm_fca130/` | 已归档的 130° 适配排查记录 |
| `outputs/tests/benchmarks/` | 性能基准及历史脚本 |
| `outputs/tests/validation/` | 几何与数据布局核验产物 |
| `outputs/tests/archive/` | 历史数据集核验记录和旧边界可视化 |
| `outputs/tests/research_archive/` | 旧消融对比、齿形离线训练和论文绘图试验 |

历史日志记录运行当时的路径。复用归档中的检查点时，请使用它在
`outputs/tests/` 下的实际路径。
