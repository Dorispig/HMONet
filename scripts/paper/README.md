# 论文插图

从仓库根目录运行：

```bash
python scripts/paper/generate_figures.py
```

脚本生成架构图、二维边界图、六方法最大角结果图、网格加密图及二维压力测试图，默认输出到 `paper/IEEE/figures`。架构图（图 1）从该目录的矢量 PDF 转出，需要 Poppler 的 `pdftoppm`。Gear Spline 和 Four Arcs 压力测试分别为图 16、17。图 2 从二维评估配置和边界生成函数绘制。图 4–6 读取 `outputs/results/2D` 中六类正式数据集最大测试参数的 101×101 评估，复用保存的最大角度和网格。MeshONet、PI-MeshONet 读取 Direct，其余方法读取已有原始网格。LaTeX 内的占位图由论文源文件负责。

```bash
python scripts/paper/generate_figures.py --only quality
python scripts/paper/generate_figures.py --only boundaries
python scripts/paper/generate_figures.py --only pdf-assets
python scripts/paper/generate_figures.py --only tri --output-dir outputs/figures
```

使用 `--output-dir` 可将生成结果写到独立目录。绘图脚本无需训练模型或重新评估网格。

## gsp 离线对照

`compare_gsp_variants.py` 可用两组离线运行和已有正式评估数据生成诊断图及统计表。传入同时包含 `tfi_residual` 和 `ccap_jac100` 子目录的旧工作目录：

```bash
python scripts/paper/compare_gsp_variants.py --run-dir <离线运行目录>
```

## 二维正式结果图

以下命令从已有评估网格生成九个数据集的四模型内部坐标 MSE 曲线。每个数据集的图片和数值分别保存在其 `summary_comparisons/interior_mse.png` 和 `summary_comparisons/interior_mse.csv`。脚本同时将正文图 7 和补充材料图 S-1 保存到 `paper/IEEE/figures`，无需训练或重新评估。

```bash
python scripts/paper/plot_2d_pde_mse.py
```

MSE 使用同逻辑位置的 Winslow 节点作为参照，对内部点和两个坐标分量取均值。空心点表示质量检测未通过或缺少检测结果。灰带表示相应分辨率下的 Winslow 参考网格存在非法单元。缺失网格在曲线上留空。图 7 按论文的 2D-1 至 2D-6 顺序排列。每类几何汇总全部测试参数和三档网格规模，两个子图分别展示工况内部点 MSE 的平均值和最大值。

二维加密图需要同一个翼型检查点的 101、201、401 和 801 节点结果。前三档读取正式结果。缺少 801 档时，先用与低分辨率结果相同的检查点生成，再绘图：

```bash
python scripts/evaluate/evaluate_2d.py --case air_t_ext_1_500_41_41 --values 0.65 --grids 801 --methods hmonet --generation-only --hmonet-mapping-mode CCAP --hmonet-checkpoint <same-best.pt> --output-root outputs/reports/2D/mesh_refinement
python scripts/paper/generate_figures.py --only refinement
```

附录的差分步长和采样配比折线图（图 18、19）可通过 `python scripts/paper/summarize_fd_ablation.py --output paper/IEEE/figures` 生成。

下游数值插图由 `summarize_downstream_poisson.py` 生成到 `outputs/reports/2D/downstream_poisson_paper`。其中 `fig16_u_notch_fields.png` 用于主稿，`figS2_poisson_convergence.png` 用于补充材料，两张图均复制至 `paper/IEEE/figures`。


ex11 figure and table: run `python scripts/paper/build_ex11_ablation.py` from the repository root. The output is in `outputs/reports/2D/ex11_paper`.


## CAH 上侧外推评估与论文统计

完成 CAH 厚度 0.36 在 41×41×11 和 81×81×11 节点上的评估后，运行
`python scripts/paper/build_benchmark_revision.py` 更新两种版式的论文统计和补充材料表格。
脚本读取正式结果目录中的六方法网格、质量摘要及 Raw、Direct、IDW 联合计时，
以 0.36 和 0.38 作为 CAH 的论文评估参数，并从已保存的 Poisson 求解记录生成 RUN 精度表。
