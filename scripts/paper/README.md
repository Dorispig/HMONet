# 论文插图

从仓库根目录运行：

```bash
python scripts/paper/generate_figures.py
```

默认生成当前正文引用的全部 PNG，输出到 `paper/figures`。图 1、20 从该目录的矢量 PDF 转出，需要 Poppler 的 `pdftoppm`。图 2 从二维评估配置和边界生成函数绘制。图 4–6 读取 `outputs/results/2D` 中六类正式数据集最大测试参数的 101×101 评估，复用保存的最大角度和网格。MeshONet、PI-MeshONet 读取 Direct，其余方法读取已有原始网格。LaTeX 内的占位图由论文源文件负责。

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
