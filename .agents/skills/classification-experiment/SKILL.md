---
name: classification-experiment
description: >-
  Runs an end-to-end scikit-learn tabular classification experiment (sample inspection,
  stratified 60/20/20 split, train-only standardization, logistic regression validation tuning,
  test evaluation, confusion-matrix sample tracing, plotting, and ACM Chinese LaTeX PDF report
  generation) parameterized by dataset name and output directory. Use this skill whenever the
  user asks to run a small classification experiment, reproduce the Iris baseline workflow on
  another dataset, or generate a standardized ACM Chinese experiment report.
---

# 小型分类实验 Skill（`classification-experiment`）

本 Skill 沉淀自本项目已完整跑通的 Iris 逻辑回归实验，将「单条样本检查 → 分层划分 → 防泄漏标准化 → 验证集选参 → 测试集评价 → 图表保存 → ACM 中文 LaTeX 报告编译」封装为可复用流程。

## 调用参数

执行本 Skill 前，确认以下两个必填参数（若用户未指定则向用户确认，或按需使用默认值）：

| 参数 | CLI 标志 | 说明 | 示例 |
| :--- | :--- | :--- | :--- |
| `dataset_name` | `--dataset` | scikit-learn 内置分类数据集，支持 `iris`、`wine`、`breast_cancer`、`digits` | `wine` |
| `output_dir` | `--output-dir` | 本次实验所有指标、逐条预测、图表及 LaTeX/PDF 报告的输出目录 | `outputs/wine_exp` |
| `seed`（可选） | `--seed` | 固定随机种子，默认 `42` | `42` |

## 项目关联文件

- 核心实验脚本：[src/iris_experiment.py](../../../src/iris_experiment.py)
- Python 依赖清单：[requirements.txt](../../../requirements.txt)
- 项目已验证的 ACM 中文报告范本：[report/iris_report.tex](../../../report/iris_report.tex)
- 参数化 ACM 中文模板（继承自上述范本）：[acm_report_template.tex](./resources/acm_report_template.tex)
- 报告渲染与 XeLaTeX 编译脚本：[render_report.py](./scripts/render_report.py)

## 执行步骤

### 第 1 步：确认运行环境与参数

1. 确认调用参数 `<dataset_name>`、`<output_dir>`（与可选 `<seed>`）。
2. 检查项目根目录下 `.venv/bin/python` 是否已安装 `scikit-learn`、`numpy`、`pandas`、`matplotlib`；若未就绪，先创建 `.venv` 并按 [requirements.txt](../../../requirements.txt) 安装依赖。

### 第 2 步：运行分类实验（读取、划分、训练、评估、画图）

在项目根目录执行项目核心脚本 [src/iris_experiment.py](../../../src/iris_experiment.py)：

```bash
MPLCONFIGDIR=/tmp/mpl_cache .venv/bin/python src/iris_experiment.py \
  --dataset <dataset_name> \
  --output-dir <output_dir> \
  --seed 42
```

该脚本自动按严格无泄漏规范完成以下工作：
1. **单条样本检查**：输出第 `0` 条样本的输入特征与目标类别标签。
2. **按类别分层划分**：固定随机种子，严格按约 60% 训练 / 20% 验证 / 20% 测试分层划分，并记录每组及各类别实际样本数。
3. **防泄漏标准化**：`StandardScaler` 仅在训练集上 `fit_transform`，再对验证集与测试集执行 `transform`。
4. **训练与验证选参**：使用 L2 正则化逻辑回归在训练集拟合，在验证集上对比 `C ∈ {0.01, 0.1, 1.0, 10.0, 100.0}`，按验证宏平均 F1 → 准确率 → Log-Loss 选定最佳 `C`。
5. **测试集评估与保存**：在冻结测试集上计算准确率、宏平均 F1、Log-Loss 与混淆矩阵，并输出以下文件至 `<output_dir>/`：
   - `metrics_summary.json`、`metrics_summary.md`
   - `validation_results.csv`
   - `test_predictions.csv`（逐条预测及所属混淆矩阵格子）
   - `confusion_matrix.csv`
   - `figures/confusion_matrix.{png,pdf}`、`figures/validation_curve.{png,pdf}`、`figures/feature_scatter.{png,pdf}`

### 第 3 步：抽查图表与逐条样本追踪

1. 读取 `<output_dir>/metrics_summary.json` 与 `<output_dir>/test_predictions.csv`。
2. 挑选 1 条代表性测试样本（优先错分样本，若全对则取第 1 条），向用户明确串联：
   - `test_row_id` 与 `original_index`
   - 真实类别（对应混淆矩阵行）与预测类别（对应混淆矩阵列）
   - 预测置信度及对应混淆矩阵格子的总计数
3. 使用 `read_file` 抽查 `<output_dir>/figures/*.png`，确认中文字体与标注无重叠、无乱码。

### 第 4 步：基于 ACM 模板生成中文 LaTeX 报告并编译 PDF

调用 [render_report.py](./scripts/render_report.py) 读取 `<output_dir>/metrics_summary.json` 与 `test_predictions.csv`，套用与 [report/iris_report.tex](../../../report/iris_report.tex) 一致的 ACM `sigconf` + `xeCJK` 模板 [acm_report_template.tex](./resources/acm_report_template.tex) 生成并编译两遍 PDF：

```bash
.venv/bin/python .agents/skills/classification-experiment/scripts/render_report.py \
  --output-dir <output_dir> \
  --compile
```

> 若环境使用 TinyTeX，脚本会自动优先调用 `~/Library/TinyTeX/bin/universal-darwin/xelatex`；如需手工微调排版，可直接编辑 `<output_dir>/report/experiment_report.tex` 后重新运行两遍 `xelatex`。

### 第 5 步：验证产物并打开 PDF

执行完成检查清单：
- [ ] `<output_dir>/metrics_summary.json` 与 `test_predictions.csv` 存在且指标非空。
- [ ] `<output_dir>/figures/` 下 3 张图均生成 `.png` 与 `.pdf` 且中文显示正常。
- [ ] `<output_dir>/report/experiment_report.pdf` 编译退出码为 0，用 `read_file` 查看页面确认无中文乱码或表格溢出。
- [ ] 在 macOS 上执行 `open <output_dir>/report/experiment_report.pdf` 打开 PDF，并在回复中列出文件链接、核心指标及追踪样本对应关系，邀请用户指出需要修改之处。
