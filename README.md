# 第一次学习规划：用可复用 Skill 跑通机器学习分类项目（Iris & Wine）

本项目记录了一次完整的机器学习入门与 Agent Skill 沉淀实践：先在 `scikit-learn` 的 **Iris（鸢尾花）** 数据集上跑通防数据泄漏的逻辑回归分类全流程并形成第一版 ACM 中文 LaTeX 报告；随后将整套流程封装为本地可复用 Skill（`classification-experiment`），迁移至 **Wine（葡萄酒）** 数据集，根据人工核查反馈完成中文映射、图表防遮挡与 2 页紧凑版式优化，并最终合成《第一次学习报告》。

---

## 1. 项目用途

- **标准化防泄漏分类基线**：严格执行「单条样本检查 → 固定种子 60%/20%/20% 分层划分 → 仅训练集拟合 `StandardScaler` → 验证集选择正则化参数 `C` → 冻结测试集评价 → 逐条预测追踪至混淆矩阵格子」。
- **可复用 Skill 封装与迁移验证**：通过参数化脚本与 ACM 中文 LaTeX 模板，一键在 `iris`、`wine`、`breast_cancer`、`digits` 等数据集上复现相同实验闭环与图文报告。
- **可追溯的学习成果归档**：完整保留实验代码、依赖、两组数据集结果、Skill 定义与自包含可编译的《第一次学习报告》。

---

## 2. 仓库目录结构

```text
.
├── README.md                                # 项目首页说明
├── requirements.txt                         # Python 依赖清单
├── src/
│   └── iris_experiment.py                   # 通用分类实验入口脚本（支持 --dataset / --output-dir / --seed）
├── .agents/skills/classification-experiment/
│   ├── SKILL.md                             # 分类实验 Skill 定义与执行步骤
│   ├── scripts/render_report.py             # 自动渲染 ACM LaTeX 报告并调用 XeLaTeX 编译 PDF
│   └── resources/acm_report_template.tex    # 参数化 ACM sigconf + xeCJK 中文模板
├── outputs/                                 # Iris 基线实验产物
│   ├── metrics_summary.{json,md}
│   ├── validation_results.csv
│   ├── test_predictions.csv
│   ├── confusion_matrix.csv
│   ├── figures/{confusion_matrix,validation_curve,feature_scatter}.{png,pdf}
│   └── wine_exp/                            # 通过 Skill 迁移生成的 Wine 实验与 2 页报告产物
│       ├── metrics_summary.{json,md}
│       ├── validation_results.csv
│       ├── test_predictions.csv
│       ├── confusion_matrix.csv
│       ├── figures/{confusion_matrix,validation_curve,feature_scatter}.{png,pdf}
│       └── report/experiment_report.{tex,pdf}
└── report/                                  # 汇总报告（PDF、LaTeX 源码与编译所需图均在同一目录）
    ├── first_learning_report.pdf            # 最终合成《第一次学习报告》（Iris + Wine 对比）
    ├── first_learning_report.tex            # 《第一次学习报告》LaTeX 源码
    ├── figures/                             # 编译《第一次学习报告》所需的全部矢量图
    ├── iris_report.pdf                      # 第一版 Iris 单数据集报告
    └── iris_report.tex                      # 第一版 Iris 报告源码
```

---

## 3. 运行入口（本地复现）

### 3.1 环境准备

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

> 如需在本地重新编译 LaTeX PDF，需安装支持 `xeCJK` 与 `acmart` 的 XeLaTeX 环境（例如 TinyTeX 或 MacTeX）。

### 3.2 运行 Iris 与 Wine 实验

```bash
# 运行 Iris 基线实验（结果输出至 outputs/）
MPLCONFIGDIR=/tmp/mpl_cache .venv/bin/python src/iris_experiment.py \
  --dataset iris \
  --output-dir outputs \
  --seed 42

# 运行 Wine 迁移实验（结果输出至 outputs/wine_exp/）
MPLCONFIGDIR=/tmp/mpl_cache .venv/bin/python src/iris_experiment.py \
  --dataset wine \
  --output-dir outputs/wine_exp \
  --seed 42
```

### 3.3 生成单数据集 ACM 中文报告与编译《第一次学习报告》

```bash
# 使用 Skill 渲染脚本生成并编译 Wine 单篇 2 页报告
.venv/bin/python .agents/skills/classification-experiment/scripts/render_report.py \
  --output-dir outputs/wine_exp \
  --compile

# 在 report/ 目录下自包含编译《第一次学习报告》（不依赖外部图表路径）
cd report
xelatex -interaction=nonstopmode first_learning_report.tex
xelatex -interaction=nonstopmode first_learning_report.tex
```

---

## 4. 怎样调用 Skill

本项目的分类实验 Skill 位于 `.agents/skills/classification-experiment/SKILL.md`，支持以下调用参数：

| 参数 | CLI 标志 | 说明 | 可选/示例值 |
| :--- | :--- | :--- | :--- |
| `dataset_name` | `--dataset` | scikit-learn 内置分类数据集 | `iris`、`wine`、`breast_cancer`、`digits` |
| `output_dir` | `--output-dir` | 实验指标、逐条预测、图表及报告输出目录 | `outputs/wine_exp` |
| `seed`（可选） | `--seed` | 固定随机种子 | 默认 `42` |

- **在对话中直接向 AI Agent 调用**：例如告诉 Agent *“请调用本项目刚创建的分类实验 Skill，用 scikit-learn 的 Wine（或 Breast Cancer）数据集完成同样流程，输出到 `outputs/xxx_exp`。”* Agent 会自动读取 `SKILL.md` 并依次执行数据检查、实验运行、图表与错分样本抽查及 ACM 中文报告编译。
- **在命令行手动按 Skill 流程调用**：依次运行上节 3.2 与 3.3 中的两条命令即可。

---

## 5. 实验结果与报告位置速查

### 核心实测结果对比（`seed = 42`，逻辑回归 L2，`C = 100.0`）

| 数据集 | 样本 / 特征 / 类别 | 分层划分（训/验/测） | 验证准确率 | 测试准确率 | 测试宏平均 F1 | 追踪错分样本 → 混淆矩阵格子 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Iris** | 150 / 4 / 3（均衡） | 90 / 30 / 30 | 96.67% | **90.00%** (27/30) | **0.8977** | `#134` (`virginica` → `versicolor`，计数 3) |
| **Wine** | 178 / 13 / 3（不均衡） | 106 / 36 / 36 | 100.00% | **97.22%** (35/36) | **0.9752** | `#68` (`class_1` → `class_0`，计数 1) |

### 结果与报告直达路径

- **《第一次学习报告》（汇总 Iris + Wine + Skill 复用 + 人工反馈）**：`report/first_learning_report.pdf`（源码 `report/first_learning_report.tex`，配套矢量图在 `report/figures/`）
- **第一版 Iris 报告**：`report/iris_report.pdf`（源码 `report/iris_report.tex`）
- **Wine 单篇 2 页紧凑报告**：`outputs/wine_exp/report/experiment_report.pdf`（源码 `outputs/wine_exp/report/experiment_report.tex`）
- **Iris 逐条预测与指标**：`outputs/test_predictions.csv`、`outputs/metrics_summary.json`、`outputs/confusion_matrix.csv`、`outputs/figures/`
- **Wine 逐条预测与指标**：`outputs/wine_exp/test_predictions.csv`、`outputs/wine_exp/metrics_summary.json`、`outputs/wine_exp/confusion_matrix.csv`、`outputs/wine_exp/figures/`
