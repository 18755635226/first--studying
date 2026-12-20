#!/usr/bin/env python3
"""
小型分类实验通用脚本（默认运行 Iris 数据集，支持 --dataset 与 --output-dir 参数）

流程：
1. 读取 scikit-learn 分类数据集并展示第 0 条样本的输入特征与目标标签
2. 按类别分层划分 60% 训练 / 20% 验证 / 20% 测试（固定随机种子）
3. 仅在训练集上拟合 StandardScaler，并应用到验证集与测试集（防数据泄漏）
4. 使用 L2 逻辑回归在训练集拟合参数、在验证集选择正则化超参数 C
5. 在测试集评估准确率、宏平均 F1、逐条预测与混淆矩阵，并追踪代表性测试样本
6. 保存结构化指标、CSV 明细与高质量中文字体可视化图表至指定输出目录
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import (
    load_breast_cancer,
    load_digits,
    load_iris,
    load_wine,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# 全局配置与数据集映射
# ---------------------------------------------------------------------------
DEFAULT_RANDOM_SEED = 42
CANDIDATE_C = [0.01, 0.1, 1.0, 10.0, 100.0]
ROOT_DIR = Path(__file__).resolve().parent.parent

DATASET_LOADERS: dict[str, tuple[str, Callable]] = {
    "iris": ("Iris 鸢尾花数据集 (load_iris)", load_iris),
    "wine": ("Wine 葡萄酒数据集 (load_wine)", load_wine),
    "breast_cancer": ("Breast Cancer 乳腺癌数据集 (load_breast_cancer)", load_breast_cancer),
    "digits": ("Digits 手写数字数据集 (load_digits)", load_digits),
}

IRIS_CLASS_CN = {
    "setosa": "山鸢尾 (setosa)",
    "versicolor": "变色鸢尾 (versicolor)",
    "virginica": "维吉尼亚鸢尾 (virginica)",
}

IRIS_CLASS_SHORT_CN = {
    "setosa": "山鸢尾\n(setosa)",
    "versicolor": "变色鸢尾\n(versicolor)",
    "virginica": "维吉尼亚鸢尾\n(virginica)",
}

IRIS_FEATURE_CN = {
    "sepal length (cm)": "花萼长度 (cm)",
    "sepal width (cm)": "花萼宽度 (cm)",
    "petal length (cm)": "花瓣长度 (cm)",
    "petal width (cm)": "花瓣宽度 (cm)",
}

WINE_CLASS_CN = {
    "class_0": "葡萄品种 0 (class_0)",
    "class_1": "葡萄品种 1 (class_1)",
    "class_2": "葡萄品种 2 (class_2)",
}

WINE_CLASS_SHORT_CN = {
    "class_0": "葡萄品种 0\n(class_0)",
    "class_1": "葡萄品种 1\n(class_1)",
    "class_2": "葡萄品种 2\n(class_2)",
}

WINE_CLASS_COMPACT_CN = {
    "class_0": "品种 0",
    "class_1": "品种 1",
    "class_2": "品种 2",
}

WINE_FEATURE_CN = {
    "alcohol": "酒精度 (% vol)",
    "malic_acid": "苹果酸 (g/L)",
    "ash": "灰分 (g/L)",
    "alcalinity_of_ash": "灰分碱度",
    "magnesium": "镁含量 (mg/L)",
    "total_phenols": "总酚",
    "flavanoids": "类黄酮",
    "nonflavanoid_phenols": "非类黄酮酚",
    "proanthocyanins": "原花青素",
    "color_intensity": "颜色强度",
    "hue": "色调",
    "od280/od315_of_diluted_wines": "稀释酒 OD280/OD315 比值",
    "proline": "脯氨酸 (mg/L)",
}


def configure_matplotlib_chinese() -> None:
    """配置 macOS 可用的中文字体，避免中文乱码或方框。"""
    plt.rcParams["font.sans-serif"] = [
        "Hiragino Sans GB",
        "Songti SC",
        "STHeiti",
        "PingFang SC",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="运行标准分层划分 + 防泄漏标准化 + 逻辑回归多分类实验"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="iris",
        choices=sorted(DATASET_LOADERS.keys()),
        help="scikit-learn 玩具分类数据集名称（默认: iris）",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(ROOT_DIR / "outputs"),
        help="实验指标、逐条预测与图表的输出目录（默认: outputs/）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help="固定随机种子（默认: 42）",
    )
    return parser.parse_args()


def display_class_cn(dataset_name: str, raw_name: str) -> str:
    if dataset_name == "iris" and raw_name in IRIS_CLASS_CN:
        return IRIS_CLASS_CN[raw_name]
    if dataset_name == "wine" and raw_name in WINE_CLASS_CN:
        return WINE_CLASS_CN[raw_name]
    return str(raw_name)


def display_class_short(dataset_name: str, raw_name: str) -> str:
    if dataset_name == "iris" and raw_name in IRIS_CLASS_SHORT_CN:
        return IRIS_CLASS_SHORT_CN[raw_name]
    if dataset_name == "wine" and raw_name in WINE_CLASS_SHORT_CN:
        return WINE_CLASS_SHORT_CN[raw_name]
    return str(raw_name)


def display_class_compact(dataset_name: str, raw_name: str) -> str:
    if dataset_name == "wine" and raw_name in WINE_CLASS_COMPACT_CN:
        return WINE_CLASS_COMPACT_CN[raw_name]
    return str(raw_name)


def display_feature_cn(dataset_name: str, feat_name: str) -> str:
    if dataset_name == "iris" and feat_name in IRIS_FEATURE_CN:
        return IRIS_FEATURE_CN[feat_name]
    if dataset_name == "wine" and feat_name in WINE_FEATURE_CN:
        return WINE_FEATURE_CN[feat_name]
    return str(feat_name)


def select_scatter_features(
    dataset_name: str,
    feature_names: list[str],
    model: LogisticRegression,
) -> tuple[str, str]:
    """为二维特征散点图挑选最具区分度的两个特征（Iris 默认使用花瓣长与花瓣宽）。"""
    if (
        dataset_name == "iris"
        and "petal length (cm)" in feature_names
        and "petal width (cm)" in feature_names
    ):
        return "petal length (cm)", "petal width (cm)"
    importance = np.linalg.norm(model.coef_, axis=0)
    top_idx = np.argsort(importance)[::-1][:2]
    return feature_names[int(top_idx[0])], feature_names[int(top_idx[1])]


def main() -> None:
    args = parse_args()
    dataset_key: str = args.dataset
    random_seed: int = args.seed
    out_dir = Path(args.output_dir).expanduser()
    if not out_dir.is_absolute():
        out_dir = (Path.cwd() / out_dir).resolve()
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    configure_matplotlib_chinese()

    # -----------------------------------------------------------------------
    # 1. 读取数据并查看单条样本
    # -----------------------------------------------------------------------
    dataset_display_name, loader = DATASET_LOADERS[dataset_key]
    bunch = loader(as_frame=True)
    df: pd.DataFrame = bunch.frame.copy()
    feature_names: list[str] = list(bunch.feature_names)
    target_names: list[str] = [str(name) for name in bunch.target_names]
    df["class_name"] = df["target"].map(lambda idx: target_names[int(idx)])

    sample_idx = 0
    sample_row = df.iloc[sample_idx]
    sample_inspection = {
        "original_index": int(sample_idx),
        "inputs": {
            feat: round(float(sample_row[feat]), 4) for feat in feature_names
        },
        "inputs_cn": {
            display_feature_cn(dataset_key, feat): round(float(sample_row[feat]), 4)
            for feat in feature_names
        },
        "target_id": int(sample_row["target"]),
        "target_name": str(sample_row["class_name"]),
        "target_name_cn": display_class_cn(dataset_key, str(sample_row["class_name"])),
    }

    print("=" * 72)
    print(f"1. 单条样本检查（数据集: {dataset_key}，第 0 条样本）")
    print("=" * 72)
    print(f"输入特征 (X，共 {len(feature_names)} 维，展示前 8 维):")
    for feat in feature_names[:8]:
        print(f"  - {display_feature_cn(dataset_key, feat)} [{feat}]: {sample_row[feat]:.4g}")
    if len(feature_names) > 8:
        print(f"  ...（其余 {len(feature_names) - 8} 个特征详见 metrics_summary.json）")
    print(
        f"预测目标标签 (y): {sample_inspection['target_id']} -> "
        f"{sample_inspection['target_name_cn']}"
    )

    # -----------------------------------------------------------------------
    # 2. 按类别分层划分：60% 训练 / 20% 验证 / 20% 测试
    # -----------------------------------------------------------------------
    X = df[feature_names]
    y = df["target"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.40,
        stratify=y,
        random_state=random_seed,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=random_seed,
    )

    def count_by_class(y_series: pd.Series) -> dict[str, int]:
        counts = y_series.value_counts().sort_index()
        return {target_names[int(k)]: int(v) for k, v in counts.items()}

    split_summary = {
        "random_seed": random_seed,
        "total_samples": int(len(df)),
        "train": {
            "count": int(len(X_train)),
            "ratio": round(len(X_train) / len(df), 4),
            "per_class": count_by_class(y_train),
        },
        "validation": {
            "count": int(len(X_val)),
            "ratio": round(len(X_val) / len(df), 4),
            "per_class": count_by_class(y_val),
        },
        "test": {
            "count": int(len(X_test)),
            "ratio": round(len(X_test) / len(df), 4),
            "per_class": count_by_class(y_test),
        },
    }

    print("\n" + "=" * 72)
    print(f"2. 分层数据集划分（random_seed = {random_seed}）")
    print("=" * 72)
    for split_name in ["train", "validation", "test"]:
        info = split_summary[split_name]
        print(
            f"  - {split_name:10s}: {info['count']:4d} 条 "
            f"({info['ratio']*100:.1f}%) | 各类别: {info['per_class']}"
        )

    # -----------------------------------------------------------------------
    # 3. 标准化：仅在训练集拟合，再变换验证集和测试集
    # -----------------------------------------------------------------------
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    scaler_params = {
        feat: {
            "mean": round(float(mean), 4),
            "std": round(float(std), 4),
        }
        for feat, mean, std in zip(feature_names, scaler.mean_, scaler.scale_)
    }

    # -----------------------------------------------------------------------
    # 4. 训练集拟合模型，验证集选择超参数 C
    # -----------------------------------------------------------------------
    val_records = []
    trained_models: dict[float, LogisticRegression] = {}
    label_ids = list(range(len(target_names)))

    for c_val in CANDIDATE_C:
        clf = LogisticRegression(
            C=c_val,
            max_iter=1000,
            random_state=random_seed,
        )
        clf.fit(X_train_scaled, y_train)
        trained_models[c_val] = clf

        train_pred = clf.predict(X_train_scaled)
        val_pred = clf.predict(X_val_scaled)
        val_proba = clf.predict_proba(X_val_scaled)

        train_acc = accuracy_score(y_train, train_pred)
        val_acc = accuracy_score(y_val, val_pred)
        val_f1 = f1_score(y_val, val_pred, average="macro")
        val_ll = log_loss(y_val, val_proba, labels=label_ids)

        val_records.append(
            {
                "C": c_val,
                "train_accuracy": round(float(train_acc), 4),
                "val_accuracy": round(float(val_acc), 4),
                "val_macro_f1": round(float(val_f1), 4),
                "val_log_loss": round(float(val_ll), 4),
            }
        )

    val_df = pd.DataFrame(val_records)
    val_df.to_csv(out_dir / "validation_results.csv", index=False)

    val_df_sorted = val_df.sort_values(
        by=["val_macro_f1", "val_accuracy", "val_log_loss"],
        ascending=[False, False, True],
    )
    best_row = val_df_sorted.iloc[0]
    best_c = float(best_row["C"])
    best_model = trained_models[best_c]

    print("\n" + "=" * 72)
    print("3. 验证集超参数选择（标准化 + L2 正则化逻辑回归）")
    print("=" * 72)
    print(val_df.to_string(index=False))
    print(
        f"\n选定最佳设置: C = {best_c} "
        f"(验证准确率 = {best_row['val_accuracy']:.4f}, "
        f"验证宏平均 F1 = {best_row['val_macro_f1']:.4f}, "
        f"验证 Log-Loss = {best_row['val_log_loss']:.4f})"
    )

    # -----------------------------------------------------------------------
    # 5. 测试集最终评估与逐条预测保存
    # -----------------------------------------------------------------------
    test_pred = best_model.predict(X_test_scaled)
    test_proba = best_model.predict_proba(X_test_scaled)

    test_acc = float(accuracy_score(y_test, test_pred))
    test_macro_f1 = float(f1_score(y_test, test_pred, average="macro"))
    test_ll = float(log_loss(y_test, test_proba, labels=label_ids))
    cm = confusion_matrix(y_test, test_pred, labels=label_ids)
    cls_report = classification_report(
        y_test,
        test_pred,
        labels=label_ids,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    cm_df = pd.DataFrame(
        cm,
        index=[f"true_{name}" for name in target_names],
        columns=[f"pred_{name}" for name in target_names],
    )
    cm_df.to_csv(out_dir / "confusion_matrix.csv")

    scatter_x_feat, scatter_y_feat = select_scatter_features(
        dataset_key, feature_names, best_model
    )

    pred_rows = []
    for test_pos, (orig_idx, feat_row) in enumerate(X_test.iterrows()):
        true_id = int(y_test.loc[orig_idx])
        pred_id = int(test_pred[test_pos])
        true_name = target_names[true_id]
        pred_name = target_names[pred_id]
        row_dict: dict[str, object] = {
            "test_row_id": test_pos + 1,
            "original_index": int(orig_idx),
        }
        # 对低维数据集保存全部原始特征；高维数据集保存前 4 维与散点图所选 2 维
        if len(feature_names) <= 15:
            for feat in feature_names:
                col_key = (
                    feat.replace(" (cm)", "_cm")
                    .replace(" ", "_")
                    .replace("/", "_")
                )
                row_dict[col_key] = round(float(feat_row[feat]), 4)
        else:
            for feat in dict.fromkeys([scatter_x_feat, scatter_y_feat] + feature_names[:4]):
                col_key = feat.replace(" ", "_").replace("/", "_")
                row_dict[col_key] = round(float(feat_row[feat]), 4)

        row_dict.update(
            {
                "true_label_id": true_id,
                "true_class": true_name,
                "pred_label_id": pred_id,
                "pred_class": pred_name,
                "pred_confidence": round(float(test_proba[test_pos, pred_id]), 4),
                "true_class_prob": round(float(test_proba[test_pos, true_id]), 4),
            }
        )
        for cls_idx, cls_name in enumerate(target_names):
            row_dict[f"prob_{cls_name}"] = round(float(test_proba[test_pos, cls_idx]), 4)

        row_dict.update(
            {
                "is_correct": bool(true_id == pred_id),
                "cm_cell": f"row={true_name}, col={pred_name}",
                "cm_cell_count": int(cm[true_id, pred_id]),
                "scatter_x": round(float(feat_row[scatter_x_feat]), 4),
                "scatter_y": round(float(feat_row[scatter_y_feat]), 4),
            }
        )
        pred_rows.append(row_dict)

    pred_df = pd.DataFrame(pred_rows)
    pred_df.to_csv(out_dir / "test_predictions.csv", index=False)

    misclassified = pred_df[~pred_df["is_correct"]]
    if len(misclassified) > 0:
        traced_sample = misclassified.iloc[0].to_dict()
        traced_type = "misclassified"
    else:
        traced_sample = pred_df.iloc[0].to_dict()
        traced_type = "correct"
    correct_df = pred_df[pred_df["is_correct"]]
    correct_example = (
        correct_df.iloc[0].to_dict() if len(correct_df) > 0 else pred_df.iloc[0].to_dict()
    )

    print("\n" + "=" * 72)
    print("4. 测试集最终表现")
    print("=" * 72)
    print(f"  测试集样本数 : {len(y_test)}")
    print(f"  测试准确率   : {test_acc:.4f} ({int((test_pred == y_test).sum())}/{len(y_test)})")
    print(f"  宏平均 F1    : {test_macro_f1:.4f}")
    print(f"  测试 Log-Loss: {test_ll:.4f}")
    print("\n混淆矩阵 (行=真实类别, 列=预测类别):")
    print(cm_df)

    print("\n" + "=" * 72)
    print("5. 测试样本 -> 混淆矩阵格子追踪示例")
    print("=" * 72)
    print(
        f"  示例样本 (test_row_id={traced_sample['test_row_id']}, "
        f"original_index={traced_sample['original_index']}, 类型={traced_type}):\n"
        f"    真实类别: {traced_sample['true_class']} (行索引 {traced_sample['true_label_id']})\n"
        f"    预测类别: {traced_sample['pred_class']} (列索引 {traced_sample['pred_label_id']})\n"
        f"    预测置信度: {traced_sample['pred_confidence']:.4f}\n"
        f"    对应混淆矩阵格子: ({traced_sample['cm_cell']}) -> 该格总计数 = {traced_sample['cm_cell_count']}"
    )

    summary = {
        "dataset": {
            "key": dataset_key,
            "name": dataset_display_name,
            "n_samples": int(len(df)),
            "n_features": int(len(feature_names)),
            "n_classes": int(len(target_names)),
            "feature_names": feature_names,
            "feature_names_cn": {
                feat: display_feature_cn(dataset_key, feat) for feat in feature_names
            },
            "target_names": target_names,
            "target_names_cn": {
                name: display_class_cn(dataset_key, name) for name in target_names
            },
            "target_names_compact": {
                name: display_class_compact(dataset_key, name) for name in target_names
            },
            "scatter_features": [scatter_x_feat, scatter_y_feat],
        },
        "output_dir": str(out_dir),
        "sample_inspection": sample_inspection,
        "split": split_summary,
        "scaler_fitted_on_train": scaler_params,
        "model": {
            "algorithm": "LogisticRegression",
            "penalty": "l2",
            "solver": best_model.solver,
            "max_iter": best_model.max_iter,
            "random_seed": random_seed,
            "candidate_C": CANDIDATE_C,
            "selected_C": best_c,
        },
        "validation_results": val_records,
        "test_metrics": {
            "n_test": int(len(y_test)),
            "n_correct": int((test_pred == y_test).sum()),
            "n_errors": int((test_pred != y_test).sum()),
            "accuracy": round(test_acc, 4),
            "macro_f1": round(test_macro_f1, 4),
            "log_loss": round(test_ll, 4),
            "per_class": {
                name: {
                    "precision": round(float(cls_report[name]["precision"]), 4),
                    "recall": round(float(cls_report[name]["recall"]), 4),
                    "f1": round(float(cls_report[name]["f1-score"]), 4),
                    "support": int(cls_report[name]["support"]),
                }
                for name in target_names
            },
        },
        "confusion_matrix": {
            "labels": target_names,
            "matrix": cm.tolist(),
        },
        "traced_test_sample": {
            "type": traced_type,
            "sample": traced_sample,
        },
        "correct_test_sample_example": correct_example,
    }

    with open(out_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    write_markdown_summary(out_dir / "metrics_summary.md", summary)

    # -----------------------------------------------------------------------
    # 6. 绘制并保存图表
    # -----------------------------------------------------------------------
    plot_confusion_matrix(fig_dir, dataset_key, cm, target_names, traced_sample)
    plot_validation_curve(fig_dir, val_df, best_c)
    plot_feature_scatter(
        fig_dir,
        dataset_key,
        X_train,
        y_train,
        X_test,
        y_test,
        test_pred,
        target_names,
        scatter_x_feat,
        scatter_y_feat,
        traced_sample,
    )

    print(f"\n所有结果已保存至: {out_dir}")


def write_markdown_summary(path: Path, summary: dict) -> None:
    """生成易读的 Markdown 实验结果摘要。"""
    ds = summary["dataset"]
    insp = summary["sample_inspection"]
    sp = summary["split"]
    tm = summary["test_metrics"]
    traced = summary["traced_test_sample"]["sample"]
    labels = summary["confusion_matrix"]["labels"]
    matrix = summary["confusion_matrix"]["matrix"]

    lines = [
        f"# {ds['name']} 逻辑回归分类实验结果汇总",
        "",
        "## 1. 单条样本检查（第 0 条样本）",
        "",
        "| 字段类型 | 特征 / 标签名称 | 数值 |",
        "| :--- | :--- | :--- |",
    ]
    for idx, (k, v) in enumerate(list(insp["inputs_cn"].items())[:8], start=1):
        lines.append(f"| 输入特征 $x_{idx}$ | {k} | `{v}` |")
    if len(insp["inputs_cn"]) > 8:
        lines.append(f"| ... | 其余 {len(insp['inputs_cn']) - 8} 维特征见 JSON | — |")
    lines.append(
        f"| **目标标签 $y$** | **类别** | `{insp['target_id']}`（{insp['target_name_cn']}） |"
    )

    lines += [
        "",
        f"## 2. 分层数据集划分（`RANDOM_SEED = {sp['random_seed']}`）",
        "",
        f"- 训练集 (Train)：`{sp['train']['count']}` 条（{sp['train']['ratio']*100:.1f}%）| 各类别：`{sp['train']['per_class']}`",
        f"- 验证集 (Validation)：`{sp['validation']['count']}` 条（{sp['validation']['ratio']*100:.1f}%）| 各类别：`{sp['validation']['per_class']}`",
        f"- 测试集 (Test)：`{sp['test']['count']}` 条（{sp['test']['ratio']*100:.1f}%）| 各类别：`{sp['test']['per_class']}`",
        "",
        "## 3. 验证集超参数选择（标准化 + L2 逻辑回归）",
        "",
        "| 参数 $C$ | 训练准确率 | 验证准确率 | 验证宏平均 F1 | 验证 Log-Loss | 选定 |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    best_c = summary["model"]["selected_C"]
    for row in summary["validation_results"]:
        mark = "✓" if float(row["C"]) == float(best_c) else ""
        lines.append(
            f"| `{row['C']}` | {row['train_accuracy']:.4f} | {row['val_accuracy']:.4f} | "
            f"{row['val_macro_f1']:.4f} | {row['val_log_loss']:.4f} | {mark} |"
        )

    lines += [
        "",
        f"## 4. 测试集最终评价（$n = {tm['n_test']}$）",
        "",
        f"- **测试准确率 (Test Accuracy)**：`{tm['accuracy']:.4f}`（{tm['n_correct']} / {tm['n_test']}）",
        f"- **测试宏平均 F1 (Macro-F1)**：`{tm['macro_f1']:.4f}`",
        f"- **测试对数损失 (Log-Loss)**：`{tm['log_loss']:.4f}`",
        "",
        "### 混淆矩阵（行 = 真实类别，列 = 预测类别）",
        "",
        "| 真实 \\ 预测 | " + " | ".join(f"`{lbl}`" for lbl in labels) + " | 合计 |",
        "| :--- | " + " | ".join(":---:" for _ in labels) + " | :---: |",
    ]
    for lbl, row_vals in zip(labels, matrix):
        lines.append(
            f"| **`{lbl}`** | " + " | ".join(str(v) for v in row_vals) + f" | {sum(row_vals)} |"
        )

    lines += [
        "",
        "## 5. 测试样本与混淆矩阵格子对应示例",
        "",
        f"- 样本定位：`test_row_id = {traced['test_row_id']}`，`original_index = {traced['original_index']}`（类型：`{summary['traced_test_sample']['type']}`）",
        f"- 真实类别：`{traced['true_class']}`（第 {int(traced['true_label_id']) + 1} 行）",
        f"- 预测类别：`{traced['pred_class']}`（第 {int(traced['pred_label_id']) + 1} 列，预测置信度 `{traced['pred_confidence']:.4f}`）",
        f"- 对应混淆矩阵格子：`({traced['cm_cell']})`，该格计数 = **`{traced['cm_cell_count']}`**",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_confusion_matrix(
    fig_dir: Path,
    dataset_key: str,
    cm: np.ndarray,
    target_names: list[str],
    traced_sample: dict,
) -> None:
    """绘制混淆矩阵热力图，并高亮追踪样本所在的格子。"""
    n_cls = len(target_names)
    fig_size = (5.6, 4.6) if n_cls <= 4 else (7.2, 6.2)
    fig, ax = plt.subplots(figsize=fig_size)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0, vmax=max(1, cm.max()) + 1)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("样本数 (Count)", fontsize=9)

    labels = [display_class_short(dataset_key, name) for name in target_names]
    ax.set_xticks(np.arange(n_cls))
    ax.set_yticks(np.arange(n_cls))
    ax.set_xticklabels(labels, fontsize=9 if n_cls <= 4 else 8)
    ax.set_yticklabels(labels, fontsize=9 if n_cls <= 4 else 8)
    ax.set_xlabel("预测类别 (Predicted Class)", fontsize=10, fontweight="bold", labelpad=8)
    ax.set_ylabel("真实类别 (True Class)", fontsize=10, fontweight="bold", labelpad=8)
    ax.set_title(f"测试集混淆矩阵 (n = {int(cm.sum())})", fontsize=11, fontweight="bold", pad=12)

    row_sums = cm.sum(axis=1, keepdims=True)
    thresh = cm.max() / 2.0

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = cm[i, j]
            pct = (count / row_sums[i, 0]) * 100.0 if row_sums[i, 0] > 0 else 0.0
            color = "white" if count > thresh else "#1f2937"
            text_str = f"{count}\n({pct:.0f}%)" if n_cls <= 5 else f"{count}"
            ax.text(
                j,
                i,
                text_str,
                ha="center",
                va="center",
                color=color,
                fontsize=10 if n_cls <= 4 else 8,
                fontweight="bold",
            )

    tr_i = int(traced_sample["true_label_id"])
    tr_j = int(traced_sample["pred_label_id"])
    rect = plt.Rectangle(
        (tr_j - 0.48, tr_i - 0.48),
        0.96,
        0.96,
        fill=False,
        edgecolor="#dc2626",
        linewidth=2.2,
        linestyle="--",
    )
    ax.add_patch(rect)
    if n_cls <= 5:
        ax.text(
            tr_j,
            tr_i + 0.36,
            f"追踪样本 #{traced_sample['original_index']}",
            ha="center",
            va="center",
            color="#dc2626",
            fontsize=7.5,
            fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=0.15", facecolor="white", edgecolor="#dc2626", alpha=0.9
            ),
        )

    fig.tight_layout()
    fig.savefig(fig_dir / "confusion_matrix.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "confusion_matrix.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_validation_curve(fig_dir: Path, val_df: pd.DataFrame, best_c: float) -> None:
    """绘制验证集超参数 C 选择曲线（准确率、宏平均 F1 与对数损失）。"""
    fig, ax1 = plt.subplots(figsize=(6.0, 3.8))
    x_pos = np.arange(len(val_df))
    c_labels = [str(c) for c in val_df["C"]]

    l1 = ax1.plot(
        x_pos,
        val_df["val_accuracy"],
        marker="o",
        linewidth=2.0,
        color="#2563eb",
        label="验证准确率 (Val Accuracy)",
    )
    l2 = ax1.plot(
        x_pos,
        val_df["val_macro_f1"],
        marker="s",
        linewidth=1.8,
        linestyle="--",
        color="#059669",
        label="验证宏平均 F1 (Val Macro-F1)",
    )
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(c_labels)
    ax1.set_xlabel("正则化强度参数 C (越大正则化越弱)", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("准确率 / 宏平均 F1", fontsize=9.5, color="#1e3a8a")
    y_min = max(0.0, float(min(val_df["val_accuracy"].min(), val_df["val_macro_f1"].min())) - 0.12)
    ax1.set_ylim(y_min, 1.05)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    ax2 = ax1.twinx()
    l3 = ax2.plot(
        x_pos,
        val_df["val_log_loss"],
        marker="^",
        linewidth=1.8,
        color="#dc2626",
        label="验证对数损失 (Val Log-Loss)",
    )
    ax2.set_ylabel("对数损失 (Log-Loss，越低越好)", fontsize=9.5, color="#991b1b")

    best_idx = int(val_df.index[val_df["C"] == best_c][0])
    ax1.axvline(best_idx, color="#6b7280", linestyle="-.", linewidth=1.2, alpha=0.8)
    annot_x = best_idx - 0.85 if best_idx >= len(val_df) - 1 else best_idx + 0.35
    annot_y = y_min + (1.0 - y_min) * 0.25
    ax1.annotate(
        f"选定 C={best_c}",
        xy=(best_idx, val_df.loc[best_idx, "val_macro_f1"]),
        xytext=(annot_x, annot_y),
        arrowprops=dict(arrowstyle="->", color="#374151", lw=1.0),
        fontsize=8.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fef3c7", edgecolor="#d97706"),
    )

    lines = l1 + l2 + l3
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="lower left", fontsize=8, frameon=True)
    ax1.set_title("验证集模型选择：不同正则化参数 C 的表现对比", fontsize=10.5, fontweight="bold", pad=10)

    fig.tight_layout()
    fig.savefig(fig_dir / "validation_curve.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "validation_curve.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_feature_scatter(
    fig_dir: Path,
    dataset_key: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    test_pred: np.ndarray,
    target_names: list[str],
    x_feat: str,
    y_feat: str,
    traced_sample: dict,
) -> None:
    """绘制两个核心特征上的训练集分布与测试集预测结果散点图。"""
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    cmap = plt.get_cmap("tab10")
    iris_colors = ["#2563eb", "#f59e0b", "#10b981"]

    for cls_id, name in enumerate(target_names):
        color = iris_colors[cls_id] if dataset_key == "iris" and cls_id < 3 else cmap(cls_id % 10)
        tr_mask = y_train == cls_id
        ax.scatter(
            X_train.loc[tr_mask, x_feat],
            X_train.loc[tr_mask, y_feat],
            c=[color],
            alpha=0.28,
            s=36,
            marker="o",
            label=f"训练集: {display_class_cn(dataset_key, name)}" if len(target_names) <= 4 else None,
        )
        te_mask = (y_test == cls_id).to_numpy()
        ax.scatter(
            X_test.iloc[te_mask][x_feat],
            X_test.iloc[te_mask][y_feat],
            c=[color],
            edgecolors="#111827",
            linewidths=0.9,
            s=65,
            marker="^",
            label=f"测试集(真实): {display_class_compact(dataset_key, name)}",
        )

    err_mask = test_pred != y_test.to_numpy()
    if err_mask.any():
        ax.scatter(
            X_test.iloc[err_mask][x_feat],
            X_test.iloc[err_mask][y_feat],
            facecolors="none",
            edgecolors="#dc2626",
            linewidths=2.0,
            s=170,
            marker="o",
            label="测试集错分样本",
            zorder=5,
        )

    tx = float(traced_sample["scatter_x"])
    ty = float(traced_sample["scatter_y"])
    x_min, x_max = float(X_train[x_feat].min()), float(X_train[x_feat].max())
    y_min, y_max = float(X_train[y_feat].min()), float(X_train[y_feat].max())
    y_span = max(1e-6, y_max - y_min)

    if dataset_key == "iris":
        annot_xytext = (5.15, 0.52)
        ax.set_ylim(-0.05, 3.05)
    elif dataset_key == "wine":
        annot_xytext = (1090.0, 0.45)
        ax.set_ylim(-0.35, y_max + y_span * 0.34)
    else:
        annot_xytext = (
            x_min + (x_max - x_min) * 0.62,
            y_min + y_span * 0.14,
        )
        ax.set_ylim(y_min - y_span * 0.12, y_max + y_span * 0.34)

    ax.annotate(
        f"追踪样本 #{traced_sample['original_index']}\n"
        f"真: {display_class_cn(dataset_key, str(traced_sample['true_class']))}\n"
        f"预: {display_class_cn(dataset_key, str(traced_sample['pred_class']))}",
        xy=(tx, ty),
        xytext=annot_xytext,
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3),
        fontsize=8,
        fontweight="bold",
        color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#fee2e2", edgecolor="#dc2626"),
        zorder=6,
    )

    ax.set_xlabel(display_feature_cn(dataset_key, x_feat), fontsize=9.5, fontweight="bold")
    ax.set_ylabel(display_feature_cn(dataset_key, y_feat), fontsize=9.5, fontweight="bold")
    ax.set_title("核心特征空间中的训练集分布与测试集预测结果", fontsize=10.5, fontweight="bold", pad=10)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(
        loc="upper left",
        fontsize=7.2 if len(target_names) <= 4 else 6.5,
        ncol=2 if len(target_names) <= 5 else 3,
        frameon=True,
        framealpha=0.95,
    )

    fig.tight_layout()
    fig.savefig(fig_dir / "feature_scatter.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "feature_scatter.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
