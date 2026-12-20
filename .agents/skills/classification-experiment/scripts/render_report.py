#!/usr/bin/env python3
"""
根据实验输出目录中的 metrics_summary.json 与 test_predictions.csv，
使用 ACM 会议中文模板 (acm_report_template.tex) 自动生成 LaTeX 报告并可选调用 XeLaTeX 编译 PDF。
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd

SKILL_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TEMPLATE = SKILL_DIR / "resources" / "acm_report_template.tex"
TINYTEX_XELATEX = Path.home() / "Library" / "TinyTeX" / "bin" / "universal-darwin" / "xelatex"


def tex_escape(text: object) -> str:
    s = str(text)
    replacements = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    return s


def find_xelatex() -> str | None:
    if TINYTEX_XELATEX.exists():
        return str(TINYTEX_XELATEX)
    return shutil.which("xelatex")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="从分类实验结果渲染 ACM 中文 LaTeX 报告并编译 PDF"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="分类实验输出目录（需包含 metrics_summary.json、test_predictions.csv 与 figures/）",
    )
    parser.add_argument(
        "--template",
        type=str,
        default=str(DEFAULT_TEMPLATE),
        help="ACM LaTeX 模板文件路径（默认: Skill 内置 acm_report_template.tex）",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="生成 .tex 后立即调用 XeLaTeX 编译两遍生成 PDF",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir).expanduser()
    if not out_dir.is_absolute():
        out_dir = (Path.cwd() / out_dir).resolve()

    summary_path = out_dir / "metrics_summary.json"
    preds_path = out_dir / "test_predictions.csv"
    template_path = Path(args.template).expanduser().resolve()

    if not summary_path.exists():
        raise FileNotFoundError(f"未找到实验汇总文件: {summary_path}")
    if not preds_path.exists():
        raise FileNotFoundError(f"未找到逐条预测文件: {preds_path}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    preds_df = pd.read_csv(preds_path)

    ds = summary["dataset"]
    insp = summary["sample_inspection"]
    sp = summary["split"]
    scaler = summary["scaler_fitted_on_train"]
    model = summary["model"]
    val_results = summary["validation_results"]
    tm = summary["test_metrics"]
    traced_info = summary["traced_test_sample"]
    traced = traced_info["sample"]

    feat_cn_map: dict[str, str] = ds.get("feature_names_cn", {})
    cls_cn_map: dict[str, str] = ds.get("target_names_cn", {})
    cls_compact_map: dict[str, str] = ds.get("target_names_compact", {})
    scatter_feats: list[str] = ds.get("scatter_features", [])

    def feat_cn(raw_feat: str) -> str:
        return feat_cn_map.get(raw_feat, raw_feat)

    def cls_cn(raw_cls: str) -> str:
        return cls_cn_map.get(raw_cls, raw_cls)

    def cls_compact(raw_cls: str) -> str:
        return cls_compact_map.get(raw_cls, raw_cls)

    # 选择展示的代表性特征（若特征多于 6 维，优先包含前 4 维与散点图所选核心 2 维，保证紧凑与关键特征可见）
    all_features: list[str] = list(ds.get("feature_names", list(scaler.keys())))
    if len(all_features) <= 6:
        shown_features = all_features
    else:
        shown_features = list(dict.fromkeys(all_features[:4] + scatter_feats))[:6]

    # 1. 单条样本行
    single_rows = []
    for raw_feat in shown_features:
        idx = all_features.index(raw_feat) + 1
        val = insp["inputs"].get(raw_feat, insp["inputs_cn"].get(feat_cn(raw_feat), ""))
        single_rows.append(f"    输入 $x_{{{idx}}}$ & {tex_escape(feat_cn(raw_feat))} & {val} \\\\")
    if len(all_features) > len(shown_features):
        rest = len(all_features) - len(shown_features)
        single_rows.append(f"    \\dots & 其余 {rest} 维特征见 JSON & — \\\\")

    # 2. 分层划分行
    def fmt_per_class(d: dict[str, int]) -> str:
        items = list(d.items())
        if len(items) <= 4:
            return "，".join(f"{tex_escape(cls_compact(k))}: {v}" for k, v in items)
        return f"共 {len(items)} 类，每类 {min(d.values())}--{max(d.values())} 条"

    split_rows = [
        f"    训练集 (Train) & {sp['train']['count']} & {sp['train']['ratio']*100:.1f}\\% & {fmt_per_class(sp['train']['per_class'])} \\\\",
        f"    验证集 (Val)   & {sp['validation']['count']} & {sp['validation']['ratio']*100:.1f}\\% & {fmt_per_class(sp['validation']['per_class'])} \\\\",
        f"    测试集 (Test)  & {sp['test']['count']} & {sp['test']['ratio']*100:.1f}\\% & {fmt_per_class(sp['test']['per_class'])} \\\\",
        f"    \\midrule",
        f"    \\textbf{{总计}} & \\textbf{{{sp['total_samples']}}} & \\textbf{{100.0\\%}} & 共 {ds['n_classes']} 个类别 \\\\",
    ]

    # 3. 标准化参数行（与表 1 保持一致的关键特征集合）
    scaler_rows = []
    for raw_feat in shown_features:
        stats = scaler[raw_feat]
        scaler_rows.append(
            f"    {tex_escape(feat_cn(raw_feat))} & {stats['mean']:.4f} & {stats['std']:.4f} \\\\"
        )
    if len(scaler) > len(shown_features):
        scaler_rows.append(f"    \\dots（其余 {len(scaler) - len(shown_features)} 维见 JSON） & — & — \\\\")

    # 4. 验证集对比行
    best_c = float(model["selected_C"])
    best_val_row = next(r for r in val_results if float(r["C"]) == best_c)
    val_rows = []
    for row in val_results:
        is_best = float(row["C"]) == best_c
        vals = [
            f"{row['C']}",
            f"{row['train_accuracy']:.4f}",
            f"{row['val_accuracy']:.4f}",
            f"{row['val_macro_f1']:.4f}",
            f"{row['val_log_loss']:.4f}",
        ]
        if is_best:
            vals = [f"\\textbf{{{v}}}" for v in vals]
        val_rows.append("    " + " & ".join(vals) + r" \\")

    # 5. 测试集各类别指标行
    test_metric_rows = []
    for cls_name, metrics in tm["per_class"].items():
        test_metric_rows.append(
            f"    {tex_escape(cls_cn(cls_name))} & {metrics['precision']:.4f} & "
            f"{metrics['recall']:.4f} & {metrics['f1']:.4f} & {metrics['support']} \\\\"
        )

    # 6. 追踪样本表（单栏紧凑版：错分样本前 3 条 + 正确样本前 2 条）
    mis_df = preds_df[~preds_df["is_correct"]].head(3)
    cor_df = preds_df[preds_df["is_correct"]].head(2)
    trace_subset = pd.concat([mis_df, cor_df], ignore_index=True)
    trace_rows = []
    for _, r in trace_subset.iterrows():
        is_traced = int(r["original_index"]) == int(traced["original_index"])
        ok_str = "正确" if bool(r["is_correct"]) else "错分"
        row_cells = [
            str(int(r["test_row_id"])),
            f"\\#{int(r['original_index'])}",
            tex_escape(cls_compact(str(r["true_class"]))),
            tex_escape(cls_compact(str(r["pred_class"]))),
            f"{float(r['pred_confidence']):.4f}",
            ok_str,
            str(int(r["cm_cell_count"])),
        ]
        if is_traced:
            row_cells[0] = f"\\textbf{{{row_cells[0]}}}"
            row_cells[1] = f"\\textbf{{{row_cells[1]}}}"
            row_cells[4] = f"\\textbf{{{row_cells[4]}}}"
            row_cells[5] = f"\\textbf{{{row_cells[5]}}}"
        trace_rows.append("    " + " & ".join(row_cells) + r" \\")

    clean_title = str(ds["name"]).split(" (load_")[0]
    scatter_pair_cn = "与".join(tex_escape(feat_cn(f)) for f in scatter_feats[:2])

    replacements = {
        "@@DATASET_TITLE@@": tex_escape(clean_title),
        "@@DATASET_KEY@@": tex_escape(ds["key"]),
        "@@OUTPUT_DIR_ESC@@": tex_escape(out_dir.name),
        "@@N_SAMPLES@@": str(ds["n_samples"]),
        "@@N_FEATURES@@": str(ds["n_features"]),
        "@@N_CLASSES@@": str(ds["n_classes"]),
        "@@RANDOM_SEED@@": str(sp["random_seed"]),
        "@@N_TRAIN@@": str(sp["train"]["count"]),
        "@@TRAIN_PCT@@": f"{sp['train']['ratio']*100:.1f}",
        "@@N_VAL@@": str(sp["validation"]["count"]),
        "@@VAL_PCT@@": f"{sp['validation']['ratio']*100:.1f}",
        "@@N_TEST@@": str(sp["test"]["count"]),
        "@@TEST_PCT@@": f"{sp['test']['ratio']*100:.1f}",
        "@@BEST_C@@": str(model["selected_C"]),
        "@@VAL_ACC_PCT@@": f"{best_val_row['val_accuracy']*100:.2f}",
        "@@VAL_F1@@": f"{best_val_row['val_macro_f1']:.4f}",
        "@@TEST_ACC@@": f"{tm['accuracy']:.4f}",
        "@@TEST_ACC_PCT@@": f"{tm['accuracy']*100:.2f}",
        "@@TEST_F1@@": f"{tm['macro_f1']:.4f}",
        "@@TEST_LOGLOSS@@": f"{tm['log_loss']:.4f}",
        "@@N_CORRECT@@": str(tm["n_correct"]),
        "@@SINGLE_SAMPLE_ROWS@@": "\n".join(single_rows),
        "@@SAMPLE0_TARGET@@": tex_escape(f"{insp['target_id']}（{insp['target_name_cn']}）"),
        "@@SPLIT_ROWS@@": "\n".join(split_rows),
        "@@SCALER_ROWS@@": "\n".join(scaler_rows),
        "@@VAL_ROWS@@": "\n".join(val_rows),
        "@@TEST_METRIC_ROWS@@": "\n".join(test_metric_rows),
        "@@TRACE_ROWS@@": "\n".join(trace_rows),
        "@@TRACED_ROW_ID@@": str(int(traced["test_row_id"])),
        "@@TRACED_ORIG_IDX@@": str(int(traced["original_index"])),
        "@@TRACED_TYPE_CN@@": "错分样本" if traced_info["type"] == "misclassified" else "正确样本",
        "@@TRACED_TRUE_CLASS@@": tex_escape(cls_cn(str(traced["true_class"]))),
        "@@TRACED_TRUE_ROW@@": str(int(traced["true_label_id"]) + 1),
        "@@TRACED_PRED_CLASS@@": tex_escape(cls_cn(str(traced["pred_class"]))),
        "@@TRACED_PRED_COL@@": str(int(traced["pred_label_id"]) + 1),
        "@@TRACED_CONF@@": f"{float(traced['pred_confidence']):.4f}",
        "@@TRACED_CM_COUNT@@": str(int(traced["cm_cell_count"])),
        "@@SCATTER_FEATURES_CN@@": scatter_pair_cn,
    }

    tex_content = template_path.read_text(encoding="utf-8")
    for token, value in replacements.items():
        tex_content = tex_content.replace(token, value)

    report_dir = out_dir / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    tex_path = report_dir / "experiment_report.tex"
    tex_path.write_text(tex_content, encoding="utf-8")
    print(f"已生成 LaTeX 报告源码: {tex_path}")

    if args.compile:
        xelatex = find_xelatex()
        if not xelatex:
            raise RuntimeError(
                "未找到 xelatex（请检查 ~/Library/TinyTeX/bin/universal-darwin/xelatex 或系统 PATH）"
            )
        for pass_num in (1, 2):
            print(f"正在执行 XeLaTeX 第 {pass_num} 遍编译...")
            proc = subprocess.run(
                [xelatex, "-interaction=nonstopmode", tex_path.name],
                cwd=report_dir,
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                print(proc.stdout[-2000:])
                print(proc.stderr[-1000:])
                raise RuntimeError(f"XeLaTeX 第 {pass_num} 遍编译失败（退出码 {proc.returncode}）")
        pdf_path = report_dir / "experiment_report.pdf"
        print(f"PDF 编译完成: {pdf_path}")


if __name__ == "__main__":
    main()
