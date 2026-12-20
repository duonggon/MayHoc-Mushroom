"""
run_evaluation.py — Nhóm 5 (UCI Mushroom) | Thành viên 4 (SV4: Đánh giá mô hình)

Chạy toàn bộ quy trình đánh giá SV4 từ kết quả bàn giao của SV1, SV2, SV3:
1. Kiểm tra toàn vẹn SHA-256 dữ liệu gốc, manifest, và 103.984 dự đoán OOF.
2. Tính đầy đủ chỉ số (Accuracy, Precision, Recall, F1, F2, Macro-F1, Weighted-F1,
   Balanced Accuracy, ROC-AUC, PR-AUC, Brier Score, Mean Cost) cho 16 cấu hình SV3
   và đối chứng Always-p (luôn dự đoán lớp p = 1).
3. Vẽ Confusion Matrix, ROC Curve, PR Curve, Calibration Plot, Threshold-Cost Curve,
   và Subgroup Evaluation chart.
4. So sánh ngưỡng 0.5, ngưỡng tối ưu chi phí (10*FN + FP)/N, và ngưỡng ưu tiên Recall
   (cả OOF và nested theo fold).
5. Phân tích lỗi (FN, FP) nối với thuộc tính gốc của nấm + ghi nhận audit của SV3.
6. Đánh giá theo 4 nhóm dữ liệu: odor, cap-color, habitat, stalk-root (thiếu/đủ).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_recall_curve, roc_curve

# Đường dẫn nội bộ
BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_PATH = BASE_DIR / "data" / "agaricus-lepiota.data"
SV3_DIR = BASE_DIR.parent / "Mo hinh tu lam" / "Mo hinh tu lam" / "SV3_new_Ket_qua"
OUT_DIR = BASE_DIR / "SV4_Ket_qua"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(BASE_DIR))
import decision_rule as dr  # noqa: E402

# Cấu hình đồ thị gọn gàng, hỗ trợ tiếng Việt Unicode
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

COLUMN_NAMES = [
    "class",
    "cap-shape", "cap-surface", "cap-color", "bruises", "odor",
    "gill-attachment", "gill-spacing", "gill-size", "gill-color",
    "stalk-shape", "stalk-root",
    "stalk-surface-above-ring", "stalk-surface-below-ring",
    "stalk-color-above-ring", "stalk-color-below-ring",
    "veil-type", "veil-color", "ring-number", "ring-type",
    "spore-print-color", "population", "habitat",
]

C_FN = 10.0
C_FP = 1.0
RECALL_TARGET = 0.999

# Nhật ký: biểu đồ nào chứa mô hình nào (phục vụ kiểm chứng tự động)
FIG_MANIFEST: Dict[str, dict] = {}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_normalized(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n").strip()
    return hashlib.sha256(raw).hexdigest()


def load_and_verify() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict, pd.DataFrame]:
    protocol = json.loads((SV3_DIR / "protocol.json").read_text(encoding="utf-8"))
    manifest = pd.read_csv(SV3_DIR / "split_manifest.csv", encoding="utf-8-sig")
    preds = pd.read_csv(SV3_DIR / "validation_predictions.csv")
    audit = pd.read_csv(SV3_DIR / "audit_development.csv")

    # 1. Xác minh SHA-256 dữ liệu gốc & manifest
    raw_hash = sha256_file(RAW_DATA_PATH)
    norm_hash = sha256_normalized(RAW_DATA_PATH)
    manifest_hash = sha256_file(SV3_DIR / "split_manifest.csv")

    assert raw_hash == protocol["data_sha256_raw"], f"Raw hash mismatch: {raw_hash}"
    assert norm_hash == protocol["data_sha256_normalized"], f"Normalized hash mismatch: {norm_hash}"
    assert manifest_hash == protocol["split_manifest_sha256"], f"Manifest hash mismatch: {manifest_hash}"

    # 2. Đọc dữ liệu gốc 8.124 dòng, row_id = 0..8123
    raw_df = pd.read_csv(RAW_DATA_PATH, header=None, names=COLUMN_NAMES, dtype=str)
    assert len(raw_df) == 8124, f"Expected 8124 rows, got {len(raw_df)}"
    raw_df["row_id"] = np.arange(len(raw_df))
    raw_df["y_true_raw"] = (raw_df["class"] == "p").astype(int)
    raw_df["stalk_root_status"] = np.where(raw_df["stalk-root"] == "?", "missing (?)", "present")

    # 3. CHỈ giữ đúng 6.499 dòng development (test 1.625 dòng bị khóa kín)
    dev_manifest = manifest[manifest["split"] == "development"].copy()
    assert len(dev_manifest) == 6499, f"Expected 6499 dev rows, got {len(dev_manifest)}"
    assert (dev_manifest["fold"].between(0, 4)).all(), "Invalid fold values in manifest"
    test_count = int((manifest["split"] == "test").sum())
    assert test_count == 1625, f"Expected 1625 test rows locked, got {test_count}"

    dev_df = dev_manifest.merge(raw_df, on="row_id", how="inner", validate="one_to_one")
    assert len(dev_df) == 6499, "Merge with raw data failed"

    # 4. Kiểm tra toàn vẹn validation_predictions.csv
    expected_rows = 6499 * 16
    assert len(preds) == expected_rows, f"Expected {expected_rows} pred rows, got {len(preds)}"

    groups = list(preds.groupby(["feature_set", "model", "variant"]))
    assert len(groups) == 16, f"Expected 16 configs, got {len(groups)}"

    dev_lookup = dev_df.set_index("row_id")[["fold", "y_true_raw"]]
    for (fset, model, variant), g in groups:
        assert len(g) == 6499, f"Config {fset}/{model}/{variant} has {len(g)} rows"
        assert g["row_id"].nunique() == 6499, f"Duplicate row_id in {fset}/{model}/{variant}"
        joined = g.merge(dev_lookup.reset_index(), on="row_id", how="inner", suffixes=("_x", "_y"))
        assert len(joined) == 6499, f"row_id outside development in {fset}/{model}/{variant}"
        assert (joined["fold_x"] == joined["fold_y"]).all(), f"Fold mismatch in {fset}/{model}/{variant}"
        assert (joined["y_true"] == joined["y_true_raw"]).all(), f"y_true mismatch in {fset}/{model}/{variant}"
        assert joined["score"].between(0.0, 1.0).all(), f"Score out of [0,1] in {fset}/{model}/{variant}"

    print("[OK] Xác minh toàn vẹn SHA-256, 6.499 row_id development, 5 fold và 16 cấu hình thành công!")
    return dev_df, manifest, preds, protocol, audit


def add_always_p_baseline(preds: pd.DataFrame, dev_df: pd.DataFrame) -> pd.DataFrame:
    """Thêm đối chứng Always-p (luôn dự đoán lớp dương p = 1, score = 1.0)."""
    base_rows = []
    for fset in ["T3_full", "T2_early"]:
        sub = dev_df[["row_id", "fold", "y_true_raw"]].copy()
        sub = sub.rename(columns={"y_true_raw": "y_true"})
        sub["model"] = "AlwaysPBaseline"
        sub["feature_set"] = fset
        sub["variant"] = "always_p"
        sub["y_pred"] = 1
        sub["score"] = 1.0
        base_rows.append(sub)
    return pd.concat([preds] + base_rows, ignore_index=True)


def compute_metrics_tables(preds_all: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    oof_rows: List[Dict[str, object]] = []
    fold_rows: List[Dict[str, object]] = []

    metric_cols_for_std = [
        "accuracy", "precision_p", "recall_p", "f1_p", "f2_p",
        "macro_f1", "weighted_f1", "balanced_accuracy",
        "roc_auc", "pr_auc", "brier", "mean_cost",
    ]

    for (fset, model, variant), g in preds_all.groupby(["feature_set", "model", "variant"], sort=False):
        m_oof = dr.compute_binary_metrics(
            g["y_true"].values, g["score"].values, threshold=0.5, y_pred=g["y_pred"].values, c_fn=C_FN, c_fp=C_FP
        )
        per_fold_list = []
        for fold, gf in g.groupby("fold"):
            mf = dr.compute_binary_metrics(
                gf["y_true"].values, gf["score"].values, threshold=0.5, y_pred=gf["y_pred"].values, c_fn=C_FN, c_fp=C_FP
            )
            mf.update({"feature_set": fset, "model": model, "variant": variant, "fold": int(fold)})
            per_fold_list.append(mf)
            fold_rows.append(mf)

        df_f = pd.DataFrame(per_fold_list)
        row: Dict[str, object] = {
            "feature_set": fset,
            "model": model,
            "variant": variant,
            "config_id": f"{model}__{variant}",
            "n_samples": m_oof["n_samples"],
            "TN_oof": m_oof["TN"],
            "FP_oof": m_oof["FP"],
            "FN_oof": m_oof["FN"],
            "TP_oof": m_oof["TP"],
            "accuracy_oof": m_oof["accuracy"],
            "precision_p_oof": m_oof["precision_p"],
            "recall_p_oof": m_oof["recall_p"],
            "f1_p_oof": m_oof["f1_p"],
            "f2_p_oof": m_oof["f2_p"],
            "macro_f1_oof": m_oof["macro_f1"],
            "weighted_f1_oof": m_oof["weighted_f1"],
            "balanced_accuracy_oof": m_oof["balanced_accuracy"],
            "roc_auc_oof": m_oof["roc_auc"],
            "pr_auc_oof": m_oof["pr_auc"],
            "brier_oof": m_oof["brier"],
            "mean_cost_oof": m_oof["mean_cost"],
            "total_cost_oof": m_oof["total_cost"],
        }
        for c in metric_cols_for_std:
            row[f"{c}_mean"] = float(df_f[c].mean())
            row[f"{c}_std"] = float(df_f[c].std(ddof=1))
        oof_rows.append(row)

    metrics_df = pd.DataFrame(oof_rows).sort_values(
        by=["feature_set", "f2_p_oof", "FN_oof", "brier_oof"],
        ascending=[False, False, True, True],
    ).reset_index(drop=True)
    fold_df = pd.DataFrame(fold_rows)
    return metrics_df, fold_df


def plot_confusion_matrices(preds_all: pd.DataFrame, feature_set: str, out_path: Path) -> None:
    targets = [
        ("RandomForest", "balanced", "RandomForest (balanced)"),
        ("DecisionTree", "balanced", "DecisionTree (balanced)"),
        ("LogisticRegression", "balanced", "LogisticRegression (balanced)"),
        ("BernoulliNB", "default", "BernoulliNB (default)"),
        ("DummyClassifier", "default", "DummyClassifier (prior)"),
        ("AlwaysPBaseline", "always_p", "Always-p Baseline"),
    ]
    FIG_MANIFEST[out_path.name] = {
        "type": "confusion_matrix",
        "feature_sets": [feature_set],
        "models": [f"{m}__{v}" for m, v, _ in targets],
    }
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2))
    fig.suptitle(f"Ma trận nhầm lẫn (Confusion Matrix) — OOF Development | {feature_set}", fontsize=13.5, fontweight="bold")
    for ax, (model, variant, title) in zip(axes.ravel(), targets):
        sub = preds_all[
            (preds_all["feature_set"] == feature_set)
            & (preds_all["model"] == model)
            & (preds_all["variant"] == variant)
        ]
        cm = confusion_matrix(sub["y_true"], sub["y_pred"], labels=[0, 1])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["e (0)", "p (1)"])
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        tn, fp, fn, tp = cm.ravel()
        cost = (C_FN * fn + C_FP * fp) / len(sub)
        ax.set_title(f"{title}\nFN={fn}, FP={fp}, cost={cost:.4f}", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Dự đoán")
        ax.set_ylabel("Thực tế")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_roc_pr_curves(preds_all: pd.DataFrame, out_path: Path) -> None:
    curve_models = [
        ("RandomForest", "balanced", "RandomForest (bal)", "#1f77b4", "-"),
        ("DecisionTree", "balanced", "DecisionTree (bal)", "#2ca02c", "--"),
        ("LogisticRegression", "balanced", "LogisticReg (bal)", "#ff7f0e", "-."),
        ("BernoulliNB", "default", "BernoulliNB", "#d62728", ":"),
        ("DummyClassifier", "default", "Dummy (prior)", "#7f7f7f", "-"),
        ("AlwaysPBaseline", "always_p", "Always-p", "#9467bd", "--"),
    ]
    FIG_MANIFEST[out_path.name] = {
        "type": "roc_pr_overlay",
        "feature_sets": ["T3_full", "T2_early"],
        "models": [f"{m}__{v}" for m, v, *_ in curve_models],
    }
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle("Đường cong ROC & Precision–Recall (OOF 6.499 mẫu development)", fontsize=14, fontweight="bold")

    for row_idx, fset in enumerate(["T3_full", "T2_early"]):
        ax_roc = axes[row_idx, 0]
        ax_pr = axes[row_idx, 1]
        for model, variant, label, color, ls in curve_models:
            sub = preds_all[
                (preds_all["feature_set"] == fset)
                & (preds_all["model"] == model)
                & (preds_all["variant"] == variant)
            ]
            y_t = sub["y_true"].values
            s = sub["score"].values
            m = dr.compute_binary_metrics(y_t, s, threshold=0.5, y_pred=sub["y_pred"].values)

            fpr, tpr, _ = roc_curve(y_t, s)
            ax_roc.plot(fpr, tpr, label=f"{label} (AUC={m['roc_auc']:.5f})", color=color, linestyle=ls, lw=2)

            prec, rec, _ = precision_recall_curve(y_t, s)
            ax_pr.plot(rec, prec, label=f"{label} (AP={m['pr_auc']:.5f})", color=color, linestyle=ls, lw=2)

        ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.35, lw=1)
        ax_roc.set_title(f"ROC Curve — {fset}", fontsize=11.5, fontweight="bold")
        ax_roc.set_xlabel("False Positive Rate (FPR)")
        ax_roc.set_ylabel("True Positive Rate (Recall p)")
        ax_roc.legend(loc="lower right", fontsize=8.5)
        ax_roc.grid(alpha=0.25)

        ax_pr.axhline(y=3133 / 6499, color="k", linestyle="--", alpha=0.35, lw=1, label="Tỷ lệ lớp p (0.482)")
        ax_pr.set_title(f"Precision–Recall Curve — {fset}", fontsize=11.5, fontweight="bold")
        ax_pr.set_xlabel("Recall (lớp p)")
        ax_pr.set_ylabel("Precision (lớp p)")
        ax_pr.set_ylim(0.4, 1.02)
        ax_pr.legend(loc="lower left", fontsize=8.5)
        ax_pr.grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def compute_calibration_bins(preds_all: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    """Bảng số liệu Reliability Diagram (10 bin đều) cho mọi cấu hình — bằng chứng dạng số cho Calibration Plot."""
    rows = []
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for (fset, model, variant), g in preds_all.groupby(["feature_set", "model", "variant"], sort=False):
        s = g["score"].to_numpy(dtype=float)
        y = g["y_true"].to_numpy(dtype=int)
        idx = np.clip(np.digitize(s, edges[1:-1], right=False), 0, n_bins - 1)
        for b in range(n_bins):
            mask = idx == b
            n_b = int(mask.sum())
            rows.append({
                "feature_set": fset, "model": model, "variant": variant,
                "bin": b, "bin_low": float(edges[b]), "bin_high": float(edges[b + 1]),
                "n_in_bin": n_b,
                "mean_score": float(s[mask].mean()) if n_b else float("nan"),
                "frac_positive": float(y[mask].mean()) if n_b else float("nan"),
                "abs_gap": float(abs(s[mask].mean() - y[mask].mean())) if n_b else float("nan"),
            })
    df = pd.DataFrame(rows)
    return df


def plot_calibration(preds_all: pd.DataFrame, metrics_df: pd.DataFrame, out_path: Path) -> None:
    cal_models = [
        ("RandomForest", "balanced", "RandomForest (bal)", "#1f77b4", "o"),
        ("DecisionTree", "balanced", "DecisionTree (bal)", "#2ca02c", "s"),
        ("LogisticRegression", "balanced", "LogisticReg (bal)", "#ff7f0e", "^"),
        ("BernoulliNB", "default", "BernoulliNB", "#d62728", "D"),
    ]
    FIG_MANIFEST[out_path.name] = {
        "type": "calibration_reliability",
        "feature_sets": ["T3_full", "T2_early"],
        "models": [f"{m}__{v}" for m, v, *_ in cal_models],
    }
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    fig.suptitle("Hiệu chỉnh xác suất (Calibration Plot) & Brier Score — OOF Development", fontsize=13.5, fontweight="bold")

    for i, fset in enumerate(["T3_full", "T2_early"]):
        ax = axes[i]
        ax.plot([0, 1], [0, 1], "k--", label="Hiệu chỉnh hoàn hảo", alpha=0.55)
        for model, variant, label, color, marker in cal_models:
            sub = preds_all[
                (preds_all["feature_set"] == fset)
                & (preds_all["model"] == model)
                & (preds_all["variant"] == variant)
            ]
            prob_true, prob_pred = calibration_curve(sub["y_true"], sub["score"], n_bins=10, strategy="uniform")
            brier = dr.compute_binary_metrics(sub["y_true"], sub["score"], y_pred=sub["y_pred"])["brier"]
            ax.plot(prob_pred, prob_true, marker=marker, color=color, lw=1.8, markersize=5, label=f"{label} (Brier={brier:.5f})")
        ax.set_title(f"Reliability Diagram — {fset}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Xác suất dự đoán trung bình")
        ax.set_ylabel("Tỷ lệ dương thực tế (p)")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.25)

    # Bar chart Brier Score so sánh T3 vs T2 (bỏ Dummy/AlwaysP vì quá lớn để nhìn rõ mô hình chính)
    ax_b = axes[2]
    b_models = ["RandomForest__balanced", "RandomForest__default", "DecisionTree__balanced",
                "LogisticRegression__balanced", "LogisticRegression__default", "BernoulliNB__default"]
    short_labels = ["RF\n(bal)", "RF\n(def)", "DT\n(bal)", "LR\n(bal)", "LR\n(def)", "BNB\n(def)"]
    t3_vals = [float(metrics_df.loc[(metrics_df.feature_set == "T3_full") & (metrics_df.config_id == c), "brier_oof"].iloc[0]) for c in b_models]
    t2_vals = [float(metrics_df.loc[(metrics_df.feature_set == "T2_early") & (metrics_df.config_id == c), "brier_oof"].iloc[0]) for c in b_models]

    x = np.arange(len(b_models))
    w = 0.36
    ax_b.bar(x - w / 2, t3_vals, w, label="T3_full", color="#1f77b4")
    ax_b.bar(x + w / 2, t2_vals, w, label="T2_early", color="#ff7f0e")
    ax_b.set_yscale("log")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(short_labels, fontsize=8.5)
    ax_b.set_ylabel("Brier Score (thang log, thấp hơn là tốt)")
    ax_b.set_title("So sánh Brier Score (T3 vs T2)", fontsize=11, fontweight="bold")
    ax_b.legend(fontsize=8.5)
    ax_b.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def compute_thresholds_and_plot(preds: pd.DataFrame, out_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    oof_rows = []
    nested_summary_rows = []
    nested_fold_rows = []

    for (fset, model, variant), g in preds.groupby(["feature_set", "model", "variant"], sort=False):
        comp = dr.compare_decision_rules(
            g["y_true"].values, g["score"].values,
            default_threshold=0.5, min_recall=RECALL_TARGET, c_fn=C_FN, c_fp=C_FP
        )
        comp["feature_set"] = fset
        comp["model"] = model
        comp["variant"] = variant
        oof_rows.append(comp)

        pf, sm = dr.evaluate_nested_oof_thresholds(
            g, fold_col="fold", y_col="y_true", score_col="score",
            c_fn=C_FN, c_fp=C_FP, min_recall=RECALL_TARGET
        )
        pf["feature_set"] = fset
        pf["model"] = model
        pf["variant"] = variant
        sm["feature_set"] = fset
        sm["model"] = model
        sm["variant"] = variant
        nested_fold_rows.append(pf)
        nested_summary_rows.append(sm)

    thr_oof = pd.concat(oof_rows, ignore_index=True)
    thr_nested_fold = pd.concat(nested_fold_rows, ignore_index=True)
    thr_nested_summary = pd.concat(nested_summary_rows, ignore_index=True)

    # Biểu đồ chi phí & Recall theo ngưỡng cho 3 mô hình tiêu biểu trên T3_full và T2_early
    plot_models = [
        ("LogisticRegression", "balanced", "LogisticRegression (bal)"),
        ("RandomForest", "balanced", "RandomForest (bal)"),
        ("BernoulliNB", "default", "BernoulliNB (def)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6))
    fig.suptitle("Chi phí sai sót (10×FN + FP)/N và Recall(p) theo ngưỡng dự đoán", fontsize=13.5, fontweight="bold")
    grid = np.linspace(0.01, 0.99, 99)

    for r_idx, fset in enumerate(["T3_full", "T2_early"]):
        for c_idx, (model, variant, title) in enumerate(plot_models):
            ax = axes[r_idx, c_idx]
            sub = preds[
                (preds["feature_set"] == fset)
                & (preds["model"] == model)
                & (preds["variant"] == variant)
            ]
            df_g = dr.evaluate_threshold_grid(sub["y_true"].values, sub["score"].values, thresholds=grid, c_fn=C_FN, c_fp=C_FP)
            best_cost = dr.select_cost_optimal_threshold(sub["y_true"].values, sub["score"].values, thresholds=grid, c_fn=C_FN, c_fp=C_FP)

            color_cost = "#d62728"
            color_rec = "#1f77b4"
            ax.plot(df_g["threshold"], df_g["mean_cost"], color=color_cost, lw=2, label="Mean cost")
            ax.axvline(0.5, color="gray", linestyle="--", lw=1.2, label="Ngưỡng 0.5")
            ax.axvline(best_cost["threshold"], color="#2ca02c", linestyle="-.", lw=1.4, label=f"Tối ưu ({best_cost['threshold']:.2f})")
            ax.set_xlabel("Ngưỡng xác suất (threshold)")
            ax.set_ylabel("Mean cost", color=color_cost)
            ax.tick_params(axis="y", labelcolor=color_cost)
            ax.set_title(f"{title} — {fset}", fontsize=10.5, fontweight="bold")
            ax.grid(alpha=0.25)

            ax2 = ax.twinx()
            ax2.plot(df_g["threshold"], df_g["recall_p"], color=color_rec, lw=1.6, linestyle=":", label="Recall(p)")
            ax2.set_ylabel("Recall(p)", color=color_rec)
            ax2.tick_params(axis="y", labelcolor=color_rec)
            ax2.set_ylim(0.5, 1.03)

            if r_idx == 0 and c_idx == 0:
                h1, l1 = ax.get_legend_handles_labels()
                h2, l2 = ax2.get_legend_handles_labels()
                ax.legend(h1 + h2, l1 + l2, loc="upper center", fontsize=7.5)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    return thr_oof, thr_nested_summary, thr_nested_fold


ERROR_ATTR_COLS = [
    "row_id", "class", "odor", "spore-print-color", "cap-color",
    "cap-shape", "gill-size", "gill-color", "stalk-root",
    "stalk_root_status", "ring-type", "population", "habitat",
]
ERROR_FOCUS_MODELS = ["RandomForest", "DecisionTree", "LogisticRegression", "BernoulliNB"]
PROFILE_ATTRS = ["odor", "spore-print-color", "gill-size", "stalk_root_status", "habitat", "cap-color"]


def compute_error_analysis(preds: pd.DataFrame, dev_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Liệt kê mọi ca FN/FP (nối thuộc tính gốc theo row_id), tóm tắt theo cấu hình và hồ sơ đặc điểm lỗi."""
    sub_all = preds[preds["model"].isin(ERROR_FOCUS_MODELS)].copy()
    sub = sub_all[sub_all["y_true"] != sub_all["y_pred"]].copy()
    sub["error_type"] = np.where((sub["y_true"] == 1) & (sub["y_pred"] == 0), "FN (bỏ sót p)", "FP (báo nhầm e)")
    err_df = sub.merge(dev_df[ERROR_ATTR_COLS], on="row_id", how="left", validate="many_to_one")
    err_df = err_df.sort_values(by=["feature_set", "model", "variant", "error_type", "score"]).reset_index(drop=True)

    summary_rows = []
    # Duyệt theo MỌI cấu hình (kể cả cấu hình 0 lỗi như RandomForest) để không bỏ sót dòng
    for (fset, model, variant), _g in sub_all.groupby(["feature_set", "model", "variant"]):
        g = err_df[(err_df.feature_set == fset) & (err_df.model == model) & (err_df.variant == variant)]
        fn_g = g[g["error_type"].str.startswith("FN")]
        fp_g = g[g["error_type"].str.startswith("FP")]
        n_fn = int(len(fn_g))
        both = int(((fn_g["odor"] == "n") & fn_g["spore-print-color"].isin(["r", "w"])).sum())
        summary_rows.append({
            "feature_set": fset,
            "model": model,
            "variant": variant,
            "total_errors": int(len(g)),
            "FN": n_fn,
            "FP": int(len(fp_g)),
            "FN_odor_n": int((fn_g["odor"] == "n").sum()),
            "FN_spore_r_or_w": int(fn_g["spore-print-color"].isin(["r", "w"]).sum()),
            "FN_odor_n_and_spore_rw": both,
            "share_FN_odor_n_and_spore_rw": (both / n_fn) if n_fn else float("nan"),
            "FN_odor_foul_type_(p,c,f,y,s,m)": int(fn_g["odor"].isin(["p", "c", "f", "y", "s", "m"]).sum()),
            "FN_stalk_missing": int((fn_g["stalk-root"] == "?").sum()),
            "FN_score_median": float(fn_g["score"].median()) if n_fn else float("nan"),
            "FP_odor_n": int((fp_g["odor"] == "n").sum()),
            "top_FN_odor": json.dumps(fn_g["odor"].value_counts().head(4).to_dict()),
            "top_FN_spore": json.dumps(fn_g["spore-print-color"].value_counts().head(4).to_dict()),
            "top_FP_spore": json.dumps(fp_g["spore-print-color"].value_counts().head(4).to_dict()),
        })
    err_summary = pd.DataFrame(summary_rows)

    # Hồ sơ đặc điểm lỗi: tỷ lệ mỗi giá trị thuộc tính trong nhóm FN / FP so với toàn bộ mẫu p / e
    dev_p = dev_df[dev_df["y_true_raw"] == 1]
    dev_e = dev_df[dev_df["y_true_raw"] == 0]
    prof_rows = []
    for (fset, model, variant, etype), g in err_df.groupby(["feature_set", "model", "variant", "error_type"]):
        ref = dev_p if etype.startswith("FN") else dev_e
        for attr in PROFILE_ATTRS:
            vc = g[attr].value_counts()
            ref_vc = ref[attr].value_counts(normalize=True)
            for val, cnt in vc.items():
                prof_rows.append({
                    "feature_set": fset, "model": model, "variant": variant, "error_type": etype,
                    "attribute": attr, "value": val, "count_in_errors": int(cnt),
                    "share_in_errors": float(cnt / len(g)),
                    "share_in_reference_class": float(ref_vc.get(val, 0.0)),
                })
    err_profile = pd.DataFrame(prof_rows)
    return err_df, err_summary, err_profile


def compute_subgroup_evaluation(preds: pd.DataFrame, dev_df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    subgroup_cols = ["odor", "cap-color", "habitat", "stalk_root_status"]
    # Đánh giá nhóm cho TOÀN BỘ 16 cấu hình của SV3 (từng cấu hình riêng, không gộp)
    focus_configs = [tuple(k) for k in preds[["feature_set", "model", "variant"]].drop_duplicates().itertuples(index=False)]
    rows = []
    for fset, model, variant in focus_configs:
        sub = preds[
            (preds["feature_set"] == fset)
            & (preds["model"] == model)
            & (preds["variant"] == variant)
        ].merge(dev_df[["row_id"] + subgroup_cols], on="row_id", how="left")

        for gcol in subgroup_cols:
            for gval, gg in sub.groupby(gcol, sort=True):
                n = len(gg)
                n_p = int((gg["y_true"] == 1).sum())
                n_e = int((gg["y_true"] == 0).sum())
                counts = dr.compute_confusion_counts(gg["y_true"].values, gg["y_pred"].values)
                if n_p > 0:
                    recall_p = counts["TP"] / n_p
                    recall_note = f"{recall_p:.6f}"
                else:
                    recall_p = float("nan")
                    recall_note = "Không xác định (n_p = 0)"
                cost = (C_FN * counts["FN"] + C_FP * counts["FP"]) / n
                rows.append({
                    "feature_set": fset,
                    "model": model,
                    "variant": variant,
                    "subgroup_col": gcol,
                    "subgroup_val": str(gval),
                    "n_samples": n,
                    "n_p": n_p,
                    "n_e": n_e,
                    "TN": counts["TN"],
                    "FP": counts["FP"],
                    "FN": counts["FN"],
                    "TP": counts["TP"],
                    "recall_p": recall_p,
                    "recall_p_display": recall_note,
                    "mean_cost": cost,
                })

    sg_df = pd.DataFrame(rows)

    # Biểu đồ tổng hợp nhóm mẫu cho BernoulliNB (nơi có FN rõ nhất) & LogisticRegression (T3_full vs T2_early)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.2))
    fig.suptitle("Đánh giá theo nhóm dữ liệu — Số ca FN & Recall(p) | BernoulliNB (T3_full) & LogisticRegression (T2_early)", fontsize=13, fontweight="bold")
    plot_specs = [
        ("odor", "Theo mùi (odor)"),
        ("cap-color", "Theo màu mũ (cap-color)"),
        ("habitat", "Theo sinh cảnh (habitat)"),
        ("stalk_root_status", "Theo trạng thái gốc thân (stalk-root)"),
    ]
    for ax, (gcol, title) in zip(axes.ravel(), plot_specs):
        bnb = sg_df[(sg_df.feature_set == "T3_full") & (sg_df.model == "BernoulliNB") & (sg_df.variant == "default") & (sg_df.subgroup_col == gcol)].sort_values("subgroup_val")
        lr = sg_df[(sg_df.feature_set == "T2_early") & (sg_df.model == "LogisticRegression") & (sg_df.variant == "balanced") & (sg_df.subgroup_col == gcol)].sort_values("subgroup_val")
        x = np.arange(len(bnb))
        w = 0.36
        ax.bar(x - w / 2, bnb["FN"], w, label="BNB (T3_full) — FN", color="#d62728", alpha=0.85)
        ax.bar(x + w / 2, lr["FN"], w, label="LR (T2_early) — FN", color="#1f77b4", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(bnb["subgroup_val"], rotation=20, ha="right", fontsize=8.5)
        ax.set_ylabel("Số ca bỏ sót nấm p (FN)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    return sg_df


def main() -> None:
    dev_df, manifest, preds, protocol, audit = load_and_verify()
    preds_all = add_always_p_baseline(preds, dev_df)

    # 1. Chỉ số tổng hợp & theo fold
    metrics_df, fold_df = compute_metrics_tables(preds_all)
    metrics_df.to_csv(OUT_DIR / "evaluation_metrics.csv", index=False, encoding="utf-8-sig")
    fold_df.to_csv(OUT_DIR / "evaluation_per_fold.csv", index=False, encoding="utf-8-sig")

    # 2. Biểu đồ
    plot_confusion_matrices(preds_all, "T3_full", OUT_DIR / "confusion_matrices_T3.png")
    plot_confusion_matrices(preds_all, "T2_early", OUT_DIR / "confusion_matrices_T2.png")
    plot_roc_pr_curves(preds_all, OUT_DIR / "roc_pr_curves.png")
    plot_calibration(preds_all, metrics_df, OUT_DIR / "calibration_plot.png")
    compute_calibration_bins(preds_all).to_csv(OUT_DIR / "calibration_bins.csv", index=False, encoding="utf-8-sig")

    # Bảng "mean ± std" (5 fold) dễ đưa vào báo cáo
    ms_cols = ["accuracy", "precision_p", "recall_p", "f1_p", "f2_p", "macro_f1", "weighted_f1",
               "balanced_accuracy", "roc_auc", "pr_auc", "brier", "mean_cost"]
    ms = metrics_df[["feature_set", "config_id"]].copy()
    for c in ms_cols:
        ms[c] = [f"{a:.4f} ± {b:.4f}" for a, b in zip(metrics_df[f"{c}_mean"], metrics_df[f"{c}_std"])]
    ms.to_csv(OUT_DIR / "metrics_mean_std.csv", index=False, encoding="utf-8-sig")

    # 3. Ngưỡng dự đoán & chi phí sai sót (OOF + Nested theo fold)
    thr_oof, thr_nested_sum, thr_nested_fold = compute_thresholds_and_plot(
        preds, OUT_DIR / "threshold_cost_curve.png"
    )
    thr_oof.to_csv(OUT_DIR / "threshold_comparison_oof.csv", index=False, encoding="utf-8-sig")
    thr_nested_sum.to_csv(OUT_DIR / "threshold_comparison_nested.csv", index=False, encoding="utf-8-sig")
    thr_nested_fold.to_csv(OUT_DIR / "threshold_nested_per_fold.csv", index=False, encoding="utf-8-sig")

    # 4. Phân tích lỗi (Error Analysis)
    err_df, err_summary, err_profile = compute_error_analysis(preds, dev_df)
    err_df.to_csv(OUT_DIR / "error_analysis.csv", index=False, encoding="utf-8-sig")
    err_summary.to_csv(OUT_DIR / "error_summary.csv", index=False, encoding="utf-8-sig")
    err_profile.to_csv(OUT_DIR / "error_profile.csv", index=False, encoding="utf-8-sig")

    # 5. Đánh giá theo 4 nhóm dữ liệu (Subgroup Evaluation)
    sg_df = compute_subgroup_evaluation(preds, dev_df, OUT_DIR / "subgroup_evaluation.png")
    sg_df.to_csv(OUT_DIR / "subgroup_evaluation.csv", index=False, encoding="utf-8-sig")
    FIG_MANIFEST["subgroup_evaluation.png"] = {
        "type": "subgroup_fn", "feature_sets": ["T3_full", "T2_early"],
        "models": ["BernoulliNB__default", "LogisticRegression__balanced"],
    }
    FIG_MANIFEST["threshold_cost_curve.png"] = {
        "type": "threshold_cost", "feature_sets": ["T3_full", "T2_early"],
        "models": ["LogisticRegression__balanced", "RandomForest__balanced", "BernoulliNB__default"],
    }
    (OUT_DIR / "figures_manifest.json").write_text(json.dumps(FIG_MANIFEST, ensure_ascii=False, indent=2), encoding="utf-8")

    # 6. Lưu bản tóm tắt JSON
    summary = {
        "n_development": int(len(dev_df)),
        "n_test_locked": int((manifest["split"] == "test").sum()),
        "n_predictions_sv3": int(len(preds)),
        "raw_sha256_verified": True,
        "manifest_sha256_verified": True,
        "cost_formula": "(10 * FN + FP) / N",
        "top_T3_models": metrics_df[metrics_df.feature_set == "T3_full"].head(4)[
            ["config_id", "f2_p_oof", "FN_oof", "FP_oof", "brier_oof", "mean_cost_oof"]
        ].to_dict(orient="records"),
        "top_T2_models": metrics_df[metrics_df.feature_set == "T2_early"].head(4)[
            ["config_id", "f2_p_oof", "FN_oof", "FP_oof", "brier_oof", "mean_cost_oof"]
        ].to_dict(orient="records"),
        "audit_note": audit.to_dict(orient="records"),
    }
    (OUT_DIR / "evaluation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== TÓM TẮT KẾT QUẢ SV4 (T3_full, top 6) ===")
    cols = ["config_id", "accuracy_oof", "precision_p_oof", "recall_p_oof", "f1_p_oof", "f2_p_oof", "brier_oof", "FN_oof", "FP_oof", "mean_cost_oof"]
    print(metrics_df[metrics_df.feature_set == "T3_full"][cols].head(6).to_string(index=False))
    print("\n=== TÓM TẮT PHÂN TÍCH LỖI ===")
    print(err_summary[["feature_set", "model", "variant", "FN", "FP", "FN_odor_n", "FN_spore_r_or_w"]].to_string(index=False))
    print(f"\n[DONE] Toàn bộ kết quả đã lưu tại: {OUT_DIR}")


if __name__ == "__main__":
    main()
