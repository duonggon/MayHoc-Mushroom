"""
decision_rule.py — Nhóm 5 (UCI Mushroom) | Thành viên 4 (SV4: Đánh giá mô hình)

Mô-đun quy tắc quyết định (ngưỡng xác suất) dùng chung cho SV4 (đánh giá OOF)
và SV5 (chọn lại ngưỡng từ dự đoán ngoài fold sau khi tối ưu hyperparameter).

Quy ước bài toán:
- Lớp dương p = 1: nấm độc hoặc chưa rõ khả năng ăn được.
- Lớp âm e = 0: nấm ăn được theo tài liệu UCI.
- Chi phí sai sót giả định của nhóm: mean_cost = (C_FN * FN + C_FP * FP) / N
  (mặc định C_FN = 10, C_FP = 1).
- Dự đoán nhị phân: y_pred = 1 khi score >= threshold, ngược lại 0.
- Kết quả chỉ phục vụ mục đích học thuật, không dùng để khuyến nghị ăn nấm.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

DEFAULT_C_FN: float = 10.0
DEFAULT_C_FP: float = 1.0
DEFAULT_THRESHOLD: float = 0.5
DEFAULT_RECALL_TARGET: float = 0.999


def apply_threshold(scores: Sequence[float], threshold: float) -> np.ndarray:
    """Chuyển xác suất lớp dương p = 1 thành nhãn dự đoán nhị phân (score >= threshold)."""
    arr = np.asarray(scores, dtype=float)
    return (arr >= float(threshold)).astype(int)


def compute_confusion_counts(
    y_true: Sequence[int], y_pred: Sequence[int]
) -> Dict[str, int]:
    """Tính TN, FP, FN, TP luôn theo thứ tự nhãn [0, 1]."""
    tn, fp, fn, tp = confusion_matrix(
        np.asarray(y_true, dtype=int),
        np.asarray(y_pred, dtype=int),
        labels=[0, 1],
    ).ravel()
    return {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def compute_expected_cost(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    c_fn: float = DEFAULT_C_FN,
    c_fp: float = DEFAULT_C_FP,
) -> float:
    """Tính chi phí sai sót trung bình trên mỗi mẫu: (C_FN * FN + C_FP * FP) / N."""
    y_t = np.asarray(y_true, dtype=int)
    if len(y_t) == 0:
        return float("nan")
    counts = compute_confusion_counts(y_t, y_pred)
    return float((c_fn * counts["FN"] + c_fp * counts["FP"]) / len(y_t))


def compute_binary_metrics(
    y_true: Sequence[int],
    scores: Sequence[float],
    threshold: float = DEFAULT_THRESHOLD,
    y_pred: Optional[Sequence[int]] = None,
    c_fn: float = DEFAULT_C_FN,
    c_fp: float = DEFAULT_C_FP,
) -> Dict[str, float]:
    """Tính đầy đủ các chỉ số phân loại & xác suất theo yêu cầu đề bài SV4."""
    y_t = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    y_p = apply_threshold(s, threshold) if y_pred is None else np.asarray(y_pred, dtype=int)

    counts = compute_confusion_counts(y_t, y_p)
    has_both_classes = len(np.unique(y_t)) == 2

    roc_auc = float(roc_auc_score(y_t, s)) if has_both_classes else float("nan")
    pr_auc = float(average_precision_score(y_t, s)) if has_both_classes else float("nan")

    return {
        "n_samples": int(len(y_t)),
        "n_pos": int(np.sum(y_t == 1)),
        "n_neg": int(np.sum(y_t == 0)),
        "threshold": float(threshold),
        "TN": counts["TN"],
        "FP": counts["FP"],
        "FN": counts["FN"],
        "TP": counts["TP"],
        "accuracy": float(accuracy_score(y_t, y_p)),
        "precision_p": float(precision_score(y_t, y_p, pos_label=1, zero_division=0)),
        "recall_p": float(recall_score(y_t, y_p, pos_label=1, zero_division=0)),
        "f1_p": float(f1_score(y_t, y_p, pos_label=1, zero_division=0)),
        "f2_p": float(fbeta_score(y_t, y_p, beta=2.0, pos_label=1, zero_division=0)),
        "macro_f1": float(f1_score(y_t, y_p, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_t, y_p, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_t, y_p)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier": float(brier_score_loss(y_t, s)),
        "mean_cost": float((c_fn * counts["FN"] + c_fp * counts["FP"]) / len(y_t)),
        "total_cost": float(c_fn * counts["FN"] + c_fp * counts["FP"]),
    }


def make_threshold_grid(
    scores: Optional[Sequence[float]] = None,
    step: float = 0.005,
) -> np.ndarray:
    """Tạo lưới ngưỡng CỐ ĐỊNH từ 0.0 đến 1.0 (bước `step`, kèm các mốc gần 0 và 1).

    Lưới không phụ thuộc dữ liệu (tham số `scores` chỉ giữ để tương thích ngược),
    nhờ vậy khi chọn ngưỡng nested theo fold, fold giữ lại không ảnh hưởng tới
    tập ngưỡng ứng viên.
    """
    grid = np.round(np.arange(0.0, 1.0 + step / 2.0, step), 6)
    extras = np.array([0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 0.9, 0.95, 0.99, 0.999])
    combined = np.unique(np.clip(np.concatenate([grid, extras]), 0.0, 1.0))
    return np.sort(combined)


def evaluate_threshold_grid(
    y_true: Sequence[int],
    scores: Sequence[float],
    thresholds: Optional[Iterable[float]] = None,
    c_fn: float = DEFAULT_C_FN,
    c_fp: float = DEFAULT_C_FP,
) -> pd.DataFrame:
    """Quét toàn bộ lưới ngưỡng (vectorized nhanh) và trả về bảng DataFrame chi tiết chỉ số."""
    y_t = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    n = len(y_t)
    grid = make_threshold_grid(s) if thresholds is None else np.sort(np.unique(list(thresholds)))

    has_both = len(np.unique(y_t)) == 2
    roc_auc = float(roc_auc_score(y_t, s)) if has_both else float("nan")
    pr_auc = float(average_precision_score(y_t, s)) if has_both else float("nan")
    brier = float(brier_score_loss(y_t, s))

    n_pos = int(np.sum(y_t == 1))
    n_neg = int(n - n_pos)

    rows: List[Dict[str, float]] = []
    for thr in grid:
        y_p = s >= float(thr)
        tp = int(np.sum((y_t == 1) & y_p))
        fn = n_pos - tp
        fp = int(np.sum((y_t == 0) & y_p))
        tn = n_neg - fp

        acc = (tp + tn) / n if n > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / n_pos if n_pos > 0 else 0.0
        f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        f2 = (5.0 * tp) / (5.0 * tp + fp + 4.0 * fn) if (5 * tp + fp + 4 * fn) > 0 else 0.0
        f1_neg = (2.0 * tn) / (2.0 * tn + fp + fn) if (2 * tn + fp + fn) > 0 else 0.0
        macro_f1 = 0.5 * (f1 + f1_neg)
        weighted_f1 = (n_pos * f1 + n_neg * f1_neg) / n if n > 0 else 0.0
        spec = tn / n_neg if n_neg > 0 else 0.0
        bal_acc = 0.5 * (rec + spec)
        total_cost = float(c_fn * fn + c_fp * fp)
        mean_cost = total_cost / n if n > 0 else float("nan")

        rows.append({
            "n_samples": int(n),
            "n_pos": int(n_pos),
            "n_neg": int(n_neg),
            "threshold": float(thr),
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "accuracy": float(acc),
            "precision_p": float(prec),
            "recall_p": float(rec),
            "f1_p": float(f1),
            "f2_p": float(f2),
            "macro_f1": float(macro_f1),
            "weighted_f1": float(weighted_f1),
            "balanced_accuracy": float(bal_acc),
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "brier": brier,
            "mean_cost": mean_cost,
            "total_cost": total_cost,
        })
    return pd.DataFrame(rows)


def select_cost_optimal_threshold(
    y_true: Sequence[int],
    scores: Sequence[float],
    thresholds: Optional[Iterable[float]] = None,
    c_fn: float = DEFAULT_C_FN,
    c_fp: float = DEFAULT_C_FP,
    prefer_closer_to: float = DEFAULT_THRESHOLD,
) -> Dict[str, float]:
    """
    Chọn ngưỡng tối thiểu hóa mean_cost = (C_FN * FN + C_FP * FP) / N.

    Quy tắc phá hòa (tie-break) minh bạch & an toàn:
    1) mean_cost nhỏ nhất
    2) FN nhỏ nhất
    3) f2_p cao nhất
    4) gần prefer_closer_to (mặc định 0.5) nhất để tránh chọn ngưỡng quá cực đoan.
    """
    df = evaluate_threshold_grid(y_true, scores, thresholds=thresholds, c_fn=c_fn, c_fp=c_fp)
    df["dist_pref"] = (df["threshold"] - prefer_closer_to).abs()
    best = df.sort_values(
        by=["mean_cost", "FN", "f2_p", "dist_pref"],
        ascending=[True, True, False, True],
    ).iloc[0]
    out = best.drop(labels=["dist_pref"]).to_dict()
    out["rule"] = f"cost_optimal (C_FN={c_fn:g}, C_FP={c_fp:g})"
    return out


def select_recall_priority_threshold(
    y_true: Sequence[int],
    scores: Sequence[float],
    min_recall: float = DEFAULT_RECALL_TARGET,
    thresholds: Optional[Iterable[float]] = None,
    c_fn: float = DEFAULT_C_FN,
    c_fp: float = DEFAULT_C_FP,
) -> Dict[str, float]:
    """
    Quy tắc ưu tiên Recall: chọn ngưỡng CAO NHẤT trên lưới sao cho Recall(p) >= min_recall.
    Vì Recall(p) không tăng khi ngưỡng tăng, ngưỡng cao nhất còn đạt mục tiêu chính là
    ngưỡng ít FP nhất (Precision cao nhất) trong số các ngưỡng an toàn.

    Nếu không có ngưỡng nào đạt min_recall (hiếm), chọn ngưỡng cho Recall cao nhất
    và sau đó có chi phí thấp nhất.
    """
    df = evaluate_threshold_grid(y_true, scores, thresholds=thresholds, c_fn=c_fn, c_fp=c_fp)
    feasible = df[df["recall_p"] >= float(min_recall)]
    if len(feasible) > 0:
        best = feasible.sort_values(by="threshold", ascending=False).iloc[0]
        met = True
    else:
        best = df.sort_values(
            by=["recall_p", "mean_cost", "threshold"],
            ascending=[False, True, False],
        ).iloc[0]
        met = False
    out = best.to_dict()
    out["rule"] = f"recall_priority (target>={min_recall:.3f}, met={met})"
    return out


def compare_decision_rules(
    y_true: Sequence[int],
    scores: Sequence[float],
    default_threshold: float = DEFAULT_THRESHOLD,
    min_recall: float = DEFAULT_RECALL_TARGET,
    c_fn: float = DEFAULT_C_FN,
    c_fp: float = DEFAULT_C_FP,
    thresholds: Optional[Iterable[float]] = None,
) -> pd.DataFrame:
    """
    So sánh 3 chiến lược ngưỡng trên cùng (y_true, score):
    1) Ngưỡng mặc định 0.5
    2) Ngưỡng tối ưu chi phí (C_FN * FN + C_FP * FP) / N
    3) Ngưỡng ưu tiên Recall(p) >= min_recall
    """
    grid = make_threshold_grid(scores) if thresholds is None else np.sort(np.unique(list(thresholds)))

    m_default = compute_binary_metrics(y_true, scores, threshold=default_threshold, c_fn=c_fn, c_fp=c_fp)
    m_default["rule"] = f"default ({default_threshold:g})"

    m_cost = select_cost_optimal_threshold(
        y_true, scores, thresholds=grid, c_fn=c_fn, c_fp=c_fp
    )
    m_recall = select_recall_priority_threshold(
        y_true, scores, min_recall=min_recall, thresholds=grid, c_fn=c_fn, c_fp=c_fp
    )

    df = pd.DataFrame([m_default, m_cost, m_recall])
    first_cols = [
        "rule", "threshold", "TN", "FP", "FN", "TP",
        "accuracy", "precision_p", "recall_p", "f1_p", "f2_p",
        "mean_cost", "total_cost", "brier",
    ]
    other_cols = [c for c in df.columns if c not in first_cols]
    return df[first_cols + other_cols]


def evaluate_nested_oof_thresholds(
    df_preds: pd.DataFrame,
    fold_col: str = "fold",
    y_col: str = "y_true",
    score_col: str = "score",
    c_fn: float = DEFAULT_C_FN,
    c_fp: float = DEFAULT_C_FP,
    min_recall: float = DEFAULT_RECALL_TARGET,
    thresholds: Optional[Iterable[float]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Đánh giá ngưỡng theo kiểu nested ngoài fold để tránh lạc quan giả tạo:
    Với mỗi fold k, chọn ngưỡng CHỈ trên các fold != k rồi áp dụng lên fold k.

    Trả về:
    - per_fold_df: ngưỡng được chọn và kết quả thực tế trên từng fold k.
    - summary_df: tổng hợp OOF trên toàn bộ 6.499 mẫu.
    """
    folds = sorted(df_preds[fold_col].unique())
    grid = make_threshold_grid(df_preds[score_col].values) if thresholds is None else np.sort(np.unique(list(thresholds)))

    rows: List[Dict[str, object]] = []
    oof_preds: Dict[str, np.ndarray] = {
        "default_0.5": np.zeros(len(df_preds), dtype=int),
        "cost_optimal_nested": np.zeros(len(df_preds), dtype=int),
        "recall_priority_nested": np.zeros(len(df_preds), dtype=int),
    }

    y_all = df_preds[y_col].to_numpy(dtype=int)
    s_all = df_preds[score_col].to_numpy(dtype=float)
    f_all = df_preds[fold_col].to_numpy()

    for fold in folds:
        mask_val = f_all == fold
        mask_trn = ~mask_val
        y_trn, s_trn = y_all[mask_trn], s_all[mask_trn]
        y_val, s_val = y_all[mask_val], s_all[mask_val]

        thr_cost = float(
            select_cost_optimal_threshold(y_trn, s_trn, thresholds=grid, c_fn=c_fn, c_fp=c_fp)["threshold"]
        )
        thr_rec = float(
            select_recall_priority_threshold(
                y_trn, s_trn, min_recall=min_recall, thresholds=grid, c_fn=c_fn, c_fp=c_fp
            )["threshold"]
        )

        for name, thr in [
            ("default_0.5", DEFAULT_THRESHOLD),
            ("cost_optimal_nested", thr_cost),
            ("recall_priority_nested", thr_rec),
        ]:
            yp_val = apply_threshold(s_val, thr)
            oof_preds[name][mask_val] = yp_val
            m = compute_binary_metrics(y_val, s_val, threshold=thr, y_pred=yp_val, c_fn=c_fn, c_fp=c_fp)
            m["rule"] = name
            m["fold"] = int(fold)
            rows.append(m)

    per_fold_df = pd.DataFrame(rows)

    summary_rows: List[Dict[str, object]] = []
    for name in ["default_0.5", "cost_optimal_nested", "recall_priority_nested"]:
        sub = per_fold_df[per_fold_df["rule"] == name]
        m = compute_binary_metrics(y_all, s_all, threshold=float("nan"), y_pred=oof_preds[name], c_fn=c_fn, c_fp=c_fp)
        m["rule"] = name
        m["threshold_mean"] = float(sub["threshold"].mean())
        m["threshold_std"] = float(sub["threshold"].std(ddof=1)) if len(sub) > 1 else 0.0
        m["threshold_min"] = float(sub["threshold"].min())
        m["threshold_max"] = float(sub["threshold"].max())
        summary_rows.append(m)

    summary_df = pd.DataFrame(summary_rows)
    return per_fold_df, summary_df
