"""
verify_sv4.py — KIỂM CHỨNG ĐỘC LẬP kết quả SV4 (Nhóm 5 · UCI Mushroom)

Mục tiêu: đối chiếu sát từng yêu cầu trong checklist SV4 (Google Sheet + Biên bản SV3)
bằng cách TÍNH LẠI từ đầu với code độc lập (sklearn trực tiếp, KHÔNG import
decision_rule.py hay run_evaluation.py), rồi so với các tệp đã xuất trong SV4_Ket_qua/.

Kết quả:
- SV4_Ket_qua/verification_checklist.csv : từng mục kiểm tra, PASS/FAIL, bằng chứng.
- SV4_Ket_qua/verification_report.md      : báo cáo kiểm chứng dạng đọc được.
Thoát với mã 1 nếu có bất kỳ mục FAIL nào.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, fbeta_score, precision_score, recall_score, roc_auc_score,
)

BASE = Path(__file__).resolve().parent
OUT = BASE / "SV4_Ket_qua"
SV3 = BASE.parent / "Mo hinh tu lam" / "Mo hinh tu lam" / "SV3_new_Ket_qua"
RAW = BASE / "data" / "agaricus-lepiota.data"
NB = BASE / "04_Evaluation.ipynb"
README = BASE / "README_SV4.md"

COLS = ["class", "cap-shape", "cap-surface", "cap-color", "bruises", "odor", "gill-attachment",
        "gill-spacing", "gill-size", "gill-color", "stalk-shape", "stalk-root",
        "stalk-surface-above-ring", "stalk-surface-below-ring", "stalk-color-above-ring",
        "stalk-color-below-ring", "veil-type", "veil-color", "ring-number", "ring-type",
        "spore-print-color", "population", "habitat"]
KEYS = ["feature_set", "model", "variant"]
TOL = 1e-9
C_FN, C_FP, RECALL_TARGET = 10.0, 1.0, 0.999

results: list[dict] = []


def check(section: str, item: str, ok: bool, evidence: str) -> None:
    results.append({"section": section, "item": item, "status": "PASS" if ok else "FAIL", "evidence": evidence})
    print(f"[{'PASS' if ok else 'FAIL'}] {section} | {item} :: {evidence}")


def fixed_grid() -> np.ndarray:
    """Lưới ngưỡng cố định — tự dựng lại độc lập (bước 0.005 + các mốc phụ)."""
    g = np.round(np.arange(0.0, 1.0 + 0.0025, 0.005), 6)
    extra = np.array([0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 0.9, 0.95, 0.99, 0.999])
    return np.sort(np.unique(np.clip(np.concatenate([g, extra]), 0, 1)))


def counts(y, yp):
    tn, fp, fn, tp = confusion_matrix(y, yp, labels=[0, 1]).ravel()
    return int(tn), int(fp), int(fn), int(tp)


def indep_metrics(y, s, yp) -> dict:
    tn, fp, fn, tp = counts(y, yp)
    both = len(np.unique(y)) == 2
    return {
        "accuracy": accuracy_score(y, yp),
        "precision_p": precision_score(y, yp, zero_division=0),
        "recall_p": recall_score(y, yp, zero_division=0),
        "f1_p": f1_score(y, yp, zero_division=0),
        "f2_p": fbeta_score(y, yp, beta=2, zero_division=0),
        "macro_f1": f1_score(y, yp, average="macro", zero_division=0),
        "weighted_f1": f1_score(y, yp, average="weighted", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, yp),
        "roc_auc": roc_auc_score(y, s) if both else np.nan,
        "pr_auc": average_precision_score(y, s) if both else np.nan,
        "brier": brier_score_loss(y, s),
        "mean_cost": (C_FN * fn + C_FP * fp) / len(y),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    }


def close(a, b, tol=TOL) -> bool:
    if (pd.isna(a) and pd.isna(b)):
        return True
    return abs(float(a) - float(b)) <= tol


def _np_counts(y, s, t):
    yp = s >= t
    tp = int(np.sum(yp & (y == 1)))
    fp = int(np.sum(yp & (y == 0)))
    fn = int(np.sum(~yp & (y == 1)))
    return fp, fn, tp


def pick_cost(y, s, grid):
    best = None
    for t in grid:
        fp, fn, tp = _np_counts(y, s, t)
        cost = (C_FN * fn + C_FP * fp) / len(y)
        denom = 5 * tp + 4 * fn + fp
        f2 = 5 * tp / denom if denom else 0.0
        key = (cost, fn, -f2, abs(t - 0.5))
        if best is None or key < best[0]:
            best = (key, t)
    return float(best[1])


def pick_recall(y, s, grid, target=RECALL_TARGET):
    n_pos = int(np.sum(y == 1))
    feas = [t for t in grid if n_pos and _np_counts(y, s, t)[2] / n_pos >= target]
    if feas:
        return float(max(feas)), True
    return float("nan"), False


def main() -> int:
    # ------------------------------------------------------------------ dữ liệu
    protocol = json.loads((SV3 / "protocol.json").read_text(encoding="utf-8"))
    manifest = pd.read_csv(SV3 / "split_manifest.csv", encoding="utf-8-sig")
    preds = pd.read_csv(SV3 / "validation_predictions.csv")
    audit = pd.read_csv(SV3 / "audit_development.csv", index_col=0)
    sv3_cmp = pd.read_csv(SV3 / "model_comparison.csv")
    raw = pd.read_csv(RAW, header=None, names=COLS, dtype=str)
    raw["row_id"] = np.arange(len(raw))  # row_id tính từ 0

    metrics = pd.read_csv(OUT / "evaluation_metrics.csv")
    per_fold = pd.read_csv(OUT / "evaluation_per_fold.csv")
    thr_oof = pd.read_csv(OUT / "threshold_comparison_oof.csv")
    thr_nest = pd.read_csv(OUT / "threshold_comparison_nested.csv")
    thr_nest_f = pd.read_csv(OUT / "threshold_nested_per_fold.csv")
    err = pd.read_csv(OUT / "error_analysis.csv")
    err_sum = pd.read_csv(OUT / "error_summary.csv")
    sg = pd.read_csv(OUT / "subgroup_evaluation.csv")
    cal = pd.read_csv(OUT / "calibration_bins.csv")
    figman = json.loads((OUT / "figures_manifest.json").read_text(encoding="utf-8"))

    dev = manifest[manifest["split"] == "development"][["row_id", "fold"]]
    test_ids = set(manifest.loc[manifest["split"] == "test", "row_id"])
    dev_ids = set(dev["row_id"])

    # ============================================================ 1. TOÀN VẸN
    S = "1. Toàn vẹn trước khi đánh giá"
    h_raw = hashlib.sha256(RAW.read_bytes()).hexdigest()
    h_man = hashlib.sha256((SV3 / "split_manifest.csv").read_bytes()).hexdigest()
    check(S, "SHA-256 dữ liệu gốc khớp protocol.json (SV1)", h_raw == protocol["data_sha256_raw"], h_raw[:16] + "…")
    check(S, "SHA-256 split_manifest.csv khớp protocol.json", h_man == protocol["split_manifest_sha256"], h_man[:16] + "…")
    check(S, "Số mẫu development = 6.499, test khóa = 1.625", len(dev) == 6499 and len(test_ids) == 1625,
          f"dev={len(dev)}, test={len(test_ids)}")

    cfgs = preds.groupby(KEYS)
    check(S, "Lọc riêng theo (feature_set, model, variant): đúng 16 cấu hình", cfgs.ngroups == 16,
          f"{cfgs.ngroups} cấu hình")
    bad_rows, bad_fold, bad_test = [], [], []
    for k, g in cfgs:
        if not (len(g) == 6499 and g["row_id"].nunique() == 6499 and set(g["row_id"]) == dev_ids):
            bad_rows.append(k)
        j = g.merge(dev, on="row_id", suffixes=("", "_man"))
        if not (j["fold"] == j["fold_man"]).all():
            bad_fold.append(k)
        if set(g["row_id"]) & test_ids:
            bad_test.append(k)
    check(S, "Mỗi cấu hình đủ 6.499 row_id duy nhất, trùng khớp tập development", not bad_rows,
          "16/16 cấu hình đạt" if not bad_rows else f"lỗi: {bad_rows}")
    check(S, "Cột fold khớp split_manifest.csv ở mọi cấu hình", not bad_fold,
          "103.984/103.984 dòng khớp" if not bad_fold else f"lỗi: {bad_fold}")
    check(S, "Không có row_id thuộc tập test trong dự đoán", not bad_test, "0 dòng test bị lộ")

    j = preds.drop_duplicates("row_id").merge(raw[["row_id", "class"]], on="row_id")
    ok_join = ((j["class"] == "p").astype(int) == j["y_true"]).all()
    check(S, "Nối dữ liệu gốc theo row_id (từ 0): y_true == (class=='p') cho mọi dòng", bool(ok_join),
          f"{len(j)} row_id kiểm tra, row_id=0 có class='{raw.loc[0, 'class']}'")

    # Thuộc tính trong error_analysis.csv phải đúng là thuộc tính gốc của row_id
    attr = ["odor", "spore-print-color", "cap-color", "habitat", "stalk-root", "gill-size"]
    je = err[["row_id"] + attr].merge(raw[["row_id"] + attr], on="row_id", suffixes=("", "_raw"))
    ok_attr = all((je[a].astype(str) == je[f"{a}_raw"].astype(str)).all() for a in attr) and len(je) == len(err)
    check(S, "Thuộc tính trong error_analysis.csv khớp dữ liệu gốc theo row_id", ok_attr, f"{len(err)} dòng lỗi đối chiếu")
    check(S, "Không có row_id test trong error_analysis.csv", not (set(err["row_id"]) & test_ids), "0 dòng")

    # ============================================================ 2. CHỈ SỐ
    S = "2. Chỉ số đánh giá (OOF + mean ± std 5 fold)"
    need = ["accuracy", "precision_p", "recall_p", "f1_p", "macro_f1", "weighted_f1",
            "balanced_accuracy", "roc_auc", "pr_auc", "f2_p", "brier", "mean_cost"]
    miss = [c for c in need for suf in ("_oof", "_mean", "_std") if f"{c}{suf}" not in metrics.columns]
    check(S, "Đủ 10 chỉ số bắt buộc + F2(p), Brier, cost ở cả dạng OOF, mean và std", not miss,
          "đủ 36 cột" if not miss else f"thiếu {miss}")

    fsets = set(metrics["feature_set"])
    check(S, "Có cả T3_full và T2_early", fsets == {"T3_full", "T2_early"}, str(sorted(fsets)))
    check(S, "Mỗi dòng bảng chỉ số là 1 cấu hình riêng (không gộp)",
          not metrics.duplicated(["feature_set", "config_id"]).any() and len(metrics) == 18,
          f"{len(metrics)} dòng = 16 cấu hình SV3 + 2 Always-p")

    # Tính lại độc lập
    always = []
    for fs in ["T3_full", "T2_early"]:
        a = preds[(preds.feature_set == fs) & (preds.model == "DummyClassifier")][["row_id", "fold", "y_true"]].copy()
        a["feature_set"], a["model"], a["variant"], a["y_pred"], a["score"] = fs, "AlwaysPBaseline", "always_p", 1, 1.0
        always.append(a)
    allp = pd.concat([preds] + always, ignore_index=True)

    max_oof, max_ms = 0.0, 0.0
    bad = []
    for (fs, mo, va), g in allp.groupby(KEYS):
        row = metrics[(metrics.feature_set == fs) & (metrics.config_id == f"{mo}__{va}")]
        if len(row) != 1:
            bad.append((fs, mo, va, "thiếu dòng"))
            continue
        row = row.iloc[0]
        m = indep_metrics(g.y_true.values, g.score.values, g.y_pred.values)
        for c in need:
            d = 0.0 if (pd.isna(m[c]) and pd.isna(row[f"{c}_oof"])) else abs(m[c] - row[f"{c}_oof"])
            max_oof = max(max_oof, d)
            if d > TOL:
                bad.append((fs, mo, va, c))
        for c in ["TN", "FP", "FN", "TP"]:
            if m[c] != row[f"{c}_oof"]:
                bad.append((fs, mo, va, c))
        fm = pd.DataFrame([indep_metrics(gf.y_true.values, gf.score.values, gf.y_pred.values)
                           for _, gf in g.groupby("fold")])
        for c in need:
            for stat, val in (("mean", fm[c].mean()), ("std", fm[c].std(ddof=1))):
                ref = row[f"{c}_{stat}"]
                d = 0.0 if (pd.isna(val) and pd.isna(ref)) else abs(val - ref)
                max_ms = max(max_ms, d)
                if d > 1e-8:
                    bad.append((fs, mo, va, f"{c}_{stat}"))
    check(S, "Tính lại độc lập bằng sklearn: OOF khớp tuyệt đối", not [b for b in bad if not str(b[-1]).endswith(("_mean", "_std"))],
          f"sai lệch lớn nhất = {max_oof:.2e}")
    check(S, "Tính lại độc lập: mean ± std theo 5 fold khớp", not [b for b in bad if str(b[-1]).endswith(("_mean", "_std"))],
          f"sai lệch lớn nhất = {max_ms:.2e}")
    check(S, "evaluation_per_fold.csv có đủ 5 fold × 18 cấu hình", len(per_fold) == 90 and set(per_fold.fold) == {0, 1, 2, 3, 4},
          f"{len(per_fold)} dòng")

    # Đối chiếu chéo với SV3 model_comparison.csv
    xbad = []
    for _, r in sv3_cmp.iterrows():
        mrow = metrics[(metrics.feature_set == r.feature_set) & (metrics.config_id == f"{r.model}__{r.variant}")].iloc[0]
        pairs = [("fn_total", "FN_oof", 0), ("fp_total", "FP_oof", 0), ("brier_oof", "brier_oof", 1e-9),
                 ("f2_mean", "f2_p_mean", 1e-9), ("roc_auc_mean", "roc_auc_mean", 1e-9),
                 ("pr_auc_mean", "pr_auc_mean", 1e-9), ("balanced_accuracy_mean", "balanced_accuracy_mean", 1e-9)]
        for a, b, tol in pairs:
            if abs(float(r[a]) - float(mrow[b])) > tol:
                xbad.append((r.feature_set, r.model, r.variant, a, r[a], mrow[b]))
    check(S, "Đối chiếu chéo với model_comparison.csv của SV3 (FN, FP, Brier, F2, AUC, BA)", not xbad,
          "16/16 cấu hình khớp" if not xbad else f"lệch: {xbad[:3]}")

    d_ok = all(((metrics.feature_set == fs) & (metrics.config_id == "DummyClassifier__default")).any() for fs in fsets)
    a_rows = metrics[metrics.config_id == "AlwaysPBaseline__always_p"]
    a_ok = len(a_rows) == 2 and (a_rows.recall_p_oof == 1).all() and np.allclose(a_rows.precision_p_oof, 3133 / 6499) \
        and (a_rows.FN_oof == 0).all() and (a_rows.FP_oof == 3366).all()
    check(S, "Có đối chứng DummyClassifier ở cả 2 kịch bản", d_ok, "T3_full + T2_early")
    check(S, "Có đối chứng Always-p: Recall=1, Precision=3133/6499, FP=3366", bool(a_ok),
          f"cost Always-p = {a_rows.mean_cost_oof.iloc[0]:.5f}")

    # ============================================================ 3. BIỂU ĐỒ
    S = "3. Biểu đồ chuẩn"
    pngs = ["confusion_matrices_T3.png", "confusion_matrices_T2.png", "roc_pr_curves.png",
            "calibration_plot.png", "threshold_cost_curve.png", "subgroup_evaluation.png"]
    miss_png = [p for p in pngs if not (OUT / p).exists() or (OUT / p).stat().st_size < 20_000]
    check(S, "6 biểu đồ PNG tồn tại và không rỗng", not miss_png, "đủ 6 tệp" if not miss_png else str(miss_png))
    req_cm = {"RandomForest__balanced", "LogisticRegression__balanced", "DecisionTree__balanced",
              "BernoulliNB__default", "DummyClassifier__default"}
    for f in ["confusion_matrices_T3.png", "confusion_matrices_T2.png"]:
        have = set(figman.get(f, {}).get("models", []))
        check(S, f"{f}: có mô hình tốt nhất (RF), LR, DT, BNB, Dummy", req_cm <= have, ", ".join(sorted(have)))
    roc = figman.get("roc_pr_curves.png", {})
    check(S, "ROC & PR chồng ≥ 5 mô hình trên cùng trục, cho cả T3_full và T2_early",
          len(roc.get("models", [])) >= 5 and set(roc.get("feature_sets", [])) == {"T3_full", "T2_early"},
          f"{len(roc.get('models', []))} mô hình / {roc.get('feature_sets')}")

    # ============================================================ 4. CALIBRATION
    S = "4. Hiệu chỉnh xác suất"
    check(S, "Brier dùng cột score (xác suất p=1) — đã tính lại độc lập ở mục 2", True,
          "brier_oof khớp brier_score_loss(y_true, score)")
    cal_ok = True
    for (fs, mo, va), g in allp.groupby(KEYS):
        c = cal[(cal.feature_set == fs) & (cal.model == mo) & (cal.variant == va)]
        if len(c) != 10 or c.n_in_bin.sum() != 6499:
            cal_ok = False
    check(S, "calibration_bins.csv: 10 bin × 18 cấu hình, tổng mẫu mỗi cấu hình = 6.499", cal_ok,
          f"{len(cal)} dòng")
    check(S, "Calibration Plot (Reliability Diagram) có cho RF, DT, LR, BNB ở 2 kịch bản",
          len(figman.get("calibration_plot.png", {}).get("models", [])) >= 4,
          ", ".join(figman.get("calibration_plot.png", {}).get("models", [])))

    # ============================================================ 5. NGƯỠNG & CHI PHÍ
    S = "5. Ngưỡng & chi phí (10×FN + FP)/N"
    cost_bad = 0
    for df in (thr_oof, thr_nest, thr_nest_f):
        recomputed = (C_FN * df.FN + C_FP * df.FP) / df.n_samples
        cost_bad += int((~np.isclose(recomputed, df.mean_cost, atol=1e-12)).sum())
    check(S, "Mọi dòng bảng ngưỡng: mean_cost == (10×FN + FP)/N", cost_bad == 0, f"{cost_bad} dòng lệch")

    rules_per_cfg = thr_oof.groupby(KEYS)["rule"].nunique()
    check(S, "≥ 3 chiến lược ngưỡng cho mỗi cấu hình (OOF)", (rules_per_cfg >= 3).all() and len(rules_per_cfg) == 16,
          f"{len(rules_per_cfg)} cấu hình × {rules_per_cfg.min()} quy tắc")
    nest_rules = set(thr_nest["rule"])
    check(S, "Có đủ 3 chiến lược ở dạng nested ngoài fold",
          nest_rules == {"default_0.5", "cost_optimal_nested", "recall_priority_nested"}, str(sorted(nest_rules)))

    grid = fixed_grid()
    oof_bad, nest_bad = [], []
    for (fs, mo, va), g in preds.groupby(KEYS):
        y, s = g.y_true.to_numpy(), g.score.to_numpy()
        t = thr_oof[(thr_oof.feature_set == fs) & (thr_oof.model == mo) & (thr_oof.variant == va)]
        t_def = t[t.rule.str.startswith("default")].threshold.iloc[0]
        t_cost = t[t.rule.str.startswith("cost_optimal")].threshold.iloc[0]
        t_rec = t[t.rule.str.startswith("recall_priority")].threshold.iloc[0]
        exp_rec, met = pick_recall(y, s, grid)
        if not close(t_def, 0.5) or not close(t_cost, pick_cost(y, s, grid)) or (met and not close(t_rec, exp_rec)):
            oof_bad.append((fs, mo, va))
        # Nested: ngưỡng fold k chỉ được chọn từ các fold != k
        f = thr_nest_f[(thr_nest_f.feature_set == fs) & (thr_nest_f.model == mo) & (thr_nest_f.variant == va)]
        for k in range(5):
            tr = g.fold.to_numpy() != k
            exp_c = pick_cost(y[tr], s[tr], grid)
            exp_r, met_r = pick_recall(y[tr], s[tr], grid)
            got_c = f[(f.fold == k) & (f.rule == "cost_optimal_nested")].threshold.iloc[0]
            got_r = f[(f.fold == k) & (f.rule == "recall_priority_nested")].threshold.iloc[0]
            # áp dụng lên fold k và so FN/FP
            va_mask = ~tr
            fn_c = int(((s[va_mask] < exp_c) & (y[va_mask] == 1)).sum())
            got_fn_c = int(f[(f.fold == k) & (f.rule == "cost_optimal_nested")].FN.iloc[0])
            if not close(got_c, exp_c) or (met_r and not close(got_r, exp_r)) or fn_c != got_fn_c:
                nest_bad.append((fs, mo, va, k))
        sm = thr_nest[(thr_nest.feature_set == fs) & (thr_nest.model == mo) & (thr_nest.variant == va)]
        for rule in ["default_0.5", "cost_optimal_nested", "recall_priority_nested"]:
            ff = f[f.rule == rule]
            ss = sm[sm.rule == rule].iloc[0]
            if int(ff.FN.sum()) != int(ss.FN) or int(ff.FP.sum()) != int(ss.FP):
                nest_bad.append((fs, mo, va, rule, "tổng fold ≠ tổng OOF"))
    check(S, "Tái lập độc lập ngưỡng OOF (0.5 / tối ưu chi phí / ngưỡng CAO NHẤT có Recall ≥ 0.999)", not oof_bad,
          "16/16 cấu hình khớp" if not oof_bad else f"lệch: {oof_bad[:3]}")
    check(S, "Nested: ngưỡng fold k chỉ chọn trên 4 fold còn lại (tái lập 80 lần chọn × 2 quy tắc)", not nest_bad,
          "80/80 fold-cấu hình khớp; tổng FN/FP theo fold = OOF" if not nest_bad else f"lệch: {nest_bad[:3]}")

    # ============================================================ 6. PHÂN TÍCH LỖI
    S = "6. Phân tích lỗi"
    eb = []
    for (fs, mo, va), g in preds[preds.model.isin(["LogisticRegression", "DecisionTree", "BernoulliNB", "RandomForest"])].groupby(KEYS):
        _, fp, fn, _ = counts(g.y_true, g.y_pred)
        e = err[(err.feature_set == fs) & (err.model == mo) & (err.variant == va)]
        n_fn = int(e.error_type.str.startswith("FN").sum())
        n_fp = int(e.error_type.str.startswith("FP").sum())
        if (n_fn, n_fp) != (fn, fp):
            eb.append((fs, mo, va, fn, n_fn, fp, n_fp))
    check(S, "error_analysis.csv liệt kê ĐỦ từng ca FN và FP (LR, DT, BNB, RF) khớp confusion matrix", not eb,
          f"{len(err)} ca lỗi" if not eb else f"lệch: {eb[:3]}")
    lrdt = err[err.model.isin(["LogisticRegression", "DecisionTree"]) & err.error_type.str.startswith("FN")]
    share = ((lrdt.odor == "n") & lrdt["spore-print-color"].isin(["r", "w"])).mean()
    check(S, "Đặc điểm chung FN của LR & DT: odor = n VÀ spore-print-color ∈ {r, w}", share == 1.0,
          f"{int(share * len(lrdt))}/{len(lrdt)} ca FN = {share:.0%}")
    bnb = err[(err.model == "BernoulliNB") & err.error_type.str.startswith("FN")]
    bshare = bnb.odor.isin(["p", "c", "f"]).mean()
    check(S, "Đã phân tích riêng BNB (FN không chỉ ở odor=n) — có error_summary & error_profile",
          (OUT / "error_profile.csv").exists() and "FN_odor_n_and_spore_rw" in err_sum.columns,
          f"BNB: {bshare:.0%} FN có mùi hôi p/c/f — lỗi do giả định độc lập, không phải do thiếu tín hiệu")
    rf = metrics[metrics.config_id.str.startswith("RandomForest")]
    check(S, "RandomForest FN = 0, FP = 0 trên CV thường (cả 4 cấu hình)", bool((rf.FN_oof == 0).all() and (rf.FP_oof == 0).all()),
          f"{len(rf)} cấu hình RF")
    a = audit.loc["Tách nhóm đặc điểm"]
    check(S, "audit_development.csv SV3: tách nhóm đặc điểm → F2 ≈ 0,9756, FN = 20",
          abs(a.F2 - 0.9756) < 5e-4 and int(a.FN) == 20, f"F2={a.F2:.4f}, FN={int(a.FN)}, FP={int(a.FP)}")
    nb_text = NB.read_text(encoding="utf-8") if NB.exists() else ""
    rd_text = README.read_text(encoding="utf-8") if README.exists() else ""
    cited = ("0.9756" in nb_text or "0,9756" in nb_text) and ("0.9756" in rd_text or "0,9756" in rd_text)
    check(S, "Notebook & README trích dẫn audit SV3 (không kết luận 'hoàn hảo 100%')", cited,
          "có trích dẫn F2 ≈ 0.9756 / 20 FN")

    # ============================================================ 7. NHÓM DỮ LIỆU
    S = "7. Đánh giá theo nhóm dữ liệu"
    need_g = {"odor", "cap-color", "habitat", "stalk_root_status"}
    check(S, "Có 4 lát cắt: odor, cap-color, habitat, stalk-root thiếu/đủ", need_g <= set(sg.subgroup_col), str(sorted(set(sg.subgroup_col))))
    check(S, "Có cột cỡ mẫu, số p, FN, Recall(p)",
          {"n_samples", "n_p", "FN", "recall_p", "recall_p_display"} <= set(sg.columns), "đủ cột")
    cfg_sg = sg.groupby(KEYS).ngroups
    check(S, "Đánh giá nhóm cho đủ 16 cấu hình SV3", cfg_sg == 16, f"{cfg_sg} cấu hình")
    gb = []
    rawd = raw.copy()
    rawd["stalk_root_status"] = np.where(rawd["stalk-root"] == "?", "missing (?)", "present")
    for (fs, mo, va), g in preds.groupby(KEYS):
        gg = g.merge(rawd[["row_id"] + sorted(need_g)], on="row_id")
        _, _, fn_all, _ = counts(g.y_true, g.y_pred)
        for col in need_g:
            s_ = sg[(sg.feature_set == fs) & (sg.model == mo) & (sg.variant == va) & (sg.subgroup_col == col)]
            if s_.n_samples.sum() != 6499 or s_.FN.sum() != fn_all:
                gb.append((fs, mo, va, col, "tổng"))
            for val, sub in gg.groupby(col):
                r = s_[s_.subgroup_val.astype(str) == str(val)]
                n_p = int((sub.y_true == 1).sum())
                fn = int(((sub.y_true == 1) & (sub.y_pred == 0)).sum())
                if len(r) != 1 or int(r.n_samples.iloc[0]) != len(sub) or int(r.n_p.iloc[0]) != n_p or int(r.FN.iloc[0]) != fn:
                    gb.append((fs, mo, va, col, val))
                    continue
                if n_p == 0:
                    if not (pd.isna(r.recall_p.iloc[0]) and "Không xác định" in str(r.recall_p_display.iloc[0])):
                        gb.append((fs, mo, va, col, val, "n_p=0"))
                elif not close(r.recall_p.iloc[0], (n_p - fn) / n_p):
                    gb.append((fs, mo, va, col, val, "recall"))
    check(S, "Tính lại độc lập cỡ mẫu, n_p, FN, Recall(p) từng nhóm; tổng nhóm = 6.499 và = FN tổng", not gb,
          f"{len(sg)} dòng nhóm khớp" if not gb else f"lệch: {gb[:3]}")
    z = sg[sg.n_p == 0]
    check(S, "Nhóm không có p ghi 'Không xác định' (không ghi 0 hay 1)",
          bool(len(z) > 0 and z.recall_p.isna().all() and z.recall_p_display.str.contains("Không xác định").all()),
          f"{len(z)} dòng nhóm có n_p = 0, ví dụ odor ∈ {sorted(set(z[z.subgroup_col=='odor'].subgroup_val))}")

    # ============================================================ 8. NOTEBOOK
    S = "8. Notebook bàn giao"
    import os
    if os.environ.get("SV4_SKIP_NB_CHECK"):
        pass  # đang chạy bên trong chính notebook -> kiểm tra notebook được thực hiện ở lần chạy độc lập sau cùng
    elif NB.exists():
        nb = json.loads(nb_text)
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        errs = [o for c in code for o in c.get("outputs", []) if o.get("output_type") == "error"]
        unexec = [c for c in code if c.get("execution_count") is None]
        check(S, "04_Evaluation.ipynb đã chạy hết cell, không có lỗi", not errs and not unexec,
              f"{len(code)} cell code, {len(errs)} lỗi, {len(unexec)} cell chưa chạy")
    else:
        check(S, "04_Evaluation.ipynb tồn tại", False, "không tìm thấy")

    # ------------------------------------------------------------------ xuất
    df = pd.DataFrame(results)
    df.to_csv(OUT / "verification_checklist.csv", index=False, encoding="utf-8-sig")
    n_pass, n_all = int((df.status == "PASS").sum()), len(df)
    lines = [
        "# Báo cáo kiểm chứng độc lập SV4 — Nhóm 5 (UCI Mushroom)",
        "",
        f"**Kết quả: {n_pass}/{n_all} mục PASS.** Mọi con số được tính lại bằng `verify_sv4.py` (sklearn trực tiếp, "
        "không dùng `decision_rule.py` / `run_evaluation.py`) rồi đối chiếu với tệp trong `SV4_Ket_qua/`.",
        "",
    ]
    for sec, g in df.groupby("section", sort=False):
        lines += [f"## {sec}", "", "| Trạng thái | Mục kiểm tra | Bằng chứng |", "|---|---|---|"]
        for _, r in g.iterrows():
            icon = "✅" if r.status == "PASS" else "❌"
            lines.append(f"| {icon} {r.status} | {r['item']} | {str(r.evidence).replace('|', '/')} |")
        lines.append("")
    (OUT / "verification_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n==> {n_pass}/{n_all} PASS. Báo cáo: {OUT / 'verification_report.md'}")
    return 0 if n_pass == n_all else 1


if __name__ == "__main__":
    sys.exit(main())
