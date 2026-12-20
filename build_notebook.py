"""
build_notebook.py — Tạo notebook 04_Evaluation.ipynb cho SV4 (Nhóm 5) và thực thi toàn bộ cell.
Notebook tự chạy lại run_evaluation.main() (tái lập toàn bộ kết quả) rồi chạy verify_sv4 (kiểm chứng độc lập).
"""

from pathlib import Path
import os
import nbformat as nbf
from nbclient import NotebookClient

BASE_DIR = Path(__file__).resolve().parent
NB_PATH = BASE_DIR / "04_Evaluation.ipynb"

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python", "version": "3.13"}

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = []

cells.append(md("""# 04_Evaluation — Đánh giá mô hình (SV4 · Nhóm 5)

**Đề tài:** Phân loại nấm ăn được (`e = 0`) và nấm độc / chưa rõ khả năng ăn được (`p = 1`) — **UCI Mushroom (ID 73)**.  
**Người đảm nhiệm:** SV4 (Huỳnh Nhựt Cường & Dương Vĩnh Gôn).  
**Đầu vào:** `validation_predictions.csv` của SV3 (dự đoán ngoài fold), `split_manifest.csv` + `protocol.json` của SV1, dữ liệu gốc `agaricus-lepiota.data`.  
**Phạm vi:** Chỉ **6.499 mẫu `development`** trên **5 fold cố định**; **1.625 mẫu `test` khóa kín** cho SV5.  
**Lưu ý an toàn:** Kết quả chỉ phục vụ học thuật, không dùng để khuyến nghị ăn nấm.

| Mục | Yêu cầu (Google Sheet + Biên bản SV3) | Phần trong notebook |
|---|---|---|
| 0 | Kiểm tra toàn vẹn, lọc riêng 16 cấu hình, đối chiếu fold, nối dữ liệu gốc theo `row_id` | §0 |
| 1 | Accuracy, Precision, Recall, F1, Macro-F1, Weighted-F1, Balanced Accuracy, ROC-AUC, PR-AUC, F2(p); Dummy + Always-p | §1 |
| 2 | Confusion Matrix, ROC Curve, PR Curve | §2, §3 |
| 3 | Brier Score + Calibration Plot | §4 |
| 4 | So sánh ngưỡng & chi phí `(10 × FN + FP) / N` (OOF + nested) | §5 |
| 5 | Phân tích các ca dự đoán sai | §6 |
| 6 | Đánh giá theo ≥ 3 nhóm dữ liệu | §7 |
| 7 | Kiểm chứng độc lập toàn bộ checklist | §8 |"""))

cells.append(md("## 0. Tái lập toàn bộ kết quả & kiểm tra toàn vẹn"))
cells.append(code("""import json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import display, Image, Markdown

BASE_DIR = Path.cwd()
if not (BASE_DIR / "decision_rule.py").exists():
    BASE_DIR = Path(r"E:/MachineLearning/BAOCAO_Cuoiki/SV4_Danh_Gia")
OUT_DIR = BASE_DIR / "SV4_Ket_qua"
sys.path.insert(0, str(BASE_DIR))
pd.set_option("display.max_columns", 40); pd.set_option("display.width", 220)

import decision_rule as dr
import run_evaluation as re_sv4

# Chạy lại toàn bộ pipeline SV4 (assert SHA-256, 6.499 row_id/cấu hình, fold khớp manifest, y_true khớp dữ liệu gốc)
re_sv4.main()"""))

cells.append(code("""dev_df, manifest, preds, protocol, audit = re_sv4.load_and_verify()
chk = (preds.groupby(["feature_set", "model", "variant"])
         .agg(n_rows=("row_id", "size"), n_unique_row_id=("row_id", "nunique"),
              n_fold=("fold", "nunique"), n_p=("y_true", "sum"))
         .reset_index())
print(f"development = {len(dev_df):,} | test khóa = {(manifest['split']=='test').sum():,} | dự đoán SV3 = {len(preds):,}")
display(chk)"""))

cells.append(md("""## 1. Bảng chỉ số đánh giá (OOF gộp & mean ± std theo 5 fold)

Mỗi dòng là **một cấu hình riêng** `(feature_set, model, variant)` — không gộp 16 cấu hình. Có thêm đối chứng `DummyClassifier` và **Always-p** (luôn dự đoán `p`)."""))
cells.append(code("""metrics_df = pd.read_csv(OUT_DIR / "evaluation_metrics.csv")
show = ["config_id", "TN_oof", "FP_oof", "FN_oof", "TP_oof", "accuracy_oof", "precision_p_oof", "recall_p_oof",
        "f1_p_oof", "f2_p_oof", "macro_f1_oof", "weighted_f1_oof", "balanced_accuracy_oof",
        "roc_auc_oof", "pr_auc_oof", "brier_oof", "mean_cost_oof"]
for fs in ["T3_full", "T2_early"]:
    display(Markdown(f"**OOF gộp — {fs}**"))
    display(metrics_df[metrics_df.feature_set == fs][show].round(6).reset_index(drop=True))"""))
cells.append(code("""ms = pd.read_csv(OUT_DIR / "metrics_mean_std.csv")
for fs in ["T3_full", "T2_early"]:
    display(Markdown(f"**Mean ± std theo 5 fold — {fs}**"))
    display(ms[ms.feature_set == fs].drop(columns="feature_set").reset_index(drop=True))"""))

cells.append(md("## 2. Ma trận nhầm lẫn (mô hình tốt nhất RF, LR, DT, BNB, Dummy, Always-p)"))
cells.append(code("""display(Image(filename=str(OUT_DIR / "confusion_matrices_T3.png")))
display(Image(filename=str(OUT_DIR / "confusion_matrices_T2.png")))"""))

cells.append(md("## 3. ROC Curve & PR Curve (chồng nhiều mô hình, cả T3_full và T2_early)"))
cells.append(code("""display(Image(filename=str(OUT_DIR / "roc_pr_curves.png")))"""))

cells.append(md("""## 4. Hiệu chỉnh xác suất: Brier Score & Calibration Plot

Dùng cột `score` = xác suất lớp `p = 1`. Bảng `calibration_bins.csv` là số liệu của Reliability Diagram (10 bin đều)."""))
cells.append(code("""brier = metrics_df.pivot_table(index="config_id", columns="feature_set", values="brier_oof").sort_values("T3_full")
display(brier.round(6))
cal = pd.read_csv(OUT_DIR / "calibration_bins.csv")
display(Markdown("**Số liệu Reliability Diagram — BernoulliNB (T3_full)** (mô hình lệch hiệu chỉnh rõ nhất)"))
display(cal[(cal.feature_set=="T3_full") & (cal.model=="BernoulliNB")][["bin_low","bin_high","n_in_bin","mean_score","frac_positive","abs_gap"]].round(4))
display(Image(filename=str(OUT_DIR / "calibration_plot.png")))"""))

cells.append(md("""## 5. So sánh ngưỡng dự đoán & chi phí `(10 × FN + FP) / N`

Ba chiến lược (mô-đun `decision_rule.py`, lưới ngưỡng cố định bước 0,005):
1. **Mặc định `0.5`**.
2. **Tối ưu chi phí** — ngưỡng cực tiểu hóa `(10 × FN + FP) / N`.
3. **Ưu tiên Recall** — ngưỡng **cao nhất** sao cho `Recall(p) ≥ 0,999`.

**Chống lạc quan:** bảng *nested* chọn ngưỡng cho fold *k* **chỉ từ 4 fold còn lại**, rồi áp dụng lên fold *k*; ghép 5 fold lại thành kết quả ngoài fold."""))
cells.append(code("""thr_oof = pd.read_csv(OUT_DIR / "threshold_comparison_oof.csv")
thr_nested = pd.read_csv(OUT_DIR / "threshold_comparison_nested.csv")
focus = ["RandomForest", "DecisionTree", "LogisticRegression", "BernoulliNB"]
cols_n = ["feature_set", "model", "variant", "rule", "threshold_mean", "threshold_min", "threshold_max",
          "FN", "FP", "recall_p", "precision_p", "f2_p", "mean_cost"]
display(Markdown("**Nested ngoài fold (ước lượng trung thực)**"))
display(thr_nested[thr_nested.model.isin(focus)][cols_n].round(5).reset_index(drop=True))
display(Markdown("**Chọn trên toàn bộ OOF (tham khảo — lạc quan hơn vì chọn & đánh giá cùng tập)**"))
display(thr_oof[thr_oof.model.isin(focus)][["feature_set","model","variant","rule","threshold","FN","FP","recall_p","f2_p","mean_cost"]].round(5).reset_index(drop=True))
display(Image(filename=str(OUT_DIR / "threshold_cost_curve.png")))"""))
cells.append(code("""def nrow(fs, mo, va, rule):
    return thr_nested[(thr_nested.feature_set==fs)&(thr_nested.model==mo)&(thr_nested.variant==va)&(thr_nested.rule==rule)].iloc[0]
lines = []
for fs in ["T3_full", "T2_early"]:
    for mo, va in [("BernoulliNB","default"), ("LogisticRegression","balanced"), ("RandomForest","balanced")]:
        d, c, r = (nrow(fs, mo, va, x) for x in ["default_0.5", "cost_optimal_nested", "recall_priority_nested"])
        lines.append(f"- **{mo} ({va}) — {fs}:** 0.5 → FN={int(d.FN)}, FP={int(d.FP)}, cost={d.mean_cost:.5f}; "
                     f"tối ưu chi phí (ngưỡng TB {c.threshold_mean:.3f}) → FN={int(c.FN)}, FP={int(c.FP)}, cost={c.mean_cost:.5f}; "
                     f"ưu tiên Recall (ngưỡng TB {r.threshold_mean:.3f}) → FN={int(r.FN)}, FP={int(r.FP)}, cost={r.mean_cost:.5f}")
display(Markdown("**Nhận xét tự động (nested):**\\n" + "\\n".join(lines)))"""))
cells.append(md("""**Diễn giải:** Với mô hình xác suất kém hiệu chỉnh (BernoulliNB), hạ ngưỡng giảm mạnh FN và chi phí ngay cả khi đánh giá nested. Với các mô hình gần như tách hoàn hảo (RF, LR, DT), ngưỡng chọn trên 4 fold có thể không tổng quát sang fold thứ 5: quy tắc "ngưỡng cao nhất còn đạt Recall mục tiêu" đặt ngưỡng sát mép phân bố score, nên có thể **phát sinh FN ngoài fold** — đây chính là lý do phải đánh giá nested thay vì chọn ngưỡng trên cùng tập."""))

cells.append(md("""## 6. Phân tích các trường hợp dự đoán sai

- `error_analysis.csv`: **từng ca** FN/FP của LR, DT, BNB (và RF — 0 ca), nối thuộc tính gốc theo `row_id`.
- `error_summary.csv`: đếm theo cấu hình; `error_profile.csv`: tỷ lệ mỗi giá trị thuộc tính trong nhóm lỗi so với toàn bộ lớp tương ứng."""))
cells.append(code("""err = pd.read_csv(OUT_DIR / "error_analysis.csv")
err_sum = pd.read_csv(OUT_DIR / "error_summary.csv")
display(err_sum[["feature_set","model","variant","FN","FP","FN_odor_n","FN_spore_r_or_w","FN_odor_n_and_spore_rw",
                 "share_FN_odor_n_and_spore_rw","FN_odor_foul_type_(p,c,f,y,s,m)","FN_score_median","FP_odor_n","top_FN_odor","top_FN_spore","top_FP_spore"]])
cols_e = ["feature_set","model","variant","error_type","row_id","fold","score","odor","spore-print-color","gill-size","cap-color","stalk-root","habitat","population"]
display(Markdown("**Toàn bộ ca FN của LogisticRegression & DecisionTree (mọi variant, cả 2 kịch bản)**"))
display(err[err.model.isin(["LogisticRegression","DecisionTree"]) & err.error_type.str.startswith("FN")][cols_e].reset_index(drop=True))
display(Markdown("**Các ca FP của BernoulliNB (T3_full)**"))
display(err[(err.model=="BernoulliNB") & (err.feature_set=="T3_full") & err.error_type.str.startswith("FP")][cols_e].reset_index(drop=True))
display(Markdown("**20 ca FN có score thấp nhất của BernoulliNB (T3_full)**"))
display(err[(err.model=="BernoulliNB") & (err.feature_set=="T3_full") & err.error_type.str.startswith("FN")][cols_e].head(20).reset_index(drop=True))"""))
cells.append(code("""prof = pd.read_csv(OUT_DIR / "error_profile.csv")
p = prof[(prof.feature_set=="T3_full") & (prof.model=="BernoulliNB") & prof.error_type.str.startswith("FN") & prof.attribute.isin(["odor","spore-print-color","gill-size"])]
display(Markdown("**Hồ sơ FN BernoulliNB (T3_full): tỷ lệ trong nhóm FN so với toàn bộ mẫu p**"))
display(p.sort_values(["attribute","count_in_errors"], ascending=[True, False])[["attribute","value","count_in_errors","share_in_errors","share_in_reference_class"]].round(4).reset_index(drop=True))
lrdt = err[err.model.isin(["LogisticRegression","DecisionTree"]) & err.error_type.str.startswith("FN")]
share = ((lrdt.odor=="n") & lrdt["spore-print-color"].isin(["r","w"])).mean()
display(Markdown(f"→ **{share:.0%}** ca FN của LR & DT ({len(lrdt)} dòng, cộng cả variant và kịch bản) có `odor = n` **và** `spore-print-color ∈ {{r, w}}`."))
display(Markdown("**Kiểm chứng bổ sung của SV3 — `audit_development.csv`**"))
display(audit)"""))
cells.append(md("""**Giải thích đặc điểm chung:**

1. **LR & DT — FN tập trung ở nấm không mùi.** Toàn bộ ca FN của LR và DT có `odor = n` (không mùi) và dấu bào tử `r` (xanh lục) hoặc `w` (trắng). Theo `data_card.md` (SV1): nhóm không mùi chủ yếu là nấm ăn được (chỉ 3,43 % là `p`) và cả 97 ca `p` không mùi đều có dấu `r` (61) hoặc `w` (36). Mô hình phải dựa vào tổ hợp thuộc tính hiếm nên dễ sót. Ở `T2_early` (bỏ `spore-print-color`) FN tăng (LR 4 → 6, DT 2 → 5) vì mất tín hiệu `r`.
2. **BernoulliNB — lỗi do giả định độc lập.** Phần lớn FN của BNB lại có **mùi hôi rõ** (`p` pungent, `c` creosote, `f` foul — nhóm 100 % độc), với `gill-size = n` và dấu bào tử `n`/`k`. BNB cộng dồn log-xác suất của từng thuộc tính độc lập trên 117 cột one-hot: nhiều thuộc tính "giống nấm ăn được" lấn át tín hiệu mạnh duy nhất là mùi → score rất thấp (trung vị ≈ 0,02). Đây là lỗi mô hình, không phải dữ liệu thiếu tín hiệu. FP của BNB đều là nấm ăn được không mùi (`odor = n`) có dấu `w`/`h`.
3. **RandomForest — không kết luận "hoàn hảo 100 %".** RF đạt FN = 0, FP = 0 trên CV phân tầng thường, nhưng theo `audit_development.csv` của SV3, khi **tách theo nhóm đặc điểm** (validation khác biệt hơn với train), RF balanced chỉ đạt **F2 ≈ 0,9756, bỏ sót 20 FN** (FP = 52). Kết hợp với phân tích của SV1 (99,97 % mẫu validation chỉ khác mẫu train gần nhất 1 thuộc tính), điểm tuyệt đối trên CV thường phần lớn do dữ liệu rất đồng nhất, chưa chứng minh khả năng tổng quát sang mẫu nấm mới."""))

cells.append(md("""## 7. Đánh giá theo nhóm dữ liệu

4 lát cắt (theo `data_card.md` và biên bản SV3): `odor`, `cap-color`, `habitat`, `stalk-root` thiếu/đủ — cho **cả 16 cấu hình**. Mỗi nhóm có **cỡ mẫu, số p, FN, Recall(p)**; nhóm **không có p** ghi `"Không xác định (n_p = 0)"`."""))
cells.append(code("""sg = pd.read_csv(OUT_DIR / "subgroup_evaluation.csv")
cols_g = ["subgroup_val","n_samples","n_p","n_e","FN","FP","recall_p_display","mean_cost"]
for fs, mo, va in [("T3_full","RandomForest","balanced"), ("T3_full","LogisticRegression","balanced"),
                   ("T2_early","LogisticRegression","balanced"), ("T3_full","BernoulliNB","default")]:
    for col in ["odor","cap-color","habitat","stalk_root_status"]:
        display(Markdown(f"**{mo} ({va}) — {fs} — theo `{col}`**"))
        display(sg[(sg.feature_set==fs)&(sg.model==mo)&(sg.variant==va)&(sg.subgroup_col==col)][cols_g].reset_index(drop=True))
display(Image(filename=str(OUT_DIR / "subgroup_evaluation.png")))"""))
cells.append(code("""# Tổng hợp: nhóm nào chứa FN ở từng mô hình (FN > 0)
hot = sg[sg.FN > 0].groupby(["feature_set","model","variant","subgroup_col"]).apply(
    lambda d: ", ".join(f"{v}:{fn}/{npp}" for v, fn, npp in zip(d.subgroup_val, d.FN, d.n_p)), include_groups=False).rename("nhóm có FN (FN/n_p)")
display(hot.reset_index())"""))

cells.append(md("""## 8. Kiểm chứng độc lập toàn bộ checklist (`verify_sv4.py`)

Script tính lại **mọi** con số bằng sklearn trực tiếp (không dùng `decision_rule.py` / `run_evaluation.py`), tái lập lại việc chọn ngưỡng nested cho 80 cặp fold × cấu hình, đối chiếu chéo với `model_comparison.csv` của SV3 và kiểm tra từng nhóm dữ liệu."""))
cells.append(code("""os.environ["SV4_SKIP_NB_CHECK"] = "1"   # mục 'notebook đã chạy' được kiểm ở lần chạy độc lập sau cùng
import importlib, verify_sv4
importlib.reload(verify_sv4)
rc = verify_sv4.main()
vc = pd.read_csv(OUT_DIR / "verification_checklist.csv")
display(Markdown(f"### Kết quả: **{(vc.status=='PASS').sum()}/{len(vc)} PASS**"))
display(vc)"""))

cells.append(md("## 9. Kết luận & bàn giao cho SV5"))
cells.append(code("""t3 = metrics_df[metrics_df.feature_set=="T3_full"].set_index("config_id")
t2 = metrics_df[metrics_df.feature_set=="T2_early"].set_index("config_id")
a = audit.set_index(audit.columns[0]).loc["Tách nhóm đặc điểm"] if audit.columns[0] != "F2" else audit.iloc[3]
txt = f'''
1. **Ứng viên dẫn đầu (T3_full):** RandomForest balanced — F2 = {t3.loc["RandomForest__balanced","f2_p_oof"]:.4f}, FN = {int(t3.loc["RandomForest__balanced","FN_oof"])}, FP = {int(t3.loc["RandomForest__balanced","FP_oof"])}, Brier = {t3.loc["RandomForest__balanced","brier_oof"]:.6f} (thấp nhất); RF default Brier = {t3.loc["RandomForest__default","brier_oof"]:.6f}.
2. **Không kết luận hoàn hảo:** audit SV3 (tách nhóm đặc điểm) → F2 = {float(a["F2"]):.4f}, FN = {int(a["FN"])}. SV5 cần kiểm tra overfitting/robustness trước khi khóa.
3. **T3 vs T2:** bỏ `spore-print-color` làm FN tăng ở LR ({int(t3.loc["LogisticRegression__balanced","FN_oof"])} → {int(t2.loc["LogisticRegression__balanced","FN_oof"])}) và DT ({int(t3.loc["DecisionTree__balanced","FN_oof"])} → {int(t2.loc["DecisionTree__balanced","FN_oof"])}); RF vẫn FN = 0.
4. **Đối chứng:** Dummy cost = {t3.loc["DummyClassifier__default","mean_cost_oof"]:.4f} (bỏ sót toàn bộ 3.133 p); Always-p cost = {t3.loc["AlwaysPBaseline__always_p","mean_cost_oof"]:.4f} (Recall = 1 nhưng FP = 3.366).
5. **Ngưỡng:** SV5 dùng `decision_rule.evaluate_nested_oof_thresholds(...)` trên dự đoán ngoài fold của mô hình sau tối ưu; chỉ đổi ngưỡng khỏi 0.5 khi kết quả nested cho chi phí thấp hơn.
6. **Phạm vi:** toàn bộ chỉ dùng 6.499 mẫu development; 1.625 mẫu test chưa được chạm tới.
'''
display(Markdown(txt))"""))

nb.cells = cells
nbf.write(nb, NB_PATH)
print(f"[OK] Đã tạo notebook: {NB_PATH}")

client = NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(BASE_DIR)}})
client.execute()
nbf.write(nb, NB_PATH)
print(f"[OK] Đã thực thi và lưu kết quả vào: {NB_PATH}")
