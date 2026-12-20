# BÀN GIAO KẾT QUẢ NGƯỜI 4 (SV4 – ĐÁNH GIÁ MÔ HÌNH / EVALUATION)

**Nhóm 5 | Bộ dữ liệu:** UCI Mushroom (ID 73 – 8.124 mẫu)  
**Người đảm nhiệm:** Huỳnh Nhựt Cường & Dương Vĩnh Gôn  
**Bàn giao cho:** SV5 (Nguyễn Thành Đạt – Tối ưu, kiểm tra độ ổn định & đánh giá test cuối)

> **Lưu ý an toàn:** Lớp dương `p = 1` gồm cả nấm độc và nấm chưa rõ khả năng ăn được. Kết quả **chỉ phục vụ học thuật**, không dùng để khuyến nghị ăn nấm.

---

## 0. Kiểm chứng độc lập: **43/43 mục PASS**
`verify_sv4.py` tính lại **mọi** con số bằng sklearn trực tiếp (không dùng `decision_rule.py` hay `run_evaluation.py`), tái lập việc chọn ngưỡng nested cho 80 cặp fold × cấu hình, đối chiếu chéo với `model_comparison.csv` của SV3 và kiểm tra từng nhóm dữ liệu. Chi tiết xem `SV4_Ket_qua/verification_report.md` và `SV4_Ket_qua/verification_checklist.csv`.

| Yêu cầu checklist | Bằng chứng kiểm chứng |
|---|---|
| Lọc riêng 16 cấu hình `(feature_set, model, variant)`, không gộp | 16 nhóm; bảng chỉ số 18 dòng (16 + 2 Always-p), không trùng khóa |
| Mỗi cấu hình đủ 6.499 `row_id` duy nhất, `fold` khớp manifest | 16/16 cấu hình; 103.984/103.984 dòng khớp `fold`; 0 `row_id` test |
| Nối dữ liệu gốc theo `row_id` (từ 0) | `y_true == (class == 'p')` cho cả 6.499 dòng; thuộc tính của 798 ca lỗi khớp dữ liệu gốc |
| Accuracy, Precision, Recall, F1, Macro-F1, Weighted-F1, BA, ROC-AUC, PR-AUC, F2 (OOF + mean ± std) | Tính lại bằng sklearn: sai lệch lớn nhất **0** (OOF và mean ± std); khớp SV3 ở 16/16 cấu hình |
| Dummy + Always-p | Cả 2 kịch bản; Always-p: Recall = 1, Precision = 3.133/6.499, FP = 3.366, cost = 0,51793 |
| Confusion Matrix (RF, LR, DT, BNB, Dummy) | `confusion_matrices_T3.png`, `confusion_matrices_T2.png` (+ Always-p) |
| ROC & PR chồng nhiều mô hình, T3 và T2 | `roc_pr_curves.png`: 6 mô hình × 2 kịch bản |
| Brier + Calibration Plot | Brier tính lại khớp; `calibration_plot.png` + số liệu `calibration_bins.csv` (10 bin × 18 cấu hình) |
| Chi phí `(10 × FN + FP) / N`, 3 chiến lược ngưỡng | Mọi dòng bảng ngưỡng khớp công thức; 3 quy tắc × 16 cấu hình |
| Ngưỡng tính ngoài fold (nested) | Ngưỡng fold *k* chỉ chọn từ 4 fold còn lại — tái lập 80/80; tổng FN/FP theo fold = OOF |
| Liệt kê FN/FP (LR, DT, BNB) + đặc điểm chung | 798 ca lỗi khớp confusion matrix; **34/34** ca FN của LR & DT có `odor = n` **và** `spore-print-color ∈ {r, w}` |
| RF không kết luận "hoàn hảo" — trích audit SV3 | `audit_development.csv`: tách nhóm đặc điểm → **F2 = 0,9756, FN = 20, FP = 52** |
| ≥ 3 nhóm: odor, cap-color, habitat, stalk-root | 4 lát cắt × **16 cấu hình** (448 dòng); tổng mỗi lát = 6.499 mẫu và = FN tổng; 80 dòng `n_p = 0` ghi "Không xác định" |
| Notebook chạy được | `04_Evaluation.ipynb` chạy hết cell, 0 lỗi |

---

## 1. Danh mục tệp bàn giao
- `04_Evaluation.ipynb` — notebook đã chạy sẵn; tự chạy lại toàn bộ pipeline và phần kiểm chứng.
- `decision_rule.py` — mô-đun cho SV5: chỉ số, chi phí, chọn ngưỡng (tối ưu chi phí / ngưỡng cao nhất đạt Recall mục tiêu), đánh giá nested theo fold. Lưới ngưỡng cố định (bước 0,005), không phụ thuộc dữ liệu.
- `run_evaluation.py` — script tái lập toàn bộ kết quả.
- `verify_sv4.py` — script kiểm chứng độc lập (thoát mã 1 nếu có mục FAIL).
- `build_notebook.py` — dựng và thực thi notebook.
- `SV4_Ket_qua/`:
  - Chỉ số: `evaluation_metrics.csv`, `evaluation_per_fold.csv`, `metrics_mean_std.csv`, `evaluation_summary.json`
  - Ngưỡng: `threshold_comparison_oof.csv`, `threshold_comparison_nested.csv`, `threshold_nested_per_fold.csv`
  - Lỗi: `error_analysis.csv` (từng ca), `error_summary.csv`, `error_profile.csv`
  - Nhóm: `subgroup_evaluation.csv`
  - Calibration: `calibration_bins.csv`
  - Biểu đồ: `confusion_matrices_T3.png`, `confusion_matrices_T2.png`, `roc_pr_curves.png`, `calibration_plot.png`, `threshold_cost_curve.png`, `subgroup_evaluation.png`, kèm `figures_manifest.json`
  - Kiểm chứng: `verification_report.md`, `verification_checklist.csv`

> Dữ liệu gốc `data/agaricus-lepiota.data` (tải từ UCI, SHA-256 khớp `protocol.json`) không đưa vào zip; `run_evaluation.py` cần tệp này ở thư mục `data/`.

---

## 2. Kết quả chính (OOF 6.499 mẫu development, ngưỡng 0.5)

### `T3_full` (22 biến)
| Cấu hình | Accuracy | Precision(p) | Recall(p) | F1(p) | F2(p) | Brier | FN | FP | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RandomForest balanced | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | **0.000127** | 0 | 0 | 0.000000 |
| RandomForest default | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.000136 | 0 | 0 | 0.000000 |
| DecisionTree (bal/def) | 0.999692 | 1.000000 | 0.999362 | 0.999681 | 0.999489 | 0.000308 | 2 | 0 | 0.003077 |
| LogisticRegression balanced | 0.999385 | 1.000000 | 0.998723 | 0.999361 | 0.998978 | 0.000827 | 4 | 0 | 0.006155 |
| BernoulliNB | — | — | 0.890848 | — | 0.908 | 0.0514 | 342 | 43 | 0.53285 |

Bỏ `spore-print-color` (`T2_early`): FN của LR tăng 4 → 6, DT 2 → 5; RF vẫn FN = 0.

### Ngưỡng (nested ngoài fold)
| Mô hình | Kịch bản | 0.5 (FN / FP / cost) | Tối ưu chi phí | Ưu tiên Recall ≥ 0,999 |
|---|---|---|---|---|
| BernoulliNB | T3_full | 342 / 43 / 0,53285 | ngưỡng ≈ 0,001 → 69 / 117 / **0,12417** | ngưỡng 0 → 0 / 3.366 / 0,51793 |
| BernoulliNB | T2_early | 365 / 14 / 0,56378 | ngưỡng ≈ 0,005 → 68 / 100 / **0,12002** | ngưỡng 0 → 0 / 3.366 / 0,51793 |
| LogisticRegression bal | T3_full | 4 / 0 / **0,00615** | ≈ 0,203 → 4 / 22 / 0,00954 | ≈ 0,313 → 6 / 1 / 0,00939 |
| RandomForest bal | T3_full | 0 / 0 / **0** | 0,500 → 0 / 0 / 0 | ≈ 0,694 → 6 / 0 / 0,00923 |
| RandomForest bal | T2_early | 0 / 0 / **0** | 0,500 → 0 / 0 / 0 | ≈ 0,710 → 7 / 0 / 0,01077 |

**Diễn giải:** Hạ ngưỡng chỉ có lợi rõ với mô hình kém hiệu chỉnh (BNB). Với RF/LR, quy tắc "ngưỡng cao nhất còn đạt Recall ≥ 0,999" chọn trên 4 fold lại **gây FN ở fold giữ lại** — đúng lý do phải đánh giá nested. Khuyến nghị: giữ 0.5 cho RF, chỉ đổi ngưỡng khi kết quả nested cho chi phí thấp hơn.

---

## 3. Phân tích lỗi
1. **LR & DT:** 34/34 ca FN có `odor = n` và `spore-print-color ∈ {r, w}`. Nhóm không mùi chủ yếu là nấm ăn được (3,43 % `p`), và cả 97 ca `p` không mùi đều có dấu `r` hoặc `w` (theo `data_card.md`).
2. **BernoulliNB:** khoảng 80 % ca FN lại có **mùi hôi** (`p`, `c`, `f` – nhóm 100 % độc) với `gill-size = n`. Giả định độc lập làm nhiều thuộc tính "giống nấm ăn được" lấn át tín hiệu mùi, nên score rất thấp (trung vị ≈ 0,02). 43 ca FP (T3) đều là nấm ăn được không mùi có dấu `w`/`h`.
3. **RandomForest:** FN = 0, FP = 0 trên CV phân tầng, **nhưng** audit của SV3 (tách nhóm đặc điểm) cho **F2 ≈ 0,9756, sót 20 FN**. Theo SV1, 99,97 % mẫu validation chỉ khác mẫu train gần nhất 1 thuộc tính, nên điểm tuyệt đối chưa chứng minh khả năng tổng quát. SV5 cần kiểm tra robustness.

---

## 4. Cách tái lập
```powershell
python run_evaluation.py      # tạo lại SV4_Ket_qua/
python verify_sv4.py          # kiểm chứng độc lập (43 mục)
python build_notebook.py      # dựng + chạy 04_Evaluation.ipynb
```

## 5. SV5 dùng `decision_rule.py`
```python
import decision_rule as dr
per_fold_df, summary_df = dr.evaluate_nested_oof_thresholds(
    df_oof, fold_col="fold", y_col="y_true", score_col="score",
    c_fn=10.0, c_fp=1.0, min_recall=0.999,
)
```
