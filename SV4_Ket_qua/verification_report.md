# Báo cáo kiểm chứng độc lập SV4 — Nhóm 5 (UCI Mushroom)

**Kết quả: 43/43 mục PASS.** Mọi con số được tính lại bằng `verify_sv4.py` (sklearn trực tiếp, không dùng `decision_rule.py` / `run_evaluation.py`) rồi đối chiếu với tệp trong `SV4_Ket_qua/`.

## 1. Toàn vẹn trước khi đánh giá

| Trạng thái | Mục kiểm tra | Bằng chứng |
|---|---|---|
| ✅ PASS | SHA-256 dữ liệu gốc khớp protocol.json (SV1) | e65d082030501a3e… |
| ✅ PASS | SHA-256 split_manifest.csv khớp protocol.json | 0d9f083203d10eae… |
| ✅ PASS | Số mẫu development = 6.499, test khóa = 1.625 | dev=6499, test=1625 |
| ✅ PASS | Lọc riêng theo (feature_set, model, variant): đúng 16 cấu hình | 16 cấu hình |
| ✅ PASS | Mỗi cấu hình đủ 6.499 row_id duy nhất, trùng khớp tập development | 16/16 cấu hình đạt |
| ✅ PASS | Cột fold khớp split_manifest.csv ở mọi cấu hình | 103.984/103.984 dòng khớp |
| ✅ PASS | Không có row_id thuộc tập test trong dự đoán | 0 dòng test bị lộ |
| ✅ PASS | Nối dữ liệu gốc theo row_id (từ 0): y_true == (class=='p') cho mọi dòng | 6499 row_id kiểm tra, row_id=0 có class='p' |
| ✅ PASS | Thuộc tính trong error_analysis.csv khớp dữ liệu gốc theo row_id | 798 dòng lỗi đối chiếu |
| ✅ PASS | Không có row_id test trong error_analysis.csv | 0 dòng |

## 2. Chỉ số đánh giá (OOF + mean ± std 5 fold)

| Trạng thái | Mục kiểm tra | Bằng chứng |
|---|---|---|
| ✅ PASS | Đủ 10 chỉ số bắt buộc + F2(p), Brier, cost ở cả dạng OOF, mean và std | đủ 36 cột |
| ✅ PASS | Có cả T3_full và T2_early | ['T2_early', 'T3_full'] |
| ✅ PASS | Mỗi dòng bảng chỉ số là 1 cấu hình riêng (không gộp) | 18 dòng = 16 cấu hình SV3 + 2 Always-p |
| ✅ PASS | Tính lại độc lập bằng sklearn: OOF khớp tuyệt đối | sai lệch lớn nhất = 0.00e+00 |
| ✅ PASS | Tính lại độc lập: mean ± std theo 5 fold khớp | sai lệch lớn nhất = 0.00e+00 |
| ✅ PASS | evaluation_per_fold.csv có đủ 5 fold × 18 cấu hình | 90 dòng |
| ✅ PASS | Đối chiếu chéo với model_comparison.csv của SV3 (FN, FP, Brier, F2, AUC, BA) | 16/16 cấu hình khớp |
| ✅ PASS | Có đối chứng DummyClassifier ở cả 2 kịch bản | T3_full + T2_early |
| ✅ PASS | Có đối chứng Always-p: Recall=1, Precision=3133/6499, FP=3366 | cost Always-p = 0.51793 |

## 3. Biểu đồ chuẩn

| Trạng thái | Mục kiểm tra | Bằng chứng |
|---|---|---|
| ✅ PASS | 6 biểu đồ PNG tồn tại và không rỗng | đủ 6 tệp |
| ✅ PASS | confusion_matrices_T3.png: có mô hình tốt nhất (RF), LR, DT, BNB, Dummy | AlwaysPBaseline__always_p, BernoulliNB__default, DecisionTree__balanced, DummyClassifier__default, LogisticRegression__balanced, RandomForest__balanced |
| ✅ PASS | confusion_matrices_T2.png: có mô hình tốt nhất (RF), LR, DT, BNB, Dummy | AlwaysPBaseline__always_p, BernoulliNB__default, DecisionTree__balanced, DummyClassifier__default, LogisticRegression__balanced, RandomForest__balanced |
| ✅ PASS | ROC & PR chồng ≥ 5 mô hình trên cùng trục, cho cả T3_full và T2_early | 6 mô hình / ['T3_full', 'T2_early'] |

## 4. Hiệu chỉnh xác suất

| Trạng thái | Mục kiểm tra | Bằng chứng |
|---|---|---|
| ✅ PASS | Brier dùng cột score (xác suất p=1) — đã tính lại độc lập ở mục 2 | brier_oof khớp brier_score_loss(y_true, score) |
| ✅ PASS | calibration_bins.csv: 10 bin × 18 cấu hình, tổng mẫu mỗi cấu hình = 6.499 | 180 dòng |
| ✅ PASS | Calibration Plot (Reliability Diagram) có cho RF, DT, LR, BNB ở 2 kịch bản | RandomForest__balanced, DecisionTree__balanced, LogisticRegression__balanced, BernoulliNB__default |

## 5. Ngưỡng & chi phí (10×FN + FP)/N

| Trạng thái | Mục kiểm tra | Bằng chứng |
|---|---|---|
| ✅ PASS | Mọi dòng bảng ngưỡng: mean_cost == (10×FN + FP)/N | 0 dòng lệch |
| ✅ PASS | ≥ 3 chiến lược ngưỡng cho mỗi cấu hình (OOF) | 16 cấu hình × 3 quy tắc |
| ✅ PASS | Có đủ 3 chiến lược ở dạng nested ngoài fold | ['cost_optimal_nested', 'default_0.5', 'recall_priority_nested'] |
| ✅ PASS | Tái lập độc lập ngưỡng OOF (0.5 / tối ưu chi phí / ngưỡng CAO NHẤT có Recall ≥ 0.999) | 16/16 cấu hình khớp |
| ✅ PASS | Nested: ngưỡng fold k chỉ chọn trên 4 fold còn lại (tái lập 80 lần chọn × 2 quy tắc) | 80/80 fold-cấu hình khớp; tổng FN/FP theo fold = OOF |

## 6. Phân tích lỗi

| Trạng thái | Mục kiểm tra | Bằng chứng |
|---|---|---|
| ✅ PASS | error_analysis.csv liệt kê ĐỦ từng ca FN và FP (LR, DT, BNB, RF) khớp confusion matrix | 798 ca lỗi |
| ✅ PASS | Đặc điểm chung FN của LR & DT: odor = n VÀ spore-print-color ∈ {r, w} | 34/34 ca FN = 100% |
| ✅ PASS | Đã phân tích riêng BNB (FN không chỉ ở odor=n) — có error_summary & error_profile | BNB: 80% FN có mùi hôi p/c/f — lỗi do giả định độc lập, không phải do thiếu tín hiệu |
| ✅ PASS | RandomForest FN = 0, FP = 0 trên CV thường (cả 4 cấu hình) | 4 cấu hình RF |
| ✅ PASS | audit_development.csv SV3: tách nhóm đặc điểm → F2 ≈ 0,9756, FN = 20 | F2=0.9756, FN=20, FP=52 |
| ✅ PASS | Notebook & README trích dẫn audit SV3 (không kết luận 'hoàn hảo 100%') | có trích dẫn F2 ≈ 0.9756 / 20 FN |

## 7. Đánh giá theo nhóm dữ liệu

| Trạng thái | Mục kiểm tra | Bằng chứng |
|---|---|---|
| ✅ PASS | Có 4 lát cắt: odor, cap-color, habitat, stalk-root thiếu/đủ | ['cap-color', 'habitat', 'odor', 'stalk_root_status'] |
| ✅ PASS | Có cột cỡ mẫu, số p, FN, Recall(p) | đủ cột |
| ✅ PASS | Đánh giá nhóm cho đủ 16 cấu hình SV3 | 16 cấu hình |
| ✅ PASS | Tính lại độc lập cỡ mẫu, n_p, FN, Recall(p) từng nhóm; tổng nhóm = 6.499 và = FN tổng | 448 dòng nhóm khớp |
| ✅ PASS | Nhóm không có p ghi 'Không xác định' (không ghi 0 hay 1) | 80 dòng nhóm có n_p = 0, ví dụ odor ∈ ['a', 'l'] |

## 8. Notebook bàn giao

| Trạng thái | Mục kiểm tra | Bằng chứng |
|---|---|---|
| ✅ PASS | 04_Evaluation.ipynb đã chạy hết cell, không có lỗi | 15 cell code, 0 lỗi, 0 cell chưa chạy |
