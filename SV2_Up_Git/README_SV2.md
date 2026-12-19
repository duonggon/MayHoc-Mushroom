# Nhóm 5 · UCI Mushroom | Bàn giao Thành viên 2 (SV2)

Thư mục này chứa toàn bộ mã nguồn, notebook đã chạy kiểm chứng, kết quả thí nghiệm tiền xử lý / ablation và hợp đồng dữ liệu đầu vào của **Thành viên 2 (SV2 — Tiền xử lý và thử bỏ thuộc tính)**.

> **Lưu ý học thuật:** Dữ liệu UCI Mushroom (ID 73, 8.124 dòng) gán `e = 0` và `p = 1` (gồm cả nấm độc và trường hợp chưa rõ khả năng ăn được). Mọi kết quả chỉ dùng cho bài tập học thuật. Tập `test` (1.625 dòng) giữ khóa kín tuyệt đối cho SV5.

---

## 1. Danh sách tệp bàn giao

### Gửi Người 3 (Benchmark) & Người 5 (Tối ưu & Test cuối)
- `02_Preprocessing.ipynb` — Notebook chạy được trên Google Colab và máy cục bộ, tái lập toàn bộ bảng số liệu và biểu đồ từ đầu đến cuối.
- `preprocessing.py` — Mô-đun Python tái sử dụng chứa:
  - `build_pipeline(estimator, feature_set, missing_strategy)` (`ColumnTransformer` + `Pipeline`, xử lý `?` -> thiếu, `OneHotEncoder(handle_unknown="ignore")`).
  - `load_development_data(...)` nạp đúng 6.499 dòng `development` và kiểm tra SHA-256 theo `protocol.json` của SV1.
  - `evaluate_cv_experiment(...)` & `extract_feature_mapping(...)`.
- `feature_mapping.csv` — Số chiều trước/sau mã hóa, tên cột sau mã hóa và ánh xạ về cột gốc theo từng fold `0..4` (khớp 100% giữa train và validation).
- `ablation_results.csv` — Bảng so sánh `most_frequent` vs `missing_label` (`MISSING`), 3 thí nghiệm ablation (`odor`, `cap-*`, `stalk-*`), đối chứng kịch bản `T2_early` (bỏ `spore-print-color`) và chênh lệch so với mốc.
- `ket_qua/control_config_sv3.json` — Cấu hình đối chứng chi tiết để SV3 tái lập mốc của SV2.
- `ket_qua/ablation_per_fold.csv` — Kết quả chi tiết từng fold.

### Gửi Người 6 (Đóng gói & Demo)
- `preprocessing.py` — Chứa hàm `validate_input(...)` và các lớp transformer chuẩn scikit-learn tương thích `joblib.dump`/`joblib.load`.
- `schema.json` — Hợp đồng đầu vào đầy đủ (22 thuộc tính, kiểu dữ liệu, miền mã hợp lệ theo UCI, mã tần suất 0 trên development, ký hiệu thiếu `?`, cột cấm, kịch bản T3/T2 và quy tắc xử lý mã lạ).
- `ket_qua/validate_input_tests.json` — Nhật ký kiểm thử 11 tình huống đầu vào (hợp lệ, thiếu `?`, thiếu `None`, thiếu cột, cột cấm `class`/`row_id`, sai kiểu, mã hợp lệ tần suất 0, mã lạ ngoài miền UCI, chuẩn hóa `bruises?`).

### Gói nén tiện chia sẻ
- `Ket_qua_SV2.zip` — Đóng gói các tệp bàn giao ở trên.

---

## 2. Hướng dẫn chạy lại trên Google Colab
1. Mở `02_Preprocessing.ipynb` trên Google Colab.
2. Tải lên thư mục `/content` các tệp:
   - `preprocessing.py`
   - `mushroom.zip` (hoặc `agaricus-lepiota.data`)
   - `MayHoc-Mushroom-gon.zip` (hoặc `Nhom5_Gon.zip`, hoặc 3 tệp rời `split_manifest.csv`, `data_dictionary.csv`, `protocol.json` của SV1)
3. Chọn **Runtime -> Run all**. Notebook tự tìm tệp, kiểm tra SHA-256 của SV1 và xuất lại toàn bộ bảng/biểu đồ.

---

## 3. Tóm tắt kết quả đã chạy (5 fold development, 6.499 mẫu)
- **Mô hình tham chiếu tạm thời (chưa khóa mô hình chính):** `LogisticRegression(max_iter=1000, solver='lbfgs', random_state=42)`, ngưỡng `0.5`, chi phí giả định tạm thời `C_FN=10, C_FP=1`.
- **So sánh xử lý `?` ở `stalk-root` trên `T3_full` (22 biến):**
  - `most_frequent` (mode `b` học trên mọi train fold, 116 cột): `F2 = 0.998978 ± 0.002285`, `FN = 4`, `FP = 0`, `Brier OOF = 0.000907`.
  - `missing_label` (`MISSING`, 117 cột): `F2 = 0.998978 ± 0.002285`, `FN = 4`, `FP = 0`, `Brier OOF = 0.000834` (**giảm 8,0% Brier**, đồng thời vượt trội trên `T3_drop_odor`, `T3_drop_cap` và `T2_early`).
  - **Đề xuất SV2 (tạm thời):** dùng `missing_label` (`MISSING`).
- **Ablation trên `T3` + `missing_label` (so với mốc `T3_full`):**
  - Bỏ `odor` (21 -> 108 cột): `F2 = 0.996997` (`-0.001981`), `FN = 10` (`+6`), `FP = 7` (`+7`), `Brier = 0.003151` (`+0.002317`).
  - Bỏ `cap-*` (19 -> 97 cột): `F2 = 0.998978` (`0.000000`), `FN = 4` (`+0`), `FP = 0` (`+0`), `Brier = 0.000924` (`+0.000089`).
  - Bỏ `stalk-*` (16 -> 84 cột): `F2 = 0.998210` (`-0.000768`), `FN = 7` (`+3`), `FP = 0` (`+0`), `Brier = 0.001357` (`+0.000523`).
  - Đối chứng kịch bản `T2_early` (bỏ `spore-print-color`, 21 -> 108 cột): `F2 = 0.998466` (`-0.000512`), `FN = 6` (`+2`), `FP = 0` (`+0`), `Brier = 0.001207` (`+0.000372`).
