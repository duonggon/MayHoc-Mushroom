# Mushroom · Hồ sơ dữ liệu của nhóm 5

**Kịch bản đang chờ nhóm xác nhận.** Đề xuất T3 nếu đã có màu dấu bào tử lúc dự đoán. Khi chưa có kết quả này, dùng T2 và loại spore-print-color. Chốt kịch bản chính theo điều kiện đầu vào trước khi chạy benchmark. Các con số dưới đây mô tả dữ liệu của bài tập, không dùng để quyết định ăn nấm.

## Nguồn

[Mushroom, UCI Machine Learning Repository](https://doi.org/10.24432/C5959T), ID 73. Dữ liệu dựa trên sách *The Audubon Society Field Guide to North American Mushrooms* (1981). Tệp agaricus-lepiota.names, mục 2, 4 và 7–9, mô tả nguồn gốc, phạm vi, mã, dữ liệu thiếu và phân bố nhãn. Mục 3 ghi lại quy tắc P_1 dùng trong phân tích lỗi.

## Giấy phép

Đối chiếu mục **License** trên [trang UCI Mushroom](https://archive.ics.uci.edu/dataset/73/mushroom) cho thấy bộ dữ liệu dùng [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Nhóm giữ nguyên tệp gốc. Các thay đổi ở tệp dẫn xuất gồm chuẩn hóa tên bruises?, biểu diễn giá trị thiếu, lập danh sách chia mẫu và tổng hợp thống kê.

## Mô tả nhãn

Cột đầu là class. Nhãn e = 0 chỉ mẫu được tài liệu xếp là ăn được. Nhãn p = 1 là lớp dương, gồm cả mẫu độc và mẫu chưa rõ khả năng ăn được. Loại class khỏi X. Mã p ở cột khác có ý nghĩa riêng, chẳng hạn veil-type = p nghĩa là partial.

| Phạm vi | Dòng | e | p |
|---|---:|---:|---:|
| Gốc | 8.124 | 4.208 | 3.916 |
| Phát triển | 6.499 | 3.366 | 3.133 |
| Test đã khóa | 1.625 | 842 | 783 |

Số lượng lớp test được suy ra bằng phép trừ. Các phân tích về mùi, đặc điểm bị thiếu và độ tương đồng chỉ dùng tập phát triển.

## Giả định

Tệp .names quy định ý nghĩa và mã của từng cột nhưng không cung cấp thời điểm thu thập. Nhóm đề xuất các mốc sau để kiểm tra thuộc tính có thể biết trước dự đoán. Chúng không phải mốc thời gian do UCI quan sát.

| Mốc | Điều kiện có dữ liệu | Số biến ở riêng mốc này |
|---|---|---:|
| T0 | Ngữ cảnh tại nơi mọc | 2 |
| T1 | Quan sát hình thái | 16 |
| T2 | Ghi nhận bổ sung | 3 |
| T3 | Có kết quả dấu bào tử | 1 |

- T2 là kịch bản sớm gồm 21 biến ở T0–T2. T3 là kịch bản đầy đủ gồm 22 biến ở T0–T3. Cả hai đều cho phép stalk-root bị thiếu.
- Bản ghi về nơi mọc, trạng thái bầm và mùi được giả định có sẵn trước nhãn. Với các mã theo vị trí vòng, dùng đúng bản ghi UCI. Nếu thiếu thông tin về một vùng, không tự suy giá trị từ vùng khác.
- Nhóm đề xuất coi màu dấu bào tử là kết quả của một bước kiểm tra riêng và đặt biến này ở T3.
- Trong data_dictionary.csv, cột basis phân biệt thông tin nguồn với giả định của nhóm. Các cờ include_in_main và include_in_early lần lượt mô tả T3 và T2 trước bước chọn biến.

## Nguy cơ leakage

Dữ liệu không có ID đối tượng hoặc thời gian, chưa thấy thuộc tính nào được tài liệu mô tả là tính từ nhãn. Loại class, row_id, split và fold khỏi đầu vào. Không tra cứu thuộc tính còn thiếu từ nhãn hoặc loài đã biết. Dùng spore-print-color ở T2 sẽ đưa thông tin tương lai vào mô hình. Mùi có liên hệ mạnh với nhãn nhưng chưa có bằng chứng rằng mùi được tạo từ nhãn.

### Kiểm tra trùng lặp và độ tương đồng

Tệp gốc có 0 dòng trùng toàn bộ 23 cột và 0 dòng trùng trên 22 thuộc tính. Để kiểm tra các mẫu gần giống, đếm số thuộc tính khác nhau trên 22 biến. Hai ô cùng thiếu gốc thân được tính là bằng nhau. Mỗi mẫu validation chỉ được so với train tương ứng.

Trong 5 fold, 6.497/6.499 mẫu validation khác mẫu train gần nhất đúng 1 thuộc tính và 2 mẫu khác 2. Cả 6.499 mẫu đều có khoảng cách không quá 2. Số mẫu trùng hoàn toàn với train là 0.

| Cách chia | Dòng validation | Cách tối đa 1 biến | Tỷ lệ |
|---|---:|---:|---:|
| 5 fold gộp | 6.499 | 6.497 | 99,97% |
| Chia phụ phân tầng | 1.300 | 1.300 | 100,00% |
| Chia phụ theo thứ tự | 1.300 | 853 | 65,62% |

Chênh lệch tỷ lệ p là 0,03 điểm phần trăm khi chia phân tầng và 25,99 khi chia theo thứ tự. Với bộ dữ liệu này, chia phân tầng giữ tỷ lệ lớp sát nhau hơn. Phép so sánh này không thay đổi tệp chia chung.

Hai phép chia phụ cùng cỡ validation. Khi lấy các dòng cuối, cả tỷ lệ lớp và độ tương đồng với train đều đổi. Điều này có thể khiến kết quả phân tầng lạc quan khi ứng dụng cho mẫu khác biệt. Tương đồng cao tự nó chưa chứng minh có rò rỉ nhãn.

## Các nhóm dữ liệu

### Nhóm thuộc tính dành cho SV2

| feature_group | Ý nghĩa | Số biến | Các cột |
|---|---|---:|---|
| cap | Mũ | 3 | cap-shape, cap-surface, cap-color |
| bruises | Phản ứng bầm | 1 | bruises |
| odor | Mùi | 1 | odor |
| gill | Phiến | 4 | gill-attachment, gill-spacing, gill-size, gill-color |
| stalk | Thân và gốc | 6 | stalk-shape, stalk-root, stalk-surface-above-ring, stalk-surface-below-ring, stalk-color-above-ring, stalk-color-below-ring |
| veil | Màng che | 2 | veil-type, veil-color |
| ring | Vòng | 2 | ring-number, ring-type |
| spore | Dấu bào tử | 1 | spore-print-color |
| context | Quần thể và sinh cảnh | 2 | population, habitat |

SV2 bỏ riêng từng nhóm odor, cap, stalk trên cùng fold và cùng chỉ số. Nếu bắt đầu từ 22 biến ở T3 thì mỗi lượt lần lượt còn 21, 19, 16 biến trước mọi bước lọc khác. Không bỏ cộng dồn.

### Đề xuất so sánh hai kịch bản cho SV3

Hai mã dấu bào tử r và h có tỷ lệ p cao trên tập phát triển. Cần kiểm tra mức độ thay đổi kết quả khi bỏ thông tin này. Đề nghị báo cáo cả T2 và T3 trên cùng 5 fold với cùng cấu hình. Chỉ thay đổi cột spore-print-color. Xếp hạng riêng từng kịch bản và so sánh F2, FN, Brier theo từng cặp. Chưa có kết quả huấn luyện để kết luận mô hình nào sẽ đạt F2 bằng 1.

### Các nhóm mẫu dành cho SV4

Đánh giá riêng theo mùi, màu mũ và sinh cảnh. Bổ sung lát cắt thiếu hay đủ gốc thân. Mỗi nhóm cần nêu cỡ mẫu, số p, FN và recall p nếu có p. Khi nhóm không có p, ghi recall p không xác định thay vì suy diễn từ 0.

Trong 6.499 mẫu phát triển có 3.366 mẫu e (51,8%) và 3.133 mẫu p (48,2%). Hai lớp gần cân bằng.

Trong các nhóm mùi, 6 nhóm có 100% mẫu p gồm foul (f), fishy (y), spicy (s), pungent (p), creosote (c), musty (m). 2 nhóm có 0% mẫu p gồm anise (l), almond (a). Nhóm lớn nhất là nhóm không mùi, mã n, với 2.826 mẫu. Trong đó có 97 mẫu p (3,43%).

Màu mũ — buff (b) có 95/133 mẫu p (71,4%), green (r) có 0/15 mẫu p (0,0%), purple (u) có 0/10 mẫu p (0,0%).

Sinh cảnh — paths (p) có 782/891 mẫu p (87,8%), waste (w) có 0/157 mẫu p (0,0%).

Các tỷ lệ 0% và 100% có thể đến từ nhóm rất nhỏ, cần xem số mẫu đi kèm.

### Thiếu dữ liệu gốc thân

| Trạng thái | Số mẫu | e | p | Tỷ lệ p |
|---|---:|---:|---:|---:|
| thiếu (?) | 1.968 | 575 | 1.393 | 70,8% |
| có giá trị | 4.531 | 2.791 | 1.740 | 38,4% |

Nhóm thiếu có tỷ lệ p cao hơn 32,4 điểm phần trăm. Tỷ lệ thiếu trong 5 fold dao động từ 28,2% đến 31,9%. Trạng thái thiếu có liên hệ với nhãn trong mẫu này. Chưa thể xác định nguyên nhân hay kết luận việc thiếu có phụ thuộc vào chính giá trị chưa quan sát hay không.

SV2 so sánh điền giá trị phổ biến nhất với gán mã riêng MISSING trên cùng fold. Chỉ học giá trị điền từ train.

### Kiểm tra quy tắc mùi

Quy tắc P_1 trong .names dự đoán p khi odor nằm ngoài a, l, n. Quy tắc chỉ dùng mùi bỏ sót 97 mẫu p (FN), báo nhầm 0 mẫu e (FP). Accuracy 98,51%, recall lớp p 96,90%. Có 97/97 trường hợp bỏ sót thuộc nhóm không mùi.

Dấu bào tử màu xanh lục (r) có 61/61 mẫu p (100,0%). Màu nâu sô-cô-la (h) có 1.294/1.332 mẫu p (97,1%). Trong 97 mẫu p không mùi, 61 mẫu có dấu xanh lục (r) và 36 mẫu có dấu trắng (w).

Phân tích này dùng một quy tắc đã công bố về chính bộ dữ liệu. Dùng để chọn nhóm cần xem xét lỗi, không dùng để ước tính hiệu năng ngoài mẫu.

### Tính hợp lệ và tần suất mã

Kiểm tra tệp gốc cho thấy 0 ô rỗng, 0 mã unknown, 0 mã -1, 0 ô NA khi đọc nguyên mã và không có mã ngoài miền. Có 2.480 dấu ? tại stalk-root (30,53%). Đổi ? thành NA ở cột này. Giữ nguyên mã n của odor.

Tên bruises? đổi thành bruises. Cột hằng veil-type chỉ có mã p trên development. Biến này không giúp tách lớp và không gây rò rỉ chỉ vì trùng ký tự với nhãn. Nếu áp dụng lọc biến hằng, SV2 học bộ lọc trên train của từng fold.

**Mã hợp lệ có tần suất 0 trong toàn bộ tệp gốc**

- gill-attachment — d, n
- gill-spacing — d
- stalk-root — u, z
- veil-type — u
- ring-type — c, s, z

Đọc code_counts_raw, zero_frequency_codes và zero_frequency_codes_dev trong từ điển dưới dạng JSON. Phân biệt mã hợp lệ chưa thấy với mã sai miền. Bộ mã hóa chỉ học từ train fold.

**Mã hiếm trên tập phát triển.** Bảng dưới liệt kê các mã có tần suất dương và dưới 1%. Số trong ngoặc là số dòng. Không tự gộp hoặc xóa mã.

| Thuộc tính | Mã (số dòng) |
|---|---|
| cap-shape | s (27), c (4) |
| cap-surface | g (3) |
| cap-color | c (35), r (15), u (10) |
| odor | m (27) |
| gill-color | o (49), r (21) |
| stalk-surface-above-ring | y (17) |
| stalk-color-above-ring | c (27), y (5) |
| stalk-color-below-ring | c (27), y (19) |
| veil-color | y (5) |
| ring-number | n (27) |
| ring-type | f (38), n (27) |
| spore-print-color | r (61), y (38), o (37), b (36), u (34) |

## Giới hạn

1. Các bản ghi là mẫu giả định được mô tả từ sách hướng dẫn, không phải kết quả thu thập trực tiếp ngoài thực địa. Cách xây dựng này có thể góp phần tạo ra nhiều tổ hợp rất gần nhau. Tài liệu không xác nhận nguyên nhân của từng cặp chỉ khác một biến.
2. Phạm vi chỉ gồm 23 loài thuộc hai nhóm Agaricus và Lepiota trong tài liệu năm 1981. Không suy rộng sang các loài hay điều kiện khác.
3. Không có mã loài theo từng dòng nên không thể dùng GroupKFold theo loài từ các trường hiện có. Điểm CV phản ánh chủ yếu khả năng nhận diện các mẫu tương tự trong bộ dữ liệu. Chưa kiểm tra được khả năng dự đoán cho loài chưa gặp.
4. Nhãn p gộp cả trường hợp chưa rõ khả năng ăn được. Mô hình không thể phân biệt hai trường hợp này từ mục tiêu nhị phân hiện có.

## Mục tiêu đánh giá

Đề xuất xếp mô hình theo F2 trung bình cao nhất ở ngưỡng 0,5. Khi hòa, xét tổng FN thấp hơn, Brier ngoài fold thấp hơn, kiến trúc đơn giản hơn rồi mã cấu hình để chốt thứ tự. Chọn ngưỡng riêng bằng chi phí trung bình trên development. Tỷ lệ chi phí 10:1 là giả định tạm thời. Chi tiết nằm trong protocol.md và protocol.json. Test vẫn khóa cho đến khi SV5 hoàn tất các điều kiện trong giao thức.
