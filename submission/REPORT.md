# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603974
- **Họ và tên:** Khổng Ngọc Anh
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? |  Dễ dẫn điến điểm cao giả. Các khung hình liên tiếp trong cùng một scene_id có bối cảnh, ánh sáng và vị trí vật thể gần như trùng khớp. Mô hình dễ dàng "học thuộc" các khung hình lân cận ở tập huấn luyện để đoán đúng trên tập kiểm định thay vì học khả năng tổng quát hóa sang cảnh đêm mưa mới.|
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Recall đêm mưa giảm hoặc không cải thiện, đồng thời Recall ban ngày cũng suy giảm. Dữ liệu AI sinh chưa kiểm chứng thường mang nhãn nhiễu và có khoảng cách miền với ảnh thật. Tín hiệu nhãn sai làm lệch hướng cập nhật trọng số, khiến mô hình vừa không học đúng đặc trưng đêm mưa thật, vừa phá vỡ ranh giới quyết định vốn ổn định của nhóm ban ngày.|
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không. Nhân bản nguyên mẫu không tạo thêm thông tin hay sự đa dạng mới|
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn cho kết quả tốt hơn. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | Sự sụt giảm (regression) của Recall (và Precision/mAP) trên các nhóm dữ liệu thật ban đầu, đặc biệt là recall nhóm ban ngày|

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = **0.9833** (98.33%), đêm mưa `night_rain` = **0.6500** (65.00%), `macro_recall` = **0.8931** (89.31%).
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = **0.8182** (81.82%), độ thổi phồng `optimism_gap` = **+0.1682** (+16.82 điểm %).
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`):
  1. `overall recall` đạt **0.9150** vì nhóm `day_clear` chiếm tới 360/612 mẫu (58.8%) với recall 98.33%, kéo trung bình gộp lên cao và che lấp mức recall 65.00% của `night_rain` (chỉ 120/612 mẫu).
  2. Khi chia ngẫu nhiên theo khung (`leaky_split`), toàn bộ 216 cảnh kiểm định bị trùng sang tập huấn luyện (`shared_scene_count = 216`, `leaked_val_ratio = 1.0`), khiến mô hình ghi nhớ bối cảnh các khung liền kề và thổi phồng giả recall đêm mưa thêm +16.82 điểm %.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | **640** | Gồm nhiều mẫu nhãn ảo giác, trùng lặp và rò rỉ tập kiểm định |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | **193** loại (**447** giữ, tỷ lệ giữ 69.84%) | Thiếu vật: 64, lệch hộp: 64, vật ma: 65. Precision mẫu sạch trên tập kiểm tay = **1.000** (100%, 45/45 mẫu giữ sạch; `dirty_rejection_recall = 1.000`, `residual_noise_rate = 0.000`) |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | **131** loại (**316** giữ cuối) | Rò rỉ kiểm định: 20, gần trùng lặp: 111; sau đó chọn **140** mẫu bất định cao nhất theo ngân sách (`informative_budget_selected`) |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | **215.27** | So với số lượt danh nghĩa = **852.0** (tỷ lệ hiệu dụng chỉ ~25.3%, do bình phương trọng số của các khung lặp lại ×15 làm mẫu số `sum(w^2)` tăng vọt) |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = **0.1917** (~19.17%), khoảng cách chuẩn L2 `mean_l2_gap` = **8.0715**. (Trước đó đã lọc bỏ 9 mẫu non-finite và 4 mẫu outlier trong `sim_pool`, giữ 407/420 mẫu.)
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`real_only`, `raw_sim`, `wide_dr`, `targeted_dr`):
  - `real_only`: `night_rain_recall` = **0.6500**, `day_clear_recall` = **0.9833**, `day_clear_f1` = **0.9725**, `macro_recall` = **0.8931**.
  - `raw_sim`: `night_rain_recall` = **0.7000**, nhưng `day_clear_recall` sập xuống **0.4222** (`day_clear_f1` = **0.5084**, `macro_recall` = **0.7139**) do đặc trưng mô phỏng lệch thang đo (`mean_l2_gap = 8.07`) và thiếu dropout nên kéo lệch ranh giới phân loại ban ngày.
  - `wide_dr`: `night_rain_recall` = **0.8333**, `day_clear_recall` = **0.9611**, `day_clear_f1` = **0.9428**, `macro_recall` = **0.9111**; nhiễu quá rộng làm mờ tín hiệu phân biệt ở cả ca đêm mưa lẫn ban ngày.
  - `targeted_dr`: `night_rain_recall` = **0.9667** (+31.67 điểm % so với `real_only`), `day_clear_recall` = **0.9500**, `day_clear_f1` = **0.9243**, `macro_recall` = **0.9708** — vượt trội nhờ căn chỉnh đúng mean/std từng kênh chủ động và mô phỏng đúng tỷ lệ dropout 19.17% của log thật.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = **0.20**; các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %`, ngưỡng tối thiểu `0.9325`): **[0.30, 0.45, 0.65, 0.85]** (ở `α = 0.30`, `day_clear_f1` tụt xuống `0.9243 < 0.9325`; đến `α = 0.85` tụt còn `0.8329`).
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = **0.65** (FPR ban ngày = **0.0500**), sai số hiệu chuẩn `ECE` = **0.0426** (4.26%).
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = **0.6500**, F1 ban ngày = **0.9725**.
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = **0.6333** (giảm cả so với `v1`), F1 ban ngày = **0.7168** (sập mạnh -25.58 điểm %).
  - `det-v2` đã lọc + Targeted DR tại `α* = 0.20`: trước hiệu chuẩn ngưỡng (0.50) đạt `night_rain_recall` = **0.9667**, `day_clear_f1` = **0.9405**; sau hiệu chuẩn ngưỡng `0.65` đạt `night_rain_recall` = **0.9333**, `night_rain_f1` = **0.9492**, `day_clear_f1` = **0.9441** (`precision = 0.9494`).
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành? Vì đường này tăng vọt lên **0.9673** ở `α = 0.45` và vẫn đạt **0.9477** ở `α = 0.85`, che khuất hoàn toàn việc `day_clear_f1` đã vi phạm ngưỡng bảo vệ (`0.9194` và `0.8329`) trên dữ liệu thật — dùng tập test có lẫn ảnh sinh sẽ khiến ta chọn `α` quá cao và gây quên nhóm ban ngày khi triển khai thật.
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa?
  - `B1` (`starter/audit.py::optimism_gap`): đảo dấu `honest - leaky` thay vì `leaky - honest`, làm độ thổi phồng rò rỉ cảnh bị báo âm.
  - `B2` (`starter/label_trust.py::box_area`): không chặn dưới chiều rộng/cao về `0.0`, khiến hộp suy biến có cả `x2 < x1` và `y2 < y1` cho diện tích dương giả (hỏng IoU).
  - `B3` (`starter/sim_adapt.py::channel_mean_std`): tính một giá trị mean/std gộp toàn ma trận thay vì theo từng kênh (`axis=0`), phá hỏng bước chuẩn hoá theo kênh trong `Targeted DR`.
  - `B4` (`starter/mixing.py::expected_calibration_error`): lấy trung bình cộng đều qua các bin thay vì nhân trọng số `n_b / N`, khiến bin thưa có sai số lớn bóp méo chỉ số `ECE`.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn):
  1. **Dự đoán 1 (Đúng):** Chia theo khung làm `night_rain_recall` tăng giả từ **0.6500** lên **0.8182** (`optimism_gap = +0.1682`) do toàn bộ 216 cảnh kiểm định bị rò rỉ sang tập huấn luyện.
  2. **Dự đoán 2 (Đúng):** Trộn thẳng dữ liệu AI sinh chưa lọc (`α = 0.30`) làm `night_rain_recall` giảm còn **0.6333** (thấp hơn cả `v1` = 0.6500) và `day_clear_f1` sập từ **0.9725** xuống **0.7168**.
  3. **Dự đoán 3 (Đúng):** Oversample ×15 lên **852.0** lượt danh nghĩa chỉ đạt **ESS = 215.27** (~25.3% số lượt) và `night_rain_recall` chỉ lên **0.8167**, kém xa `det-v2` (**0.9333** ở ngưỡng 0.65 / **0.9667** ở ngưỡng 0.50).
  4. **Dự đoán 4 (Đúng):** `targeted_dr` đạt `night_rain_recall = 0.9667` (`macro_recall = 0.9708`), vượt trội so với `wide_dr` (`0.8333`) và `raw_sim` (`0.7000`, `day_clear_f1` sập còn `0.5084`).
  5. **Dự đoán 5 (Đúng):** Khi tăng `α` lên `0.85`, `day_clear_recall` tụt còn **0.8444** và `day_clear_f1` tụt còn **0.8329**, xác nhận hiện tượng quên nhóm ban ngày và buộc cổng bảo vệ loại các mức `α >= 0.30`.
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`:
  - Đưa `results/candidate_v2.json` (`α* = 0.20`, `threshold = 0.65`) vào phát lại nhật ký (log replay) và mô phỏng vòng kín (closed-loop) để đo tỷ lệ báo động giả ban ngày, độ trễ phản xạ phanh/tránh vật cản vào đêm mưa, và kiểm tra cổng phát hành trên các cảnh thật chưa từng thấy.
