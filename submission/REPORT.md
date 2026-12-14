# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** _(điền)_
- **Họ và tên:** _(điền)_
- **Lớp (L3/L4):** _(điền)_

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

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = _(điền)_, đêm mưa `night_rain` = _(điền)_, `macro_recall` = _(điền)_.
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = _(điền)_, độ thổi phồng `optimism_gap` = _(điền)_.
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`): _(điền)_

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | _(điền)_ | _(điền)_ |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | _(điền)_ | Precision mẫu sạch trên tập kiểm tay = _(điền)_ |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | _(điền)_ | _(điền)_ |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | _(điền)_ | So với số lượt danh nghĩa = _(điền)_ |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = _(điền)_, khoảng cách chuẩn L2 `mean_l2_gap` = _(điền)_.
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`real_only`, `raw_sim`, `wide_dr`, `targeted_dr`): _(điền)_

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = _(điền)_; các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %`): _(điền)_ (nếu không có tỷ lệ nào bị loại, ghi `không có` và đối chiếu thêm `precision` ban ngày trong `candidate_v2.json`).
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = _(điền)_ (FPR ban ngày = _(điền)_), sai số hiệu chuẩn `ECE` = _(điền)_.
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = _(điền)_, F1 ban ngày = _(điền)_.
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = _(điền)_, F1 ban ngày = _(điền)_.
  - `det-v2` đã lọc + Targeted DR tại `α*`: đêm mưa = _(điền)_, F1 ban ngày = _(điền)_.
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành? _(điền)_
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa? _(điền)_

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn): _(điền)_
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`: _(điền)_
