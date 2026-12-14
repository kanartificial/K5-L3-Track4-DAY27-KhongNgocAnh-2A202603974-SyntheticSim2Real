# Phần mở rộng (Stretch · ST1 & ST2) · Lab Day 27

- **MSHV:** 2A202603974
- **Họ và tên:** Khổng Ngọc Anh

## ST1 · Hiệu chỉnh ngưỡng lọc Label Trust từ tập kiểm tay (`stretch/tune_trust.py`)

- **Phương pháp:** Quét lưới `min_iou ∈ [0.40, 0.85]` (10 mốc) × `min_score ∈ [0.35, 0.80]` (10 mốc) trên tập con 60 mẫu kiểm tay (`audit_mask`, `audit_is_clean`) với ràng buộc `clean_precision_kept >= 0.98` và tối đa hoá số mẫu giữ lại `kept`.
- **Kết quả tìm ngưỡng:**
  - Ngưỡng tối ưu tìm được: `min_iou* = 0.60`, `min_score* = 0.55` (trùng với cấu hình mặc định).
  - Số mẫu giữ sau Label Trust: **447 / 640** (`clean_precision_kept = 1.000`, `dirty_rejection_recall = 1.000`); sau khử trùng lặp và rò rỉ còn **316** mẫu.
  - Ở CP5 (`max_day_drop = 0.04`): `selected_alpha = 0.20`, `selected_night_rain_recall = 0.9667`, `selected_day_clear_f1 = 0.9380`; sau hiệu chuẩn ngưỡng (`threshold = 0.65`): `night_rain_recall = 0.9167`, `night_rain_f1 = 0.9322`.
  - Độ thay đổi Recall đêm mưa so với ngưỡng mặc định: `Δ = 0.0000` (vì ngưỡng mặc định `(0.60, 0.55)` đã đạt cực trị tối ưu trên tập kiểm tay của MSHV `2A202603974`).

## ST2 · Tuyển chọn mẫu khó (Hard-Example Curation) tiết kiệm ngân sách (`stretch/hard_mining.py`)

- **Phương pháp:** Từ **723** mẫu tổng hợp đã làm sạch (`316` từ `gen_pool` + `407` từ `sim_pool` sau Targeted DR), chấm độ bất định bằng `det-v1` và giữ lại 50 % (**361** mẫu) theo hai cách ở cùng ngân sách trộn `α`:
  1. **Hard-mining 50 %:** giữ 361 mẫu có `|p - 0.5|` nhỏ nhất.
  2. **Random 50 %:** chọn ngẫu nhiên 361 mẫu (`seed = 42`).

- **So sánh đường cong trộn `α` (`max_day_drop = 0.04`, ngưỡng bảo vệ `day_clear_f1 >= 0.9325`):**

| `α` | Hard-mining `night_rain_recall` | Hard-mining `day_clear_f1` | Random 50% `night_rain_recall` | Random 50% `day_clear_f1` |
|---|---|---|---|---|
| 0.00 | 0.6500 | 0.9725 | 0.6500 | 0.9725 |
| 0.10 | 0.8667 | 0.9589 | 0.9333 | 0.9534 |
| 0.20 | 0.9333 | 0.9534 | **0.9667** | 0.9380 |
| 0.30 | **0.9667** | **0.9482** | 0.9667 | 0.9243 *(loại)* |
| 0.45 | 0.9667 | 0.9344 | 0.9667 | 0.9189 *(loại)* |
| 0.65 | 0.9667 | 0.9264 *(loại)* | 0.9833 | 0.8907 *(loại)* |
| 0.85 | 0.9833 | 0.8691 *(loại)* | 0.9833 | 0.8099 *(loại)* |

- **Nhận xét:**
  - **Hard-mining 50 %** bảo vệ nhóm ban ngày tốt hơn rõ rệt khi tăng `α`: giữ được tới `α ∈ [0.0, 0.45]` hợp lệ (so với chỉ `[0.0, 0.2]` ở Random 50 %), đạt `α* = 0.30` với `night_rain_recall = 0.9667` và `day_clear_f1 = 0.9482` (+0.0102 F1 ban ngày so với `α* = 0.20` của Random 50 %).
  - Lý do: các mẫu gần biên quyết định (`|p - 0.5|` nhỏ) tập trung trực tiếp vào vùng nhập nhằng của ca đêm mưa mà ít kéo lệch phân phối đặc trưng ban ngày vốn đã tách biệt rõ.
