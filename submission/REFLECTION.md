# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Antigravity 
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...): Hỗ trợ rà soát yêu cầu bài lab, gợi ý cài đặt các hàm NumPy trong `starter/`, kiểm tra lỗi `B1`–`B4`, và tổng hợp số liệu từ `results/*.json` vào báo cáo.

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc đoạn mã bạn đã tự kiểm chứng bằng số đo / test (và nếu công cụ AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện):
  - Đã chạy độc lập toàn bộ bộ kiểm thử đơn vị theo từng mốc (`python run.py check CP1` đến `CP5`), chạy pipeline đầy đủ (`python run.py all`), chạy chấm điểm công khai (`python evaluate.py` đạt **70.0/70.0** trên hai fixture `P1`, `P2`, bao gồm **15.0/15.0** cho thử thách mở `build_v2_recipe`), và đối chiếu trực tiếp các chỉ số trong `results/cp1_audit.json`–`cp5_mixing.json` với `submission/REPORT.md`.
  - Cụ thể ở `B2` (`box_area`), đã kiểm chứng bằng test `test_b2_box_area_degenerate_and_negative` rằng hộp đảo ngược `[30, 50, 10, 20]` cho diện tích `0.0` thay vì `+600.0`; ở `B4` (`expected_calibration_error`), đã kiểm chứng trên đầu vào `[0.85]*9 + [0.05]` ra đúng `0.23` theo trọng số `n_b / N`.
