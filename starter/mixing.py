"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        count = int(np.sum(m))
        if count > 0:
            ece += (count / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    if not (0.0 <= alpha <= 0.95):
        raise ValueError(f"alpha must be in [0.0, 0.95], got {alpha}")

    rX = np.asarray(real_X, dtype=float)
    ry = np.asarray(real_y, dtype=int)
    sX = np.asarray(synth_X, dtype=float)
    sy = np.asarray(synth_y, dtype=int)

    if alpha <= 0.0 or len(sy) == 0:
        return rX.copy(), ry.copy(), np.ones(len(ry), dtype=float)

    B = float(len(ry))
    w_real = np.full(len(ry), (1.0 - alpha) * B / len(ry), dtype=float)
    w_synth = np.full(len(sy), alpha * B / len(sy), dtype=float)
    return np.vstack([rX, sX]), np.concatenate([ry, sy]), np.concatenate([w_real, w_synth])


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    if not sweep_rows:
        raise ValueError("sweep_rows cannot be empty")

    sorted_rows = sorted(sweep_rows, key=lambda r: float(r["alpha"]))
    base = sorted_rows[0]

    def _f1(row: dict) -> float:
        return float(row.get("day_clear_f1", row["day_clear_recall"]))

    base_f1 = _f1(base)
    base_rec = float(base["day_clear_recall"])
    min_allowed_f1 = base_f1 - max_day_drop
    min_allowed_rec = base_rec - max_day_drop

    eligible: list[dict] = []
    rejected_alphas: list[float] = []
    for row in sorted_rows:
        f1_ok = _f1(row) + 1e-12 >= min_allowed_f1
        rec_ok = float(row["day_clear_recall"]) + 1e-12 >= min_allowed_rec
        if f1_ok and rec_ok:
            eligible.append(row)
        else:
            rejected_alphas.append(float(row["alpha"]))

    pool = eligible if eligible else [base]
    best_nr = max(float(r["night_rain_recall"]) for r in pool)
    tied = [r for r in pool if best_nr - float(r["night_rain_recall"]) <= 1e-9]
    best = min(tied, key=lambda r: float(r["alpha"]))

    return {
        "selected_alpha": float(best["alpha"]),
        "baseline_day_clear_f1": base_f1,
        "min_allowed_day_clear_f1": float(min_allowed_f1),
        "selected_night_rain_recall": float(best["night_rain_recall"]),
        "selected_day_clear_f1": _f1(best),
        "selected_day_clear_recall": float(best["day_clear_recall"]),
        "eligible_alphas": [float(r["alpha"]) for r in eligible],
        "rejected_alphas": rejected_alphas,
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    sl = np.asarray(slice_ids, dtype=int)
    day_mask = sl == 0
    nr_mask = sl == 3

    candidates: list[dict] = []
    for t in np.round(np.linspace(0.15, 0.85, 15), 2):
        pred = (yp >= t).astype(int)
        fp_d = int(np.sum((yt[day_mask] == 0) & (pred[day_mask] == 1)))
        tn_d = int(np.sum((yt[day_mask] == 0) & (pred[day_mask] == 0)))
        day_fpr = fp_d / (fp_d + tn_d) if (fp_d + tn_d) > 0 else 0.0

        tp_n = int(np.sum((yt[nr_mask] == 1) & (pred[nr_mask] == 1)))
        fp_n = int(np.sum((yt[nr_mask] == 0) & (pred[nr_mask] == 1)))
        fn_n = int(np.sum((yt[nr_mask] == 1) & (pred[nr_mask] == 0)))
        prec_n = tp_n / (tp_n + fp_n) if (tp_n + fp_n) > 0 else 0.0
        rec_n = tp_n / (tp_n + fn_n) if (tp_n + fn_n) > 0 else 0.0
        f1_n = (2.0 * prec_n * rec_n / (prec_n + rec_n)) if (prec_n + rec_n) > 0 else 0.0

        candidates.append({
            "threshold": float(t),
            "night_rain_f1": float(f1_n),
            "night_rain_recall": float(rec_n),
            "day_clear_fpr": float(day_fpr),
        })

    feasible = [c for c in candidates if c["day_clear_fpr"] <= max_day_fpr + 1e-12]
    if feasible:
        pool = feasible
    else:
        min_fpr = min(c["day_clear_fpr"] for c in candidates)
        pool = [c for c in candidates if c["day_clear_fpr"] - min_fpr <= 1e-12]

    best_f1 = max(c["night_rain_f1"] for c in pool)
    tied = [c for c in pool if best_f1 - c["night_rain_f1"] <= 1e-9]
    return min(tied, key=lambda c: abs(c["threshold"] - 0.50))


def _binary_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    denom = 2 * tp + fp + fn
    return float(2.0 * tp / denom) if denom > 0 else 0.0


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    from lib.model import train_detector_head
    from starter import curation, label_trust, sim_adapt

    rX_tr = np.asarray(real_train_X, dtype=float)
    ry_tr = np.asarray(real_train_y, dtype=int)
    rX_va = np.asarray(real_val_X, dtype=float)
    ry_va = np.asarray(real_val_y, dtype=int)
    sl_va = np.asarray(real_val_slices, dtype=int)

    # 1. Lọc dữ liệu AI sinh (Label Trust + Decontamination + Near-Dedup)
    keep_lt, _ = label_trust.filter_label_trust(gen_pack, min_iou=0.60, min_score=0.55, max_ghosts=0)
    keep_gen, _ = curation.dedup_and_decontaminate(
        gen_pack["emb"], keep_lt, rX_va, dup_thresh=0.95, leak_thresh=0.95
    )
    gen_X = np.asarray(gen_pack["emb"], dtype=float)[keep_gen]
    gen_y = np.asarray(gen_pack["label"], dtype=int)[keep_gen]

    # 2. Làm sạch Sim và áp dụng Targeted Domain Randomization
    clean_sim_X, clean_sim_y, _ = sim_adapt.sanitize_sim_pool(sim_embs, sim_labels, max_abs=20.0)
    if len(clean_sim_X) > 0 and len(real_unlabeled_nr) > 0:
        gap_stats = sim_adapt.estimate_real_gap(clean_sim_X, real_unlabeled_nr)
        sim_dr = sim_adapt.apply_targeted_dr(clean_sim_X, gap_stats, seed=42, jitter_range=0.15)
    else:
        sim_dr = clean_sim_X

    # Gộp nguồn tổng hợp đã làm sạch
    synth_parts_X = [arr for arr in (gen_X, sim_dr) if len(arr) > 0]
    synth_parts_y = [arr for arr in (gen_y, clean_sim_y) if len(arr) > 0]
    if synth_parts_X:
        synth_X = np.vstack(synth_parts_X)
        synth_y = np.concatenate(synth_parts_y)
    else:
        synth_X = np.empty((0, rX_tr.shape[1]), dtype=float)
        synth_y = np.empty((0,), dtype=int)

    # 3. Baseline trên real_val để đặt ngưỡng bảo vệ day_clear_f1
    dc_m = sl_va == 0
    nr_m = sl_va == 3
    m_base = train_detector_head(rX_tr, ry_tr)
    p_base = m_base.predict_proba(rX_va)
    base_dc_f1 = _binary_f1(ry_va[dc_m], (p_base[dc_m] >= 0.5).astype(int)) if np.any(dc_m) else 1.0

    # 4. Quét (alpha, threshold) cùng ngân sách trên real_val
    alphas = (0.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75)
    thresholds = np.round(np.linspace(0.20, 0.80, 13), 2)

    best_obj = -1e9
    best_out: dict | None = None

    for alpha in alphas:
        Xm, ym, wm = make_same_budget_mix(rX_tr, ry_tr, synth_X, synth_y, alpha)
        head = train_detector_head(Xm, ym, wm)
        p_va = head.predict_proba(rX_va)
        ece = expected_calibration_error(ry_va, p_va, n_bins=10)
        ece_pen = max(0.0, ece - 0.055) * 5.0

        for th in thresholds:
            pred = (p_va >= th).astype(int)
            dc_f1 = _binary_f1(ry_va[dc_m], pred[dc_m]) if np.any(dc_m) else 1.0
            nr_f1 = _binary_f1(ry_va[nr_m], pred[nr_m]) if np.any(nr_m) else 0.0

            # Phạt mạnh nếu day_clear_f1 tụt quá 0.020 (dự phòng biên 0.025 trên test ẩn)
            dc_pen = max(0.0, (base_dc_f1 - 0.020) - dc_f1) * 12.0
            obj = nr_f1 - dc_pen - ece_pen - 0.005 * abs(float(th) - 0.50)

            if obj > best_obj:
                best_obj = obj
                best_out = {
                    "w": head.w.copy(),
                    "b": float(head.b),
                    "threshold": float(th),
                }

    assert best_out is not None
    return best_out
