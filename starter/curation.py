"""CP3 · Khử mẫu gần trùng, chống rò rỉ tập kiểm định và tính cỡ mẫu hiệu dụng (ESS)."""
from __future__ import annotations

import math
import numpy as np


def cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Tính ma trận độ tương đồng cosine kích thước (N, M) giữa A (N, D) và B (M, D).

    An toàn với vector không (chia cho max(||v||_2, 1e-12)).
    Ví dụ: A = [[1, 0]], B = [[1, 1], [0, 2]] -> [[0.707107, 0.0]].
    """
    A_arr = np.asarray(A, dtype=float)
    B_arr = np.asarray(B, dtype=float)
    if A_arr.shape[0] == 0 or B_arr.shape[0] == 0:
        return np.zeros((A_arr.shape[0], B_arr.shape[0]), dtype=float)
    a_norm = np.maximum(np.linalg.norm(A_arr, axis=1, keepdims=True), 1e-12)
    b_norm = np.maximum(np.linalg.norm(B_arr, axis=1, keepdims=True), 1e-12)
    return (A_arr / a_norm) @ (B_arr / b_norm).T


def dedup_and_decontaminate(
    embs: np.ndarray,
    candidate_mask: np.ndarray,
    val_embs: np.ndarray,
    dup_thresh: float = 0.95,
    leak_thresh: float = 0.95,
) -> tuple[np.ndarray, dict]:
    """Khử rò rỉ sang tập kiểm định thật (decontamination) và khử trùng lặp nội bộ (near-dedup).

    Quy tắc theo thứ tự trên các mẫu có `candidate_mask[i] == True`:
        1. Chống rò rỉ: nếu độ tương đồng cosine lớn nhất giữa mẫu i và `val_embs` >= `leak_thresh`
           (khi `len(val_embs) > 0`), loại mẫu i và tăng `dropped_val_leak`.
        2. Khử trùng lặp tham lam theo thứ tự chỉ số tăng dần: duyệt các ứng viên còn lại,
           giữ mẫu i nếu chưa có mẫu nào đã giữ trước đó có cosine similarity với i >= `dup_thresh`;
           ngược lại loại mẫu i và tăng `dropped_duplicate`.

    Trả về `(final_keep_mask, stats)` với `stats` gồm:
        `candidates_in`, `dropped_val_leak`, `dropped_duplicate`, `kept_final`.
    """
    emb_arr = np.asarray(embs, dtype=float)
    cand_mask = np.asarray(candidate_mask, dtype=bool)
    val_arr = np.asarray(val_embs, dtype=float)

    cand_indices = np.where(cand_mask)[0]
    candidates_in = int(len(cand_indices))
    dropped_val_leak = 0
    dropped_duplicate = 0
    final_keep_mask = np.zeros(len(emb_arr), dtype=bool)

    if len(val_arr) > 0 and candidates_in > 0:
        sim_val = cosine_sim_matrix(emb_arr[cand_indices], val_arr)
        is_leak = np.max(sim_val, axis=1) >= leak_thresh
        dropped_val_leak = int(np.sum(is_leak))
        remaining_indices = cand_indices[~is_leak]
    else:
        remaining_indices = cand_indices

    if len(remaining_indices) > 0:
        rem_embs = emb_arr[remaining_indices]
        rem_norms = np.maximum(np.linalg.norm(rem_embs, axis=1, keepdims=True), 1e-12)
        rem_unit = rem_embs / rem_norms
        kept_units: list[np.ndarray] = []
        for pos, idx in enumerate(remaining_indices):
            vec = rem_unit[pos]
            if kept_units:
                sims = np.dot(np.asarray(kept_units), vec)
                if float(np.max(sims)) >= dup_thresh:
                    dropped_duplicate += 1
                    continue
            kept_units.append(vec)
            final_keep_mask[idx] = True

    stats = {
        "candidates_in": candidates_in,
        "dropped_val_leak": dropped_val_leak,
        "dropped_duplicate": dropped_duplicate,
        "kept_final": int(np.sum(final_keep_mask)),
    }
    return final_keep_mask, stats


def effective_sample_size(weights: np.ndarray) -> float:
    """Tính cỡ mẫu hiệu dụng Kish: ESS = (sum w_i)^2 / sum(w_i^2) cho trọng số không âm.

    Ví dụ (Slide 95): 980 mẫu trọng số 1 và 20 mẫu hiếm lặp lại ×10 (trọng số 10):
    tổng số lượt mẫu = 1180, nhưng sum(w^2) = 980 + 2000 = 2980 -> ESS = 1180^2 / 2980 ≈ 467.25.
    Trả về 0.0 nếu mảng rỗng hoặc tổng trọng số <= 0.
    """
    w = np.asarray(weights, dtype=float)
    if w.size == 0:
        return 0.0
    total = float(np.sum(w))
    if total <= 0.0:
        return 0.0
    denom = float(np.sum(w * w))
    if denom <= 0.0:
        return 0.0
    return float((total * total) / denom)


def select_informative_budget(
    labels: np.ndarray,
    v1_probs: np.ndarray,
    keep_mask: np.ndarray,
    budget_k: int = 120,
    min_class_ratio: float = 0.40,
) -> np.ndarray:
    """Chọn tối đa `budget_k` mẫu hữu ích nhất (bất định cao nhất) từ các mẫu đã qua lọc `keep_mask`,
    đồng thời bảo đảm cân bằng lớp (Active / Hard-Example Curation dưới ngân sách cố định).

    Độ bất định của mẫu i dưới model hiện tại `v1`: `u_i = 1.0 - |2 * p_i - 1.0|` (cao nhất bằng 1.0 khi p = 0.5).
    Quy tắc chọn tất định:
        1. Chỉ xét các chỉ số `i` có `keep_mask[i] == True`. Nếu tổng số ứng viên <= `budget_k`, giữ toàn bộ.
        2. Tách ứng viên thành 2 nhóm `pos` (`label == 1`) và `neg` (`label == 0`), mỗi nhóm sắp xếp theo
           `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        3. Định mức tối thiểu mỗi lớp: `q = int(math.floor(budget_k * min_class_ratio))`.
           Lấy trước tối đa `q` mẫu đầu từ `pos` và tối đa `q` mẫu đầu từ `neg`.
        4. Phần ngân sách còn dư (`budget_k - len(chosen)`) lấy tiếp từ các ứng viên chưa chọn của cả hai lớp
           theo `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        5. Trả về mảng bool `selected_mask` dài bằng `len(labels)`.
    """
    y = np.asarray(labels, dtype=int)
    p = np.asarray(v1_probs, dtype=float)
    km = np.asarray(keep_mask, dtype=bool)
    selected_mask = np.zeros(len(y), dtype=bool)

    cand = np.where(km)[0]
    if budget_k <= 0 or len(cand) == 0:
        return selected_mask
    if len(cand) <= budget_k:
        selected_mask[cand] = True
        return selected_mask

    u = 1.0 - np.abs(2.0 * p - 1.0)
    pos = sorted([int(i) for i in cand if y[i] == 1], key=lambda i: (-float(u[i]), i))
    neg = sorted([int(i) for i in cand if y[i] == 0], key=lambda i: (-float(u[i]), i))

    q = int(math.floor(budget_k * min_class_ratio))
    chosen_set = set(pos[:q]) | set(neg[:q])
    rem_budget = max(0, budget_k - len(chosen_set))
    remaining = sorted([int(i) for i in cand if int(i) not in chosen_set], key=lambda i: (-float(u[i]), i))
    final_chosen = list(chosen_set) + remaining[:rem_budget]

    selected_mask[final_chosen] = True
    return selected_mask
