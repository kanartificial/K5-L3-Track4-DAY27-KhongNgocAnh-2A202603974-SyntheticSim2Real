"""ST2 · Tuyển chọn mẫu khó (Hard-Example Curation) giữ 50% mẫu gần biên quyết định nhất."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.io import load_pack
from lib.model import train_detector_head
from starter import audit, curation, label_trust, mixing, sim_adapt


def sweep_alpha(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    sl_va: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alphas: tuple[float, ...],
) -> list[dict]:
    rows = []
    for alpha in alphas:
        Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, synth_X, synth_y, alpha)
        head = train_detector_head(Xm, ym, wm)
        sm = audit.slice_metrics(y_va, head.predict_proba(X_va), sl_va)
        rows.append({
            "alpha": float(alpha),
            "night_rain_recall": round(sm["per_slice"]["night_rain"]["recall"], 6),
            "day_clear_f1": round(sm["per_slice"]["day_clear"]["f1"], 6),
            "day_clear_recall": round(sm["per_slice"]["day_clear"]["recall"], 6),
            "macro_recall": round(sm["macro_recall"], 6),
        })
    return rows


def main() -> None:
    pack = load_pack(ROOT / "data" / "my_data")
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    keep_lt, _ = label_trust.filter_label_trust(G, min_iou=0.60, min_score=0.55, max_ghosts=0)
    keep_gen, _ = curation.dedup_and_decontaminate(G["emb"], keep_lt, X_va)

    csX, csy, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gs = sim_adapt.estimate_real_gap(csX, R["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(csX, gs, seed=42)

    cur_X = np.vstack([G["emb"][keep_gen], sim_dr])
    cur_y = np.concatenate([G["label"][keep_gen], csy])

    v1 = train_detector_head(X_tr, y_tr)
    probs_v1 = v1.predict_proba(cur_X)
    margin = np.abs(probs_v1 - 0.5)

    k_half = len(cur_y) // 2
    hard_idx = np.argsort(margin, kind="mergesort")[:k_half]
    rng = np.random.default_rng(42)
    rand_idx = rng.choice(len(cur_y), size=k_half, replace=False)

    alphas = (0.0, 0.1, 0.2, 0.3, 0.45, 0.65, 0.85)
    hard_curve = sweep_alpha(X_tr, y_tr, X_va, y_va, sl_va, cur_X[hard_idx], cur_y[hard_idx], alphas)
    rand_curve = sweep_alpha(X_tr, y_tr, X_va, y_va, sl_va, cur_X[rand_idx], cur_y[rand_idx], alphas)

    hard_sel = mixing.select_mix_ratio(hard_curve, max_day_drop=0.04)
    rand_sel = mixing.select_mix_ratio(rand_curve, max_day_drop=0.04)

    out = {
        "curated_total": int(len(cur_y)),
        "subset_size_50pct": int(k_half),
        "hard_mining_curve": hard_curve,
        "random_50pct_curve": rand_curve,
        "hard_mining_selection": hard_sel,
        "random_50pct_selection": rand_sel,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
