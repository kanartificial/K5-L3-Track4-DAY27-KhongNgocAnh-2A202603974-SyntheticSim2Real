"""ST1 · Hiệu chỉnh ngưỡng lọc Label Trust từ tập kiểm tay 60 mẫu."""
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


def evaluate_cp5_with_trust(
    pack_dir: Path,
    min_iou: float,
    min_score: float,
    max_day_drop: float = 0.04,
) -> dict:
    pack = load_pack(pack_dir)
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    keep_lt, rep = label_trust.filter_label_trust(
        G, min_iou=min_iou, min_score=min_score, max_ghosts=0
    )
    aq = label_trust.audit_filter_quality(keep_lt, G["audit_mask"], G["audit_is_clean"])
    keep_gen, _ = curation.dedup_and_decontaminate(G["emb"], keep_lt, X_va)

    csX, csy, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gs = sim_adapt.estimate_real_gap(csX, R["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(csX, gs, seed=42)

    cur_X = np.vstack([G["emb"][keep_gen], sim_dr])
    cur_y = np.concatenate([G["label"][keep_gen], csy])

    sweep = []
    for alpha in (0.0, 0.1, 0.2, 0.3, 0.45, 0.65, 0.85):
        Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, cur_X, cur_y, alpha)
        head = train_detector_head(Xm, ym, wm)
        sm = audit.slice_metrics(y_va, head.predict_proba(X_va), sl_va)
        sweep.append({
            "alpha": alpha,
            "day_clear_f1": sm["per_slice"]["day_clear"]["f1"],
            "day_clear_recall": sm["per_slice"]["day_clear"]["recall"],
            "night_rain_recall": sm["per_slice"]["night_rain"]["recall"],
        })

    sel = mixing.select_mix_ratio(sweep, max_day_drop=max_day_drop)
    Xm_sel, ym_sel, wm_sel = mixing.make_same_budget_mix(
        X_tr, y_tr, cur_X, cur_y, sel["selected_alpha"]
    )
    head_sel = train_detector_head(Xm_sel, ym_sel, wm_sel)
    cal = mixing.calibrate_decision_threshold(
        y_va, head_sel.predict_proba(X_va), sl_va, max_day_fpr=0.05
    )

    return {
        "min_iou": min_iou,
        "min_score": min_score,
        "kept_after_trust": rep["kept"],
        "kept_after_dedup": int(np.sum(keep_gen)),
        "clean_precision_kept": aq["clean_precision_kept"],
        "dirty_rejection_recall": aq["dirty_rejection_recall"],
        "selected_alpha": sel["selected_alpha"],
        "selected_night_rain_recall": sel["selected_night_rain_recall"],
        "selected_day_clear_f1": sel["selected_day_clear_f1"],
        "calibrated_threshold": cal["threshold"],
        "calibrated_night_rain_recall": cal["night_rain_recall"],
        "calibrated_night_rain_f1": cal["night_rain_f1"],
    }


def main() -> None:
    pack_dir = ROOT / "data" / "my_data"
    G = load_pack(pack_dir).gen

    best: dict | None = None
    for min_iou in np.round(np.linspace(0.40, 0.85, 10), 2):
        for min_score in np.round(np.linspace(0.35, 0.80, 10), 2):
            keep, rep = label_trust.filter_label_trust(
                G, min_iou=float(min_iou), min_score=float(min_score), max_ghosts=0
            )
            aq = label_trust.audit_filter_quality(keep, G["audit_mask"], G["audit_is_clean"])
            if aq["clean_precision_kept"] + 1e-12 < 0.98:
                continue
            cand = {
                "min_iou": float(min_iou),
                "min_score": float(min_score),
                "kept": int(rep["kept"]),
                "clean_precision_kept": float(aq["clean_precision_kept"]),
                "dirty_rejection_recall": float(aq["dirty_rejection_recall"]),
            }
            if best is None or (
                cand["kept"],
                cand["clean_precision_kept"],
                -abs(cand["min_iou"] - 0.60) - abs(cand["min_score"] - 0.55),
            ) > (
                best["kept"],
                best["clean_precision_kept"],
                -abs(best["min_iou"] - 0.60) - abs(best["min_score"] - 0.55),
            ):
                best = cand

    assert best is not None, "Không tìm thấy ngưỡng thoả clean_precision_kept >= 0.98"

    baseline_res = evaluate_cp5_with_trust(pack_dir, min_iou=0.60, min_score=0.55)
    tuned_res = evaluate_cp5_with_trust(
        pack_dir, min_iou=best["min_iou"], min_score=best["min_score"]
    )

    out = {
        "best_grid_point": best,
        "baseline_0.60_0.55": baseline_res,
        "tuned": tuned_res,
        "delta_selected_night_rain_recall": round(
            tuned_res["selected_night_rain_recall"] - baseline_res["selected_night_rain_recall"], 6
        ),
        "delta_calibrated_night_rain_recall": round(
            tuned_res["calibrated_night_rain_recall"] - baseline_res["calibrated_night_rain_recall"], 6
        ),
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
