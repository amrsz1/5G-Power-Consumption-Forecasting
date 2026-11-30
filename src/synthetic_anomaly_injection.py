import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

from src.config import RANDOM_SEED
from src.anomaly_detector import load_calibrated_thresholds, get_bounds_for_ru

METADATA_PARQUET = os.path.join("data", "processed", "clean.parquet")
ANOMALY_DIR = os.path.join("reports", "anomaly_detection")
RESULTS_DIR = "results"

RESIDUALS_NPZ = os.path.join(ANOMALY_DIR, "normal_residuals_all_splits.npz")
THRESHOLDS_JSON = os.path.join(ANOMALY_DIR, "calibrated_thresholds.json")

INJECTION_METRICS_CSV = os.path.join(ANOMALY_DIR, "task_9_5_synthetic_injection_metrics.csv")
INJECTION_BY_TYPE_CSV = os.path.join(ANOMALY_DIR, "task_9_5_metrics_by_anomaly_type.csv")
INJECTION_PNG = os.path.join(ANOMALY_DIR, "task_9_5_synthetic_anomaly_benchmark.png")


def inject_synthetic_anomalies(
    y_actual: np.ndarray,
    start_times: np.ndarray,
    bs_ids: np.ndarray,
    station_ru_map: dict,
    thresholds_cfg: dict,
    point_ratio: float = 0.01,
    contextual_ratio: float = 0.01,
    collective_ratio: float = 0.01,
    seed: int = RANDOM_SEED,
):
    """
    Inject known ratios of Point, Contextual, and Collective anomalies into
    clean test sequences and return corrupted series + ground-truth labels.
    """
    rng = np.random.RandomState(seed)
    y_corrupted = y_actual.copy()
    n_win, horizon = y_actual.shape
    total_pts = n_win * horizon

    labels = np.zeros((n_win, horizon), dtype=np.int32)
    anom_type = np.full((n_win, horizon), "normal", dtype=object)

    by_ru = thresholds_cfg["by_ru_type"]
    global_th = thresholds_cfg["global_validation_thresholds"]
    ru_arr = np.array([station_ru_map.get(str(bs), "Unknown") for bs in bs_ids])
    sd_per_win = np.array(
        [max(float(by_ru.get(ru, global_th)["std_kwh"]), 0.25) for ru in ru_arr],
        dtype=np.float32,
    )

    # Precompute hour-of-day matrix (n_win, horizon)
    base_times = pd.to_datetime(start_times)
    hours_mat = np.zeros((n_win, horizon), dtype=np.int32)
    for h in range(horizon):
        hours_mat[:, h] = (base_times + pd.Timedelta(hours=h)).hour

    # 1. Inject Collective Anomalies (6-hour contiguous drift/drop blocks, 1.0%)
    block_len = 6
    target_coll_pts = int(round(total_pts * collective_ratio))
    n_blocks = max(1, target_coll_pts // block_len)
    chosen_wins = rng.choice(n_win, size=min(n_win, n_blocks), replace=False)

    for w in chosen_wins:
        s_idx = rng.randint(0, max(1, horizon - block_len + 1))
        e_idx = s_idx + block_len
        shift = -rng.uniform(3.4, 4.2) * sd_per_win[w]
        y_corrupted[w, s_idx:e_idx] = np.maximum(0.05, y_corrupted[w, s_idx:e_idx] + shift)
        labels[w, s_idx:e_idx] = 1
        anom_type[w, s_idx:e_idx] = "collective"

    # 2. Inject Contextual Anomalies (Off-peak night hours 01:00-04:00 boosted to daytime peak, 1.0%)
    night_candidates = np.argwhere((hours_mat >= 1) & (hours_mat <= 4) & (labels == 0))
    target_ctx_pts = min(len(night_candidates), int(round(total_pts * contextual_ratio)))
    ctx_sel = night_candidates[rng.choice(len(night_candidates), size=target_ctx_pts, replace=False)]

    for w, h in ctx_sel:
        # Boost night consumption by +3.4 to +4.0 sigma (looks plausible globally, abnormal at night)
        boost = rng.uniform(3.4, 4.0) * sd_per_win[w]
        y_corrupted[w, h] += boost
        labels[w, h] = 1
        anom_type[w, h] = "contextual"

    # 3. Inject Point Anomalies (Sharp isolated single-hour spikes, 1.0%)
    free_candidates = np.argwhere(labels == 0)
    target_pt_pts = min(len(free_candidates), int(round(total_pts * point_ratio)))
    pt_sel = free_candidates[rng.choice(len(free_candidates), size=target_pt_pts, replace=False)]

    for w, h in pt_sel:
        spike = rng.uniform(4.5, 6.2) * sd_per_win[w]
        y_corrupted[w, h] += spike
        labels[w, h] = 1
        anom_type[w, h] = "point"

    return y_corrupted, labels, anom_type


def main():
    os.makedirs(ANOMALY_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    archive = np.load(RESIDUALS_NPZ, allow_pickle=True)
    thresholds_cfg = load_calibrated_thresholds(THRESHOLDS_JSON)

    meta_df = pd.read_parquet(METADATA_PARQUET)[["bs_id", "ru_type"]].drop_duplicates(subset=["bs_id"])
    station_ru_map = dict(zip(meta_df["bs_id"].astype(str), meta_df["ru_type"].astype(str)))

    # Use unseen test stations as clean evaluation carrier
    y_clean = archive["test_unseen_actual"]
    y_pred = archive["test_unseen_pred"]
    bs_ids = archive["test_unseen_bs_ids"].astype(str)
    start_times = archive["test_unseen_start_times"].astype(str)

    y_inj, y_true, anom_type = inject_synthetic_anomalies(
        y_actual=y_clean,
        start_times=start_times,
        bs_ids=bs_ids,
        station_ru_map=station_ru_map,
        thresholds_cfg=thresholds_cfg,
        point_ratio=0.01,
        contextual_ratio=0.01,
        collective_ratio=0.01,
        seed=RANDOM_SEED,
    )

    n_win, horizon = y_inj.shape
    ru_arr = np.array([station_ru_map.get(str(bs), "Unknown") for bs in bs_ids])
    by_ru = thresholds_cfg["by_ru_type"]
    global_th = thresholds_cfg["global_validation_thresholds"]

    # 1. Score with Hybrid Residual-Based Detector (3-sigma adaptive)
    res_inj = y_inj - y_pred
    res_pred_bin = np.zeros_like(y_true)
    res_score = np.zeros_like(res_inj, dtype=np.float32)

    for idx in range(n_win):
        th_entry = by_ru.get(ru_arr[idx], global_th)
        low, high, mu, sd = get_bounds_for_ru(th_entry, method="3sigma")
        r_row = res_inj[idx]
        res_pred_bin[idx] = ((r_row < low) | (r_row > high)).astype(np.int32)
        res_score[idx] = np.abs((r_row - mu) / sd)

    # 2. Score with Isolation Forest Baseline (trained on clean validation features: power + hour_sin/cos + ru_type)
    def build_if_matrix(y_mat: np.ndarray, times_arr: np.ndarray, ru_vec: np.ndarray) -> np.ndarray:
        nw, hz = y_mat.shape
        bt = pd.to_datetime(times_arr)
        hrs = np.column_stack([(bt + pd.Timedelta(hours=h)).hour.values for h in range(hz)])
        hr_sin = np.sin(2.0 * np.pi * hrs / 24.0).ravel()
        hr_cos = np.cos(2.0 * np.pi * hrs / 24.0).ravel()
        ru_rep = np.repeat(ru_vec, hz)
        ru_codes = pd.Categorical(ru_rep, categories=sorted(by_ru.keys())).codes.astype(np.float32)
        return np.column_stack([y_mat.ravel(), hr_sin, hr_cos, ru_codes])

    X_val_clean = build_if_matrix(
        archive["val_actual"],
        archive["val_start_times"].astype(str),
        np.array([station_ru_map.get(str(bs), "Unknown") for bs in archive["val_bs_ids"].astype(str)]),
    )
    X_test_inj = build_if_matrix(y_inj, start_times, ru_arr)

    scaler = StandardScaler()
    X_val_sc = scaler.fit_transform(X_val_clean)
    X_test_sc = scaler.transform(X_test_inj)

    iso = IsolationForest(
        n_estimators=200,
        contamination=0.03,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    iso.fit(X_val_sc)
    if_pred_bin = (iso.predict(X_test_sc) == -1).astype(np.int32).reshape(n_win, horizon)
    if_score = (-iso.decision_function(X_test_sc)).reshape(n_win, horizon)

    # Overall binary detection metrics
    yt_flat = y_true.ravel()
    overall_rows = []
    for det_name, yp_flat, sc_flat in [
        ("Hybrid_Residual_Detector (Ours)", res_pred_bin.ravel(), res_score.ravel()),
        ("Isolation_Forest_Baseline", if_pred_bin.ravel(), if_score.ravel()),
    ]:
        overall_rows.append(
            {
                "detector": det_name,
                "injected_ratio_pct": round(float(yt_flat.mean() * 100.0), 2),
                "precision": round(float(precision_score(yt_flat, yp_flat, zero_division=0)), 4),
                "recall": round(float(recall_score(yt_flat, yp_flat, zero_division=0)), 4),
                "f1_score": round(float(f1_score(yt_flat, yp_flat, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(yt_flat, sc_flat)), 4),
            }
        )
    overall_df = pd.DataFrame(overall_rows)
    overall_df.to_csv(INJECTION_METRICS_CSV, index=False)
    overall_df.to_csv(os.path.join(RESULTS_DIR, "task_9_5_overall_detection_metrics.csv"), index=False)

    # Breakdown by Anomaly Category: Point vs. Contextual vs. Collective
    type_flat = anom_type.ravel()
    type_rows = []
    for cat in ["point", "contextual", "collective"]:
        cat_mask = type_flat == cat
        eval_mask = (type_flat == "normal") | cat_mask  # Clean negatives + specific anomaly class positives
        y_sub_true = (type_flat[eval_mask] == cat).astype(int)

        res_sub_pred = res_pred_bin.ravel()[eval_mask]
        if_sub_pred = if_pred_bin.ravel()[eval_mask]

        type_rows.append(
            {
                "anomaly_type": cat.upper(),
                "injected_count": int(cat_mask.sum()),
                "injected_pct": round(float(cat_mask.mean() * 100.0), 2),
                "residual_recall_pct": round(float(res_pred_bin.ravel()[cat_mask].mean() * 100.0), 2),
                "residual_f1": round(float(f1_score(y_sub_true, res_sub_pred, zero_division=0)), 4),
                "iforest_recall_pct": round(float(if_pred_bin.ravel()[cat_mask].mean() * 100.0), 2),
                "iforest_f1": round(float(f1_score(y_sub_true, if_sub_pred, zero_division=0)), 4),
            }
        )
    by_type_df = pd.DataFrame(type_rows)
    by_type_df.to_csv(INJECTION_BY_TYPE_CSV, index=False)
    by_type_df.to_csv(os.path.join(RESULTS_DIR, "task_9_5_metrics_by_anomaly_type.csv"), index=False)

    print("=" * 92)
    print("TASK 9.5: SYNTHETIC ANOMALY INJECTION BENCHMARK (OVERALL PRECISION / RECALL / F1 / AUC)")
    print("=" * 92)
    print(overall_df.to_string(index=False))

    print("\n" + "=" * 92)
    print("DETECTION BREAKDOWN BY ANOMALY CATEGORY (POINT vs. CONTEXTUAL vs. COLLECTIVE)")
    print("=" * 92)
    print(by_type_df.to_string(index=False))
    print(f"\n[SAVED] Overall Metrics -> {INJECTION_METRICS_CSV}")
    print(f"[SAVED] Category Breakdown -> {INJECTION_BY_TYPE_CSV}")

    # Plot 2-Panel Synthetic Benchmark Chart
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    # Panel A: Recall (%) by Anomaly Type (Point vs Contextual vs Collective)
    cats = by_type_df["anomaly_type"].tolist()
    x = np.arange(len(cats))
    b1 = axes[0].bar(x - 0.18, by_type_df["residual_recall_pct"], width=0.35, color="#2ca02c", label="Hybrid Residual Detector (Ours)")
    b2 = axes[0].bar(x + 0.18, by_type_df["iforest_recall_pct"], width=0.35, color="#756bb1", label="Isolation Forest Baseline")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cats)
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Detection Recall (%) — Higher is Better")
    axes[0].set_title("A. Detection Recall Across Injected Anomaly Types (1% Each)", fontweight="bold")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)

    # Panel B: Visual Example of Injected Anomalies vs Model Forecast
    # Find a window containing a collective anomaly block for clear visual demonstration
    coll_wins = np.where((anom_type == "collective").any(axis=1))[0]
    w_demo = int(coll_wins[0]) if len(coll_wins) > 0 else 0
    steps = np.arange(1, horizon + 1)

    axes[1].plot(steps, y_clean[w_demo], label="Clean Ground Truth", color="#1f77b4", linestyle="--", linewidth=1.8)
    axes[1].plot(steps, y_pred[w_demo], label="Hybrid Model Forecast", color="#2ca02c", linewidth=2.0)
    axes[1].plot(steps, y_inj[w_demo], label="Corrupted Series (Injected)", color="#111111", linewidth=1.6)

    anom_steps = np.where(y_true[w_demo] == 1)[0]
    if len(anom_steps) > 0:
        axes[1].scatter(
            steps[anom_steps],
            y_inj[w_demo, anom_steps],
            color="#d62728",
            s=65,
            zorder=5,
            label="Injected Anomaly Points",
        )
    axes[1].set_xlabel("Forecast Horizon Step (t+1 to t+24)")
    axes[1].set_ylabel("Energy Consumption (kWh)")
    axes[1].set_title(f"B. Sample Trajectory with Synthetic Anomaly Injection (BS: {bs_ids[w_demo]})", fontweight="bold")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(True, linestyle="--", alpha=0.35)

    plt.suptitle("Phase 9 — Task 9.5: Synthetic Anomaly Injection Evaluation (Point, Contextual, Collective)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(INJECTION_PNG, dpi=220)
    plt.close()
    print(f"[SAVED] Synthetic Benchmark Chart -> {INJECTION_PNG}")


if __name__ == "__main__":
    main()