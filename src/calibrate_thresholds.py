import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

METADATA_PARQUET = os.path.join("data", "processed", "clean.parquet")
ANOMALY_DIR = os.path.join("reports", "anomaly_detection")
RESULTS_DIR = "results"

RESIDUALS_NPZ = os.path.join(ANOMALY_DIR, "normal_residuals_all_splits.npz")
THRESHOLDS_JSON = os.path.join(ANOMALY_DIR, "calibrated_thresholds.json")
THRESHOLDS_RU_CSV = os.path.join(ANOMALY_DIR, "task_9_2_calibrated_thresholds_by_ru.csv")
THRESHOLDS_FPR_CSV = os.path.join(ANOMALY_DIR, "task_9_2_validation_vs_test_fpr.csv")
THRESHOLDS_PNG = os.path.join(ANOMALY_DIR, "task_9_2_threshold_calibration_val.png")


def compute_threshold_stats(err_vec: np.ndarray) -> dict:
    mu = float(np.mean(err_vec))
    sd = float(np.std(err_vec, ddof=1))
    med = float(np.median(err_vec))
    mad = float(np.median(np.abs(err_vec - med)))
    robust_sd = 1.4826 * mad

    return {
        "n_points": int(len(err_vec)),
        "mean_kwh": round(mu, 4),
        "std_kwh": round(sd, 4),
        "median_kwh": round(med, 4),
        "robust_sigma_kwh": round(robust_sd, 4),
        # 1. Parametric 3-Sigma bounds
        "low_3sigma": round(mu - 3.0 * sd, 4),
        "high_3sigma": round(mu + 3.0 * sd, 4),
        # 2. Robust MAD 3.5-Sigma bounds
        "low_mad_3_5": round(med - 3.5 * robust_sd, 4),
        "high_mad_3_5": round(med + 3.5 * robust_sd, 4),
        # 3. Non-parametric 99th percentile bounds (1st & 99th percentiles)
        "low_p01": round(float(np.percentile(err_vec, 1.0)), 4),
        "high_p99": round(float(np.percentile(err_vec, 99.0)), 4),
        # 4. Strict 99.5th percentile bounds (0.5th & 99.5th percentiles)
        "low_p005": round(float(np.percentile(err_vec, 0.5)), 4),
        "high_p995": round(float(np.percentile(err_vec, 99.5)), 4),
        # Absolute error 99th percentile (one-sided magnitude threshold)
        "abs_p99": round(float(np.percentile(np.abs(err_vec), 99.0)), 4),
    }


def main():
    os.makedirs(ANOMALY_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    if not os.path.exists(RESIDUALS_NPZ):
        raise FileNotFoundError(
            f"{RESIDUALS_NPZ} not found. Run python -m src.compute_residuals first."
        )

    archive = np.load(RESIDUALS_NPZ, allow_pickle=True)
    meta_df = pd.read_parquet(METADATA_PARQUET)[["bs_id", "ru_type"]].drop_duplicates(subset=["bs_id"])
    station_ru_map = dict(zip(meta_df["bs_id"].astype(str), meta_df["ru_type"].astype(str)))

    # Calibrate thresholds strictly on the validation split (no test leakage)
    val_res = archive["val_residuals"]
    val_bs = archive["val_bs_ids"].astype(str)
    val_ru = np.array([station_ru_map.get(bs, "Unknown") for bs in val_bs])

    global_val_stats = compute_threshold_stats(val_res.ravel())

    ru_rows = []
    ru_threshold_dict = {}
    for ru in sorted(np.unique(val_ru).tolist()):
        r_vec = val_res[val_ru == ru].ravel()
        st = compute_threshold_stats(r_vec)
        st_row = {"ru_type": ru, **st}
        ru_rows.append(st_row)
        ru_threshold_dict[ru] = st

    # Per-station thresholds calibrated on validation split
    station_threshold_dict = {}
    for bs in sorted(np.unique(val_bs).tolist()):
        r_bs = val_res[val_bs == bs].ravel()
        station_threshold_dict[bs] = {
            "ru_type": station_ru_map.get(bs, "Unknown"),
            **compute_threshold_stats(r_bs),
        }

    ru_df = pd.DataFrame(ru_rows)
    ru_df.to_csv(THRESHOLDS_RU_CSV, index=False)
    ru_df.to_csv(os.path.join(RESULTS_DIR, "task_9_2_calibrated_thresholds.csv"), index=False)

    # Save complete threshold config JSON for downstream anomaly detection (Tasks 9.3 - 9.5)
    payload = {
        "calibration_split": "val",
        "recommended_primary_method": "ru_adaptive_3sigma_and_p99",
        "global_validation_thresholds": global_val_stats,
        "by_ru_type": ru_threshold_dict,
        "by_station_val": station_threshold_dict,
    }
    with open(THRESHOLDS_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Evaluate False Alarm Rate (FPR) on normal validation and unseen/seen test splits
    fpr_rows = []
    for sp in ["val", "test_seen", "test_unseen"]:
        sp_res = archive[f"{sp}_residuals"]
        sp_bs = archive[f"{sp}_bs_ids"].astype(str)
        sp_ru = np.array([station_ru_map.get(bs, "Unknown") for bs in sp_bs])

        flag_3s = np.zeros(sp_res.shape, dtype=bool)
        flag_p99 = np.zeros(sp_res.shape, dtype=bool)
        flag_mad = np.zeros(sp_res.shape, dtype=bool)

        for ru, th in ru_threshold_dict.items():
            mask = sp_ru == ru
            if not np.any(mask):
                continue
            sub = sp_res[mask]
            flag_3s[mask] = (sub < th["low_3sigma"]) | (sub > th["high_3sigma"])
            flag_p99[mask] = (sub < th["low_p01"]) | (sub > th["high_p99"])
            flag_mad[mask] = (sub < th["low_mad_3_5"]) | (sub > th["high_mad_3_5"])

        fpr_rows.append(
            {
                "split": sp,
                "total_points": int(sp_res.size),
                "fpr_3sigma_pct": round(float(np.mean(flag_3s) * 100.0), 2),
                "fpr_p01_p99_pct": round(float(np.mean(flag_p99) * 100.0), 2),
                "fpr_robust_mad_pct": round(float(np.mean(flag_mad) * 100.0), 2),
            }
        )

    fpr_df = pd.DataFrame(fpr_rows)
    fpr_df.to_csv(THRESHOLDS_FPR_CSV, index=False)
    fpr_df.to_csv(os.path.join(RESULTS_DIR, "task_9_2_false_alarm_rates.csv"), index=False)

    print("=" * 92)
    print("TASK 9.2: CALIBRATED ANOMALY THRESHOLDS ON VALIDATION SET BY RU HARDWARE TYPE")
    print("=" * 92)
    cols_show = [
        "ru_type",
        "n_points",
        "std_kwh",
        "low_3sigma",
        "high_3sigma",
        "low_p01",
        "high_p99",
        "abs_p99",
    ]
    print(ru_df[cols_show].to_string(index=False))

    print("\n" + "=" * 92)
    print("FALSE ALARM RATE (FPR %) ON CLEAN DATA USING VALIDATION-CALIBRATED THRESHOLDS")
    print("=" * 92)
    print(fpr_df.to_string(index=False))
    print(f"\n[SAVED] Calibrated Thresholds JSON -> {THRESHOLDS_JSON}")
    print(f"[SAVED] RU Thresholds CSV -> {THRESHOLDS_RU_CSV}")

    # Plot 2-Panel Threshold Calibration Figure
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    # Panel A: Validation Residual Distribution + Threshold Cutoffs
    v_flat = val_res.ravel()
    axes[0].hist(v_flat, bins=90, density=True, alpha=0.65, color="#2b8cbe", label="Validation Residuals (Normal)")
    axes[0].axvline(global_val_stats["low_3sigma"], color="#d62728", linestyle="--", linewidth=1.6,
                    label=f"±3σ Global ({global_val_stats['low_3sigma']} / +{global_val_stats['high_3sigma']} kWh)")
    axes[0].axvline(global_val_stats["high_3sigma"], color="#d62728", linestyle="--", linewidth=1.6)
    axes[0].axvline(global_val_stats["low_p01"], color="#ff7f0e", linestyle="-.", linewidth=1.6,
                    label=f"P01 / P99 ({global_val_stats['low_p01']} / +{global_val_stats['high_p99']} kWh)")
    axes[0].axvline(global_val_stats["high_p99"], color="#ff7f0e", linestyle="-.", linewidth=1.6)
    axes[0].set_xlim(-4.5, 4.5)
    axes[0].set_xlabel("Validation Residual = Actual - Predicted (kWh)")
    axes[0].set_ylabel("Density")
    axes[0].set_title("A. Global Validation Error Distribution & Cutoff Bounds", fontweight="bold")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(True, linestyle="--", alpha=0.35)

    # Panel B: Adaptive Threshold Bounds Across RU Hardware Types
    ru_names = ru_df["ru_type"].tolist()
    x = np.arange(len(ru_names))
    axes[1].bar(x - 0.18, ru_df["high_3sigma"], width=0.35, color="#d62728", label="+3σ Upper Threshold (kWh)")
    axes[1].bar(x + 0.18, ru_df["high_p99"], width=0.35, color="#ff7f0e", label="99th Percentile Upper (kWh)")
    axes[1].bar(x - 0.18, ru_df["low_3sigma"], width=0.35, color="#1f77b4", label="-3σ Lower Threshold (kWh)")
    axes[1].bar(x + 0.18, ru_df["low_p01"], width=0.35, color="#2ca02c", label="1st Percentile Lower (kWh)")
    axes[1].axhline(0.0, color="black", linewidth=1.0)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(ru_names, rotation=15, ha="right")
    axes[1].set_ylabel("Calibrated Threshold (kWh)")
    axes[1].set_title("B. Hardware-Adaptive Thresholds Calibrated on Validation", fontweight="bold")
    axes[1].legend(fontsize=8, ncol=2)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    plt.suptitle("Phase 9 — Task 9.2: Validation-Calibrated Anomaly Detection Thresholds", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(THRESHOLDS_PNG, dpi=220)
    plt.close()
    print(f"[SAVED] Threshold Calibration Chart -> {THRESHOLDS_PNG}")


if __name__ == "__main__":
    main()