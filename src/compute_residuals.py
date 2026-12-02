import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from src.config import FORECAST_HORIZON, RANDOM_SEED
from src.reproducibility import set_global_seed
from src.windowing import WINDOWS_DIR
from src.models_hybrid import (
    HybridCNNGRUAttentionForecaster,
    build_station_static_lookup,
    STATION_MAP_JSON,
)

CHECKPOINT_PATH = os.path.join("models", "checkpoints", "Hybrid_CNN_GRU_Attn_StaticEmb_best.pt")
ALT_CHECKPOINT_PATH = os.path.join("models", "Hybrid_CNN_GRU_Attn_StaticEmb_best.pt")
SCALER_BUNDLE_PATH = os.path.join("models", "scalers_bundle.joblib")
METADATA_PARQUET = os.path.join("data", "processed", "clean.parquet")

ANOMALY_DIR = os.path.join("reports", "anomaly_detection")
RESULTS_DIR = "results"

RESIDUALS_NPZ = os.path.join(ANOMALY_DIR, "normal_residuals_all_splits.npz")
STATION_STATS_CSV = os.path.join(ANOMALY_DIR, "residual_baseline_stats_by_station.csv")
RU_STATS_CSV = os.path.join(ANOMALY_DIR, "residual_baseline_stats_by_ru.csv")
RESIDUALS_PNG = os.path.join(ANOMALY_DIR, "task_9_1_normal_residuals_distribution.png")


def resolve_checkpoint() -> str:
    if os.path.exists(CHECKPOINT_PATH):
        return CHECKPOINT_PATH
    if os.path.exists(ALT_CHECKPOINT_PATH):
        return ALT_CHECKPOINT_PATH
    for root, _, files in os.walk("models"):
        for fname in files:
            if "Hybrid_CNN_GRU_Attn_StaticEmb" in fname and fname.endswith(".pt"):
                return os.path.join(root, fname)
    raise FileNotFoundError("Trained checkpoint for Hybrid_CNN_GRU_Attn_StaticEmb not found.")


def inverse_target(arr: np.ndarray, scaler_bundle) -> np.ndarray:
    if scaler_bundle is None:
        return arr
    target_scaler = scaler_bundle.get("target_scaler") or scaler_bundle.get("y_scaler")
    if target_scaler is None:
        return arr
    orig_shape = arr.shape
    return target_scaler.inverse_transform(arr.reshape(-1, 1)).reshape(orig_shape)


def main():
    set_global_seed(RANDOM_SEED)
    os.makedirs(ANOMALY_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scaler_bundle = joblib.load(SCALER_BUNDLE_PATH) if os.path.exists(SCALER_BUNDLE_PATH) else None

    if os.path.exists(STATION_MAP_JSON):
        with open(STATION_MAP_JSON, "r", encoding="utf-8") as f:
            station_to_idx = {str(k): int(v) for k, v in json.load(f).items()}
    else:
        meta_all = pd.read_parquet(METADATA_PARQUET)
        unique_bs = sorted(meta_all["bs_id"].astype(str).unique().tolist())
        station_to_idx = {bs: idx for idx, bs in enumerate(unique_bs)}

    meta_df = pd.read_parquet(METADATA_PARQUET)[["bs_id", "ru_type", "duplex_mode"]].drop_duplicates(subset=["bs_id"])
    station_ru_map = dict(zip(meta_df["bs_id"].astype(str), meta_df["ru_type"].astype(str)))

    sample_data = np.load(os.path.join(WINDOWS_DIR, "test_unseen_windows.npz"), allow_pickle=True)
    num_features = sample_data["X"].shape[-1]

    ru_lookup, dup_lookup, num_ru, num_dup, num_stations = build_station_static_lookup(num_features)
    model = HybridCNNGRUAttentionForecaster(
        num_features=num_features,
        ru_lookup=ru_lookup,
        dup_lookup=dup_lookup,
        num_ru_types=num_ru,
        num_duplex_modes=num_dup,
        num_stations=num_stations,
        cnn_channels=64,
        gru_hidden=128,
        gru_layers=2,
        attn_dim=64,
        static_out_dim=32,
        dropout=0.2,
        horizon=FORECAST_HORIZON,
    ).to(device)

    ckpt_path = resolve_checkpoint()
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(
        state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state
    )
    model.eval()

    # Compute residuals (Actual - Predicted) on clean/normal splits
    splits_to_process = ["val", "test_seen", "test_unseen"]
    archive_dict = {}
    records = []

    for sp in splits_to_process:
        npz_path = os.path.join(WINDOWS_DIR, f"{sp}_windows.npz")
        if not os.path.exists(npz_path):
            continue
        data = np.load(npz_path, allow_pickle=True)
        X = data["X"].astype(np.float32)
        y_actual = (
            data["y_raw"].astype(np.float32)
            if "y_raw" in data
            else inverse_target(data["y"].astype(np.float32), scaler_bundle)
        )
        bs_ids = data["bs_ids"].astype(str)
        start_times = data["forecast_start_times"].astype(str)
        st_indices = np.array([station_to_idx.get(bs, 0) for bs in bs_ids], dtype=np.int64)

        preds_list = []
        with torch.no_grad():
            for i in range(0, len(X), 256):
                xb = torch.tensor(X[i : i + 256], dtype=torch.float32, device=device)
                sb = torch.tensor(st_indices[i : i + 256], dtype=torch.long, device=device)
                preds_list.append(model(xb, sb).cpu().numpy())

        y_pred = inverse_target(np.concatenate(preds_list, axis=0), scaler_bundle)
        residuals = y_actual - y_pred  # Core formula: Residual = Actual - Predicted

        archive_dict[f"{sp}_actual"] = y_actual
        archive_dict[f"{sp}_pred"] = y_pred
        archive_dict[f"{sp}_residuals"] = residuals
        archive_dict[f"{sp}_bs_ids"] = bs_ids
        archive_dict[f"{sp}_start_times"] = start_times

        # Aggregate per-station statistics on normal data
        for bs in sorted(np.unique(bs_ids).tolist()):
            mask = bs_ids == bs
            res_bs = residuals[mask].ravel()
            med = float(np.median(res_bs))
            mad = float(np.median(np.abs(res_bs - med)))
            robust_sigma = 1.4826 * mad
            mean_val = float(np.mean(res_bs))
            std_val = float(np.std(res_bs, ddof=1))
            records.append(
                {
                    "split": sp,
                    "bs_id": bs,
                    "ru_type": station_ru_map.get(bs, "Unknown"),
                    "num_windows": int(np.sum(mask)),
                    "mean_residual_kwh": round(mean_val, 4),
                    "std_residual_kwh": round(std_val, 4),
                    "median_residual_kwh": round(med, 4),
                    "mad_kwh": round(mad, 4),
                    "robust_sigma_kwh": round(robust_sigma, 4),
                    "p01_kwh": round(float(np.percentile(res_bs, 1)), 4),
                    "p99_kwh": round(float(np.percentile(res_bs, 99)), 4),
                    "threshold_low_3sigma": round(mean_val - 3.0 * std_val, 4),
                    "threshold_high_3sigma": round(mean_val + 3.0 * std_val, 4),
                }
            )

    np.savez_compressed(RESIDUALS_NPZ, **archive_dict)
    station_stats_df = pd.DataFrame(records)
    station_stats_df.to_csv(STATION_STATS_CSV, index=False)
    station_stats_df.to_csv(os.path.join(RESULTS_DIR, "task_9_1_station_residuals.csv"), index=False)

    # Summarize by RU hardware type on test_unseen
    unseen_res = archive_dict["test_unseen_residuals"]
    unseen_bs = archive_dict["test_unseen_bs_ids"]
    unseen_ru = np.array([station_ru_map.get(bs, "Unknown") for bs in unseen_bs])

    ru_rows = []
    for ru in sorted(np.unique(unseen_ru).tolist()):
        r_vec = unseen_res[unseen_ru == ru].ravel()
        med = float(np.median(r_vec))
        mad = float(np.median(np.abs(r_vec - med)))
        mean_v = float(np.mean(r_vec))
        std_v = float(np.std(r_vec, ddof=1))
        ru_rows.append(
            {
                "ru_type": ru,
                "num_points": int(len(r_vec)),
                "mean_kwh": round(mean_v, 4),
                "std_kwh": round(std_v, 4),
                "median_kwh": round(med, 4),
                "robust_sigma_kwh": round(1.4826 * mad, 4),
                "p01_kwh": round(float(np.percentile(r_vec, 1)), 4),
                "p99_kwh": round(float(np.percentile(r_vec, 99)), 4),
            }
        )
    ru_stats_df = pd.DataFrame(ru_rows)
    ru_stats_df.to_csv(RU_STATS_CSV, index=False)
    ru_stats_df.to_csv(os.path.join(RESULTS_DIR, "task_9_1_ru_residuals.csv"), index=False)

    print("=" * 84)
    print("TASK 9.1: NORMAL RESIDUALS BASELINE BY HARDWARE RU TYPE (test_unseen)")
    print("=" * 84)
    print(ru_stats_df.to_string(index=False))
    print(f"\n[SAVED] Residuals Archive -> {RESIDUALS_NPZ}")
    print(f"[SAVED] Station Residual Stats -> {STATION_STATS_CSV}")
    print(f"[SAVED] RU Residual Stats -> {RU_STATS_CSV}")

    # Plot 2-panel Residual Diagnostic Chart
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    # Panel A: Residual Distribution Histogram (test_seen vs test_unseen)
    r_seen = archive_dict["test_seen_residuals"].ravel()
    r_unseen = archive_dict["test_unseen_residuals"].ravel()
    axes[0].hist(r_unseen, bins=90, density=True, alpha=0.65, color="#1f77b4", label=f"test_unseen (std={np.std(r_unseen):.3f} kWh)")
    axes[0].hist(r_seen, bins=90, density=True, alpha=0.50, color="#ff7f0e", label=f"test_seen (std={np.std(r_seen):.3f} kWh)")
    mu_u, sd_u = np.mean(r_unseen), np.std(r_unseen)
    axes[0].axvline(0.0, color="black", linestyle="-", linewidth=1.2)
    axes[0].axvline(mu_u + 3 * sd_u, color="#d62728", linestyle="--", linewidth=1.5, label=f"+3σ Threshold ({mu_u + 3 * sd_u:.2f} kWh)")
    axes[0].axvline(mu_u - 3 * sd_u, color="#d62728", linestyle="--", linewidth=1.5, label=f"-3σ Threshold ({mu_u - 3 * sd_u:.2f} kWh)")
    axes[0].set_xlim(-4.5, 4.5)
    axes[0].set_xlabel("Residual Error = Actual - Predicted (kWh)")
    axes[0].set_ylabel("Probability Density")
    axes[0].set_title("A. Normal Residuals Distribution & ±3σ Anomaly Bounds", fontweight="bold")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(True, linestyle="--", alpha=0.35)

    # Panel B: Boxplot of Residuals across RU Hardware Types (test_unseen)
    ru_types = sorted(np.unique(unseen_ru).tolist())
    box_data = [unseen_res[unseen_ru == ru].ravel() for ru in ru_types]
    axes[1].boxplot(
        box_data,
        tick_labels=ru_types,
        showfliers=False,
        patch_artist=True,
        boxprops=dict(facecolor="#9ecae1", color="#1f77b4"),
        medianprops=dict(color="#d62728", linewidth=2),
    )
    axes[1].axhline(0.0, color="black", linestyle="--", linewidth=1.1)
    axes[1].set_ylabel("Residual Error = Actual - Predicted (kWh)")
    axes[1].set_title("B. Residual Spread Across Hardware RU Types (test_unseen)", fontweight="bold")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    plt.suptitle("Phase 9 — Task 9.1: Normal Residuals Baseline (Hybrid_CNN_GRU_Attn_StaticEmb)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESIDUALS_PNG, dpi=220)
    plt.close()
    print(f"[SAVED] Residuals Distribution Chart -> {RESIDUALS_PNG}")


if __name__ == "__main__":
    main()