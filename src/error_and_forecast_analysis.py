import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from src.config import INPUT_WINDOW, FORECAST_HORIZON, RANDOM_SEED
from src.reproducibility import set_global_seed
from src.windowing import WINDOWS_DIR
from src.models_hybrid import (
    HybridCNNGRUAttentionForecaster,
    build_station_static_lookup,
    STATION_MAP_JSON,
)
from src.ablation_hybrid import AblatedHybridForecaster

REPORT_DIR = os.path.join("reports", "final_benchmark")
SCALER_BUNDLE_PATH = os.path.join("models", "scalers_bundle.joblib")
METADATA_PARQUET = os.path.join("data", "processed", "clean.parquet")

ACTUAL_VS_PRED_PNG = os.path.join(REPORT_DIR, "multi_station_actual_vs_predicted.png")
ERROR_ANALYSIS_PNG = os.path.join(REPORT_DIR, "error_analysis_by_hour_ru_load.png")
ERROR_SUMMARY_CSV = os.path.join(REPORT_DIR, "error_analysis_summary.csv")


def inverse_target(arr: np.ndarray, scaler_bundle) -> np.ndarray:
    if scaler_bundle is None:
        return arr
    target_scaler = scaler_bundle.get("target_scaler") or scaler_bundle.get("y_scaler")
    if target_scaler is None:
        return arr
    orig_shape = arr.shape
    return target_scaler.inverse_transform(arr.reshape(-1, 1)).reshape(orig_shape)


def load_all_predictions(X: np.ndarray, station_indices: np.ndarray, scaler_bundle) -> dict[str, np.ndarray]:
    preds_dict = {}

    # 1. Seasonal Naive 24h Baseline
    preds_dict["SeasonalNaive_24h"] = inverse_target(X[:, -FORECAST_HORIZON:, 0], scaler_bundle)

    # 2. Load Hybrid and Ablation checkpoints
    num_features = X.shape[-1]
    ru_lookup, dup_lookup, num_ru, num_dup, num_stations = build_station_static_lookup(num_features)

    ckpt_map = {}
    for root, _, files in os.walk("models"):
        for fname in sorted(files):
            if fname.endswith("_best.pt"):
                ckpt_map[fname.replace("_best.pt", "")] = os.path.join(root, fname)

    X_tensor = torch.tensor(X, dtype=torch.float32)
    st_tensor = torch.tensor(station_indices, dtype=torch.long)

    for model_name, ckpt_path in ckpt_map.items():
        if model_name == "Hybrid_CNN_GRU_Attn_StaticEmb":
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
            )
        elif model_name.startswith("Ablation_"):
            model = AblatedHybridForecaster(
                num_features=num_features,
                ru_lookup=ru_lookup,
                dup_lookup=dup_lookup,
                num_ru_types=num_ru,
                num_duplex_modes=num_dup,
                num_stations=num_stations,
                use_cnn="No_CNN" not in model_name,
                use_attention="No_Attention" not in model_name,
                use_embedding="No_Embedding" not in model_name,
                dropout=0.2,
                horizon=FORECAST_HORIZON,
            )
        else:
            continue

        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state)
        model.eval()

        out_batches = []
        with torch.no_grad():
            for i in range(0, len(X_tensor), 256):
                out_batches.append(model(X_tensor[i : i + 256], st_tensor[i : i + 256]).numpy())
        preds_dict[model_name] = inverse_target(np.concatenate(out_batches, axis=0), scaler_bundle)

    return preds_dict


def plot_multi_station_forecasts(
    y_raw: np.ndarray,
    preds_dict: dict[str, np.ndarray],
    bs_ids: np.ndarray,
    start_times: np.ndarray,
    station_ru_map: dict[str, str],
):
    # Pick up to 4 diverse stations (covering different RU types and load scales)
    unique_bs = sorted(np.unique(bs_ids).tolist())
    selected_bs = []
    seen_ru = set()
    for bs in unique_bs:
        ru = station_ru_map.get(bs, "Unknown")
        if ru not in seen_ru:
            selected_bs.append(bs)
            seen_ru.add(ru)
        if len(selected_bs) == 4:
            break
    for bs in unique_bs:
        if len(selected_bs) >= 4:
            break
        if bs not in selected_bs:
            selected_bs.append(bs)

    n_plots = len(selected_bs)
    fig, axes = plt.subplots(n_plots, 1, figsize=(13, 3.4 * n_plots), sharex=True)
    if n_plots == 1:
        axes = [axes]

    horizon_x = np.arange(1, FORECAST_HORIZON + 1)
    style_map = {
        "Hybrid_CNN_GRU_Attn_StaticEmb": ("#d62728", "-", 2.4, "Hybrid Full (Ours)"),
        "Ablation_No_CNN": ("#2ca02c", "--", 1.6, "Ablation: No CNN"),
        "Ablation_No_Attention": ("#9467bd", "-.", 1.5, "Ablation: No Attention"),
        "Ablation_No_Embedding": ("#8c564b", ":", 1.5, "Ablation: No Embedding"),
        "SeasonalNaive_24h": ("#7f7f7f", "--", 1.4, "Baseline: Seasonal Naive 24h"),
    }

    for ax, bs in zip(axes, selected_bs):
        idx = int(np.where(bs_ids == bs)[0][0])
        ru_label = station_ru_map.get(bs, "N/A")
        ax.plot(horizon_x, y_raw[idx], color="#111111", linewidth=2.8, marker="o", markersize=4, label="Actual Energy (kWh)")

        for m_name, preds in preds_dict.items():
            color, ls, lw, label = style_map.get(m_name, ("#1f77b4", "-", 1.5, m_name))
            ax.plot(horizon_x, preds[idx], color=color, linestyle=ls, linewidth=lw, label=label)

        ax.set_title(f"Station: {bs} | Hardware RU: {ru_label} | Forecast Origin: {start_times[idx][:16]}", fontweight="bold")
        ax.set_ylabel("Energy (kWh)")
        ax.grid(True, linestyle="--", alpha=0.4)

    axes[0].legend(loc="upper right", ncol=3, fontsize=8.5, frameon=True)
    axes[-1].set_xlabel("Forecast Horizon Step (t+1 to t+24 Hours)")
    plt.suptitle("Actual vs. Predicted 24-Hour Energy Across Diverse Base Stations (test_unseen)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(ACTUAL_VS_PRED_PNG, dpi=220)
    plt.close()
    print(f"[SAVED] Multi-station Actual vs Predicted -> {ACTUAL_VS_PRED_PNG}")


def run_error_analysis(
    y_raw: np.ndarray,
    y_pred: np.ndarray,
    bs_ids: np.ndarray,
    start_times: np.ndarray,
    station_ru_map: dict[str, str],
):
    abs_err = np.abs(y_raw - y_pred)       # (N, 24)
    sq_err = (y_raw - y_pred) ** 2         # (N, 24)
    signed_err = y_pred - y_raw            # Positive = over-prediction, Negative = under-prediction

    summary_rows = []

    # 1. Error by Forecast Horizon Hour (t+1 .. t+24) & Clock Hour (00 .. 23)
    mae_by_horizon = abs_err.mean(axis=0)
    rmse_by_horizon = np.sqrt(sq_err.mean(axis=0))

    start_hours = pd.to_datetime(start_times).hour.to_numpy()  # (N,)
    clock_hours = (start_hours[:, None] + np.arange(FORECAST_HORIZON)[None, :]) % 24
    mae_by_clock = [float(abs_err[clock_hours == h].mean()) for h in range(24)]

    for h in range(FORECAST_HORIZON):
        summary_rows.append({
            "dimension": "forecast_horizon_step",
            "category": f"t+{h+1}",
            "mae_kwh": round(float(mae_by_horizon[h]), 4),
            "rmse_kwh": round(float(rmse_by_horizon[h]), 4),
            "mean_bias_kwh": round(float(signed_err[:, h].mean()), 4),
        })

    # 2. Error by RU Hardware Type
    ru_arr = np.array([station_ru_map.get(bs, "Unknown") for bs in bs_ids])
    ru_categories = sorted(np.unique(ru_arr).tolist())
    ru_mae, ru_rmse = [], []
    for ru in ru_categories:
        mask = ru_arr == ru
        m_val = float(abs_err[mask].mean())
        r_val = float(np.sqrt(sq_err[mask].mean()))
        ru_mae.append(m_val)
        ru_rmse.append(r_val)
        summary_rows.append({
            "dimension": "ru_type",
            "category": ru,
            "mae_kwh": round(m_val, 4),
            "rmse_kwh": round(r_val, 4),
            "mean_bias_kwh": round(float(signed_err[mask].mean()), 4),
        })

    # 3. Error by Energy/Traffic Load Regime (Low / Medium / High / Peak quantiles)
    q25, q50, q75 = np.quantile(y_raw, [0.25, 0.50, 0.75])
    regimes = [
        ("Low Load (<Q25)", y_raw < q25),
        ("Moderate Load (Q25-Q50)", (y_raw >= q25) & (y_raw < q50)),
        ("High Load (Q50-Q75)", (y_raw >= q50) & (y_raw < q75)),
        ("Peak Load (>=Q75)", y_raw >= q75),
    ]
    reg_names, reg_mae, reg_bias = [], [], []
    for r_name, r_mask in regimes:
        m_val = float(abs_err[r_mask].mean())
        b_val = float(signed_err[r_mask].mean())
        reg_names.append(r_name)
        reg_mae.append(m_val)
        reg_bias.append(b_val)
        summary_rows.append({
            "dimension": "load_regime",
            "category": r_name,
            "mae_kwh": round(m_val, 4),
            "rmse_kwh": round(float(np.sqrt(sq_err[r_mask].mean())), 4),
            "mean_bias_kwh": round(b_val, 4),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(ERROR_SUMMARY_CSV, index=False)
    print(f"[SAVED] Error Analysis CSV -> {ERROR_SUMMARY_CSV}")

    # Plot 3-panel diagnostic figure
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel A: Error by Clock Hour of Day
    axes[0].plot(range(24), mae_by_clock, marker="o", color="#1f77b4", linewidth=2.2)
    axes[0].set_title("A. Error by Hour of Day (00:00 - 23:00)", fontweight="bold")
    axes[0].set_xlabel("Clock Hour of Day")
    axes[0].set_ylabel("MAE (kWh)")
    axes[0].set_xticks(range(0, 24, 3))
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # Panel B: Error by RU Hardware Type
    x_ru = np.arange(len(ru_categories))
    axes[1].bar(x_ru - 0.18, ru_mae, width=0.35, label="MAE (kWh)", color="#2ca02c")
    axes[1].bar(x_ru + 0.18, ru_rmse, width=0.35, label="RMSE (kWh)", color="#ff7f0e")
    axes[1].set_title("B. Error by Radio Unit (RU) Type", fontweight="bold")
    axes[1].set_xticks(x_ru)
    axes[1].set_xticklabels(ru_categories, rotation=15, ha="right")
    axes[1].set_ylabel("Error (kWh)")
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    # Panel C: Error & Bias by Load Regime
    x_reg = np.arange(len(reg_names))
    axes[2].bar(x_reg - 0.18, reg_mae, width=0.35, label="MAE (kWh)", color="#9467bd")
    axes[2].bar(x_reg + 0.18, reg_bias, width=0.35, label="Mean Bias (Pred - Actual)", color="#d62728")
    axes[2].axhline(0, color="black", linewidth=1)
    axes[2].set_title("C. Error & Bias by Load Regime", fontweight="bold")
    axes[2].set_xticks(x_reg)
    axes[2].set_xticklabels(["Low\n(<Q25)", "Moderate\n(Q25-50)", "High\n(Q50-75)", "Peak\n(>=Q75)"])
    axes[2].set_ylabel("kWh")
    axes[2].legend()
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)

    plt.suptitle("Diagnostic Error Analysis — Hybrid_CNN_GRU_Attn_StaticEmb (test_unseen)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(ERROR_ANALYSIS_PNG, dpi=220)
    plt.close()
    print(f"[SAVED] Error Analysis Chart -> {ERROR_ANALYSIS_PNG}")

    print("\n" + "=" * 75)
    print("KEY ERROR ANALYSIS FINDINGS (test_unseen)")
    print("=" * 75)
    print(summary_df.to_string(index=False))


def main():
    set_global_seed(RANDOM_SEED)
    os.makedirs(REPORT_DIR, exist_ok=True)

    scaler_bundle = joblib.load(SCALER_BUNDLE_PATH) if os.path.exists(SCALER_BUNDLE_PATH) else None
    station_to_idx = {}
    if os.path.exists(STATION_MAP_JSON):
        with open(STATION_MAP_JSON, "r", encoding="utf-8") as f:
            station_to_idx = {str(k): int(v) for k, v in json.load(f).items()}

    station_ru_map = {}
    if os.path.exists(METADATA_PARQUET):
        meta_df = pd.read_parquet(METADATA_PARQUET)
        if {"bs_id", "ru_type"}.issubset(meta_df.columns):
            dedup = meta_df[["bs_id", "ru_type"]].drop_duplicates(subset=["bs_id"])
            station_ru_map = dict(zip(dedup["bs_id"].astype(str), dedup["ru_type"].astype(str)))

    test_path = os.path.join(WINDOWS_DIR, "test_unseen_windows.npz")
    data = np.load(test_path, allow_pickle=True)
    X = data["X"].astype(np.float32)
    y_raw = data["y_raw"].astype(np.float32) if "y_raw" in data else inverse_target(data["y"].astype(np.float32), scaler_bundle)
    bs_ids = data["bs_ids"].astype(str)
    start_times = data["forecast_start_times"].astype(str)
    station_indices = np.array([station_to_idx.get(bs, 0) for bs in bs_ids], dtype=np.int64)

    preds_dict = load_all_predictions(X, station_indices, scaler_bundle)
    plot_multi_station_forecasts(y_raw, preds_dict, bs_ids, start_times, station_ru_map)
    run_error_analysis(y_raw, preds_dict["Hybrid_CNN_GRU_Attn_StaticEmb"], bs_ids, start_times, station_ru_map)


if __name__ == "__main__":
    main()