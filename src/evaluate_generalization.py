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

REPORT_DIR = os.path.join("reports", "final_benchmark")
BENCHMARK_CSV = os.path.join(REPORT_DIR, "final_test_benchmark_all_models.csv")
METADATA_PARQUET = os.path.join("data", "processed", "clean.parquet")
SCALER_BUNDLE_PATH = os.path.join("models", "scalers_bundle.joblib")
CHECKPOINT_PATH = os.path.join("models", "checkpoints", "Hybrid_CNN_GRU_Attn_StaticEmb_best.pt")

GEN_CSV = os.path.join(REPORT_DIR, "generalization_seen_vs_unseen_summary.csv")
GEN_PNG = os.path.join(REPORT_DIR, "generalization_seen_vs_unseen.png")


def inverse_target(arr: np.ndarray, scaler_bundle) -> np.ndarray:
    if scaler_bundle is None:
        return arr
    target_scaler = scaler_bundle.get("target_scaler") or scaler_bundle.get("y_scaler")
    if target_scaler is None:
        return arr
    orig_shape = arr.shape
    return target_scaler.inverse_transform(arr.reshape(-1, 1)).reshape(orig_shape)


def evaluate_by_ru_across_splits(model, scaler_bundle, station_to_idx, station_ru_map) -> pd.DataFrame:
    rows = []
    for split_name in ["test_seen", "test_unseen"]:
        data = np.load(os.path.join(WINDOWS_DIR, f"{split_name}_windows.npz"), allow_pickle=True)
        X = data["X"].astype(np.float32)
        y_raw = (
            data["y_raw"].astype(np.float32)
            if "y_raw" in data
            else inverse_target(data["y"].astype(np.float32), scaler_bundle)
        )
        bs_ids = data["bs_ids"].astype(str)
        st_indices = np.array([station_to_idx.get(bs, 0) for bs in bs_ids], dtype=np.int64)

        preds_list = []
        with torch.no_grad():
            for i in range(0, len(X), 256):
                out = model(
                    torch.tensor(X[i : i + 256], dtype=torch.float32),
                    torch.tensor(st_indices[i : i + 256], dtype=torch.long),
                )
                preds_list.append(out.numpy())
        preds_kwh = inverse_target(np.concatenate(preds_list, axis=0), scaler_bundle)

        ru_arr = np.array([station_ru_map.get(bs, "Unknown") for bs in bs_ids])
        for ru in sorted(np.unique(ru_arr).tolist()):
            mask = ru_arr == ru
            err = y_raw[mask] - preds_kwh[mask]
            mae = float(np.mean(np.abs(err)))
            rmse = float(np.sqrt(np.mean(err ** 2)))
            smape = float(
                np.mean(
                    200.0 * np.abs(err) / (np.abs(y_raw[mask]) + np.abs(preds_kwh[mask]) + 1e-8)
                )
            )
            rows.append(
                {
                    "split": split_name,
                    "ru_type": ru,
                    "num_stations": int(len(np.unique(bs_ids[mask]))),
                    "num_windows": int(np.sum(mask)),
                    "mae_kwh": round(mae, 4),
                    "rmse_kwh": round(rmse, 4),
                    "smape_pct": round(smape, 2),
                }
            )
    return pd.DataFrame(rows)


def main():
    set_global_seed(RANDOM_SEED)
    os.makedirs(REPORT_DIR, exist_ok=True)

    scaler_bundle = joblib.load(SCALER_BUNDLE_PATH) if os.path.exists(SCALER_BUNDLE_PATH) else None

    if os.path.exists(STATION_MAP_JSON):
        with open(STATION_MAP_JSON, "r", encoding="utf-8") as f:
            station_to_idx = {str(k): int(v) for k, v in json.load(f).items()}
    else:
        meta_all = pd.read_parquet(METADATA_PARQUET)
        unique_bs = sorted(meta_all["bs_id"].astype(str).unique().tolist())
        station_to_idx = {bs: idx for idx, bs in enumerate(unique_bs)}

    meta_df = pd.read_parquet(METADATA_PARQUET)[["bs_id", "ru_type"]].drop_duplicates(subset=["bs_id"])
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
    )
    state = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(
        state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state
    )
    model.eval()

    ru_gen_df = evaluate_by_ru_across_splits(model, scaler_bundle, station_to_idx, station_ru_map)
    ru_gen_df.to_csv(GEN_CSV, index=False)
    print(f"[SAVED] Generalization RU Breakdown CSV -> {GEN_CSV}")
    print("\n" + "=" * 78)
    print("GENERALIZATION BREAKDOWN BY HARDWARE RU TYPE (test_seen vs test_unseen)")
    print("=" * 78)
    print(ru_gen_df.to_string(index=False))

    # Build 2-panel Generalization comparison plot
    bench_df = pd.read_csv(BENCHMARK_CSV)
    piv_model = bench_df.pivot(index="model", columns="split", values="rmse").loc[
        [
            "Hybrid_CNN_GRU_Attn_StaticEmb",
            "Ablation_No_CNN",
            "Ablation_No_Embedding",
            "Ablation_No_Attention",
            "Baseline_SeasonalNaive_24h",
            "Baseline_Persistence_LastHour",
        ]
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))

    # Panel A: Model-level Seen vs Unseen RMSE
    x_m = np.arange(len(piv_model))
    axes[0].bar(x_m - 0.18, piv_model["test_seen"], width=0.35, label="test_seen (64 Known Stations)", color="#1f77b4")
    axes[0].bar(x_m + 0.18, piv_model["test_unseen"], width=0.35, label="test_unseen (16 New Stations)", color="#2ca02c")
    axes[0].set_xticks(x_m)
    axes[0].set_xticklabels(piv_model.index, rotation=22, ha="right", fontsize=8.5)
    axes[0].set_ylabel("RMSE (kWh) — Lower is Better")
    axes[0].set_title("A. Model Generalization: Known vs. Unseen Stations", fontweight="bold")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    # Panel B: Hardware RU-level Seen vs Unseen RMSE for Hybrid Model
    piv_ru = ru_gen_df.pivot(index="ru_type", columns="split", values="rmse_kwh")
    x_r = np.arange(len(piv_ru))
    axes[1].bar(x_r - 0.18, piv_ru["test_seen"], width=0.35, label="test_seen (Known)", color="#9467bd")
    axes[1].bar(x_r + 0.18, piv_ru["test_unseen"], width=0.35, label="test_unseen (Unseen)", color="#ff7f0e")
    axes[1].set_xticks(x_r)
    axes[1].set_xticklabels(piv_ru.index, rotation=15, ha="right")
    axes[1].set_ylabel("RMSE (kWh) — Lower is Better")
    axes[1].set_title("B. Hybrid Model Hardware Transferability by RU Type", fontweight="bold")
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.suptitle("Generalization Analysis (B + C): Seen vs. Unseen Base Stations", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(GEN_PNG, dpi=220)
    plt.close()
    print(f"[SAVED] Generalization Chart -> {GEN_PNG}")


if __name__ == "__main__":
    main()