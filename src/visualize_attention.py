import os
import json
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

CHECKPOINT_PATH = os.path.join("models", "Hybrid_CNN_GRU_Attn_StaticEmb_best.pt")
ALT_CHECKPOINT_PATH = os.path.join("models", "dl", "Hybrid_CNN_GRU_Attn_StaticEmb_best.pt")
REPORT_DIR = os.path.join("reports", "dl_training")
HEATMAP_PNG = os.path.join(REPORT_DIR, "hybrid_attention_heatmap.png")
WEIGHTS_CSV = os.path.join(REPORT_DIR, "hybrid_attention_weights_summary.csv")


def resolve_checkpoint() -> str:
    if os.path.exists(CHECKPOINT_PATH):
        return CHECKPOINT_PATH
    if os.path.exists(ALT_CHECKPOINT_PATH):
        return ALT_CHECKPOINT_PATH
    for root, _, files in os.walk("models"):
        for fname in files:
            if "Hybrid_CNN_GRU_Attn_StaticEmb" in fname and fname.endswith(".pt"):
                return os.path.join(root, fname)
    raise FileNotFoundError("Could not find trained checkpoint for Hybrid_CNN_GRU_Attn_StaticEmb.")


def extract_and_plot_attention():
    set_global_seed(RANDOM_SEED)
    os.makedirs(REPORT_DIR, exist_ok=True)

    test_npz_path = os.path.join(WINDOWS_DIR, "test_unseen_windows.npz")
    if not os.path.exists(test_npz_path):
        test_npz_path = os.path.join(WINDOWS_DIR, "test_seen_windows.npz")

    data = np.load(test_npz_path, allow_pickle=True)
    X_all = torch.tensor(data["X"], dtype=torch.float32)
    bs_ids_all = data["bs_ids"].astype(str)
    start_times_all = data["forecast_start_times"].astype(str)

    station_to_idx = {}
    if os.path.exists(STATION_MAP_JSON):
        with open(STATION_MAP_JSON, "r", encoding="utf-8") as f:
            station_to_idx = {str(k): int(v) for k, v in json.load(f).items()}

    station_indices = np.array([station_to_idx.get(bs, 0) for bs in bs_ids_all], dtype=np.int64)
    station_all = torch.tensor(station_indices, dtype=torch.long)

    num_features = X_all.shape[-1]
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

    ckpt_path = resolve_checkpoint()
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
    else:
        model.load_state_dict(state)
    model.eval()
    print(f"[LOADED] Checkpoint: {ckpt_path}")

    # Pick a sample unseen base station with full consecutive windows
    unique_bs, counts = np.unique(bs_ids_all, return_counts=True)
    sample_bs_name = str(unique_bs[np.argmax(counts)])
    st_mask = bs_ids_all == sample_bs_name

    X_station = X_all[st_mask][:24]  # 24 consecutive forecast windows (one full day)
    st_tensor = station_all[st_mask][:24]
    sample_times = [t[-8:-3] if len(t) >= 16 else t for t in start_times_all[st_mask][:24]]

    with torch.no_grad():
        _ = model(X_station, st_tensor)
        station_attn = model.last_attention_weights.cpu().numpy()  # (24, 48)

        # Compute aggregate attention distribution across up to 2,000 test windows
        eval_n = min(2000, X_all.size(0))
        _ = model(X_all[:eval_n], station_all[:eval_n])
        global_attn = model.last_attention_weights.cpu().numpy()  # (N, 48)

    mean_weights = global_attn.mean(axis=0)
    std_weights = global_attn.std(axis=0)
    lag_labels = [f"t-{INPUT_WINDOW - i}" for i in range(INPUT_WINDOW)]

    summary_df = pd.DataFrame({
        "step_idx": np.arange(INPUT_WINDOW),
        "relative_lag": lag_labels,
        "global_mean_weight": mean_weights,
        "global_std_weight": std_weights,
        "sample_station_mean_weight": station_attn.mean(axis=0),
    })
    summary_df.to_csv(WEIGHTS_CSV, index=False)
    print(f"[SAVED] Attention weights CSV -> {WEIGHTS_CSV}")

    # Print quantitative insights
    top5_idx = np.argsort(mean_weights)[::-1][:5]
    print("\n" + "=" * 75)
    print(f"TEMPORAL ATTENTION INSIGHTS | Sample Station: {sample_bs_name}")
    print("=" * 75)
    for rank, idx in enumerate(top5_idx, 1):
        print(f"  Rank {rank}: Step {idx:02d} ({lag_labels[idx]:>4s}) -> Mean Weight = {mean_weights[idx]:.5f}")

    recent_6h_share = mean_weights[-6:].sum() * 100.0
    diurnal_24h_share = mean_weights[20:28].sum() * 100.0
    diurnal_48h_share = mean_weights[:8].sum() * 100.0
    print(f"  - Last 6 hours (t-6 to t-1) cumulative attention   : {recent_6h_share:.2f}%")
    print(f"  - 24h-ago diurnal window (t-28 to t-21) attention  : {diurnal_24h_share:.2f}%")
    print(f"  - 48h-ago diurnal window (t-48 to t-41) attention  : {diurnal_48h_share:.2f}%")

    # Plot 2-panel figure
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 9), gridspec_kw={"height_ratios": [1.4, 1.0]}
    )

    im = ax1.imshow(station_attn, aspect="auto", cmap="magma", interpolation="nearest")
    ax1.set_title(
        f"Temporal Attention Weights Heatmap — Sample Base Station ({sample_bs_name}, 24 Rolling Windows)",
        fontsize=12,
        fontweight="bold",
    )
    ax1.set_ylabel("Forecast Origin Hour")
    ax1.set_xlabel("Historical Input Lookback Step (t-48 to t-1)")
    y_ticks = np.arange(0, len(sample_times), 3)
    ax1.set_yticks(y_ticks)
    ax1.set_yticklabels([sample_times[i] for i in y_ticks])

    tick_positions = np.arange(0, INPUT_WINDOW, 3)
    ax1.set_xticks(tick_positions)
    ax1.set_xticklabels([lag_labels[i] for i in tick_positions], rotation=35, ha="right")
    cbar = plt.colorbar(im, ax=ax1, pad=0.015)
    cbar.set_label("Attention Weight ($\\alpha_t$)")

    steps = np.arange(INPUT_WINDOW)
    ax2.plot(steps, mean_weights, color="#1f77b4", linewidth=2.2, label="Global Mean Attention Weight")
    ax2.fill_between(
        steps,
        np.maximum(0, mean_weights - std_weights),
        mean_weights + std_weights,
        color="#1f77b4",
        alpha=0.2,
        label="±1 Std Dev across Test Windows",
    )
    ax2.axvspan(INPUT_WINDOW - 6, INPUT_WINDOW - 1, color="#ff7f0e", alpha=0.14, label="Immediate Momentum (t-6 to t-1)")
    ax2.axvspan(20, 27, color="#2ca02c", alpha=0.14, label="24h Diurnal Cycle Anchor (~t-24)")
    ax2.set_title("Aggregate Attention Distribution Across 48-Hour Lookback Window", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Historical Input Lookback Step (t-48 to t-1)")
    ax2.set_ylabel("Mean Attention Weight")
    ax2.set_xticks(tick_positions)
    ax2.set_xticklabels([lag_labels[i] for i in tick_positions], rotation=35, ha="right")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper left", frameon=True)

    plt.tight_layout()
    plt.savefig(HEATMAP_PNG, dpi=220)
    plt.close()
    print(f"[SAVED] Attention Heatmap PNG -> {HEATMAP_PNG}")


if __name__ == "__main__":
    extract_and_plot_attention()