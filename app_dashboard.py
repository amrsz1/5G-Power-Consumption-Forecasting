import os
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch

from src.config import INPUT_WINDOW, FORECAST_HORIZON
from src.windowing import WINDOWS_DIR
from src.models_hybrid import (
    HybridCNNGRUAttentionForecaster,
    build_station_static_lookup,
    STATION_MAP_JSON,
)

st.set_page_config(
    page_title="5G Base Station Energy Forecasting Dashboard",
    layout="wide",
)

CHECKPOINT_PATH = os.path.join("models", "checkpoints", "Hybrid_CNN_GRU_Attn_StaticEmb_best.pt")
ALT_CHECKPOINT_PATH = os.path.join("models", "Hybrid_CNN_GRU_Attn_StaticEmb_best.pt")
SCALER_BUNDLE_PATH = os.path.join("models", "scalers_bundle.joblib")
METADATA_PARQUET = os.path.join("data", "processed", "clean.parquet")
FINAL_BENCHMARK_CSV = os.path.join("reports", "final_benchmark", "final_test_benchmark_all_models.csv")
ERROR_ANALYSIS_CSV = os.path.join("reports", "final_benchmark", "error_analysis_summary.csv")


def resolve_checkpoint() -> str:
    if os.path.exists(CHECKPOINT_PATH):
        return CHECKPOINT_PATH
    if os.path.exists(ALT_CHECKPOINT_PATH):
        return ALT_CHECKPOINT_PATH
    for root, _, files in os.walk("models"):
        for fname in files:
            if "Hybrid_CNN_GRU_Attn_StaticEmb" in fname and fname.endswith(".pt"):
                return os.path.join(root, fname)
    raise FileNotFoundError("Trained model checkpoint not found.")


@st.cache_resource
def load_model_and_scalers(num_features: int):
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

    scaler_bundle = joblib.load(SCALER_BUNDLE_PATH) if os.path.exists(SCALER_BUNDLE_PATH) else None
    station_to_idx = {}
    if os.path.exists(STATION_MAP_JSON):
        with open(STATION_MAP_JSON, "r", encoding="utf-8") as f:
            station_to_idx = {str(k): int(v) for k, v in json.load(f).items()}

    station_meta = {}
    if os.path.exists(METADATA_PARQUET):
        meta_df = pd.read_parquet(METADATA_PARQUET)
        cols = [c for c in ["bs_id", "ru_type", "duplex_mode", "bandwidth_mhz_sum", "antennas_count_sum"] if c in meta_df.columns]
        if "bs_id" in cols:
            dedup = meta_df[cols].drop_duplicates(subset=["bs_id"])
            station_meta = dedup.set_index("bs_id").to_dict(orient="index")

    return model, scaler_bundle, station_to_idx, station_meta


@st.cache_data
def load_split_npz(split_name: str):
    path = os.path.join(WINDOWS_DIR, f"{split_name}_windows.npz")
    data = np.load(path, allow_pickle=True)
    return {
        "X": data["X"],
        "y": data["y"],
        "y_raw": data["y_raw"] if "y_raw" in data else None,
        "bs_ids": data["bs_ids"].astype(str),
        "start_times": data["forecast_start_times"].astype(str),
    }


def inverse_target(arr: np.ndarray, scaler_bundle) -> np.ndarray:
    if scaler_bundle is None:
        return arr
    target_scaler = scaler_bundle.get("target_scaler") or scaler_bundle.get("y_scaler")
    if target_scaler is None:
        return arr
    orig_shape = arr.shape
    return target_scaler.inverse_transform(arr.reshape(-1, 1)).reshape(orig_shape)


def load_benchmark_dataframe() -> pd.DataFrame:
    if os.path.exists(FINAL_BENCHMARK_CSV):
        return pd.read_csv(FINAL_BENCHMARK_CSV)

    for root, _, files in os.walk("reports"):
        for fname in files:
            if fname.endswith(".csv") and ("ablation" in fname.lower() or "metrics" in fname.lower()):
                candidate = os.path.join(root, fname)
                df_cand = pd.read_csv(candidate)
                if {"model", "split", "rmse", "smape"}.issubset(df_cand.columns):
                    return df_cand

    return pd.DataFrame([
        {"model": "Hybrid_CNN_GRU_Attn_StaticEmb", "split": "test_unseen", "mae": 0.5549, "rmse": 0.7994, "smape": 6.90, "r2": 0.9601},
        {"model": "Ablation_No_CNN", "split": "test_unseen", "mae": 0.5464, "rmse": 0.7879, "smape": 6.86, "r2": 0.9612},
        {"model": "Ablation_No_Embedding", "split": "test_unseen", "mae": 0.5702, "rmse": 0.8250, "smape": 7.10, "r2": 0.9575},
        {"model": "Ablation_No_Attention", "split": "test_unseen", "mae": 0.5905, "rmse": 0.8314, "smape": 7.43, "r2": 0.9568},
        {"model": "Baseline_SeasonalNaive_24h", "split": "test_unseen", "mae": 0.6398, "rmse": 0.9749, "smape": 7.98, "r2": 0.9406},
        {"model": "Baseline_Persistence_LastHour", "split": "test_unseen", "mae": 1.7867, "rmse": 2.5200, "smape": 20.58, "r2": 0.6030},
    ])


st.title("5G Base Station Energy Consumption Forecasting Dashboard")
st.caption("Hybrid Architecture: MultiScaleConv1D + 2-Layer GRU + Temporal Attention + Static Hardware Embeddings")

# Sidebar controls
st.sidebar.header("Simulation & Station Controls")
split_choice = st.sidebar.selectbox("Dataset Split", ["test_unseen", "test_seen", "val"], index=0)
split_data = load_split_npz(split_choice)

num_features = split_data["X"].shape[-1]
model, scaler_bundle, station_to_idx, station_meta = load_model_and_scalers(num_features)

unique_stations = sorted(np.unique(split_data["bs_ids"]).tolist())
default_idx = unique_stations.index("BS_006") if "BS_006" in unique_stations else 0
selected_station = st.sidebar.selectbox("Base Station ID", unique_stations, index=default_idx)

st_mask = split_data["bs_ids"] == selected_station
X_st = split_data["X"][st_mask]
y_st_scaled = split_data["y"][st_mask]
y_st_raw = split_data["y_raw"][st_mask] if split_data["y_raw"] is not None else inverse_target(y_st_scaled, scaler_bundle)
times_st = split_data["start_times"][st_mask]

window_idx = st.sidebar.slider(
    "Forecast Start Window Index",
    min_value=0,
    max_value=max(0, len(X_st) - 1),
    value=0,
)

# Run inference for all windows of the selected station
st_idx_val = station_to_idx.get(selected_station, 0)
st_tensor = torch.full((len(X_st),), st_idx_val, dtype=torch.long)
with torch.no_grad():
    preds_scaled = model(torch.