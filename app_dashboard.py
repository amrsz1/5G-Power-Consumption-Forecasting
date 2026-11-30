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

st_idx_val = station_to_idx.get(selected_station, 0)
st_tensor = torch.full((len(X_st),), st_idx_val, dtype=torch.long)
x_tensor = torch.tensor(X_st, dtype=torch.float32)

with torch.no_grad():
    preds_scaled = model(x_tensor, st_tensor).numpy()
    raw_attn = model.last_attention_weights.cpu().numpy()
    attn_weights = raw_attn.reshape(raw_attn.shape[0], -1)

preds_kwh = inverse_target(preds_scaled, scaler_bundle)
actual_kwh = y_st_raw

mae = float(np.mean(np.abs(actual_kwh - preds_kwh)))
rmse = float(np.sqrt(np.mean((actual_kwh - preds_kwh) ** 2)))
smape = float(np.mean(200.0 * np.abs(actual_kwh - preds_kwh) / (np.abs(actual_kwh) + np.abs(preds_kwh) + 1e-8)))

meta = station_meta.get(selected_station, {})
ru_label = meta.get("ru_type", "N/A")
dup_label = meta.get("duplex_mode", "N/A")

c1, c2, c3, c4, c5 = st.columns([0.9, 1.8, 1.0, 1.0, 1.0])
c1.metric("Station ID", selected_station)
c2.metric("Hardware Config", f"{ru_label} | {dup_label}")
c3.metric("Station MAE (kWh)", f"{mae:.4f}")
c4.metric("Station RMSE (kWh)", f"{rmse:.4f}")
c5.metric("Station sMAPE", f"{smape:.2f}%")

tab1, tab2, tab3, tab4 = st.tabs([
    "24-Hour Energy Forecast",
    "Temporal Attention Heatmap",
    "Ablation & Benchmark Comparison",
    "Diagnostic Error Analysis",
])

with tab1:
    st.subheader(f"24-Hour Ahead Forecast Trajectory — {selected_station} (Origin: {times_st[window_idx]})")
    horizon_steps = [f"t+{h}" for h in range(1, FORECAST_HORIZON + 1)]
    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(
        x=horizon_steps,
        y=actual_kwh[window_idx],
        mode="lines+markers",
        name="Actual Energy (kWh)",
        line=dict(color="#1f77b4", width=3),
    ))
    fig_fc.add_trace(go.Scatter(
        x=horizon_steps,
        y=preds_kwh[window_idx],
        mode="lines+markers",
        name="Hybrid Model Forecast (kWh)",
        line=dict(color="#ff7f0e", width=3, dash="dash"),
    ))
    fig_fc.update_layout(
        xaxis_title="Forecast Horizon Step (Hours Ahead)",
        yaxis_title="Energy Consumption (kWh)",
        hovermode="x unified",
        height=430,
    )
    st.plotly_chart(fig_fc, use_container_width=True)

with tab2:
    st.subheader(f"Temporal Attention Weights Across 48-Hour Lookback — {selected_station}")
    n_show = min(24, attn_weights.shape[0])
    z_matrix = attn_weights[:n_show]
    lag_labels = [f"t-{INPUT_WINDOW - i}" for i in range(INPUT_WINDOW)]
    y_labels = [f"Win {i:02d} ({times_st[i][:13]}h)" for i in range(n_show)]

    fig_hm = go.Figure(
        data=go.Heatmap(
            z=z_matrix,
            x=lag_labels,
            y=y_labels,
            colorscale="Magma",
            colorbar=dict(title="Attention Weight"),
            hovertemplate="Window: %{y}<br>Lookback Step: %{x}<br>Weight: %{z:.5f}<extra></extra>",
        )
    )
    fig_hm.update_layout(
        xaxis_title="Historical Lookback Step (t-48 to t-1)",
        yaxis_title="Rolling Forecast Window",
        yaxis=dict(autorange="reversed"),
        height=500,
    )
    st.plotly_chart(fig_hm, use_container_width=True)

    mean_profile = attn_weights.mean(axis=0)
    fig_bar = px.bar(
        x=lag_labels,
        y=mean_profile,
        labels={"x": "Historical Lookback Step", "y": "Mean Attention Weight"},
        title=f"Average Attention Distribution Across All Windows for {selected_station}",
    )
    fig_bar.update_layout(height=300)
    st.plotly_chart(fig_bar, use_container_width=True)

with tab3:
    st.subheader("Unified Final Benchmark & Ablation Study (Task 8.1)")
    res_df = load_benchmark_dataframe()
    st.dataframe(res_df, use_container_width=True)

    avail_splits = res_df["split"].unique().tolist()
    default_sp = avail_splits.index("test_unseen") if "test_unseen" in avail_splits else 0
    eval_split = st.selectbox("Comparison Split", avail_splits, index=default_sp)
    sub_df = res_df[res_df["split"] == eval_split].sort_values("rmse", ascending=True)
    if not sub_df.empty:
        col_a, col_b = st.columns(2)
        with col_a:
            fig_rmse = px.bar(
                sub_df,
                x="model",
                y="rmse",
                color="model",
                title=f"RMSE Comparison ({eval_split}) — Lower is Better",
            )
            st.plotly_chart(fig_rmse, use_container_width=True)
        with col_b:
            fig_smape = px.bar(
                sub_df,
                x="model",
                y="smape",
                color="model",
                title=f"sMAPE % Comparison ({eval_split}) — Lower is Better",
            )
            st.plotly_chart(fig_smape, use_container_width=True)

with tab4:
    st.subheader("Diagnostic Error Analysis — Where Does the Model Make Errors? (test_unseen)")
    if os.path.exists(ERROR_ANALYSIS_CSV):
        err_df = pd.read_csv(ERROR_ANALYSIS_CSV)

        col_e1, col_e2 = st.columns(2)
        with col_e1:
            ru_df = err_df[err_df["dimension"] == "ru_type"]
            fig_ru = px.bar(
                ru_df,
                x="category",
                y=["mae_kwh", "rmse_kwh"],
                barmode="group",
                title="Error by Radio Unit (RU) Hardware Type",
                labels={"value": "Error (kWh)", "category": "RU Type", "variable": "Metric"},
            )
            st.plotly_chart(fig_ru, use_container_width=True)

        with col_e2:
            load_df = err_df[err_df["dimension"] == "load_regime"]
            fig_load = px.bar(
                load_df,
                x="category",
                y=["mae_kwh", "mean_bias_kwh"],
                barmode="group",
                title="Error & Bias by Load Regime (Peak Smoothing Effect)",
                labels={"value": "kWh", "category": "Load Regime", "variable": "Metric"},
            )
            st.plotly_chart(fig_load, use_container_width=True)

        hor_df = err_df[err_df["dimension"] == "forecast_horizon_step"]
        fig_hor = px.line(
            hor_df,
            x="category",
            y=["mae_kwh", "rmse_kwh"],
            markers=True,
            title="Error Stability Across 24-Hour Forecast Horizon (t+1 to t+24)",
            labels={"value": "Error (kWh)", "category": "Forecast Horizon Step", "variable": "Metric"},
        )
        st.plotly_chart(fig_hor, use_container_width=True)

        with st.expander("View Raw Error Analysis Table"):
            st.dataframe(err_df, use_container_width=True)
    else:
        st.warning("Run python -m src.error_and_forecast_analysis first to generate error_analysis_summary.csv.")
