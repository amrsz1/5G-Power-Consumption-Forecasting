import os
import json
import time
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.config import FORECAST_HORIZON, RANDOM_SEED
from src.windowing import WINDOWS_DIR
from src.models_hybrid import (
    HybridCNNGRUAttentionForecaster,
    build_station_static_lookup,
    STATION_MAP_JSON,
)

CHECKPOINT_CANDIDATES = [
    os.path.join("models", "checkpoints", "Hybrid_CNN_GRU_Attn_StaticEmb_best.pt"),
    os.path.join("models", "Hybrid_CNN_GRU_Attn_StaticEmb_best.pt"),
]
SCALER_BUNDLE_PATH = os.path.join("models", "scalers_bundle.joblib")
METADATA_PARQUET = os.path.join("data", "processed", "clean.parquet")
THRESHOLDS_JSON = os.path.join("reports", "anomaly_detection", "calibrated_thresholds.json")
RESIDUALS_NPZ = os.path.join("reports", "anomaly_detection", "normal_residuals_all_splits.npz")


def find_hybrid_checkpoint() -> str:
    for path in CHECKPOINT_CANDIDATES:
        if os.path.exists(path):
            return path
    for root, _, files in os.walk("models"):
        for fname in files:
            if "Hybrid_CNN_GRU_Attn_StaticEmb" in fname and fname.endswith(".pt"):
                return os.path.join(root, fname)
    raise FileNotFoundError("Checkpoint for Hybrid_CNN_GRU_Attn_StaticEmb not found under models/.")


@st.cache_resource(show_spinner="Loading Hybrid CNN-GRU-Attention model & scalers into memory...")
def load_forecasting_bundle():
    """
    Load and cache the trained PyTorch Hybrid_CNN_GRU_Attn_StaticEmb model,
    scaler bundle, and station-to-index lookup once per Streamlit server lifecycle.
    """
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scaler_bundle = joblib.load(SCALER_BUNDLE_PATH) if os.path.exists(SCALER_BUNDLE_PATH) else None

    if os.path.exists(STATION_MAP_JSON):
        with open(STATION_MAP_JSON, "r", encoding="utf-8") as f:
            station_to_idx = {str(k): int(v) for k, v in json.load(f).items()}
    else:
        meta_all = pd.read_parquet(METADATA_PARQUET)
        unique_bs = sorted(meta_all["bs_id"].astype(str).unique().tolist())
        station_to_idx = {bs: idx for idx, bs in enumerate(unique_bs)}

    sample_npz = np.load(os.path.join(WINDOWS_DIR, "test_unseen_windows.npz"), allow_pickle=True)
    num_features = int(sample_npz["X"].shape[-1])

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

    ckpt_path = find_hybrid_checkpoint()
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(
        state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state
    )
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    disk_mb = os.path.getsize(ckpt_path) / (1024.0 * 1024.0)
    load_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "model": model,
        "device": device,
        "scaler_bundle": scaler_bundle,
        "station_to_idx": station_to_idx,
        "checkpoint_path": ckpt_path,
        "num_features": num_features,
        "total_params": int(total_params),
        "disk_size_mb": round(disk_mb, 3),
        "load_time_ms": round(load_ms, 1),
    }


@st.cache_resource(show_spinner="Initializing Anomaly Detection engines...")
def load_anomaly_resources():
    """
    Cache calibrated validation thresholds and fit a lightweight Isolation Forest
    detector on clean validation windows for live interactive comparison.
    """
    thresholds_cfg = {}
    if os.path.exists(THRESHOLDS_JSON):
        with open(THRESHOLDS_JSON, "r", encoding="utf-8") as f:
            thresholds_cfg = json.load(f)

    meta_df = pd.read_parquet(METADATA_PARQUET)[["bs_id", "ru_type", "duplex_mode"]].drop_duplicates(subset=["bs_id"])
    station_ru_map = dict(zip(meta_df["bs_id"].astype(str), meta_df["ru_type"].astype(str)))

    iso_model = None
    iso_scaler = None
    if os.path.exists(RESIDUALS_NPZ) and thresholds_cfg:
        archive = np.load(RESIDUALS_NPZ, allow_pickle=True)
        by_ru_keys = sorted(thresholds_cfg["by_ru_type"].keys())
        val_act = archive["val_actual"]
        val_times = archive["val_start_times"].astype(str)
        val_ru = np.array([station_ru_map.get(str(bs), "Unknown") for bs in archive["val_bs_ids"].astype(str)])

        hz = val_act.shape[1]
        bt = pd.to_datetime(val_times)
        hrs = np.column_stack([(bt + pd.Timedelta(hours=h)).hour.values for h in range(hz)])
        hr_sin = np.sin(2.0 * np.pi * hrs / 24.0).ravel()
        hr_cos = np.cos(2.0 * np.pi * hrs / 24.0).ravel()
        ru_codes = pd.Categorical(np.repeat(val_ru, hz), categories=by_ru_keys).codes.astype(np.float32)
        X_val = np.column_stack([val_act.ravel(), hr_sin, hr_cos, ru_codes])

        iso_scaler = StandardScaler()
        X_val_sc = iso_scaler.fit_transform(X_val)
        iso_model = IsolationForest(
            n_estimators=150,
            contamination=0.015,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        iso_model.fit(X_val_sc)

    return {
        "thresholds_cfg": thresholds_cfg,
        "station_ru_map": station_ru_map,
        "iso_model": iso_model,
        "iso_scaler": iso_scaler,
    }


@st.cache_data(show_spinner="Loading station evaluation windows...")
def load_split_windows_cached(split_name: str = "test_unseen") -> dict:
    """Cache window tensors (.npz) for fast station selection and live inference."""
    path = os.path.join(WINDOWS_DIR, f"{split_name}_windows.npz")
    data = np.load(path, allow_pickle=True)
    return {
        "X": data["X"].astype(np.float32),
        "y_raw": data["y_raw"].astype(np.float32) if "y_raw" in data else data["y"].astype(np.float32),
        "bs_ids": data["bs_ids"].astype(str),
        "start_times": data["forecast_start_times"].astype(str),
    }


def predict_single_window(bundle: dict, X_window: np.ndarray, station_id: str) -> np.ndarray:
    """Run live 24-hour forward pass on a single (1, T, F) window using cached model."""
    model = bundle["model"]
    device = bundle["device"]
    scaler_bundle = bundle["scaler_bundle"]
    st_idx = bundle["station_to_idx"].get(str(station_id), 0)

    x_tensor = torch.tensor(X_window[None, ...], dtype=torch.float32, device=device)
    s_tensor = torch.tensor([st_idx], dtype=torch.long, device=device)

    with torch.no_grad():
        pred_scaled = model(x_tensor, s_tensor).cpu().numpy()[0]

    if scaler_bundle is not None:
        target_scaler = scaler_bundle.get("target_scaler") or scaler_bundle.get("y_scaler")
        if target_scaler is not None:
            return target_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).ravel()
    return pred_scaled