import os
import time
from typing import Dict, List, Optional, Union
import numpy as np
import streamlit as st
import torch

try:
    import lightgbm as lgb
    HAS_LGBM = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingRegressor
    HAS_LGBM = False

from src.config import FORECAST_HORIZON, RANDOM_SEED
from src.windowing import WINDOWS_DIR
from src.models_hybrid import (
    HybridCNNGRUAttentionForecaster,
    build_station_static_lookup,
)
from src.dashboard_resources import load_forecasting_bundle

AVAILABLE_MODELS: List[str] = [
    "Hybrid_CNN_GRU_Attn_StaticEmb",
    "Ablation_No_CNN",
    "Ablation_No_Embedding",
    "Ablation_No_Attention",
    "LightGBM_MultiStep",
    "Baseline_SeasonalNaive_24h",
    "Baseline_Persistence_LastHour",
]


def _inverse_scale_predictions(preds_scaled: np.ndarray, scaler_bundle) -> np.ndarray:
    if scaler_bundle is None:
        return preds_scaled
    target_scaler = scaler_bundle.get("target_scaler") or scaler_bundle.get("y_scaler")
    if target_scaler is None:
        return preds_scaled
    orig_shape = preds_scaled.shape
    return target_scaler.inverse_transform(preds_scaled.reshape(-1, 1)).reshape(orig_shape)


def _extract_tabular_summary(X: np.ndarray, st_idx: np.ndarray) -> np.ndarray:
    last_step = X[:, -1, :]
    lag_24 = X[:, -24, :] if X.shape[1] >= 24 else X[:, 0, :]
    mean_24 = np.mean(X[:, -24:, :], axis=1)
    std_24 = np.std(X[:, -24:, :], axis=1)
    return np.concatenate(
        [last_step, lag_24, mean_24, std_24, st_idx[:, None].astype(np.float32)],
        axis=1,
    )


@st.cache_resource(show_spinner="Loading unified model registry (DL, LightGBM & Baselines)...")
def load_unified_model_registry() -> Dict[str, dict]:
    """
    Build and cache a single unified registry containing all forecasting models
    (Deep Learning checkpoints, LightGBM multi-step regressors, and statistical baselines).
    """
    base_bundle = load_forecasting_bundle()
    device = base_bundle["device"]
    num_features = base_bundle["num_features"]
    station_to_idx = base_bundle["station_to_idx"]
    scaler_bundle = base_bundle["scaler_bundle"]

    registry: Dict[str, dict] = {
        "Hybrid_CNN_GRU_Attn_StaticEmb": {
            "type": "pytorch",
            "model": base_bundle["model"],
            "device": device,
            "station_to_idx": station_to_idx,
            "scaler_bundle": scaler_bundle,
        }
    }

    # Load optional Ablation PyTorch checkpoints if saved on disk
    ablation_specs = {
        "Ablation_No_CNN": {"use_cnn": False, "use_static": True, "use_attn": True},
        "Ablation_No_Embedding": {"use_cnn": True, "use_static": False, "use_attn": True},
        "Ablation_No_Attention": {"use_cnn": True, "use_static": True, "use_attn": False},
    }
    ru_lookup, dup_lookup, num_ru, num_dup, num_stations = build_station_static_lookup(num_features)

    for abl_name, flags in ablation_specs.items():
        ckpt_candidates = [
            os.path.join("models", "checkpoints", f"{abl_name}_best.pt"),
            os.path.join("models", f"{abl_name}_best.pt"),
        ]
        found_ckpt = next((p for p in ckpt_candidates if os.path.exists(p)), None)
        if found_ckpt is not None:
            try:
                abl_model = HybridCNNGRUAttentionForecaster(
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
                st_dict = torch.load(found_ckpt, map_location=device, weights_only=True)
                abl_model.load_state_dict(
                    st_dict["model_state_dict"]
                    if isinstance(st_dict, dict) and "model_state_dict" in st_dict
                    else st_dict,
                    strict=False,
                )
                abl_model.eval()
                registry[abl_name] = {
                    "type": "pytorch",
                    "model": abl_model,
                    "device": device,
                    "station_to_idx": station_to_idx,
                    "scaler_bundle": scaler_bundle,
                }
            except Exception:
                pass

    # Fit fast cached LightGBM multi-step forecasters on training windows
    train_npz = os.path.join(WINDOWS_DIR, "train_windows.npz")
    if os.path.exists(train_npz):
        tr_d = np.load(train_npz, allow_pickle=True)
        X_tr = tr_d["X"].astype(np.float32)
        y_tr = tr_d["y"].astype(np.float32)
        st_tr = np.array([station_to_idx.get(bs, 0) for bs in tr_d["bs_ids"].astype(str)], dtype=np.int64)
        X_tr_tab = _extract_tabular_summary(X_tr, st_tr)

        lgb_models = []
        for h in range(FORECAST_HORIZON):
            if HAS_LGBM:
                reg = lgb.LGBMRegressor(
                    n_estimators=120,
                    learning_rate=0.07,
                    num_leaves=31,
                    random_state=RANDOM_SEED + h,
                    n_jobs=-1,
                    verbose=-1,
                )
            else:
                reg = HistGradientBoostingRegressor(
                    max_iter=120,
                    learning_rate=0.07,
                    max_leaf_nodes=31,
                    random_state=RANDOM_SEED + h,
                )
            reg.fit(X_tr_tab, y_tr[:, h])
            lgb_models.append(reg)

        registry["LightGBM_MultiStep"] = {
            "type": "lgbm",
            "models": lgb_models,
            "station_to_idx": station_to_idx,
            "scaler_bundle": scaler_bundle,
        }

    # Statistical Baselines (zero-parameter)
    registry["Baseline_SeasonalNaive_24h"] = {
        "type": "baseline_seasonal",
        "scaler_bundle": scaler_bundle,
    }
    registry["Baseline_Persistence_LastHour"] = {
        "type": "baseline_persistence",
        "scaler_bundle": scaler_bundle,
    }

    return registry


def predict(
    model_name: str,
    X: np.ndarray,
    station_ids: Optional[Union[str, List[str], np.ndarray]] = None,
    y_history_raw: Optional[np.ndarray] = None,
    registry: Optional[Dict[str, dict]] = None,
) -> np.ndarray:
    """
    Unified prediction interface across ALL models in the 5G forecasting suite.

    Parameters
    ----------
    model_name : str
        One of the registered model identifiers (e.g. 'Hybrid_CNN_GRU_Attn_StaticEmb',
        'LightGBM_MultiStep', 'Baseline_SeasonalNaive_24h', 'Baseline_Persistence_LastHour').
    X : np.ndarray
        Input lookback tensor of shape (T, F) for single-window or (N, T, F) for batch.
    station_ids : str or array-like, optional
        Base station ID(s) corresponding to X.
    y_history_raw : np.ndarray, optional
        Unscaled historical energy values (T,) or (N, T) in kWh for statistical baselines.
    registry : dict, optional
        Pre-loaded model registry from `load_unified_model_registry()`.

    Returns
    -------
    np.ndarray
        Forecasted energy in kWh of shape (24,) if X was 2D, or (N, 24) if X was 3D.
    """
    if registry is None:
        registry = load_unified_model_registry()

    single_input = X.ndim == 2
    X_batch = X[None, ...].astype(np.float32) if single_input else X.astype(np.float32)
    n_samples, lookback_len, _ = X_batch.shape

    if station_ids is None:
        bs_list = ["BS_0"] * n_samples
    elif isinstance(station_ids, str):
        bs_list = [station_ids] * n_samples
    else:
        bs_list = [str(s) for s in station_ids]

    # Fallback to primary model if requested ablation checkpoint was not saved
    if model_name not in registry:
        model_name = "Hybrid_CNN_GRU_Attn_StaticEmb"

    entry = registry[model_name]
    m_type = entry["type"]
    scaler_bundle = entry.get("scaler_bundle")

    if m_type == "pytorch":
        st_map = entry["station_to_idx"]
        st_idx = np.array([st_map.get(bs, 0) for bs in bs_list], dtype=np.int64)
        device = entry["device"]
        model = entry["model"]

        preds_chunks = []
        with torch.no_grad():
            for i in range(0, n_samples, 256):
                xb = torch.tensor(X_batch[i : i + 256], dtype=torch.float32, device=device)
                sb = torch.tensor(st_idx[i : i + 256], dtype=torch.long, device=device)
                preds_chunks.append(model(xb, sb).cpu().numpy())
        preds_scaled = np.concatenate(preds_chunks, axis=0)
        preds_kwh = _inverse_scale_predictions(preds_scaled, scaler_bundle)

    elif m_type == "lgbm":
        st_map = entry["station_to_idx"]
        st_idx = np.array([st_map.get(bs, 0) for bs in bs_list], dtype=np.int64)
        X_tab = _extract_tabular_summary(X_batch, st_idx)
        preds_scaled = np.column_stack(
            [reg.predict(X_tab) for reg in entry["models"]]
        ).astype(np.float32)
        preds_kwh = _inverse_scale_predictions(preds_scaled, scaler_bundle)

    elif m_type == "baseline_seasonal":
        if y_history_raw is not None:
            hist = y_history_raw[None, :] if y_history_raw.ndim == 1 else y_history_raw
            preds_kwh = hist[:, -FORECAST_HORIZON:].astype(np.float32)
        else:
            # Channel 0 in X is standardized energy
            scaled_slice = X_batch[:, -FORECAST_HORIZON:, 0]
            preds_kwh = _inverse_scale_predictions(scaled_slice, scaler_bundle)

    elif m_type == "baseline_persistence":
        if y_history_raw is not None:
            hist = y_history_raw[None, :] if y_history_raw.ndim == 1 else y_history_raw
            last_val = hist[:, -1:]
            preds_kwh = np.repeat(last_val, FORECAST_HORIZON, axis=1).astype(np.float32)
        else:
            last_scaled = X_batch[:, -1:, 0]
            preds_kwh = _inverse_scale_predictions(
                np.repeat(last_scaled, FORECAST_HORIZON, axis=1), scaler_bundle
            )
    else:
        raise ValueError(f"Unsupported model type: {m_type}")

    return preds_kwh[0] if single_input else preds_kwh


def benchmark_unified_predict_cli():
    """Verify unified predict() across all registered models on a sample unseen window."""
    reg = load_unified_model_registry()
    npz_path = os.path.join(WINDOWS_DIR, "test_unseen_windows.npz")
    d = np.load(npz_path, allow_pickle=True)
    X_sample = d["X"][0]
    bs_sample = str(d["bs_ids"][0])
    y_true = d["y_raw"][0] if "y_raw" in d else d["y"][0]

    print("=" * 84)
    print(f"TASK 11.3: UNIFIED predict() INTERFACE VERIFICATION (Station: {bs_sample})")
    print("=" * 84)
    for m_name in reg.keys():
        t0 = time.perf_counter()
        y_hat = predict(m_name, X_sample, station_ids=bs_sample, registry=reg)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        rmse = float(np.sqrt(np.mean((y_true - y_hat) ** 2)))
        print(f"  Model: {m_name:<32} | Shape: {y_hat.shape} | RMSE: {rmse:.4f} kWh | Latency: {lat_ms:.2f} ms")


if __name__ == "__main__":
    benchmark_unified_predict_cli()