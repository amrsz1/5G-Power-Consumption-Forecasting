import copy
import time
from typing import Dict, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

try:
    import lightgbm as lgb
    HAS_LGBM = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingRegressor
    HAS_LGBM = False

import src.config as cfg
from src.config import FORECAST_HORIZON, RANDOM_SEED
from src.unified_predictor import _extract_tabular_summary, _inverse_scale_predictions

LOOKBACK_WINDOW = getattr(cfg, "LOOKBACK_WINDOW", getattr(cfg, "INPUT_WINDOW", 48))


def build_windows_from_uploaded_df(
    df_clean: pd.DataFrame,
    scaler_bundle: dict,
    num_features: int,
    station_to_idx: dict,
    lookback: int = LOOKBACK_WINDOW,
    horizon: int = FORECAST_HORIZON,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list]:
    """
    Convert a validated DataFrame (bs_id, timestamp, energy_kwh, ru_type, ...)
    into sliding windows (X, y_scaled, y_raw, st_indices, timestamps) compatible
    with both PyTorch Hybrid and LightGBM models.
    """
    target_scaler = None
    if scaler_bundle is not None:
        target_scaler = scaler_bundle.get("target_scaler") or scaler_bundle.get("y_scaler")

    X_list, y_scaled_list, y_raw_list, st_idx_list, ts_list = [], [], [], [], []

    for bs_id, grp in df_clean.groupby("bs_id"):
        grp = grp.sort_values("timestamp").reset_index(drop=True)
        n_rows = len(grp)
        if n_rows < lookback + horizon:
            continue

        energy_raw = grp["energy_kwh"].values.astype(np.float32)
        if target_scaler is not None:
            energy_scaled = target_scaler.transform(energy_raw.reshape(-1, 1)).ravel().astype(np.float32)
        else:
            energy_scaled = ((energy_raw - energy_raw.mean()) / max(energy_raw.std(), 1e-5)).astype(np.float32)

        hrs = pd.to_datetime(grp["timestamp"]).dt.hour.values
        hr_sin = np.sin(2.0 * np.pi * hrs / 24.0).astype(np.float32)
        hr_cos = np.cos(2.0 * np.pi * hrs / 24.0).astype(np.float32)

        if "load" in grp.columns:
            load_vals = pd.to_numeric(grp["load"], errors="coerce").fillna(0.5).values.astype(np.float32)
        else:
            load_vals = np.clip(energy_raw / max(float(energy_raw.max()), 1.0), 0.05, 0.98).astype(np.float32)

        # Build feature matrix matching num_features
        feat_mat = np.zeros((n_rows, num_features), dtype=np.float32)
        feat_mat[:, 0] = energy_scaled
        if num_features > 1:
            feat_mat[:, 1] = load_vals
        if num_features > 2:
            feat_mat[:, 2] = hr_sin
        if num_features > 3:
            feat_mat[:, 3] = hr_cos

        st_code = int(station_to_idx.get(str(bs_id), 0))
        ts_arr = grp["timestamp"].astype(str).values

        for start_i in range(0, n_rows - lookback - horizon + 1):
            mid_i = start_i + lookback
            end_i = mid_i + horizon
            X_list.append(feat_mat[start_i:mid_i])
            y_scaled_list.append(energy_scaled[mid_i:end_i])
            y_raw_list.append(energy_raw[mid_i:end_i])
            st_idx_list.append(st_code)
            ts_list.append(ts_arr[mid_i])

    if not X_list:
        return (
            np.empty((0, lookback, num_features), dtype=np.float32),
            np.empty((0, horizon), dtype=np.float32),
            np.empty((0, horizon), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            [],
        )

    return (
        np.stack(X_list, axis=0),
        np.stack(y_scaled_list, axis=0),
        np.stack(y_raw_list, axis=0),
        np.array(st_idx_list, dtype=np.int64),
        ts_list,
    )


def generate_drifted_week_df(n_hours: int = 168) -> pd.DataFrame:
    """
    Generate a 7-day (168h) synthetic dataset exhibiting a +22% seasonal/traffic shift
    to demonstrate before-vs-after incremental model adaptation.
    """
    timestamps = pd.date_range("2026-07-01 00:00:00", periods=n_hours, freq="h")
    rng = np.random.RandomState(108)
    rows = []
    for ts in timestamps:
        hr = ts.hour
        diurnal = np.sin(2.0 * np.pi * (hr - 6) / 24.0)
        # Shifted regime (+22% higher baseline & steeper peak)
        load_val = np.clip(0.54 + 0.32 * diurnal + rng.normal(0, 0.03), 0.08, 0.99)
        energy_val = max(1.0, 14.8 + 5.1 * diurnal + rng.normal(0, 0.28))
        rows.append(
            {
                "bs_id": "BS_DRIFT_01",
                "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "energy_kwh": round(float(energy_val), 4),
                "ru_type": "Massive_MIMO_AAU",
                "duplex_mode": "TDD",
                "load": round(float(load_val), 4),
            }
        )
    return pd.DataFrame(rows)


def retrain_lightgbm_incremental(
    X_adapt: np.ndarray,
    y_adapt_scaled: np.ndarray,
    st_adapt: np.ndarray,
    X_eval: np.ndarray,
    y_eval_raw: np.ndarray,
    st_eval: np.ndarray,
    registry: dict,
    n_estimators: int = 140,
    learning_rate: float = 0.07,
) -> Dict[str, object]:
    """
    Evaluate pre-update LightGBM on X_eval, then fit an adapted LightGBM model
    on the newly uploaded windows and compare Before vs. After metrics.
    """
    lgb_entry = registry["LightGBM_MultiStep"]
    scaler_bundle = lgb_entry["scaler_bundle"]

    X_eval_tab = _extract_tabular_summary(X_eval, st_eval)
    X_adapt_tab = _extract_tabular_summary(X_adapt, st_adapt)

    # 1. Before-Retraining Predictions
    before_scaled = np.column_stack(
        [reg.predict(X_eval_tab) for reg in lgb_entry["models"]]
    ).astype(np.float32)
    y_pred_before = _inverse_scale_predictions(before_scaled, scaler_bundle)

    # 2. Lightweight Retraining on New Data
    t0 = time.perf_counter()
    adapted_models = []
    for h in range(FORECAST_HORIZON):
        if HAS_LGBM:
            reg = lgb.LGBMRegressor(
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                num_leaves=23,
                min_child_samples=5,
                random_state=RANDOM_SEED + h,
                n_jobs=-1,
                verbose=-1,
            )
        else:
            reg = HistGradientBoostingRegressor(
                max_iter=n_estimators,
                learning_rate=learning_rate,
                max_leaf_nodes=23,
                min_samples_leaf=5,
                random_state=RANDOM_SEED + h,
            )
        reg.fit(X_adapt_tab, y_adapt_scaled[:, h])
        adapted_models.append(reg)
    train_sec = time.perf_counter() - t0

    # 3. After-Retraining Predictions
    after_scaled = np.column_stack(
        [reg.predict(X_eval_tab) for reg in adapted_models]
    ).astype(np.float32)
    y_pred_after = _inverse_scale_predictions(after_scaled, scaler_bundle)

    return _package_retrain_results(
        method_name="LightGBM Multi-Step Incremental",
        y_true=y_eval_raw,
        y_before=y_pred_before,
        y_after=y_pred_after,
        train_time_sec=train_sec,
        adapted_artifact=adapted_models,
    )


def finetune_hybrid_pytorch(
    X_adapt: np.ndarray,
    y_adapt_scaled: np.ndarray,
    st_adapt: np.ndarray,
    X_eval: np.ndarray,
    y_eval_raw: np.ndarray,
    st_eval: np.ndarray,
    registry: dict,
    epochs: int = 6,
    lr: float = 3e-4,
) -> Dict[str, object]:
    """
    Clone the cached PyTorch Hybrid model, freeze the 1D-CNN feature extractor,
    fine-tune upper recurrent/attention layers on new data, and evaluate Before vs. After.
    """
    hyb_entry = registry["Hybrid_CNN_GRU_Attn_StaticEmb"]
    device = hyb_entry["device"]
    scaler_bundle = hyb_entry["scaler_bundle"]
    base_model = hyb_entry["model"]

    x_ev_t = torch.tensor(X_eval, dtype=torch.float32, device=device)
    s_ev_t = torch.tensor(st_eval, dtype=torch.long, device=device)

    # 1. Before Fine-Tuning Predictions
    base_model.eval()
    with torch.no_grad():
        before_scaled = base_model(x_ev_t, s_ev_t).cpu().numpy()
    y_pred_before = _inverse_scale_predictions(before_scaled, scaler_bundle)

    # 2. Clone & Freeze early CNN layers for safe lightweight fine-tuning
    ft_model = copy.deepcopy(base_model).to(device)
    for name, param in ft_model.named_parameters():
        if "cnn" in name.lower() or "conv" in name.lower():
            param.requires_grad = False
        else:
            param.requires_grad = True

    trainable_params = [p for p in ft_model.parameters() if p.requires_grad]
    if not trainable_params:
        for p in ft_model.parameters():
            p.requires_grad = True
        trainable_params = list(ft_model.parameters())

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    criterion = nn.HuberLoss(delta=1.0)

    ds = TensorDataset(
        torch.tensor(X_adapt, dtype=torch.float32),
        torch.tensor(st_adapt, dtype=torch.long),
        torch.tensor(y_adapt_scaled, dtype=torch.float32),
    )
    loader = DataLoader(ds, batch_size=min(32, max(4, len(ds))), shuffle=True)

    t0 = time.perf_counter()
    ft_model.train()
    for _ in range(epochs):
        for xb, sb, yb in loader:
            xb, sb, yb = xb.to(device), sb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = ft_model(xb, sb)
            loss = criterion(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
    train_sec = time.perf_counter() - t0

    # 3. After Fine-Tuning Predictions
    ft_model.eval()
    with torch.no_grad():
        after_scaled = ft_model(x_ev_t, s_ev_t).cpu().numpy()
    y_pred_after = _inverse_scale_predictions(after_scaled, scaler_bundle)

    return _package_retrain_results(
        method_name=f"PyTorch Hybrid Fine-Tune ({epochs} Epochs)",
        y_true=y_eval_raw,
        y_before=y_pred_before,
        y_after=y_pred_after,
        train_time_sec=train_sec,
        adapted_artifact=ft_model,
    )


def _package_retrain_results(
    method_name: str,
    y_true: np.ndarray,
    y_before: np.ndarray,
    y_after: np.ndarray,
    train_time_sec: float,
    adapted_artifact,
) -> Dict[str, object]:
    rmse_b = float(np.sqrt(np.mean((y_true - y_before) ** 2)))
    mae_b = float(np.mean(np.abs(y_true - y_before)))

    rmse_a = float(np.sqrt(np.mean((y_true - y_after) ** 2)))
    mae_a = float(np.mean(np.abs(y_true - y_after)))

    rmse_gain_pct = ((rmse_b - rmse_a) / max(rmse_b, 1e-6)) * 100.0
    mae_gain_pct = ((mae_b - mae_a) / max(mae_b, 1e-6)) * 100.0

    return {
        "method_name": method_name,
        "rmse_before": round(rmse_b, 4),
        "mae_before": round(mae_b, 4),
        "rmse_after": round(rmse_a, 4),
        "mae_after": round(mae_a, 4),
        "rmse_improvement_pct": round(rmse_gain_pct, 2),
        "mae_improvement_pct": round(mae_gain_pct, 2),
        "train_time_sec": round(train_time_sec, 3),
        "y_true": y_true,
        "y_before": y_before,
        "y_after": y_after,
        "adapted_artifact": adapted_artifact,
    }