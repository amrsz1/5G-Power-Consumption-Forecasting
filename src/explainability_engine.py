import os
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import torch

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

from src.config import FORECAST_HORIZON
from src.unified_predictor import _extract_tabular_summary, predict


DEFAULT_FEATURE_LABELS: List[str] = [
    "energy_kwh (lagged)",
    "traffic_load_ratio",
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "is_weekend",
    "tx_power_dbm",
    "bandwidth_mhz_sum",
    "antennas_count_sum",
    "es_mode_state",
    "rolling_mean_24h",
    "rolling_std_24h",
    "diff_1h",
]


def get_feature_names(num_features: int) -> List[str]:
    names = []
    for idx in range(num_features):
        if idx < len(DEFAULT_FEATURE_LABELS):
            names.append(DEFAULT_FEATURE_LABELS[idx])
        else:
            names.append(f"feature_{idx:02d}")
    return names


def extract_hybrid_temporal_attention(
    bundle: dict,
    X_window: np.ndarray,
    station_id: str,
    target_horizon_step: int = 0,
) -> Dict[str, np.ndarray]:
    """
    Extract temporal attention weights across the lookback sequence (T steps)
    from Hybrid_CNN_GRU_Attn_StaticEmb using a forward hook on the attention
    softmax/layer, falling back cleanly to gradient-based temporal saliency.
    """
    model = bundle["model"]
    device = bundle["device"]
    st_idx = bundle["station_to_idx"].get(str(station_id), 0)

    x_t = torch.tensor(X_window[None, ...], dtype=torch.float32, device=device, requires_grad=True)
    s_t = torch.tensor([st_idx], dtype=torch.long, device=device)
    lookback_len, num_features = X_window.shape

    captured_attn = []

    def hook_fn(module, inp, out):
        tensor_out = out[0] if isinstance(out, tuple) else out
        if torch.is_tensor(tensor_out):
            arr = tensor_out.detach().cpu().numpy()
            if arr.ndim >= 2 and arr.shape[1] == lookback_len:
                captured_attn.append(arr[0])

    handles = []
    for name, mod in model.named_modules():
        if "attn" in name.lower() or "attention" in name.lower():
            handles.append(mod.register_forward_hook(hook_fn))

    model.eval()
    pred_out = model(x_t, s_t)
    for h in handles:
        h.remove()

    # Compute Input-Gradient Saliency for the selected forecast horizon step
    step_idx = int(np.clip(target_horizon_step, 0, pred_out.shape[1] - 1))
    model.zero_grad()
    pred_out[0, step_idx].backward()
    grad_abs = np.abs(x_t.grad.detach().cpu().numpy()[0] * X_window)  # (T, F)

    feature_importance = np.mean(grad_abs, axis=0)
    feature_importance = feature_importance / max(float(np.sum(feature_importance)), 1e-8)

    if captured_attn:
        raw_w = np.asarray(captured_attn[-1], dtype=np.float32)
        if raw_w.ndim > 1:
            raw_w = np.mean(np.abs(raw_w), axis=-1)
        raw_w = np.maximum(raw_w, 0.0)
        if np.sum(raw_w) > 1e-8:
            attn_weights = raw_w / np.sum(raw_w)
            source_method = "Attention Layer Weights"
        else:
            attn_weights = np.sum(grad_abs, axis=1)
            attn_weights /= max(float(np.sum(attn_weights)), 1e-8)
            source_method = "Gradient × Input Temporal Saliency"
    else:
        attn_weights = np.sum(grad_abs, axis=1)
        attn_weights /= max(float(np.sum(attn_weights)), 1e-8)
        source_method = "Gradient × Input Temporal Saliency"

    return {
        "temporal_weights": attn_weights,
        "feature_importance": feature_importance,
        "saliency_matrix": grad_abs,  # (T, F)
        "source_method": source_method,
    }


def compute_shap_or_perturbation_attribution(
    registry: dict,
    X_window: np.ndarray,
    station_id: str,
    target_horizon_step: int = 0,
) -> Dict[str, object]:
    """
    Compute local feature attributions (SHAP values if shap + LightGBM are available,
    or exact occlusion/perturbation attribution in kWh) for the current prediction.
    """
    num_features = X_window.shape[-1]
    feat_names = get_feature_names(num_features)
    step_idx = int(np.clip(target_horizon_step, 0, FORECAST_HORIZON - 1))

    # Try TreeSHAP on LightGBM_MultiStep if installed
    if HAS_SHAP and "LightGBM_MultiStep" in registry:
        try:
            lgb_entry = registry["LightGBM_MultiStep"]
            st_idx = np.array([lgb_entry["station_to_idx"].get(str(station_id), 0)], dtype=np.int64)
            x_tab = _extract_tabular_summary(X_window[None, ...], st_idx)
            reg_h = lgb_entry["models"][step_idx]

            explainer = shap.TreeExplainer(reg_h)
            shap_vals = explainer.shap_values(x_tab)[0]
            base_val = float(np.atleast_1d(explainer.expected_value)[0])

            # Group summary blocks (last_step, lag_24, mean_24, std_24) back to physical features
            f_len = num_features
            grouped_shap = np.zeros(f_len, dtype=np.float32)
            for blk in range(4):
                start_c = blk * f_len
                end_c = start_c + f_len
                if end_c <= len(shap_vals):
                    grouped_shap += shap_vals[start_c:end_c]

            return {
                "method": "TreeSHAP (LightGBM Horizon Regressor)",
                "feature_names": feat_names,
                "attributions": grouped_shap,
                "base_value": round(base_val, 4),
            }
        except Exception:
            pass

    # Fallback: Exact Feature Occlusion / Sensitivity Attribution on Hybrid Model (in kWh)
    y_base_pred = predict("Hybrid_CNN_GRU_Attn_StaticEmb", X_window, station_ids=station_id, registry=registry)
    target_pred_kwh = float(y_base_pred[step_idx])

    attributions = np.zeros(num_features, dtype=np.float32)
    for f_idx in range(num_features):
        X_occluded = X_window.copy()
        # Neutralize feature channel to zero (mean in standardized space)
        X_occluded[:, f_idx] = 0.0
        y_occ_pred = predict("Hybrid_CNN_GRU_Attn_StaticEmb", X_occluded, station_ids=station_id, registry=registry)
        # Positive attribution means the feature pushed the forecast UP
        attributions[f_idx] = target_pred_kwh - float(y_occ_pred[step_idx])

    return {
        "method": "Exact Feature Perturbation Attribution (Hybrid Model kWh)",
        "feature_names": feat_names,
        "attributions": attributions,
        "base_value": round(float(np.mean(y_base_pred)), 4),
    }