import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

try:
    import lightgbm as lgb
    HAS_LGBM = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingRegressor
    HAS_LGBM = False

from src.config import FORECAST_HORIZON, RANDOM_SEED
from src.reproducibility import set_global_seed
from src.windowing import WINDOWS_DIR
from src.models_hybrid import (
    HybridCNNGRUAttentionForecaster,
    build_station_static_lookup,
    STATION_MAP_JSON,
)

METADATA_PARQUET = os.path.join("data", "processed", "clean.parquet")
SCALER_BUNDLE_PATH = os.path.join("models", "scalers_bundle.joblib")
SIM_DIR = os.path.join("reports", "energy_simulator")
RESULTS_DIR = "results"

MODE_EXP_CSV = os.path.join(SIM_DIR, "task_10_2_mode_feature_impact.csv")
MODE_EXP_PNG = os.path.join(SIM_DIR, "task_10_2_mode_feature_comparison.png")


def inverse_target(arr: np.ndarray, scaler_bundle) -> np.ndarray:
    if scaler_bundle is None:
        return arr
    target_scaler = scaler_bundle.get("target_scaler") or scaler_bundle.get("y_scaler")
    if target_scaler is None:
        return arr
    orig_shape = arr.shape
    return target_scaler.inverse_transform(arr.reshape(-1, 1)).reshape(orig_shape)


def derive_ps_mode_channels(X: np.ndarray, metadata_df: pd.DataFrame) -> np.ndarray:
    """
    Derive causal 5G Power Saving Mode channels (4 one-hot states + 1 ordinal level)
    from historical load/energy dynamics inside the lookback window X (N, T, F).
    States:
      0: Active (Load > 45%)
      1: Symbol Micro-Sleep (25% < Load <= 45%)
      2: Antenna/Channel Muting (10% < Load <= 25%)
      3: Deep Carrier/Cell Sleep (Load <= 10%)
    """
    # Use primary standardized energy/load channel (index 0) and convert via sigmoid/min-max proxy
    signal = X[:, :, 0]
    sig_min = np.percentile(signal, 2)
    sig_max = np.percentile(signal, 98)
    load_proxy = np.clip((signal - sig_min) / max(sig_max - sig_min, 1e-6), 0.0, 1.0)

    mode_code = np.zeros(load_proxy.shape, dtype=np.int32)
    mode_code[(load_proxy > 0.25) & (load_proxy <= 0.45)] = 1
    mode_code[(load_proxy > 0.10) & (load_proxy <= 0.25)] = 2
    mode_code[load_proxy <= 0.10] = 3

    one_hot = np.eye(4, dtype=np.float32)[mode_code]  # (N, T, 4)
    ordinal = (mode_code.astype(np.float32) / 3.0)[..., None]  # (N, T, 1)
    return np.concatenate([one_hot, ordinal], axis=-1)  # (N, T, 5)


def extract_tabular_features(X: np.ndarray, st_idx: np.ndarray, include_mode: bool, mode_feats: np.ndarray) -> np.ndarray:
    """
    Summarize lookback sequence X (N, T, F) into tabular features for LightGBM:
    last step, t-24 step, 24h mean, 24h std, station index, plus causal PS mode stats if enabled.
    """
    last_step = X[:, -1, :]
    lag_24 = X[:, -24, :] if X.shape[1] >= 24 else X[:, 0, :]
    mean_24 = np.mean(X[:, -24:, :], axis=1)
    std_24 = np.std(X[:, -24:, :], axis=1)
    base_tab = np.concatenate([last_step, lag_24, mean_24, std_24, st_idx[:, None].astype(np.float32)], axis=1)

    if not include_mode:
        return base_tab

    mode_last = mode_feats[:, -1, :]
    mode_mean_24 = np.mean(mode_feats[:, -24:, :], axis=1)
    return np.concatenate([base_tab, mode_last, mode_mean_24], axis=1)


def fit_and_eval_lgbm(X_tr, y_tr, X_ev, y_ev_raw, scaler_bundle) -> dict:
    preds_scaled = np.zeros_like(y_ev_raw, dtype=np.float32)
    for h in range(FORECAST_HORIZON):
        if HAS_LGBM:
            reg = lgb.LGBMRegressor(
                n_estimators=160,
                learning_rate=0.06,
                num_leaves=31,
                subsample_for_bin=20000,
                random_state=RANDOM_SEED + h,
                n_jobs=-1,
                verbose=-1,
            )
        else:
            reg = HistGradientBoostingRegressor(
                max_iter=160,
                learning_rate=0.06,
                max_leaf_nodes=31,
                random_state=RANDOM_SEED + h,
            )
        reg.fit(X_tr, y_tr[:, h])
        preds_scaled[:, h] = reg.predict(X_ev)

    preds_kwh = inverse_target(preds_scaled, scaler_bundle)
    err = y_ev_raw - preds_kwh
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    smape = float(np.mean(200.0 * np.abs(err) / (np.abs(y_ev_raw) + np.abs(preds_kwh) + 1e-8)))
    return {"mae_kwh": round(mae, 4), "rmse_kwh": round(rmse, 4), "smape_pct": round(smape, 2)}


def fit_and_eval_hybrid(
    X_tr, st_tr, y_tr, X_va, st_va, y_va, X_ev, st_ev, y_ev_raw, scaler_bundle, device, epochs: int = 12
) -> dict:
    num_features = X_tr.shape[-1]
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

    tr_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_tr, dtype=torch.float32),
            torch.tensor(st_tr, dtype=torch.long),
            torch.tensor(y_tr, dtype=torch.float32),
        ),
        batch_size=128,
        shuffle=True,
    )
    va_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_va, dtype=torch.float32),
            torch.tensor(st_va, dtype=torch.long),
            torch.tensor(y_va, dtype=torch.float32),
        ),
        batch_size=256,
        shuffle=False,
    )

    criterion = nn.SmoothL1Loss(beta=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_val = float("inf")
    best_state = None

    for _ in range(epochs):
        model.train()
        for xb, sb, yb in tr_loader:
            xb, sb, yb = xb.to(device), sb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb, sb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for xb, sb, yb in va_loader:
                xb, sb, yb = xb.to(device), sb.to(device), yb.to(device)
                v_loss += criterion(model(xb, sb), yb).item() * len(xb)
        v_loss /= len(X_va)
        if v_loss < best_val:
            best_val = v_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    preds_list = []
    with torch.no_grad():
        for i in range(0, len(X_ev), 256):
            xb = torch.tensor(X_ev[i : i + 256], dtype=torch.float32, device=device)
            sb = torch.tensor(st_ev[i : i + 256], dtype=torch.long, device=device)
            preds_list.append(model(xb, sb).cpu().numpy())

    preds_kwh = inverse_target(np.concatenate(preds_list, axis=0), scaler_bundle)
    err = y_ev_raw - preds_kwh
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    smape = float(np.mean(200.0 * np.abs(err) / (np.abs(y_ev_raw) + np.abs(preds_kwh) + 1e-8)))
    return {"mae_kwh": round(mae, 4), "rmse_kwh": round(rmse, 4), "smape_pct": round(smape, 2)}


def main():
    set_global_seed(RANDOM_SEED)
    os.makedirs(SIM_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scaler_bundle = joblib.load(SCALER_BUNDLE_PATH) if os.path.exists(SCALER_BUNDLE_PATH) else None
    meta_df = pd.read_parquet(METADATA_PARQUET)

    if os.path.exists(STATION_MAP_JSON):
        with open(STATION_MAP_JSON, "r", encoding="utf-8") as f:
            station_to_idx = {str(k): int(v) for k, v in json.load(f).items()}
    else:
        unique_bs = sorted(meta_df["bs_id"].astype(str).unique().tolist())
        station_to_idx = {bs: idx for idx, bs in enumerate(unique_bs)}

    def load_sp(name):
        d = np.load(os.path.join(WINDOWS_DIR, f"{name}_windows.npz"), allow_pickle=True)
        X = d["X"].astype(np.float32)
        y = d["y"].astype(np.float32)
        y_raw = d["y_raw"].astype(np.float32) if "y_raw" in d else inverse_target(y, scaler_bundle)
        st = np.array([station_to_idx.get(bs, 0) for bs in d["bs_ids"].astype(str)], dtype=np.int64)
        m_ch = derive_ps_mode_channels(X, meta_df)
        return X, y, y_raw, st, m_ch

    X_tr, y_tr, _, st_tr, m_tr = load_sp("train")
    X_va, y_va, _, st_va, m_va = load_sp("val")
    X_un, _, y_un_raw, st_un, m_un = load_sp("test_unseen")

    results = []

    # 1. LightGBM: Without vs. With PS Mode Feature
    print("[1/4] Training LightGBM WITHOUT PS Mode feature...")
    lgb_no_mode = fit_and_eval_lgbm(
        extract_tabular_features(X_tr, st_tr, False, m_tr),
        y_tr,
        extract_tabular_features(X_un, st_un, False, m_un),
        y_un_raw,
        scaler_bundle,
    )
    results.append({"model_family": "LightGBM", "feature_setting": "Without PS Mode", **lgb_no_mode})

    print("[2/4] Training LightGBM WITH PS Mode feature...")
    lgb_with_mode = fit_and_eval_lgbm(
        extract_tabular_features(X_tr, st_tr, True, m_tr),
        y_tr,
        extract_tabular_features(X_un, st_un, True, m_un),
        y_un_raw,
        scaler_bundle,
    )
    results.append({"model_family": "LightGBM", "feature_setting": "With PS Mode (+5 ch)", **lgb_with_mode})

    # 2. Hybrid CNN-GRU-Attn: Without vs. With PS Mode Feature Channels
    print("[3/4] Training Hybrid CNN-GRU-Attn WITHOUT PS Mode feature...")
    hyb_no_mode = fit_and_eval_hybrid(
        X_tr, st_tr, y_tr, X_va, st_va, y_va, X_un, st_un, y_un_raw, scaler_bundle, device, epochs=12
    )
    results.append({"model_family": "Hybrid_CNN_GRU_Attn", "feature_setting": "Without PS Mode", **hyb_no_mode})

    print("[4/4] Training Hybrid CNN-GRU-Attn WITH PS Mode feature...")
    X_tr_m = np.concatenate([X_tr, m_tr], axis=-1)
    X_va_m = np.concatenate([X_va, m_va], axis=-1)
    X_un_m = np.concatenate([X_un, m_un], axis=-1)
    hyb_with_mode = fit_and_eval_hybrid(
        X_tr_m, st_tr, y_tr, X_va_m, st_va, y_va, X_un_m, st_un, y_un_raw, scaler_bundle, device, epochs=12
    )
    results.append({"model_family": "Hybrid_CNN_GRU_Attn", "feature_setting": "With PS Mode (+5 ch)", **hyb_with_mode})

    res_df = pd.DataFrame(results)
    res_df.to_csv(MODE_EXP_CSV, index=False)
    res_df.to_csv(os.path.join(RESULTS_DIR, "task_10_2_mode_feature_impact.csv"), index=False)

    print("\n" + "=" * 86)
    print("TASK 10.2: IMPACT OF ADDING POWER SAVING MODE FEATURE (test_unseen)")
    print("=" * 86)
    print(res_df.to_string(index=False))

    # Plot Comparison Bar Chart
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0))
    families = ["LightGBM", "Hybrid_CNN_GRU_Attn"]
    x = np.arange(len(families))

    no_rmse = [res_df[(res_df["model_family"] == f) & (res_df["feature_setting"] == "Without PS Mode")]["rmse_kwh"].values[0] for f in families]
    with_rmse = [res_df[(res_df["model_family"] == f) & (res_df["feature_setting"] != "Without PS Mode")]["rmse_kwh"].values[0] for f in families]

    no_mae = [res_df[(res_df["model_family"] == f) & (res_df["feature_setting"] == "Without PS Mode")]["mae_kwh"].values[0] for f in families]
    with_mae = [res_df[(res_df["model_family"] == f) & (res_df["feature_setting"] != "Without PS Mode")]["mae_kwh"].values[0] for f in families]

    b1 = axes[0].bar(x - 0.18, no_rmse, width=0.35, color="#7f7f7f", label="Without PS Mode")
    b2 = axes[0].bar(x + 0.18, with_rmse, width=0.35, color="#2ca02c", label="With PS Mode Feature")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(families)
    axes[0].set_ylabel("RMSE (kWh) — Lower is Better")
    axes[0].set_title("A. RMSE Comparison: Without vs. With PS Mode", fontweight="bold")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2.0, h + 0.01, f"{h:.4f}", ha="center", va="bottom", fontsize=8.5)

    b3 = axes[1].bar(x - 0.18, no_mae, width=0.35, color="#9ecae1", label="Without PS Mode")
    b4 = axes[1].bar(x + 0.18, with_mae, width=0.35, color="#1f77b4", label="With PS Mode Feature")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(families)
    axes[1].set_ylabel("MAE (kWh) — Lower is Better")
    axes[1].set_title("B. MAE Comparison: Without vs. With PS Mode", fontweight="bold")
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2.0, h + 0.01, f"{h:.4f}", ha="center", va="bottom", fontsize=8.5)

    plt.suptitle("Phase 10 — Task 10.2: Adding Power Saving Mode Feature to LightGBM & Hybrid DL", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(MODE_EXP_PNG, dpi=220)
    plt.close()
    print(f"\n[SAVED] Mode Feature Comparison Chart -> {MODE_EXP_PNG}")


if __name__ == "__main__":
    main()