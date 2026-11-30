import os
import copy
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from src.config import FORECAST_HORIZON, RANDOM_SEED
from src.reproducibility import set_global_seed
from src.windowing import WINDOWS_DIR
from src.models_hybrid import (
    HybridCNNGRUAttentionForecaster,
    build_station_static_lookup,
    STATION_MAP_JSON,
)

REPORT_DIR = os.path.join("reports", "final_benchmark")
METADATA_PARQUET = os.path.join("data", "processed", "clean.parquet")
SCALER_BUNDLE_PATH = os.path.join("models", "scalers_bundle.joblib")

RETRAIN_CSV = os.path.join(REPORT_DIR, "retraining_experiment_metrics.csv")
RETRAIN_PNG = os.path.join(REPORT_DIR, "retraining_before_after.png")


def inverse_target(arr: np.ndarray, scaler_bundle) -> np.ndarray:
    if scaler_bundle is None:
        return arr
    target_scaler = scaler_bundle.get("target_scaler") or scaler_bundle.get("y_scaler")
    if target_scaler is None:
        return arr
    orig_shape = arr.shape
    return target_scaler.inverse_transform(arr.reshape(-1, 1)).reshape(orig_shape)


def load_all_available_windows(station_to_idx: dict, scaler_bundle):
    xs, ys, y_raws, st_idxs, times = [], [], [], [], []
    for split in ["train", "val", "test_seen", "test_unseen"]:
        path = os.path.join(WINDOWS_DIR, f"{split}_windows.npz")
        if not os.path.exists(path):
            continue
        data = np.load(path, allow_pickle=True)
        X = data["X"].astype(np.float32)
        y = data["y"].astype(np.float32)
        y_raw = (
            data["y_raw"].astype(np.float32)
            if "y_raw" in data
            else inverse_target(y, scaler_bundle)
        )
        bs_ids = data["bs_ids"].astype(str)
        st_idx = np.array([station_to_idx.get(bs, 0) for bs in bs_ids], dtype=np.int64)
        t_arr = pd.to_datetime(data["forecast_start_times"].astype(str))

        xs.append(X)
        ys.append(y)
        y_raws.append(y_raw)
        st_idxs.append(st_idx)
        times.append(t_arr)

    X_all = np.concatenate(xs, axis=0)
    y_all = np.concatenate(ys, axis=0)
    y_raw_all = np.concatenate(y_raws, axis=0)
    st_all = np.concatenate(st_idxs, axis=0)
    t_all = pd.DatetimeIndex(np.concatenate([t.values for t in times]))
    return X_all, y_all, y_raw_all, st_all, t_all


def evaluate_subset(model, X, y_raw, st_idx, scaler_bundle, device) -> dict:
    model.eval()
    preds_list = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            xb = torch.tensor(X[i : i + 256], dtype=torch.float32, device=device)
            sb = torch.tensor(st_idx[i : i + 256], dtype=torch.long, device=device)
            preds_list.append(model(xb, sb).cpu().numpy())
    preds_kwh = inverse_target(np.concatenate(preds_list, axis=0), scaler_bundle)
    err = y_raw - preds_kwh
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    smape = float(
        np.mean(200.0 * np.abs(err) / (np.abs(y_raw) + np.abs(preds_kwh) + 1e-8))
    )
    return {
        "mae_kwh": round(mae, 4),
        "rmse_kwh": round(rmse, 4),
        "smape_pct": round(smape, 2),
        "preds_kwh": preds_kwh,
    }


def train_epochs(model, loader, optimizer, criterion, device, epochs: int, label: str):
    model.train()
    for ep in range(1, epochs + 1):
        total_loss = 0.0
        n_samples = 0
        for xb, sb, yb in loader:
            xb, sb, yb = xb.to(device), sb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb, sb)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * len(xb)
            n_samples += len(xb)
        print(f"[{label}] Epoch {ep:02d}/{epochs:02d} | SmoothL1 Loss: {total_loss / max(1, n_samples):.5f}")


def main():
    set_global_seed(RANDOM_SEED)
    os.makedirs(REPORT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Temporal Retraining Experiment on device: {device}")

    scaler_bundle = joblib.load(SCALER_BUNDLE_PATH) if os.path.exists(SCALER_BUNDLE_PATH) else None

    if os.path.exists(STATION_MAP_JSON):
        with open(STATION_MAP_JSON, "r", encoding="utf-8") as f:
            station_to_idx = {str(k): int(v) for k, v in json.load(f).items()}
    else:
        meta_all = pd.read_parquet(METADATA_PARQUET)
        unique_bs = sorted(meta_all["bs_id"].astype(str).unique().tolist())
        station_to_idx = {bs: idx for idx, bs in enumerate(unique_bs)}

    X_all, y_all, y_raw_all, st_all, t_all = load_all_available_windows(station_to_idx, scaler_bundle)
    t_min = t_all.min()

    # Partition timeline into Weeks 1-4 (0-28d), Week 5 (28-35d), and Week 6 (35-42d)
    w1_4_end = t_min + pd.Timedelta(days=28)
    w5_end = t_min + pd.Timedelta(days=35)

    mask_w1_4 = t_all < w1_4_end
    mask_w5 = (t_all >= w1_4_end) & (t_all < w5_end)
    mask_w6 = t_all >= w5_end

    print(
        f"Timeline Windows -> Weeks 1-4: {mask_w1_4.sum()} | "
        f"Week 5: {mask_w5.sum()} | Week 6: {mask_w6.sum()}"
    )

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
    ).to(device)

    criterion = nn.SmoothL1Loss(beta=0.5)

    # Step 1: Initial training on Weeks 1-4
    train_ds = TensorDataset(
        torch.tensor(X_all[mask_w1_4], dtype=torch.float32),
        torch.tensor(st_all[mask_w1_4], dtype=torch.long),
        torch.tensor(y_all[mask_w1_4], dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    optimizer_init = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    train_epochs(model, train_loader, optimizer_init, criterion, device, epochs=12, label="Train Weeks 1-4")

    # Keep frozen copy of pre-update model for fair comparison
    model_before = copy.deepcopy(model)

    # Step 2: Evaluate static model on Week 5 and Week 6 (Before Update)
    res_w5_before = evaluate_subset(
        model_before, X_all[mask_w5], y_raw_all[mask_w5], st_all[mask_w5], scaler_bundle, device
    )
    res_w6_before = evaluate_subset(
        model_before, X_all[mask_w6], y_raw_all[mask_w6], st_all[mask_w6], scaler_bundle, device
    )

    # Step 3: Fine-tune on Week 5 with 20% experience replay from Weeks 1-4
    w1_4_indices = np.where(mask_w1_4)[0]
    replay_size = min(len(w1_4_indices), max(1, int(0.25 * mask_w5.sum())))
    replay_idx = np.random.choice(w1_4_indices, size=replay_size, replace=False)

    X_ft = np.concatenate([X_all[mask_w5], X_all[replay_idx]], axis=0)
    st_ft = np.concatenate([st_all[mask_w5], st_all[replay_idx]], axis=0)
    y_ft = np.concatenate([y_all[mask_w5], y_all[replay_idx]], axis=0)

    ft_ds = TensorDataset(
        torch.tensor(X_ft, dtype=torch.float32),
        torch.tensor(st_ft, dtype=torch.long),
        torch.tensor(y_ft, dtype=torch.float32),
    )
    ft_loader = DataLoader(ft_ds, batch_size=128, shuffle=True)
    optimizer_ft = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    train_epochs(model, ft_loader, optimizer_ft, criterion, device, epochs=8, label="Fine-Tune Week 5")

    # Step 4: Evaluate updated model on Week 6 (After Fine-Tuning)
    res_w6_after = evaluate_subset(
        model, X_all[mask_w6], y_raw_all[mask_w6], st_all[mask_w6], scaler_bundle, device
    )

    summary_df = pd.DataFrame(
        [
            {
                "stage": "1. Eval Week 5 (Trained on Weeks 1-4)",
                "eval_period": "Week 5",
                "model_state": "Static (Weeks 1-4)",
                "num_windows": int(mask_w5.sum()),
                "mae_kwh": res_w5_before["mae_kwh"],
                "rmse_kwh": res_w5_before["rmse_kwh"],
                "smape_pct": res_w5_before["smape_pct"],
            },
            {
                "stage": "2. Eval Week 6 BEFORE Update (Drift)",
                "eval_period": "Week 6",
                "model_state": "Before Fine-Tuning",
                "num_windows": int(mask_w6.sum()),
                "mae_kwh": res_w6_before["mae_kwh"],
                "rmse_kwh": res_w6_before["rmse_kwh"],
                "smape_pct": res_w6_before["smape_pct"],
            },
            {
                "stage": "3. Eval Week 6 AFTER Fine-Tuning (W5)",
                "eval_period": "Week 6",
                "model_state": "After Fine-Tuning",
                "num_windows": int(mask_w6.sum()),
                "mae_kwh": res_w6_after["mae_kwh"],
                "rmse_kwh": res_w6_after["rmse_kwh"],
                "smape_pct": res_w6_after["smape_pct"],
            },
        ]
    )
    summary_df.to_csv(RETRAIN_CSV, index=False)
    print(f"\n[SAVED] Retraining Metrics CSV -> {RETRAIN_CSV}")
    print("\n" + "=" * 82)
    print("TEMPORAL RETRAINING & FINE-TUNING EXPERIMENT SUMMARY")
    print("=" * 82)
    print(summary_df.drop(columns=["stage"]).to_string(index=False))

    # Plot Before vs After Fine-Tuning Comparison
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    # Panel A: Error Metrics Bar Chart (Week 5 vs Week 6 Before vs Week 6 After)
    labels = ["Week 5\n(Static W1-4)", "Week 6\nBefore Fine-Tune", "Week 6\nAfter Fine-Tune"]
    maes = [res_w5_before["mae_kwh"], res_w6_before["mae_kwh"], res_w6_after["mae_kwh"]]
    rmses = [res_w5_before["rmse_kwh"], res_w6_before["rmse_kwh"], res_w6_after["rmse_kwh"]]

    x = np.arange(len(labels))
    b1 = axes[0].bar(x - 0.18, maes, width=0.35, label="MAE (kWh)", color="#1f77b4")
    b2 = axes[0].bar(x + 0.18, rmses, width=0.35, label="RMSE (kWh)", color="#ff7f0e")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Forecast Error (kWh) — Lower is Better")
    axes[0].set_title("A. Error Reduction on Week 6 After Fine-Tuning", fontweight="bold")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2.0, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)

    # Panel B: Sample 24-Hour Trajectory on Week 6 (Actual vs Before vs After)
    sample_idx = len(y_raw_all[mask_w6]) // 2
    steps = np.arange(1, FORECAST_HORIZON + 1)
    axes[1].plot(steps, y_raw_all[mask_w6][sample_idx], label="Actual Energy (Week 6)", color="#111111", linewidth=2.5)
    axes[1].plot(steps, res_w6_before["preds_kwh"][sample_idx], label="Before Fine-Tuning (W1-4)", color="#d62728", linestyle="--", linewidth=2)
    axes[1].plot(steps, res_w6_after["preds_kwh"][sample_idx], label="After Fine-Tuning (+W5)", color="#2ca02c", linestyle="-.", linewidth=2.2)
    axes[1].set_xlabel("Forecast Horizon Step (t+1 to t+24)")
    axes[1].set_ylabel("Energy Consumption (kWh)")
    axes[1].set_title("B. Week 6 Forecast Trajectory: Before vs. After Update", fontweight="bold")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.suptitle("Retraining on New Data (B + C): Rolling Fine-Tuning Evaluation", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RETRAIN_PNG, dpi=220)
    plt.close()
    print(f"[SAVED] Retraining Before/After Chart -> {RETRAIN_PNG}")


if __name__ == "__main__":
    main()