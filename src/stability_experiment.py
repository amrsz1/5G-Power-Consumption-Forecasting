import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from src.config import FORECAST_HORIZON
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

STABILITY_RUNS_CSV = os.path.join(REPORT_DIR, "stability_3seeds_runs.csv")
STABILITY_SUMMARY_CSV = os.path.join(REPORT_DIR, "stability_3seeds_summary.csv")
STABILITY_PNG = os.path.join(REPORT_DIR, "stability_seeds_comparison.png")

SEEDS = [42, 123, 2026]


def inverse_target(arr: np.ndarray, scaler_bundle) -> np.ndarray:
    if scaler_bundle is None:
        return arr
    target_scaler = scaler_bundle.get("target_scaler") or scaler_bundle.get("y_scaler")
    if target_scaler is None:
        return arr
    orig_shape = arr.shape
    return target_scaler.inverse_transform(arr.reshape(-1, 1)).reshape(orig_shape)


def load_split_tensors(split_name: str, station_to_idx: dict, scaler_bundle):
    path = os.path.join(WINDOWS_DIR, f"{split_name}_windows.npz")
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
    return X, y, y_raw, st_idx


def evaluate_model(model, X, y_raw, st_idx, scaler_bundle, device) -> dict:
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
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_raw - np.mean(y_raw)) ** 2))
    r2 = 1.0 - (ss_res / (ss_tot + 1e-8))
    return {
        "mae_kwh": mae,
        "rmse_kwh": rmse,
        "smape_pct": smape,
        "r2": r2,
    }


def train_single_seed(
    seed: int,
    train_data: tuple,
    val_data: tuple,
    num_features: int,
    device: torch.device,
    epochs: int = 18,
):
    set_global_seed(seed)
    X_tr, y_tr, _, st_tr = train_data
    X_va, y_va, _, st_va = val_data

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

    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_tr, dtype=torch.float32),
            torch.tensor(st_tr, dtype=torch.long),
            torch.tensor(y_tr, dtype=torch.float32),
        ),
        batch_size=128,
        shuffle=True,
    )
    val_loader = DataLoader(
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
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    best_val_loss = float("inf")
    best_weights = None

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for xb, sb, yb in train_loader:
            xb, sb, yb = xb.to(device), sb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb, sb)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tr_loss += loss.item() * len(xb)
        tr_loss /= len(X_tr)

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for xb, sb, yb in val_loader:
                xb, sb, yb = xb.to(device), sb.to(device), yb.to(device)
                va_loss += criterion(model(xb, sb), yb).item() * len(xb)
        va_loss /= len(X_va)
        scheduler.step(va_loss)

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if ep in (1, 6, 12, epochs):
            print(
                f"[Seed {seed}] Epoch {ep:02d}/{epochs:02d} | "
                f"Train Loss: {tr_loss:.5f} | Val Loss: {va_loss:.5f}"
            )

    if best_weights is not None:
        model.load_state_dict(best_weights)
    return model


def main():
    os.makedirs(REPORT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running 3-Seed Stability Experiment ({SEEDS}) on device: {device}")

    scaler_bundle = joblib.load(SCALER_BUNDLE_PATH) if os.path.exists(SCALER_BUNDLE_PATH) else None

    if os.path.exists(STATION_MAP_JSON):
        with open(STATION_MAP_JSON, "r", encoding="utf-8") as f:
            station_to_idx = {str(k): int(v) for k, v in json.load(f).items()}
    else:
        meta_all = pd.read_parquet(METADATA_PARQUET)
        unique_bs = sorted(meta_all["bs_id"].astype(str).unique().tolist())
        station_to_idx = {bs: idx for idx, bs in enumerate(unique_bs)}

    train_data = load_split_tensors("train", station_to_idx, scaler_bundle)
    val_data = load_split_tensors("val", station_to_idx, scaler_bundle)
    seen_data = load_split_tensors("test_seen", station_to_idx, scaler_bundle)
    unseen_data = load_split_tensors("test_unseen", station_to_idx, scaler_bundle)

    num_features = train_data[0].shape[-1]
    run_rows = []

    for seed in SEEDS:
        print("\n" + "-" * 65)
        print(f"Training Hybrid_CNN_GRU_Attn_StaticEmb with Seed = {seed}")
        print("-" * 65)
        model = train_single_seed(seed, train_data, val_data, num_features, device, epochs=18)

        for split_name, split_tuple in [("test_seen", seen_data), ("test_unseen", unseen_data)]:
            X_ev, _, y_raw_ev, st_ev = split_tuple
            metrics = evaluate_model(model, X_ev, y_raw_ev, st_ev, scaler_bundle, device)
            run_rows.append(
                {
                    "seed": seed,
                    "split": split_name,
                    "mae_kwh": round(metrics["mae_kwh"], 4),
                    "rmse_kwh": round(metrics["rmse_kwh"], 4),
                    "smape_pct": round(metrics["smape_pct"], 2),
                    "r2": round(metrics["r2"], 4),
                }
            )

    runs_df = pd.DataFrame(run_rows)
    runs_df.to_csv(STABILITY_RUNS_CSV, index=False)

    # Aggregate Mean +- Std across the 3 seeds
    summary_rows = []
    for split_name in ["test_seen", "test_unseen"]:
        sub = runs_df[runs_df["split"] == split_name]
        mae_m, mae_s = sub["mae_kwh"].mean(), sub["mae_kwh"].std(ddof=1)
        rmse_m, rmse_s = sub["rmse_kwh"].mean(), sub["rmse_kwh"].std(ddof=1)
        smape_m, smape_s = sub["smape_pct"].mean(), sub["smape_pct"].std(ddof=1)
        r2_m, r2_s = sub["r2"].mean(), sub["r2"].std(ddof=1)
        cv_rmse = (rmse_s / rmse_m) * 100.0

        summary_rows.append(
            {
                "split": split_name,
                "num_seeds": len(SEEDS),
                "MAE (Mean +- Std)": f"{mae_m:.4f} +- {mae_s:.4f}",
                "RMSE (Mean +- Std)": f"{rmse_m:.4f} +- {rmse_s:.4f}",
                "sMAPE % (Mean +- Std)": f"{smape_m:.2f}% +- {smape_s:.2f}%",
                "R2 (Mean +- Std)": f"{r2_m:.4f} +- {r2_s:.4f}",
                "RMSE_CV_pct": round(cv_rmse, 2),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(STABILITY_SUMMARY_CSV, index=False)

    print("\n" + "=" * 84)
    print("PER-SEED EVALUATION RESULTS (Hybrid_CNN_GRU_Attn_StaticEmb)")
    print("=" * 84)
    print(runs_df.to_string(index=False))

    print("\n" + "=" * 84)
    print("STABILITY SUMMARY: MEAN +- STD ACROSS 3 SEEDS (42, 123, 2026)")
    print("=" * 84)
    print(summary_df.to_string(index=False))

    # Build 2-panel Stability Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))

    # Panel A: Per-Seed RMSE across Seen and Unseen splits
    x_s = np.arange(len(SEEDS))
    seen_rmse = runs_df[runs_df["split"] == "test_seen"]["rmse_kwh"].values
    unseen_rmse = runs_df[runs_df["split"] == "test_unseen"]["rmse_kwh"].values

    b1 = axes[0].bar(x_s - 0.18, seen_rmse, width=0.35, label="test_seen (64 Known)", color="#1f77b4")
    b2 = axes[0].bar(x_s + 0.18, unseen_rmse, width=0.35, label="test_unseen (16 New)", color="#2ca02c")
    axes[0].set_xticks(x_s)
    axes[0].set_xticklabels([f"Seed {s}" for s in SEEDS])
    axes[0].set_ylabel("RMSE (kWh) — Lower is Better")
    axes[0].set_title("A. Run-to-Run Consistency Across Random Seeds", fontweight="bold")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2.0, h + 0.01, f"{h:.4f}", ha="center", va="bottom", fontsize=8.5)

    # Panel B: Mean +- Std Error Bars
    splits = ["test_seen", "test_unseen"]
    mae_means = [runs_df[runs_df["split"] == sp]["mae_kwh"].mean() for sp in splits]
    mae_stds = [runs_df[runs_df["split"] == sp]["mae_kwh"].std(ddof=1) for sp in splits]
    rmse_means = [runs_df[runs_df["split"] == sp]["rmse_kwh"].mean() for sp in splits]
    rmse_stds = [runs_df[runs_df["split"] == sp]["rmse_kwh"].std(ddof=1) for sp in splits]

    x_p = np.arange(len(splits))
    axes[1].bar(
        x_p - 0.18,
        mae_means,
        yerr=mae_stds,
        capsize=6,
        width=0.35,
        label="MAE (Mean +- Std)",
        color="#9467bd",
    )
    axes[1].bar(
        x_p + 0.18,
        rmse_means,
        yerr=rmse_stds,
        capsize=6,
        width=0.35,
        label="RMSE (Mean +- Std)",
        color="#ff7f0e",
    )
    axes[1].set_xticks(x_p)
    axes[1].set_xticklabels(["test_seen\n(Known Stations)", "test_unseen\n(Unseen Stations)"])
    axes[1].set_ylabel("Error (kWh) with +-1 Std Error Bars")
    axes[1].set_title("B. Aggregated Stability: Mean +- Standard Deviation", fontweight="bold")
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.suptitle("Deep Learning Stability & Reproducibility Test (3 Random Seeds)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(STABILITY_PNG, dpi=220)
    plt.close()
    print(f"\n[SAVED] Stability Chart -> {STABILITY_PNG}")


if __name__ == "__main__":
    main()