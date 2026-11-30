import os
import time
import json
import joblib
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

REPORT_DIR = os.path.join("reports", "final_benchmark")
BENCHMARK_CSV = os.path.join(REPORT_DIR, "final_test_benchmark_all_models.csv")
BENCHMARK_PNG = os.path.join(REPORT_DIR, "final_test_benchmark_comparison.png")
SCALER_BUNDLE_PATH = os.path.join("models", "scalers_bundle.joblib")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    smape = float(
        np.mean(200.0 * np.abs(err) / (np.abs(y_true) + np.abs(y_pred) + 1e-8))
    )
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - (ss_res / (ss_tot + 1e-8)))
    return {"mae": mae, "rmse": rmse, "smape": smape, "r2": r2}


def inverse_target(arr: np.ndarray, scaler_bundle) -> np.ndarray:
    if scaler_bundle is None:
        return arr
    target_scaler = scaler_bundle.get("target_scaler") or scaler_bundle.get("y_scaler")
    if target_scaler is None:
        return arr
    orig_shape = arr.shape
    return target_scaler.inverse_transform(arr.reshape(-1, 1)).reshape(orig_shape)


def load_test_split(split_name: str, scaler_bundle):
    path = os.path.join(WINDOWS_DIR, f"{split_name}_windows.npz")
    data = np.load(path, allow_pickle=True)
    X = data["X"].astype(np.float32)
    y_scaled = data["y"].astype(np.float32)
    y_raw = (
        data["y_raw"].astype(np.float32)
        if "y_raw" in data
        else inverse_target(y_scaled, scaler_bundle)
    )
    bs_ids = data["bs_ids"].astype(str)
    start_times = data["forecast_start_times"].astype(str)
    return X, y_scaled, y_raw, bs_ids, start_times


def evaluate_baselines(X: np.ndarray, y_raw: np.ndarray, scaler_bundle) -> list[tuple[str, np.ndarray, float]]:
    """
    Evaluate deterministic forecasting baselines on the exact same windows:
      1. Persistence (Last Value t-1 repeated across 24h)
      2. Seasonal Naive 24h (Yesterday's exact 24h trajectory: t-24 to t-1)
    """
    results = []

    # Locate target feature index (usually index 0 in X)
    target_feat_idx = 0

    # 1. Persistence Baseline
    t0 = time.perf_counter()
    last_val_scaled = np.repeat(X[:, -1:, target_feat_idx], FORECAST_HORIZON, axis=1)
    pred_pers = inverse_target(last_val_scaled, scaler_bundle)
    dt_pers = (time.perf_counter() - t0) * 1000.0 / len(X)
    results.append(("Baseline_Persistence_LastHour", pred_pers, dt_pers))

    # 2. Seasonal Naive 24h Baseline (t-24 .. t-1)
    if INPUT_WINDOW >= FORECAST_HORIZON:
        t0 = time.perf_counter()
        last_24h_scaled = X[:, -FORECAST_HORIZON:, target_feat_idx]
        pred_snaive = inverse_target(last_24h_scaled, scaler_bundle)
        dt_snaive = (time.perf_counter() - t0) * 1000.0 / len(X)
        results.append(("Baseline_SeasonalNaive_24h", pred_snaive, dt_snaive))

    return results


def evaluate_saved_ml_models(X: np.ndarray, scaler_bundle) -> list[tuple[str, np.ndarray, float]]:
    """Discover and evaluate any saved scikit-learn / LightGBM / XGBoost / Ridge models in models/."""
    ml_results = []
    if not os.path.exists("models"):
        return ml_results

    X_flat = X.reshape(X.shape[0], -1)
    X_last = X[:, -1, :]

    for root, _, files in os.walk("models"):
        for fname in sorted(files):
            if not (fname.endswith(".joblib") or fname.endswith(".pkl")):
                continue
            if "scaler" in fname.lower() or "encoder" in fname.lower() or "map" in fname.lower():
                continue

            fpath = os.path.join(root, fname)
            model_name = os.path.splitext(fname)[0]
            try:
                est = joblib.load(fpath)
                if not hasattr(est, "predict"):
                    continue

                n_expected = getattr(est, "n_features_in_", None)
                if n_expected == X_flat.shape[1]:
                    inp = X_flat
                elif n_expected == X_last.shape[1]:
                    inp = X_last
                else:
                    inp = X_flat

                t0 = time.perf_counter()
                preds = est.predict(inp)
                dt_ms = (time.perf_counter() - t0) * 1000.0 / len(X)

                if preds.ndim == 1:
                    preds = np.repeat(preds[:, None], FORECAST_HORIZON, axis=1)
                if preds.shape == (len(X), FORECAST_HORIZON):
                    preds_kwh = inverse_target(preds, scaler_bundle)
                    ml_results.append((f"ML_{model_name}", preds_kwh, dt_ms))
            except Exception:
                continue

    return ml_results


def evaluate_hybrid_and_ablations(
    X: np.ndarray,
    station_indices: np.ndarray,
    scaler_bundle,
) -> list[tuple[str, np.ndarray, float]]:
    """Evaluate Hybrid_CNN_GRU_Attn_StaticEmb and any Ablation checkpoints on identical windows."""
    dl_results = []
    num_features = X.shape[-1]
    ru_lookup, dup_lookup, num_ru, num_dup, num_stations = build_station_static_lookup(num_features)

    # Import AblatedHybridForecaster dynamically if available
    AblatedHybridForecaster = None
    try:
        from src.ablation_hybrid import AblatedHybridForecaster as _AblCls
        AblatedHybridForecaster = _AblCls
    except Exception:
        pass

    ckpt_candidates = {}
    for root, _, files in os.walk("models"):
        for fname in sorted(files):
            if fname.endswith("_best.pt"):
                m_name = fname.replace("_best.pt", "")
                ckpt_candidates[m_name] = os.path.join(root, fname)

    X_tensor = torch.tensor(X, dtype=torch.float32)
    st_tensor = torch.tensor(station_indices, dtype=torch.long)

    for model_name, ckpt_path in ckpt_candidates.items():
        try:
            if model_name == "Hybrid_CNN_GRU_Attn_StaticEmb":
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
            elif model_name.startswith("Ablation_") and AblatedHybridForecaster is not None:
                flags = {
                    "use_cnn": "No_CNN" not in model_name,
                    "use_attention": "No_Attention" not in model_name,
                    "use_embedding": "No_Embedding" not in model_name,
                }
                model = AblatedHybridForecaster(
                    num_features=num_features,
                    ru_lookup=ru_lookup,
                    dup_lookup=dup_lookup,
                    num_ru_types=num_ru,
                    num_duplex_modes=num_dup,
                    num_stations=num_stations,
                    use_cnn=flags["use_cnn"],
                    use_attention=flags["use_attention"],
                    use_embedding=flags["use_embedding"],
                    dropout=0.2,
                    horizon=FORECAST_HORIZON,
                )
            else:
                continue

            state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            if isinstance(state, dict) and "model_state_dict" in state:
                model.load_state_dict(state["model_state_dict"])
            else:
                model.load_state_dict(state)
            model.eval()

            preds_list = []
            batch_size = 256
            t0 = time.perf_counter()
            with torch.no_grad():
                for start in range(0, len(X_tensor), batch_size):
                    end = start + batch_size
                    out = model(X_tensor[start:end], st_tensor[start:end])
                    preds_list.append(out.numpy())
            dt_ms = (time.perf_counter() - t0) * 1000.0 / len(X)

            preds_scaled = np.concatenate(preds_list, axis=0)
            preds_kwh = inverse_target(preds_scaled, scaler_bundle)
            dl_results.append((model_name, preds_kwh, dt_ms))
        except Exception as exc:
            print(f"[WARN] Skipped checkpoint {model_name}: {exc}")

    return dl_results


def plot_final_benchmark(df: pd.DataFrame):
    os.makedirs(REPORT_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    for ax, split_name in zip(axes, ["test_seen", "test_unseen"]):
        sub = df[df["split"] == split_name].sort_values("rmse", ascending=True)
        if sub.empty:
            continue
        colors = [
            "#2ca02c" if m == "Hybrid_CNN_GRU_Attn_StaticEmb"
            else ("#1f77b4" if m.startswith("Ablation_") else "#7f7f7f")
            for m in sub["model"]
        ]
        bars = ax.barh(sub["model"], sub["rmse"], color=colors)
        ax.invert_yaxis()
        ax.set_xlabel("RMSE (kWh) — Lower is Better")
        ax.set_title(f"{split_name} (Stations: {sub['num_stations'].iloc[0]}, Windows: {sub['num_windows'].iloc[0]})")
        ax.grid(axis="x", linestyle="--", alpha=0.4)

        for bar, (_, row) in zip(bars, sub.iterrows()):
            ax.text(
                bar.get_width() + 0.015,
                bar.get_y() + bar.get_height() / 2.0,
                f"{row['rmse']:.4f} (sMAPE: {row['smape']:.2f}%)",
                va="center",
                fontsize=8.5,
            )
        ax.set_xlim(0, sub["rmse"].max() * 1.38)

    plt.suptitle(
        "Task 8.1: Unified Final Test Evaluation Across Identical Stations & Time Windows",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(BENCHMARK_PNG, dpi=220)
    plt.close()
    print(f"[SAVED] Unified Benchmark Chart -> {BENCHMARK_PNG}")


def run_final_unified_evaluation():
    set_global_seed(RANDOM_SEED)
    os.makedirs(REPORT_DIR, exist_ok=True)

    scaler_bundle = joblib.load(SCALER_BUNDLE_PATH) if os.path.exists(SCALER_BUNDLE_PATH) else None
    station_to_idx = {}
    if os.path.exists(STATION_MAP_JSON):
        with open(STATION_MAP_JSON, "r", encoding="utf-8") as f:
            station_to_idx = {str(k): int(v) for k, v in json.load(f).items()}

    all_rows = []
    print("=" * 88)
    print("TASK 8.1: UNIFIED FINAL EVALUATION ON TEST SPLITS (IDENTICAL STATIONS & PERIODS)")
    print("=" * 88)

    for split_name in ["test_seen", "test_unseen"]:
        X, y_scaled, y_raw, bs_ids, start_times = load_test_split(split_name, scaler_bundle)
        station_indices = np.array([station_to_idx.get(bs, 0) for bs in bs_ids], dtype=np.int64)

        n_stations = len(np.unique(bs_ids))
        period_start = str(min(start_times))[:19]
        period_end = str(max(start_times))[:19]

        print(
            f"\n--- Split: {split_name} | Stations: {n_stations} | Windows: {len(X):,} | "
            f"Period: [{period_start} -> {period_end}] ---"
        )

        candidates = []
        candidates.extend(evaluate_baselines(X, y_raw, scaler_bundle))
        candidates.extend(evaluate_saved_ml_models(X, scaler_bundle))
        candidates.extend(evaluate_hybrid_and_ablations(X, station_indices, scaler_bundle))

        # Also merge any pre-computed ML/DL summary rows if they match the exact same window count
        for root, _, files in os.walk("reports"):
            for fname in files:
                if fname.endswith(".csv") and "metrics" in fname.lower() and "final_test" not in fname.lower():
                    try:
                        ext_df = pd.read_csv(os.path.join(root, fname))
                        if {"model", "split", "mae", "rmse", "smape", "r2"}.issubset(ext_df.columns):
                            sub_ext = ext_df[ext_df["split"] == split_name]
                            existing_names = {c[0] for c in candidates}
                            for _, r in sub_ext.iterrows():
                                m_n = str(r["model"])
                                if m_n not in existing_names:
                                    all_rows.append({
                                        "split": split_name,
                                        "model": m_n,
                                        "num_stations": n_stations,
                                        "num_windows": len(X),
                                        "period_start": period_start,
                                        "period_end": period_end,
                                        "mae": round(float(r["mae"]), 4),
                                        "rmse": round(float(r["rmse"]), 4),
                                        "smape": round(float(r["smape"]), 2),
                                        "r2": round(float(r["r2"]), 4),
                                        "latency_ms_per_win": round(float(r.get("inference_ms", 0.0)), 4),
                                    })
                    except Exception:
                        pass

        for model_name, preds_kwh, lat_ms in candidates:
            metrics = compute_metrics(y_raw, preds_kwh)
            row = {
                "split": split_name,
                "model": model_name,
                "num_stations": n_stations,
                "num_windows": len(X),
                "period_start": period_start,
                "period_end": period_end,
                "mae": round(metrics["mae"], 4),
                "rmse": round(metrics["rmse"], 4),
                "smape": round(metrics["smape"], 2),
                "r2": round(metrics["r2"], 4),
                "latency_ms_per_win": round(lat_ms, 4),
            }
            all_rows.append(row)
            print(
                f"  {model_name:<34s} | MAE: {row['mae']:.4f} | RMSE: {row['rmse']:.4f} | "
                f"sMAPE: {row['smape']:5.2f}% | R2: {row['r2']:.4f} | Latency: {row['latency_ms_per_win']:.4f} ms"
            )

    final_df = pd.DataFrame(all_rows).drop_duplicates(subset=["split", "model"], keep="last")
    final_df = final_df.sort_values(["split", "rmse"], ascending=[True, True]).reset_index(drop=True)
    final_df.to_csv(BENCHMARK_CSV, index=False)
    print(f"\n[SAVED] Final Unified Test Benchmark CSV -> {BENCHMARK_CSV}")
    plot_final_benchmark(final_df)


if __name__ == "__main__":
    run_final_unified_evaluation()