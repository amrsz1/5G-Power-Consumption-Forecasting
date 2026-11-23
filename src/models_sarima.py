# src/models_sarima.py — Statistical Baseline: ADF -> (d, D) -> auto_arima(m=24) -> 24h Rolling Origin Forecast
import os
import json
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.statespace.sarimax import SARIMAX

try:
    import pmdarima as pm
    from pmdarima.arima.utils import ndiffs, nsdiffs
except ImportError as exc:
    raise ImportError("pmdarima is required for auto_arima. Install via: pip install pmdarima") from exc

from src.config import ENTITY_COL, TIME_COL, TARGET_COL, FORECAST_HORIZON
from src.metrics import evaluate, log_model_results
from src.timing import Timer

warnings.filterwarnings("ignore")

READY_DIR = os.path.join("data", "processed", "ready")
SAMPLE_STATIONS_JSON = os.path.join("reports", "arima_prophet_sample_stations.json")
RESULTS_DIR = os.path.join("reports", "sarima")

SEASONAL_PERIOD = 24       # Daily seasonality (24 hours)
MAX_TRAIN_HISTORY = 24 * 21  # Cap training window to last 21 days (504h) per station for fast O(N) fitting
ROLLING_STRIDE = 24        # Step forward 24h per rolling-origin evaluation window


def determine_differencing_orders(series: pd.Series, m: int = SEASONAL_PERIOD) -> dict:
    """
    Step 1: Runs ADF stationarity test and determines non-seasonal (d) and seasonal (D)
    differencing orders before fitting SARIMA.
    """
    clean_s = series.dropna().astype(float)
    adf_stat, p_val, _, _, _, _ = adfuller(clean_s, autolag="AIC")

    # Determine d via ADF / KPSS check (capped at 1 to avoid over-differencing)
    d_order = 1 if p_val >= 0.05 else 0
    try:
        d_order = max(d_order, min(1, int(ndiffs(clean_s, test="adf", max_d=1))))
    except Exception:
        pass

    # Determine seasonal D (m=24) via OCSB/CH seasonal differencing test
    D_order = 0
    if len(clean_s) >= 2 * m:
        try:
            D_order = min(1, int(nsdiffs(clean_s, m=m, test="ocsb", max_D=1)))
        except Exception:
            D_order = 0

    return {
        "adf_stat": round(float(adf_stat), 4),
        "adf_pvalue": round(float(p_val), 5),
        "is_stationary_raw": bool(p_val < 0.05),
        "d": d_order,
        "D": D_order,
    }


def fit_auto_sarima_order(train_series: pd.Series, d: int, D: int, m: int = SEASONAL_PERIOD) -> tuple[tuple, tuple, float]:
    """
    Step 2: Uses stepwise `auto_arima` with m=24 to select optimal (p, d, q) x (P, D, Q, 24) by AIC.
    """
    fit_slice = train_series.iloc[-MAX_TRAIN_HISTORY:].to_numpy(dtype=float)
    auto_model = pm.auto_arima(
        fit_slice,
        start_p=1,
        start_q=1,
        max_p=2,
        max_q=2,
        d=d,
        seasonal=True,
        m=m,
        start_P=1,
        start_Q=1,
        max_P=1,
        max_Q=1,
        D=D,
        stepwise=True,
        suppress_warnings=True,
        error_action="ignore",
        trace=False,
    )
    return auto_model.order, auto_model.seasonal_order, float(auto_model.aic())


def rolling_origin_forecast_24h(
    history_series: np.ndarray,
    eval_series: np.ndarray,
    order: tuple,
    seasonal_order: tuple,
    horizon: int = FORECAST_HORIZON,
    stride: int = ROLLING_STRIDE,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Step 3: Performs 24-hour multi-step Rolling Origin evaluation.
    At each origin t, fits/updates SARIMAX on the most recent `MAX_TRAIN_HISTORY` hours
    and forecasts the next `horizon` (24) hours without future leakage.
    """
    n_eval = len(eval_series)
    if n_eval < horizon:
        return np.empty((0, horizon)), np.empty((0, horizon))

    y_true_windows, y_pred_windows = [], []

    # Fit base parameters once on initial history, then filter forward cleanly as new observations arrive
    base_history = history_series[-MAX_TRAIN_HISTORY:]
    base_model = SARIMAX(
        base_history,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted_res = base_model.fit(disp=False)

    for origin in range(0, n_eval - horizon + 1, stride):
        if origin == 0:
            active_res = fitted_res
        else:
            # Append observed actuals up to `origin` without re-estimating MLE parameters from scratch
            new_obs = eval_series[:origin]
            combined_hist = np.concatenate([base_history, new_obs])[-MAX_TRAIN_HISTORY:]
            updated_mod = SARIMAX(
                combined_hist,
                order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            active_res = updated_mod.filter(fitted_res.params)

        forecast_24 = active_res.forecast(steps=horizon)
        # Enforce physical non-negativity of 5G power consumption
        forecast_24 = np.maximum(0.0, np.asarray(forecast_24, dtype=np.float64))

        y_true_windows.append(eval_series[origin : origin + horizon])
        y_pred_windows.append(forecast_24)

    return np.asarray(y_true_windows), np.asarray(y_pred_windows)


def run_sarima_pipeline():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    if not os.path.exists(SAMPLE_STATIONS_JSON):
        raise FileNotFoundError(
            f"Sample stations list not found at '{SAMPLE_STATIONS_JSON}'. Run select_representative_stations.py first."
        )

    with open(SAMPLE_STATIONS_JSON, "r", encoding="utf-8") as f:
        sample_meta = json.load(f)

    seen_ids = sample_meta["seen_station_ids"]
    unseen_ids = sample_meta["unseen_station_ids"]

    train_df = pd.read_parquet(os.path.join(READY_DIR, "train.parquet"))
    val_df = pd.read_parquet(os.path.join(READY_DIR, "val.parquet"))
    test_df = pd.read_parquet(os.path.join(READY_DIR, "test.parquet"))
    unseen_df = pd.read_parquet(os.path.join(READY_DIR, "unseen_stations.parquet"))

    target_col = f"{TARGET_COL}_raw" if f"{TARGET_COL}_raw" in train_df.columns else TARGET_COL

    print("=" * 80)
    print(f"RUNNING SARIMA PIPELINE (ADF -> d/D -> auto_arima m=24 -> 24h Rolling Origin)")
    print(f"Target Representative Sample: {len(seen_ids)} Seen + {len(unseen_ids)} Unseen Stations")
    print("=" * 80)

    diagnostics_rows = []
    val_trues, val_preds = [], []
    test_trues, test_preds = [], []
    unseen_trues, unseen_preds = [], []

    total_train_sec = 0.0
    total_infer_sec = 0.0

    # 1. Process Seen Representative Stations (Train -> Val -> Test_Seen)
    for bs_id in seen_ids:
        tr_s = train_df[train_df[ENTITY_COL] == bs_id].sort_values(TIME_COL)[target_col]
        va_s = val_df[val_df[ENTITY_COL] == bs_id].sort_values(TIME_COL)[target_col].to_numpy(dtype=np.float64)
        te_s = test_df[test_df[ENTITY_COL] == bs_id].sort_values(TIME_COL)[target_col].to_numpy(dtype=np.float64)

        if len(tr_s) < 2 * SEASONAL_PERIOD:
            print(f"[SKIP] {bs_id}: Insufficient training history.")
            continue

        # Step A: ADF + d/D selection + auto_arima(m=24)
        with Timer(label=f"SARIMA_Fit_{bs_id}", stage="train") as t_fit:
            diff_info = determine_differencing_orders(tr_s, m=SEASONAL_PERIOD)
            order, s_order, aic_val = fit_auto_sarima_order(tr_s, d=diff_info["d"], D=diff_info["D"], m=SEASONAL_PERIOD)
        total_train_sec += t_fit.elapsed_sec

        # Step B: 24h Rolling Origin Forecast on Val & Test
        with Timer(label=f"SARIMA_Roll_{bs_id}", stage="inference") as t_inf:
            yt_v, yp_v = rolling_origin_forecast_24h(tr_s.to_numpy(dtype=np.float64), va_s, order, s_order)
            full_hist_before_test = np.concatenate([tr_s.to_numpy(dtype=np.float64), va_s])
            yt_t, yp_t = rolling_origin_forecast_24h(full_hist_before_test, te_s, order, s_order)
        total_infer_sec += t_inf.elapsed_sec

        if len(yt_v) > 0:
            val_trues.append(yt_v)
            val_preds.append(yp_v)
        if len(yt_t) > 0:
            test_trues.append(yt_t)
            test_preds.append(yp_t)

        st_metrics = evaluate(yt_t, yp_t) if len(yt_t) > 0 else {"MAE": np.nan, "RMSE": np.nan, "sMAPE": np.nan, "R2": np.nan}
        diagnostics_rows.append({
            "bs_id": bs_id,
            "split_group": "seen",
            "adf_pvalue": diff_info["adf_pvalue"],
            "d": diff_info["d"],
            "D": diff_info["D"],
            "sarima_order": f"{order}x{s_order}",
            "aic": round(aic_val, 2),
            "test_MAE": st_metrics["MAE"],
            "test_RMSE": st_metrics["RMSE"],
            "test_sMAPE": st_metrics["sMAPE"],
            "test_R2": st_metrics["R2"],
        })

    # 2. Process Unseen Representative Stations (Warm-up first 14 days -> Rolling 24h on remainder)
    warmup_hours = 14 * 24
    for bs_id in unseen_ids:
        u_s = unseen_df[unseen_df[ENTITY_COL] == bs_id].sort_values(TIME_COL)[target_col]
        if len(u_s) <= warmup_hours + FORECAST_HORIZON:
            continue

        u_hist = u_s.iloc[:warmup_hours]
        u_eval = u_s.iloc[warmup_hours:].to_numpy(dtype=np.float64)

        with Timer(label=f"SARIMA_Unseen_{bs_id}", stage="train") as t_fit_u:
            diff_info = determine_differencing_orders(u_hist, m=SEASONAL_PERIOD)
            order, s_order, aic_val = fit_auto_sarima_order(u_hist, d=diff_info["d"], D=diff_info["D"], m=SEASONAL_PERIOD)
        total_train_sec += t_fit_u.elapsed_sec

        with Timer(label=f"SARIMA_UnseenRoll_{bs_id}", stage="inference") as t_inf_u:
            yt_u, yp_u = rolling_origin_forecast_24h(u_hist.to_numpy(dtype=np.float64), u_eval, order, s_order)
        total_infer_sec += t_inf_u.elapsed_sec

        if len(yt_u) > 0:
            unseen_trues.append(yt_u)
            unseen_preds.append(yp_u)
            u_metrics = evaluate(yt_u, yp_u)
            diagnostics_rows.append({
                "bs_id": bs_id,
                "split_group": "unseen",
                "adf_pvalue": diff_info["adf_pvalue"],
                "d": diff_info["d"],
                "D": diff_info["D"],
                "sarima_order": f"{order}x{s_order}",
                "aic": round(aic_val, 2),
                "test_MAE": u_metrics["MAE"],
                "test_RMSE": u_metrics["RMSE"],
                "test_sMAPE": u_metrics["sMAPE"],
                "test_R2": u_metrics["R2"],
            })

    # 3. Save per-station SARIMA orders, ADF p-values, predictions & Leaderboard metrics
    diag_df = pd.DataFrame(diagnostics_rows)
    diag_csv_path = os.path.join(RESULTS_DIR, "sarima_station_orders_and_metrics.csv")
    diag_df.to_csv(diag_csv_path, index=False)

    if val_trues:
        yt_v_all, yp_v_all = np.vstack(val_trues), np.vstack(val_preds)
        log_model_results("SARIMA_m24", "val", yt_v_all, yp_v_all, notes=f"12 seen sample stations | fit={total_train_sec:.1f}s")

    if test_trues:
        yt_t_all, yp_t_all = np.vstack(test_trues), np.vstack(test_preds)
        log_model_results("SARIMA_m24", "test_seen", yt_t_all, yp_t_all, notes=f"24h rolling origin | infer={total_infer_sec:.1f}s")
        np.savez_compressed(os.path.join(RESULTS_DIR, "sarima_test_seen_preds.npz"), y_true=yt_t_all, y_pred=yp_t_all)

    if unseen_trues:
        yt_u_all, yp_u_all = np.vstack(unseen_trues), np.vstack(unseen_preds)
        log_model_results("SARIMA_m24", "test_unseen", yt_u_all, yp_u_all, notes="3 unseen sample stations (14d warmup)")
        np.savez_compressed(os.path.join(RESULTS_DIR, "sarima_test_unseen_preds.npz"), y_true=yt_u_all, y_pred=yp_u_all)

    print(f"\n[SAVED] Per-station SARIMA orders & ADF diagnostics: {diag_csv_path}")
    print(f"[TIME SUMMARY] Total SARIMA Auto-Fit Time: {total_train_sec:.2f}s | Total Rolling Inference Time: {total_infer_sec:.2f}s")


if __name__ == "__main__":
    run_sarima_pipeline()