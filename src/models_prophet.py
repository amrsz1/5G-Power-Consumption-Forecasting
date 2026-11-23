# src/models_prophet.py — Statistical Model: Per-Station Prophet + plot_components + 24h Forecast & Prediction Intervals
import os
import json
import logging
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from prophet import Prophet
except ImportError as exc:
    raise ImportError("prophet is required. Install via: pip install prophet") from exc

from src.config import ENTITY_COL, TIME_COL, TARGET_COL, FORECAST_HORIZON
from src.metrics import evaluate, log_model_results
from src.timing import Timer

# Silence verbose cmdstanpy logs
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)
warnings.filterwarnings("ignore")

READY_DIR = os.path.join("data", "processed", "ready")
SAMPLE_STATIONS_JSON = os.path.join("reports", "arima_prophet_sample_stations.json")
RESULTS_DIR = os.path.join("reports", "prophet")
COMPONENTS_DIR = os.path.join(RESULTS_DIR, "components")

INTERVAL_WIDTH = 0.90     # 90% prediction interval (yhat_lower, yhat_upper)
ROLLING_STRIDE = 24       # Step forward 24h per rolling-origin evaluation window
MAX_HISTORY_HOURS = 24 * 30  # Use up to last 30 days per refit window for fast execution


def build_prophet_model(interval_width: float = INTERVAL_WIDTH) -> Prophet:
    """Configures Prophet with daily (24h) and weekly (168h) seasonality for hourly 5G energy data."""
    return Prophet(
        growth="linear",
        daily_seasonality=True,
        weekly_seasonality=True,
        yearly_seasonality=False,
        seasonality_mode="additive",
        changepoint_prior_scale=0.05,
        interval_width=interval_width,
    )


def fit_and_save_components(
    train_df_station: pd.DataFrame,
    bs_id: str,
    save_plot: bool = True,
) -> Prophet:
    """Fits Prophet on a single station's training series and exports `plot_components` figure."""
    prophet_train = train_df_station[[TIME_COL, TARGET_COL]].rename(
        columns={TIME_COL: "ds", TARGET_COL: "y"}
    ).copy()
    prophet_train["ds"] = pd.to_datetime(prophet_train["ds"]).dt.tz_localize(None)

    model = build_prophet_model(interval_width=INTERVAL_WIDTH)
    model.fit(prophet_train)

    if save_plot:
        in_sample_fcst = model.predict(prophet_train[["ds"]])
        fig = model.plot_components(in_sample_fcst)
        fig.suptitle(f"Prophet Trend & Seasonality Components — Base Station {bs_id}", y=1.02)
        fig.tight_layout()
        out_fig = os.path.join(COMPONENTS_DIR, f"prophet_components_{bs_id}.png")
        fig.savefig(out_fig, dpi=180, bbox_inches="tight")
        plt.close(fig)

    return model


def prophet_rolling_origin_24h(
    history_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    horizon: int = FORECAST_HORIZON,
    stride: int = ROLLING_STRIDE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluates Prophet using 24-hour Rolling Origin forecasts and extracts
    point predictions (`yhat`) alongside 90% prediction intervals (`yhat_lower`, `yhat_upper`).
    """
    n_eval = len(eval_df)
    if n_eval < horizon:
        empty = np.empty((0, horizon))
        return empty, empty, empty, empty

    hist_p = history_df[[TIME_COL, TARGET_COL]].rename(columns={TIME_COL: "ds", TARGET_COL: "y"}).copy()
    eval_p = eval_df[[TIME_COL, TARGET_COL]].rename(columns={TIME_COL: "ds", TARGET_COL: "y"}).copy()
    hist_p["ds"] = pd.to_datetime(hist_p["ds"]).dt.tz_localize(None)
    eval_p["ds"] = pd.to_datetime(eval_p["ds"]).dt.tz_localize(None)

    y_true_list, y_pred_list, lower_list, upper_list = [], [], [], []

    for origin in range(0, n_eval - horizon + 1, stride):
        combined_train = pd.concat([hist_p, eval_p.iloc[:origin]], ignore_index=True).iloc[-MAX_HISTORY_HOURS:]
        future_df = eval_p.iloc[origin : origin + horizon][["ds"]].copy()

        m = build_prophet_model(interval_width=INTERVAL_WIDTH)
        m.fit(combined_train)
        fcst = m.predict(future_df)

        # Enforce non-negative power consumption
        yhat = np.maximum(0.0, fcst["yhat"].to_numpy(dtype=np.float64))
        yhat_low = np.maximum(0.0, fcst["yhat_lower"].to_numpy(dtype=np.float64))
        yhat_high = np.maximum(0.0, fcst["yhat_upper"].to_numpy(dtype=np.float64))
        y_actual = eval_p.iloc[origin : origin + horizon]["y"].to_numpy(dtype=np.float64)

        y_true_list.append(y_actual)
        y_pred_list.append(yhat)
        lower_list.append(yhat_low)
        upper_list.append(yhat_high)

    return (
        np.asarray(y_true_list),
        np.asarray(y_pred_list),
        np.asarray(lower_list),
        np.asarray(upper_list),
    )


def plot_sample_forecast_with_interval(
    bs_id: str,
    timestamps: pd.Series,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray,
):
    """Saves a visual diagnostic chart showing actuals vs. Prophet forecast & 90% confidence band."""
    plt.figure(figsize=(13, 4.8))
    plt.plot(timestamps, y_true, label="Actual Energy (kWh)", color="#1f77b4", linewidth=1.8)
    plt.plot(timestamps, y_pred, label="Prophet Forecast (yhat)", color="#d62728", linestyle="--", linewidth=1.8)
    plt.fill_between(
        timestamps,
        y_lower,
        y_upper,
        color="#d62728",
        alpha=0.18,
        label=f"{int(INTERVAL_WIDTH * 100)}% Prediction Interval [yhat_lower, yhat_upper]",
    )
    plt.title(f"Prophet 24h Rolling Forecast & {int(INTERVAL_WIDTH * 100)}% Interval — Station {bs_id}")
    plt.xlabel("Timestamp")
    plt.ylabel("Energy Consumption (kWh)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f"prophet_interval_forecast_{bs_id}.png"), dpi=180)
    plt.close()


def run_prophet_pipeline():
    os.makedirs(COMPONENTS_DIR, exist_ok=True)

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
    for df_part in [train_df, val_df, test_df, unseen_df]:
        df_part[TARGET_COL] = df_part[target_col]

    print("=" * 80)
    print(f"RUNNING PROPHET PIPELINE (Per-Station Fit -> plot_components -> 24h Forecast & {int(INTERVAL_WIDTH*100)}% Interval)")
    print(f"Target Representative Sample: {len(seen_ids)} Seen + {len(unseen_ids)} Unseen Stations")
    print("=" * 80)

    station_rows = []
    val_trues, val_preds = [], []
    test_trues, test_preds, test_lows, test_highs = [], [], [], []
    unseen_trues, unseen_preds, unseen_lows, unseen_highs = [], [], [], []

    total_train_sec = 0.0
    total_infer_sec = 0.0

    # 1. Process Seen Representative Stations
    for idx, bs_id in enumerate(seen_ids):
        tr_s = train_df[train_df[ENTITY_COL] == bs_id].sort_values(TIME_COL)
        va_s = val_df[val_df[ENTITY_COL] == bs_id].sort_values(TIME_COL)
        te_s = test_df[test_df[ENTITY_COL] == bs_id].sort_values(TIME_COL)

        if len(tr_s) < 48:
            continue

        # Step A: Fit on Train & Export `plot_components` for the report
        with Timer(label=f"Prophet_Fit_{bs_id}", stage="train") as t_fit:
            _ = fit_and_save_components(tr_s, bs_id=bs_id, save_plot=(idx < 6))
        total_train_sec += t_fit.elapsed_sec

        # Step B: 24h Rolling Origin Forecast + Prediction Intervals on Val & Test
        with Timer(label=f"Prophet_Roll_{bs_id}", stage="inference") as t_inf:
            yt_v, yp_v, _, _ = prophet_rolling_origin_24h(tr_s, va_s)
            full_hist = pd.concat([tr_s, va_s], ignore_index=True)
            yt_t, yp_t, yl_t, yh_t = prophet_rolling_origin_24h(full_hist, te_s)
        total_infer_sec += t_inf.elapsed_sec

        if len(yt_v) > 0:
            val_trues.append(yt_v)
            val_preds.append(yp_v)

        if len(yt_t) > 0:
            test_trues.append(yt_t)
            test_preds.append(yp_t)
            test_lows.append(yl_t)
            test_highs.append(yh_t)

            # Save visual interval plot for the first 3 stations
            if idx < 3:
                n_plot = min(len(te_s), yt_t.shape[0] * FORECAST_HORIZON)
                plot_sample_forecast_with_interval(
                    bs_id=bs_id,
                    timestamps=te_s[TIME_COL].iloc[:n_plot],
                    y_true=yt_t.ravel()[:n_plot],
                    y_pred=yp_t.ravel()[:n_plot],
                    y_lower=yl_t.ravel()[:n_plot],
                    y_upper=yh_t.ravel()[:n_plot],
                )

            st_m = evaluate(yt_t, yp_t)
            coverage = float(np.mean((yt_t >= yl_t) & (yt_t <= yh_t)) * 100.0)
            mean_width = float(np.mean(yh_t - yl_t))
            station_rows.append({
                "bs_id": bs_id,
                "split_group": "seen",
                "test_MAE": st_m["MAE"],
                "test_RMSE": st_m["RMSE"],
                "test_sMAPE": st_m["sMAPE"],
                "test_R2": st_m["R2"],
                "interval_coverage_pct": round(coverage, 2),
                "mean_interval_width_kwh": round(mean_width, 3),
            })

    # 2. Process Unseen Representative Stations (14-day warmup -> 24h Rolling Origin)
    warmup_hours = 14 * 24
    for bs_id in unseen_ids:
        u_s = unseen_df[unseen_df[ENTITY_COL] == bs_id].sort_values(TIME_COL)
        if len(u_s) <= warmup_hours + FORECAST_HORIZON:
            continue

        u_hist = u_s.iloc[:warmup_hours]
        u_eval = u_s.iloc[warmup_hours:]

        with Timer(label=f"Prophet_Unseen_{bs_id}", stage="inference") as t_u:
            yt_u, yp_u, yl_u, yh_u = prophet_rolling_origin_24h(u_hist, u_eval)
        total_infer_sec += t_u.elapsed_sec

        if len(yt_u) > 0:
            unseen_trues.append(yt_u)
            unseen_preds.append(yp_u)
            unseen_lows.append(yl_u)
            unseen_highs.append(yh_u)

            u_m = evaluate(yt_u, yp_u)
            coverage_u = float(np.mean((yt_u >= yl_u) & (yt_u <= yh_u)) * 100.0)
            mean_width_u = float(np.mean(yh_u - yl_u))
            station_rows.append({
                "bs_id": bs_id,
                "split_group": "unseen",
                "test_MAE": u_m["MAE"],
                "test_RMSE": u_m["RMSE"],
                "test_sMAPE": u_m["sMAPE"],
                "test_R2": u_m["R2"],
                "interval_coverage_pct": round(coverage_u, 2),
                "mean_interval_width_kwh": round(mean_width_u, 3),
            })

    # 3. Save Per-Station Metrics, Prediction Intervals & Update Unified Leaderboard
    summary_df = pd.DataFrame(station_rows)
    summary_csv = os.path.join(RESULTS_DIR, "prophet_station_metrics_and_intervals.csv")
    summary_df.to_csv(summary_csv, index=False)

    if val_trues:
        log_model_results(
            "Prophet",
            "val",
            np.vstack(val_trues),
            np.vstack(val_preds),
            notes=f"12 seen sample stations | fit={total_train_sec:.1f}s",
        )

    if test_trues:
        yt_t_all = np.vstack(test_trues)
        yp_t_all = np.vstack(test_preds)
        yl_t_all = np.vstack(test_lows)
        yh_t_all = np.vstack(test_highs)
        picp_test = float(np.mean((yt_t_all >= yl_t_all) & (yt_t_all <= yh_t_all)) * 100.0)

        log_model_results(
            "Prophet",
            "test_seen",
            yt_t_all,
            yp_t_all,
            notes=f"90% PI coverage={picp_test:.1f}% | infer={total_infer_sec:.1f}s",
        )
        np.savez_compressed(
            os.path.join(RESULTS_DIR, "prophet_test_seen_preds_with_intervals.npz"),
            y_true=yt_t_all,
            y_pred=yp_t_all,
            y_lower=yl_t_all,
            y_upper=yh_t_all,
        )

    if unseen_trues:
        yt_u_all = np.vstack(unseen_trues)
        yp_u_all = np.vstack(unseen_preds)
        yl_u_all = np.vstack(unseen_lows)
        yh_u_all = np.vstack(unseen_highs)
        picp_unseen = float(np.mean((yt_u_all >= yl_u_all) & (yt_u_all <= yh_u_all)) * 100.0)

        log_model_results(
            "Prophet",
            "test_unseen",
            yt_u_all,
            yp_u_all,
            notes=f"3 unseen stations | 90% PI coverage={picp_unseen:.1f}%",
        )
        np.savez_compressed(
            os.path.join(RESULTS_DIR, "prophet_test_unseen_preds_with_intervals.npz"),
            y_true=yt_u_all,
            y_pred=yp_u_all,
            y_lower=yl_u_all,
            y_upper=yh_u_all,
        )

    print(f"\n[SAVED] Component figures directory : {COMPONENTS_DIR}/")
    print(f"[SAVED] Station metrics & intervals : {summary_csv}")
    print(f"[TIME SUMMARY] Total Prophet Fit Time: {total_train_sec:.2f}s | Total Rolling Inference Time: {total_infer_sec:.2f}s")


if __name__ == "__main__":
    run_prophet_pipeline()