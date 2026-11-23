# src/baselines.py — Seasonal Naive Baselines: Yesterday Same Hour (24h) & Last Week Same Hour (168h)
import os
import numpy as np
import pandas as pd
from src.config import ENTITY_COL, TIME_COL, TARGET_COL, FORECAST_HORIZON
from src.metrics import log_model_results
from src.timing import measure_time

READY_DIR = os.path.join("data", "processed", "ready")

EVAL_SPLITS = {
    "val": "val.parquet",
    "test_seen": "test.parquet",
    "test_unseen": "unseen_stations.parquet",
}


def build_seasonal_naive_predictions(
    df: pd.DataFrame,
    lag_hours: int,
    horizon: int = FORECAST_HORIZON,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Constructs aligned 24-hour multi-step forecasts (samples, 24) per station
    using strictly past values from `lag_hours` ago (24h = yesterday, 168h = last week).
    """
    df = df.sort_values([ENTITY_COL, TIME_COL]).reset_index(drop=True)
    target_col = f"{TARGET_COL}_raw" if f"{TARGET_COL}_raw" in df.columns else TARGET_COL

    y_true_all, y_pred_all = [], []

    for _, grp in df.groupby(ENTITY_COL, sort=False):
        y = grp[target_col].to_numpy(dtype=np.float64)
        n = len(y)
        # Need at least `lag_hours` history before forecast origin and `horizon` future steps
        if n < lag_hours + horizon:
            continue

        for origin in range(lag_hours, n - horizon + 1):
            y_true_window = y[origin : origin + horizon]
            # For each step h in 0..23, predict y[origin + h - lag_hours]
            y_pred_window = y[origin - lag_hours : origin - lag_hours + horizon]

            y_true_all.append(y_true_window)
            y_pred_all.append(y_pred_window)

    return np.asarray(y_true_all), np.asarray(y_pred_all)


@measure_time(stage="inference", return_duration=True, log_to_csv=True)
def run_naive_inference(df: pd.DataFrame, lag_hours: int, model_name: str = "Naive", n_samples: int | None = None):
    return build_seasonal_naive_predictions(df, lag_hours=lag_hours)


def evaluate_all_baselines():
    print("=" * 78)
    print("RUNNING SEASONAL NAIVE BASELINES (24h YESTERDAY & 168h LAST WEEK)")
    print("=" * 78)

    baselines = [
        ("SeasonalNaive_24h", 24, "Same hour yesterday (t - 24h)"),
        ("SeasonalNaive_168h", 168, "Same hour last week (t - 168h)"),
    ]

    for split_label, filename in EVAL_SPLITS.items():
        file_path = os.path.join(READY_DIR, filename)
        if not os.path.exists(file_path):
            print(f"[SKIP] '{file_path}' not found yet.")
            continue

        df_split = pd.read_parquet(file_path)
        print(f"\n--- Evaluating on Split: {split_label} ({len(df_split):,} rows) ---")

        for model_name, lag_h, desc in baselines:
            (y_true, y_pred), _ = run_naive_inference(
                df_split,
                lag_hours=lag_h,
                model_name=f"{model_name}_{split_label}",
                n_samples=max(1, len(df_split) - lag_h),
            )
            if len(y_true) == 0:
                print(f"[WARN] Not enough history in '{split_label}' for lag={lag_h}h.")
                continue

            log_model_results(
                model_name=model_name,
                split_name=split_label,
                y_true=y_true,
                y_pred=y_pred,
                notes=desc,
            )


if __name__ == "__main__":
    evaluate_all_baselines()