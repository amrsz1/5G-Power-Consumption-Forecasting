# src/windowing.py — Sliding Window Generator for Deep Learning: X (samples, 48, features) & y (samples, 24)
import os
import json
import numpy as np
import pandas as pd
from src.config import (
    INPUT_WINDOW,
    FORECAST_HORIZON,
    STRIDE,
    ENTITY_COL,
    TIME_COL,
    TARGET_COL,
)

SPLITS_DIR = os.path.join("data", "processed", "splits")
WINDOWS_DIR = os.path.join("data", "processed", "windows")

# Columns excluded from model input X (identifiers, raw timestamps, and unscaled target duplicates)
EXCLUDE_FROM_INPUT_X = {
    TIME_COL,
    ENTITY_COL,
    TARGET_COL,
    f"{TARGET_COL}_raw",
    "is_anomaly_candidate",
}


def get_model_feature_columns(df: pd.DataFrame) -> list[str]:
    """Returns deterministic ordered list of numeric input features for DL tensors."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feat_cols = [c for c in numeric_cols if c not in EXCLUDE_FROM_INPUT_X]
    # Ensure `energy_kwh_scaled` (autoregressive history) is placed first at index 0
    scaled_target = f"{TARGET_COL}_scaled"
    if scaled_target in feat_cols:
        feat_cols.remove(scaled_target)
        feat_cols = [scaled_target] + feat_cols
    return feat_cols


def create_sliding_windows(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    input_window: int = INPUT_WINDOW,
    forecast_horizon: int = FORECAST_HORIZON,
    stride: int = STRIDE,
    scaled_target_col: str = f"{TARGET_COL}_scaled",
    raw_target_col: str = f"{TARGET_COL}_raw",
) -> dict:
    """
    Converts a multi-station time-series DataFrame into 3D Deep Learning sliding windows:
      - X      : np.ndarray of shape (samples, 48, num_features) [float32]
      - y      : np.ndarray of shape (samples, 24) [float32, scaled target for loss computation]
      - y_raw  : np.ndarray of shape (samples, 24) [float32, original kWh for metric evaluation]
      - bs_ids : np.ndarray of shape (samples,) [station ID per sample]
      - times  : np.ndarray of shape (samples,) [timestamp of first forecast step t+1]

    Strictly slices within each Base Station (`bs_id`) independently so windows never cross station boundaries.
    """
    df = df.sort_values([ENTITY_COL, TIME_COL]).reset_index(drop=True)

    if feature_cols is None:
        feature_cols = get_model_feature_columns(df)

    if scaled_target_col not in df.columns:
        scaled_target_col = TARGET_COL
    if raw_target_col not in df.columns:
        raw_target_col = TARGET_COL

    total_window = input_window + forecast_horizon
    X_list, y_scaled_list, y_raw_list, bs_list, time_list = [], [], [], [], []

    for bs_id, grp in df.groupby(ENTITY_COL, sort=False):
        n_rows = len(grp)
        if n_rows < total_window:
            continue

        feat_arr = grp[feature_cols].to_numpy(dtype=np.float32)
        y_s_arr = grp[scaled_target_col].to_numpy(dtype=np.float32)
        y_r_arr = grp[raw_target_col].to_numpy(dtype=np.float32)
        t_arr = grp[TIME_COL].to_numpy()

        # Slide window inside this station only
        for start_idx in range(0, n_rows - total_window + 1, stride):
            mid_idx = start_idx + input_window
            end_idx = mid_idx + forecast_horizon

            X_list.append(feat_arr[start_idx:mid_idx])
            y_scaled_list.append(y_s_arr[mid_idx:end_idx])
            y_raw_list.append(y_r_arr[mid_idx:end_idx])
            bs_list.append(bs_id)
            time_list.append(t_arr[mid_idx])

    if not X_list:
        X = np.empty((0, input_window, len(feature_cols)), dtype=np.float32)
        y_scaled = np.empty((0, forecast_horizon), dtype=np.float32)
        y_raw = np.empty((0, forecast_horizon), dtype=np.float32)
        bs_ids = np.empty((0,), dtype=object)
        times = np.empty((0,), dtype="datetime64[ns]")
    else:
        X = np.stack(X_list, axis=0)
        y_scaled = np.stack(y_scaled_list, axis=0)
        y_raw = np.stack(y_raw_list, axis=0)
        bs_ids = np.array(bs_list)
        times = np.array(time_list)

    return {
        "X": X,
        "y": y_scaled,
        "y_raw": y_raw,
        "bs_ids": bs_ids,
        "forecast_start_times": times,
        "feature_cols": feature_cols,
    }


def build_and_save_all_windows():
    os.makedirs(WINDOWS_DIR, exist_ok=True)
    train_path = os.path.join(SPLITS_DIR, "train_scaled.parquet")

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Scaled train split not found at '{train_path}'. Run scaling.py first.")

    train_df = pd.read_parquet(train_path)
    feature_cols = get_model_feature_columns(train_df)

    # Save exact feature column order for DL model architectures & inference
    meta_path = os.path.join(WINDOWS_DIR, "window_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "input_window": INPUT_WINDOW,
                "forecast_horizon": FORECAST_HORIZON,
                "stride": STRIDE,
                "num_features": len(feature_cols),
                "feature_columns": feature_cols,
            },
            f,
            indent=2,
        )

    print("=" * 75)
    print(f"GENERATING SLIDING WINDOWS: X (samples, {INPUT_WINDOW}, {len(feature_cols)}) -> y (samples, {FORECAST_HORIZON})")
    print("=" * 75)

    for split_name in ["train", "val", "test_seen", "test_unseen"]:
        in_path = os.path.join(SPLITS_DIR, f"{split_name}_scaled.parquet")
        if not os.path.exists(in_path):
            print(f"[SKIP] {in_path} not found.")
            continue

        df_split = pd.read_parquet(in_path)
        win_data = create_sliding_windows(df_split, feature_cols=feature_cols)

        out_npz = os.path.join(WINDOWS_DIR, f"{split_name}_windows.npz")
        np.savez_compressed(
            out_npz,
            X=win_data["X"],
            y=win_data["y"],
            y_raw=win_data["y_raw"],
            bs_ids=win_data["bs_ids"],
            forecast_start_times=win_data["forecast_start_times"],
        )
        print(
            f"[SAVED] {split_name:<11} -> X: {win_data['X'].shape} | y: {win_data['y'].shape} | File: {out_npz}"
        )


if __name__ == "__main__":
    build_and_save_all_windows()