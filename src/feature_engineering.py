# src/feature_engineering.py — Tasks 4.3 to 4.7: Calendar, Cyclical, Lags, Rolling & Static Features
import os
import numpy as np
import pandas as pd
from src.config import ENTITY_COL, TIME_COL, TARGET_COL

LAG_STEPS = [1, 2, 3, 24, 48, 168]
ROLLING_WINDOWS = [6, 24]

STATIC_HARDWARE_COLS = [
    "ru_type",
    "duplex_mode",
    "carrier_freq_mhz_mean",
    "bandwidth_mhz_sum",
    "antennas_count_sum",
    "tx_power_mean",
    "active_cells_count",
]


def add_time_features(df: pd.DataFrame, time_col: str = TIME_COL) -> pd.DataFrame:
    """Task 4.3: Extracts calendar & temporal features (hour, dow, month, is_weekend)."""
    df = df.copy()
    ts = pd.to_datetime(df[time_col])

    df["hour"] = ts.dt.hour.astype("int8")
    df["dow"] = ts.dt.dayofweek.astype("int8")
    df["month"] = ts.dt.month.astype("int8")
    df["is_weekend"] = ts.dt.dayofweek.isin([5, 6]).astype("int8")
    return df


def add_cyclical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Task 4.4: Encodes periodic hour (24h) and day-of-week (7d) onto sin/cos circles."""
    df = df.copy()
    if "hour" not in df.columns or "dow" not in df.columns:
        df = add_time_features(df)

    df["hour_sin"] = np.sin(2.0 * np.pi * df["hour"] / 24.0).astype("float32")
    df["hour_cos"] = np.cos(2.0 * np.pi * df["hour"] / 24.0).astype("float32")
    df["dow_sin"] = np.sin(2.0 * np.pi * df["dow"] / 7.0).astype("float32")
    df["dow_cos"] = np.cos(2.0 * np.pi * df["dow"] / 7.0).astype("float32")
    return df


def add_lag_features(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    entity_col: str = ENTITY_COL,
    lags: list[int] = LAG_STEPS,
) -> pd.DataFrame:
    """
    Task 4.5: Computes per-station autoregressive lags [1, 2, 3, 24, 48, 168]
    strictly grouped by `bs_id` so boundaries never bleed across stations.
    """
    df = df.sort_values([entity_col, TIME_COL]).copy()
    grouped_target = df.groupby(entity_col)[target_col]

    for lag in lags:
        df[f"{target_col}_lag_{lag}h"] = grouped_target.shift(lag).astype("float32")

    # Also add key short/diurnal lags for traffic load if available
    if "load_mean" in df.columns:
        grouped_load = df.groupby(entity_col)["load_mean"]
        for lag in [1, 24]:
            df[f"load_mean_lag_{lag}h"] = grouped_load.shift(lag).astype("float32")

    return df


def add_rolling_features(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    entity_col: str = ENTITY_COL,
    windows: list[int] = ROLLING_WINDOWS,
) -> pd.DataFrame:
    """
    Task 4.6: Computes leakage-free rolling statistics (mean, std, max) over 6h and 24h.
    Applies `.shift(1)` inside each station BEFORE rolling so y_t is strictly excluded.
    """
    df = df.sort_values([entity_col, TIME_COL]).copy()
    # Shift by 1 hour per station first to guarantee zero target leakage
    shifted_energy = df.groupby(entity_col)[target_col].shift(1)

    for w in windows:
        roller = shifted_energy.groupby(df[entity_col]).rolling(window=w, min_periods=1)
        df[f"{target_col}_roll_mean_{w}h"] = roller.mean().reset_index(level=0, drop=True).astype("float32")
        df[f"{target_col}_roll_std_{w}h"] = roller.std().fillna(0.0).reset_index(level=0, drop=True).astype("float32")
        df[f"{target_col}_roll_max_{w}h"] = roller.max().reset_index(level=0, drop=True).astype("float32")

    return df


def verify_and_enrich_static_features(df: pd.DataFrame, entity_col: str = ENTITY_COL) -> pd.DataFrame:
    """
    Task 4.7: Ensures static hardware features (RU type, frequency, bandwidth, antennas, TX power)
    are present, clean, and enriched with physical RF capacity interaction ratios.
    """
    df = df.copy()
    present_static = [c for c in STATIC_HARDWARE_COLS if c in df.columns]

    for col in present_static:
        df[col] = df.groupby(entity_col)[col].ffill().bfill()

    # Physical RF hardware interaction features (domain-informed)
    if {"tx_power_mean", "antennas_count_sum"}.issubset(df.columns):
        df["tx_power_x_antennas"] = (df["tx_power_mean"] * df["antennas_count_sum"]).astype("float32")

    if {"bandwidth_mhz_sum", "antennas_count_sum"}.issubset(df.columns):
        df["total_mimo_mhz_capacity"] = (df["bandwidth_mhz_sum"] * df["antennas_count_sum"]).astype("float32")

    print(f"[OK] Task 4.7: Verified static hardware features: {present_static}")
    return df


def build_all_features(df: pd.DataFrame, drop_initial_lag_nans: bool = False) -> pd.DataFrame:
    """
    Master Feature Engineering Pipeline (Tasks 4.3 through 4.7).
    Note: Apply AFTER chronological/station split (or ensure warm-up buffer is handled properly).
    """
    df = add_time_features(df)
    df = add_cyclical_features(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = verify_and_enrich_static_features(df)

    if drop_initial_lag_nans:
        before = len(df)
        df = df.dropna(subset=[f"{TARGET_COL}_lag_{max(LAG_STEPS)}h"]).reset_index(drop=True)
        print(f"[INFO] Dropped {before - len(df):,} warm-up rows with NaN lags (first {max(LAG_STEPS)}h per station).")

    return df


if __name__ == "__main__":
    splits_dir = os.path.join("data", "processed", "splits")
    for split_name in ["train", "val", "test_seen", "test_unseen"]:
        in_file = os.path.join(splits_dir, f"{split_name}.parquet")
        if os.path.exists(in_file):
            print(f"\nBuilding features for '{split_name}'...")
            split_df = pd.read_parquet(in_file)
            feat_df = build_all_features(split_df, drop_initial_lag_nans=(split_name == "train"))
            out_file = os.path.join(splits_dir, f"{split_name}_features.parquet")
            feat_df.to_parquet(out_file, index=False)
            print(f"[SAVED] {out_file} -> Shape: {feat_df.shape}")
        else:
            print(f"[SKIP] {in_file} not found yet.")