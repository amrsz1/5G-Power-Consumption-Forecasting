# src/feature_engineering.py — Tasks 4.3 & 4.4: Calendar & Cyclical Time Features
import numpy as np
import pandas as pd
from src.config import TIME_COL


def add_time_features(df: pd.DataFrame, time_col: str = TIME_COL) -> pd.DataFrame:
    """
    Task 4.3: Extracts calendar & temporal features from timestamp:
    - hour: Hour of day (0..23)
    - dow: Day of week (0=Monday .. 6=Sunday)
    - month: Month of year (1..12)
    - is_weekend: Binary indicator (1 if Saturday/Sunday, else 0)
    """
    df = df.copy()
    ts = pd.to_datetime(df[time_col])

    df["hour"] = ts.dt.hour.astype("int8")
    df["dow"] = ts.dt.dayofweek.astype("int8")
    df["month"] = ts.dt.month.astype("int8")
    df["is_weekend"] = ts.dt.dayofweek.isin([5, 6]).astype("int8")

    return df


def add_cyclical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Task 4.4: Encodes periodic time features onto the unit circle (sin/cos)
    so boundary transitions (23:00 -> 00:00 and Sunday -> Monday) remain continuous.
    """
    df = df.copy()
    if "hour" not in df.columns or "dow" not in df.columns:
        df = add_time_features(df)

    # 24-hour diurnal cycle
    df["hour_sin"] = np.sin(2.0 * np.pi * df["hour"] / 24.0).astype("float32")
    df["hour_cos"] = np.cos(2.0 * np.pi * df["hour"] / 24.0).astype("float32")

    # 7-day weekly cycle
    df["dow_sin"] = np.sin(2.0 * np.pi * df["dow"] / 7.0).astype("float32")
    df["dow_cos"] = np.cos(2.0 * np.pi * df["dow"] / 7.0).astype("float32")

    return df


def build_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Applies Tasks 4.3 and 4.4 sequentially."""
    df = add_time_features(df)
    df = add_cyclical_features(df)
    return df