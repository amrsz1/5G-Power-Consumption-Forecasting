# src/feature_engineering.py — Task 4.3+: Feature Engineering Pipeline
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