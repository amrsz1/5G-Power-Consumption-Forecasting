# src/time_preprocessing.py — Datetime Parsing, Timezone Standardization & Chronological Sorting
import os
import pandas as pd

RAW_DIR = os.path.join("data", "raw")
PROCESSED_DIR = os.path.join("data", "processed")

TIME_SERIES_FILES = ["CLdata.csv", "ECdata.csv", "PSdata.csv"]


def standardize_datetime_column(
    df: pd.DataFrame,
    time_col: str = "Time",
    entity_cols: list[str] | None = None,
    target_tz: str | None = None,
) -> pd.DataFrame:
    """
    1. Converts `time_col` to pandas datetime64[ns].
    2. Standardizes timezone (removes tz offset if naive/mixed, or converts to `target_tz`).
    3. Drops rows with unparseable timestamps and sorts chronologically by entity + time.
    """
    if time_col not in df.columns:
        return df

    df = df.copy()

    # 1. Convert to datetime (handles mixed formats safely)
    parsed_time = pd.to_datetime(df[time_col], errors="coerce")

    invalid_count = parsed_time.isna().sum()
    if invalid_count > 0:
        print(f"   [WARNING] Dropped {invalid_count:,} rows with invalid '{time_col}' values.")
        df = df.loc[~parsed_time.isna()].copy()
        parsed_time = parsed_time.loc[~parsed_time.isna()]

    # 2. Timezone handling
    if parsed_time.dt.tz is not None:
        if target_tz:
            parsed_time = parsed_time.dt.tz_convert(target_tz)
        else:
            # Convert to UTC first to align offsets, then strip tz info for clean merging
            parsed_time = parsed_time.dt.tz_convert("UTC").dt.tz_localize(None)
    elif target_tz:
        parsed_time = parsed_time.dt.tz_localize(target_tz)

    df[time_col] = parsed_time

    # 3. Sort chronologically (Entity first, then Time)
    if entity_cols is None:
        entity_cols = [c for c in ["BS", "CellName"] if c in df.columns]

    sort_keys = entity_cols + [time_col]
    df = df.sort_values(by=sort_keys, ascending=True).reset_index(drop=True)

    return df


def verify_time_continuity(df: pd.DataFrame, name: str, time_col: str = "Time", expected_freq: str = "1h"):
    """Checks time range, sorting order, duplicates, and sampling step distribution."""
    if time_col not in df.columns:
        return

    print(f"\n--- Time Verification: {name} ---")
    print(f"   Dtype         : {df[time_col].dtype}")
    print(f"   Timezone      : {df[time_col].dt.tz}")
    print(f"   Start -> End  : {df[time_col].min()}  -->  {df[time_col].max()}")

    group_cols = [c for c in ["BS", "CellName"] if c in df.columns]
    if group_cols:
        diffs = df.groupby(group_cols)[time_col].diff().dropna()
        dups = df.duplicated(subset=group_cols + [time_col]).sum()
    else:
        diffs = df[time_col].diff().dropna()
        dups = df.duplicated(subset=[time_col]).sum()

    print(f"   Duplicate (Entity + Time) rows: {dups:,}")
    if not diffs.empty:
        top_steps = diffs.value_counts().head(3)
        print("   Most frequent time steps:")
        for step, cnt in top_steps.items():
            print(f"      {step}: {cnt:,} transitions")


def run_time_standardization(save_interim: bool = False):
    """Runs datetime standardization across all time-indexed raw tables."""
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    for fname in TIME_SERIES_FILES:
        fpath = os.path.join(RAW_DIR, fname)
        if not os.path.exists(fpath):
            print(f"[SKIP] {fpath} not found yet.")
            continue

        print(f"\nProcessing {fname}...")
        df = pd.read_csv(fpath)
        df_clean = standardize_datetime_column(df, time_col="Time", target_tz=None)
        verify_time_continuity(df_clean, name=fname)

        if save_interim:
            out_path = os.path.join(PROCESSED_DIR, fname.replace(".csv", "_time_sorted.parquet"))
            df_clean.to_parquet(out_path, index=False)
            print(f"   [SAVED] {out_path}")


if __name__ == "__main__":
    run_time_standardization(save_interim=True)