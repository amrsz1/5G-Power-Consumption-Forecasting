from typing import Dict, List, Tuple, Union
import numpy as np
import pandas as pd

REQUIRED_CANONICAL_COLS = ["bs_id", "timestamp", "energy_kwh", "ru_type"]
OPTIONAL_PHYSICAL_COLS = ["load", "tx_power", "duplex_mode", "bandwidth_mhz_sum", "antennas_count_sum"]

COLUMN_ALIASES = {
    "timestamp": ["timestamp", "time", "datetime", "date"],
    "energy_kwh": ["energy_kwh", "energy", "power_kwh", "power"],
    "bs_id": ["bs_id", "station_id", "base_station", "site_id"],
    "ru_type": ["ru_type", "hardware_type", "radio_unit"],
}


def resolve_column_aliases(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Map common column aliases to canonical names without mutating original data."""
    df_norm = df.copy()
    rename_map = {}
    lower_lookup = {c.strip().lower(): c for c in df_norm.columns}

    for canonical, aliases in COLUMN_ALIASES.items():
        if canonical in df_norm.columns:
            continue
        for alias in aliases:
            if alias in lower_lookup:
                rename_map[lower_lookup[alias]] = canonical
                break

    if rename_map:
        df_norm = df_norm.rename(columns=rename_map)
    return df_norm, rename_map


def validate_uploaded_csv(
    df_raw: pd.DataFrame,
    min_history_hours: int = 48,
) -> Dict[str, Union[bool, str, List[str], pd.DataFrame, dict]]:
    """
    Validate an uploaded 5G base station CSV against required schema, data types,
    physical bounds, and minimum sequence length. Returns clear, actionable error messages.
    """
    errors: List[str] = []
    warnings: List[str] = []

    if df_raw is None or df_raw.empty:
        return {
            "is_valid": False,
            "errors": ["Uploaded CSV file is empty (0 rows). Please upload a file containing hourly station records."],
            "warnings": [],
            "df_clean": pd.DataFrame(),
            "stats": {},
        }

    df, mapped_cols = resolve_column_aliases(df_raw)
    if mapped_cols:
        warnings.append(f"Auto-mapped column aliases: {mapped_cols}")

    # 1. Check required columns
    missing_cols = [c for c in REQUIRED_CANONICAL_COLS if c not in df.columns]
    if missing_cols:
        errors.append(
            f"Missing required column(s): {missing_cols}. "
            f"Your file contains: {list(df_raw.columns)}. "
            f"Required columns are: {REQUIRED_CANONICAL_COLS}."
        )
        return {
            "is_valid": False,
            "errors": errors,
            "warnings": warnings,
            "df_clean": df,
            "stats": {},
        }

    # 2. Validate timestamp parsing
    parsed_ts = pd.to_datetime(df["timestamp"], errors="coerce")
    invalid_ts_count = int(parsed_ts.isna().sum())
    if invalid_ts_count > 0:
        if invalid_ts_count == len(df):
            errors.append(
                "Invalid 'timestamp' format: none of the rows could be parsed as valid datetimes "
                "(expected format e.g. '2026-05-01 00:00:00')."
            )
        else:
            warnings.append(f"Dropped {invalid_ts_count} row(s) with unparseable 'timestamp' values.")
    df["timestamp"] = parsed_ts
    df = df.dropna(subset=["timestamp"]).copy()

    # 3. Validate numeric energy column & physical bounds
    df["energy_kwh"] = pd.to_numeric(df["energy_kwh"], errors="coerce")
    nan_energy = int(df["energy_kwh"].isna().sum())
    if nan_energy > 0:
        if nan_energy == len(df):
            errors.append("Invalid 'energy_kwh' column: all values are non-numeric or missing.")
        else:
            warnings.append(f"Found {nan_energy} missing/non-numeric value(s) in 'energy_kwh'; interpolated linearly.")
            df["energy_kwh"] = df["energy_kwh"].interpolate(method="linear").bfill().ffill()

    neg_energy = int((df["energy_kwh"] < 0).sum())
    if neg_energy > 0:
        errors.append(
            f"Physical constraint violation: found {neg_energy} negative energy value(s) in 'energy_kwh' (< 0 kWh)."
        )

    # 4. Validate station IDs and minimum history length per station
    df["bs_id"] = df["bs_id"].astype(str).str.strip()
    df["ru_type"] = df["ru_type"].astype(str).str.strip()
    df = df.sort_values(["bs_id", "timestamp"]).drop_duplicates(subset=["bs_id", "timestamp"]).reset_index(drop=True)

    counts_per_bs = df.groupby("bs_id").size()
    max_len = int(counts_per_bs.max()) if not counts_per_bs.empty else 0
    if max_len < min_history_hours:
        errors.append(
            f"Insufficient temporal history: the longest station series has {max_len} hourly steps, "
            f"but at least {min_history_hours} consecutive hours are required for 24-hour forecasting."
        )

    short_stations = counts_per_bs[counts_per_bs < min_history_hours].index.tolist()
    if short_stations and max_len >= min_history_hours:
        warnings.append(
            f"{len(short_stations)} station(s) have fewer than {min_history_hours} hours and will be skipped for forecasting: {short_stations[:5]}"
        )

    stats = {
        "total_valid_rows": int(len(df)),
        "unique_stations": int(df["bs_id"].nunique()),
        "ru_types_detected": sorted(df["ru_type"].unique().tolist()),
        "date_start": str(df["timestamp"].min()) if not df.empty else "N/A",
        "date_end": str(df["timestamp"].max()) if not df.empty else "N/A",
        "mean_energy_kwh": round(float(df["energy_kwh"].mean()), 4) if not df.empty else 0.0,
    }

    return {
        "is_valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "df_clean": df,
        "stats": stats,
    }


def generate_sample_csv_template(n_hours: int = 72) -> pd.DataFrame:
    """Create a valid 72-hour sample CSV template for two 5G base stations."""
    timestamps = pd.date_range("2026-06-01 00:00:00", periods=n_hours, freq="h")
    rows = []
    specs = [
        ("BS_NEW_01", "Massive_MIMO_AAU", "TDD", 12.5, 4.2),
        ("BS_NEW_02", "Macro_RRU_High", "FDD", 6.8, 2.1),
    ]
    rng = np.random.RandomState(42)
    for bs, ru, dup, base_p, amp in specs:
        for ts in timestamps:
            hr = ts.hour
            diurnal = np.sin(2.0 * np.pi * (hr - 6) / 24.0)
            load_val = np.clip(0.45 + 0.30 * diurnal + rng.normal(0, 0.04), 0.05, 0.98)
            energy_val = max(0.5, base_p + amp * diurnal + rng.normal(0, 0.25))
            rows.append(
                {
                    "bs_id": bs,
                    "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "energy_kwh": round(float(energy_val), 4),
                    "ru_type": ru,
                    "duplex_mode": dup,
                    "load": round(float(load_val), 4),
                }
            )
    return pd.DataFrame(rows)