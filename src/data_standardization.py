# src/data_standardization.py — Tasks 2.9 to 2.11: Frequency Enforcement, Fixed Categorical Encoding & snake_case
import os
import re
import json
import pandas as pd

INPUT_PATH = os.path.join("data", "processed", "cleaned_5g_energy.parquet")
OUTPUT_PATH = os.path.join("data", "processed", "standardized_5g_energy.parquet")
MAPPING_PATH = os.path.join("reports", "categorical_mappings.json")

TARGET_FREQ = "1h"

# Explicit, human-readable snake_case column dictionary for full team alignment
EXPLICIT_RENAME_MAP = {
    "Time": "timestamp",
    "BS": "bs_id",
    "Energy": "energy_kwh",
    "RUType": "ru_type",
    "Mode": "duplex_mode",
    "TXpower_mean": "tx_power_mean",
    "Frequency_mean": "carrier_freq_mhz_mean",
    "Bandwidth_sum": "bandwidth_mhz_sum",
    "Antennas_sum": "antennas_count_sum",
}


def to_snake_case(col_name: str) -> str:
    """Converts CamelCase / PascalCase / mixed names into clean snake_case."""
    if col_name in EXPLICIT_RENAME_MAP:
        return EXPLICIT_RENAME_MAP[col_name]
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", col_name)
    s2 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1)
    return re.sub(r"[^a-zA-Z0-9]+", "_", s2).strip("_").lower()


def enforce_station_frequency(df: pd.DataFrame, freq: str = TARGET_FREQ) -> pd.DataFrame:
    """
    Task 2.9: Applies pandas `asfreq('1h')` per Base Station independently,
    fills minor induced gaps safely, and asserts uniform 1-hour step across all stations.
    """
    aligned_stations = []
    static_cols = [c for c in ["RUType", "Mode", "active_cells_count", "Antennas_sum", "Bandwidth_sum", "TXpower_mean", "Frequency_mean"] if c in df.columns]
    dynamic_num_cols = [c for c in df.select_dtypes(include=["number"]).columns if c not in static_cols and c != "is_anomaly_candidate"]

    for bs_id, grp in df.groupby("BS"):
        grp = grp.sort_values("Time").drop_duplicates(subset=["Time"], keep="first")
        grp_indexed = grp.set_index("Time").asfreq(freq)
        grp_indexed["BS"] = bs_id

        # Fill static hardware attributes
        for col in static_cols:
            grp_indexed[col] = grp_indexed[col].ffill().bfill()

        # Fill minor dynamic telemetry gaps (up to 3h ffill + linear interpolation)
        for col in dynamic_num_cols:
            if grp_indexed[col].isnull().any():
                grp_indexed[col] = grp_indexed[col].ffill(limit=3).interpolate(method="linear", limit=6)

        if "is_anomaly_candidate" in grp_indexed.columns:
            grp_indexed["is_anomaly_candidate"] = grp_indexed["is_anomaly_candidate"].fillna(0).astype(int)

        grp_reset = grp_indexed.reset_index().rename(columns={"index": "Time"})

        # Strict assertion: every single step in this station must equal `freq`
        time_diffs = grp_reset["Time"].diff().dropna()
        assert (time_diffs == pd.Timedelta(freq)).all(), (
            f"Frequency inconsistency detected in Base Station {bs_id}!"
        )
        aligned_stations.append(grp_reset)

    result = pd.concat(aligned_stations, ignore_index=True)
    # Drop any station that still has unfillable NaNs in target Energy
    result = result.dropna(subset=["Energy"]).reset_index(drop=True)
    print(f"[OK] Task 2.9 (asfreq='{freq}'): Verified uniform 1h frequency across all {result['BS'].nunique()} Base Stations.")
    return result


def encode_categoricals_fixed(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Task 2.10: Applies deterministic, leak-free sorted integer mapping to categorical features
    and saves the lookup dictionary to JSON so Train/Val/Test and all models share identical IDs.
    """
    df = df.copy()
    mappings = {}

    # Preserve string ID for reference while adding integer-encoded `bs_idx`
    if "BS" in df.columns:
        unique_bs = sorted(df["BS"].dropna().unique().tolist())
        bs_map = {val: idx for idx, val in enumerate(unique_bs)}
        df["bs_idx"] = df["BS"].map(bs_map).astype("int32")
        mappings["bs_id"] = bs_map

    cat_cols = [c for c in ["RUType", "Mode"] if c in df.columns]
    for col in cat_cols:
        df[col] = df[col].fillna("Unknown").astype(str)
        # Natural sort so 'Type2' comes before 'Type10'
        unique_vals = sorted(
            df[col].unique().tolist(),
            key=lambda x: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", x)],
        )
        col_map = {val: idx for idx, val in enumerate(unique_vals)}
        df[col] = df[col].map(col_map).astype("int32")
        mappings[to_snake_case(col)] = col_map

    print(f"[OK] Task 2.10 (Fixed Categorical Mapping): Encoded {list(mappings.keys())} deterministically.")
    return df, mappings


def run_standardization_pipeline():
    os.makedirs("reports", exist_ok=True)

    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(f"Cleaned dataset not found at {INPUT_PATH}. Run data_cleaning.py first.")

    df = pd.read_parquet(INPUT_PATH)
    print(f"Loaded Cleaned Dataset: {df.shape[0]:,} rows x {df.shape[1]} columns")

    # Task 2.9: Frequency enforcement via asfreq('1h')
    df = enforce_station_frequency(df, freq=TARGET_FREQ)

    # Task 2.10: Fixed categorical mapping (leak-free & reproducible)
    df, cat_mappings = encode_categoricals_fixed(df)
    with open(MAPPING_PATH, "w", encoding="utf-8") as f:
        json.dump(cat_mappings, f, indent=2)
    print(f"[SAVED] Categorical mapping dictionary written to: {MAPPING_PATH}")

    # Task 2.11: Clean & standardize all column names to snake_case
    rename_dict = {col: to_snake_case(col) for col in df.columns}
    df = df.rename(columns=rename_dict)

    # Reorder primary identifier and target columns first for clarity
    lead_cols = [c for c in ["timestamp", "bs_id", "bs_idx", "energy_kwh"] if c in df.columns]
    other_cols = [c for c in df.columns if c not in lead_cols]
    df = df[lead_cols + other_cols].sort_values(["bs_id", "timestamp"]).reset_index(drop=True)

    print("\n[OK] Task 2.11 (snake_case Column Standardization):")
    for old_c, new_c in rename_dict.items():
        if old_c != new_c:
            print(f"   {old_c:<22} -> {new_c}")

    df.to_parquet(OUTPUT_PATH, index=False)
    print(f"\n[SAVED] Standardized dataset written to: {OUTPUT_PATH}")
    print(f"Final Standardized Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Final Columns: {list(df.columns)}")


if __name__ == "__main__":
    run_standardization_pipeline()