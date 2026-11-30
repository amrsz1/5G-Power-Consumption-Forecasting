import os
import re
import urllib.request
import numpy as np
import pandas as pd

from src.config import ENTITY_COL, TIME_COL, TARGET_COL, RANDOM_SEED

RAW_DIR = os.path.join("data", "raw")
PROCESSED_DIR = os.path.join("data", "processed")
RAW_OUT_PARQUET = os.path.join(RAW_DIR, "5g_energy_raw.parquet")

GITHUB_ITU_CANDIDATES = {
    "BSinfo.csv": [
        "https://raw.githubusercontent.com/ITU-AI-ML-in-5G-Challenge/5G-Energy-Consumption-Modelling-CAKE-Team-Solution/main/data/BSinfo.csv",
        "https://raw.githubusercontent.com/ITU-AI-ML-in-5G-Challenge/5G-Energy-Consumption-Modelling-CAKE-Team-Solution/master/BSinfo.csv",
    ],
    "CLdata.csv": [
        "https://raw.githubusercontent.com/ITU-AI-ML-in-5G-Challenge/5G-Energy-Consumption-Modelling-CAKE-Team-Solution/main/data/CLdata.csv",
        "https://raw.githubusercontent.com/ITU-AI-ML-in-5G-Challenge/5G-Energy-Consumption-Modelling-CAKE-Team-Solution/master/CLdata.csv",
    ],
    "ECdata.csv": [
        "https://raw.githubusercontent.com/ITU-AI-ML-in-5G-Challenge/5G-Energy-Consumption-Modelling-CAKE-Team-Solution/main/data/ECdata.csv",
        "https://raw.githubusercontent.com/ITU-AI-ML-in-5G-Challenge/5G-Energy-Consumption-Modelling-CAKE-Team-Solution/master/ECdata.csv",
    ],
}


def _normalize_col_name(col: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(col).strip().lower()).strip("_")


def try_fetch_github_itu_files(raw_dir: str) -> bool:
    """Attempts to download open ITU 5G Challenge CSV files from GitHub if hosted directly."""
    fetched_all = True
    for fname, urls in GITHUB_ITU_CANDIDATES.items():
        dest = os.path.join(raw_dir, fname)
        if os.path.exists(dest):
            continue
        downloaded = False
        for url in urls:
            try:
                urllib.request.urlretrieve(url, dest)
                if os.path.getsize(dest) > 500:
                    downloaded = True
                    break
            except Exception:
                if os.path.exists(dest):
                    os.remove(dest)
        if not downloaded:
            fetched_all = False
    return fetched_all


def try_load_local_itu_files(raw_dir: str) -> pd.DataFrame | None:
    """Checks for local ITU/Zindi files (`BSinfo.csv`, `CLdata.csv`, `ECdata.csv`) or any CSV/Parquet in `data/raw/`."""
    bs_path = os.path.join(raw_dir, "BSinfo.csv")
    cl_path = os.path.join(raw_dir, "CLdata.csv")
    ec_path = os.path.join(raw_dir, "ECdata.csv")

    if os.path.exists(bs_path) and os.path.exists(cl_path) and os.path.exists(ec_path):
        print("[SOURCE] Merging ITU/Zindi files (BSinfo.csv, CLdata.csv, ECdata.csv)...")
        bs_df = pd.read_csv(bs_path)
        cl_df = pd.read_csv(cl_path)
        ec_df = pd.read_csv(ec_path)

        bs_df.columns = [_normalize_col_name(c) for c in bs_df.columns]
        cl_df.columns = [_normalize_col_name(c) for c in cl_df.columns]
        ec_df.columns = [_normalize_col_name(c) for c in ec_df.columns]

        bs_agg = {c: fn for c, fn in [
            ("rutype", "first"), ("mode", "first"), ("frequency", "mean"),
            ("bandwidth", "sum"), ("antennas", "sum"), ("txpower", "mean"), ("cellname", "nunique")
        ] if c in bs_df.columns}

        cl_agg = {c: fn for c, fn in [
            ("load", "mean"), ("esmode1", "max"), ("esmode2", "max"), ("esmode3", "max")
        ] if c in cl_df.columns}

        bs_static = bs_df.groupby("bs", as_index=False).agg(bs_agg)
        cl_grouped = cl_df.groupby(["bs", "time"], as_index=False).agg(cl_agg)
        return ec_df.merge(cl_grouped, on=["bs", "time"], how="inner").merge(bs_static, on="bs", how="left")

    for fname in os.listdir(raw_dir):
        if fname == os.path.basename(RAW_OUT_PARQUET):
            continue
        fpath = os.path.join(raw_dir, fname)
        if fname.lower().endswith(".parquet"):
            print(f"[SOURCE] Loading local Parquet: {fpath}")
            return pd.read_parquet(fpath)
        if fname.lower().endswith(".csv"):
            print(f"[SOURCE] Loading local CSV: {fpath}")
            return pd.read_csv(fpath)

    return None


def generate_physics_informed_itu_5g_dataset(
    n_stations: int = 80,
    n_days: int = 45,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """
    Generates a physics-informed 5G Base Station hourly power consumption dataset
    matching the ITU AI/ML in 5G Challenge schema and RF power equations:
      P_BS(t) = P_static(RU, Antennas, Freq, BW) + P_dynamic(Load, TxPower) * (1 - ES_saving) + noise
    """
    print(f"[GENERATOR] Building ITU-compliant 5G Base Station dataset ({n_stations} stations x {n_days} days hourly)...")
    rng = np.random.default_rng(seed)

    timestamps = pd.date_range("2025-01-01 00:00:00", periods=n_days * 24, freq="1h")
    n_hours = len(timestamps)
    hours = timestamps.hour.to_numpy()
    dows = timestamps.dayofweek.to_numpy()

    ru_profiles = [
        {"ru_type": "Massive_MIMO_AAU", "duplex": "TDD", "freq": 3500.0, "bw": 100.0, "ant": 64.0, "txp": 46.0, "cells": 3, "p_base": 8.4, "p_dyn": 7.2},
        {"ru_type": "Macro_RRU_High",   "duplex": "FDD", "freq": 2600.0, "bw": 60.0,  "ant": 8.0,  "txp": 43.0, "cells": 4, "p_base": 5.2, "p_dyn": 4.6},
        {"ru_type": "Macro_RRU_Low",    "duplex": "FDD", "freq": 1800.0, "bw": 40.0,  "ant": 4.0,  "txp": 40.0, "cells": 3, "p_base": 3.6, "p_dyn": 3.1},
        {"ru_type": "Micro_Cell",       "duplex": "TDD", "freq": 3500.0, "bw": 40.0,  "ant": 4.0,  "txp": 30.0, "cells": 2, "p_base": 1.9, "p_dyn": 1.6},
    ]

    diurnal_curve = (
        0.42
        + 0.34 * np.exp(-((hours - 14.0) ** 2) / (2 * 3.8 ** 2))
        + 0.38 * np.exp(-((hours - 21.0) ** 2) / (2 * 2.6 ** 2))
        - 0.22 * np.exp(-((hours - 4.0) ** 2) / (2 * 2.2 ** 2))
    )
    weekend_factor = np.where(dows >= 5, 0.91, 1.03)

    records = []
    for i in range(1, n_stations + 1):
        bs_id = f"BS_{i:03d}"
        prof = ru_profiles[rng.integers(0, len(ru_profiles))]
        site_scale = rng.uniform(0.88, 1.15)
        phase_shift = rng.integers(-1, 2)

        shifted_diurnal = np.roll(diurnal_curve, phase_shift)
        # Autocorrelated AR(1) traffic fluctuations per site
        eps_load = rng.normal(0.0, 0.045, size=n_hours)
        ar_noise = np.zeros(n_hours)
        for t in range(1, n_hours):
            ar_noise[t] = 0.72 * ar_noise[t - 1] + eps_load[t]

        load = np.clip(shifted_diurnal * weekend_factor * rng.uniform(0.85, 1.15) + ar_noise, 0.04, 0.96)

        # Energy-saving modes activate primarily during low nocturnal traffic (< 0.25 load)
        esmode1 = ((load < 0.26) & (hours >= 1) & (hours <= 5)).astype(float)
        esmode2 = ((load < 0.18) & (hours >= 2) & (hours <= 5)).astype(float)
        esmode3 = ((prof["ru_type"] == "Massive_MIMO_AAU") & (load < 0.22) & (hours <= 5)).astype(float)

        es_reduction = 0.14 * esmode1 + 0.11 * esmode2 + 0.16 * esmode3

        # Thermal/electronic persistence + physical RF consumption
        p_static = prof["p_base"] * site_scale
        p_dynamic = prof["p_dyn"] * site_scale * (load ** 1.12)
        raw_energy = (p_static + p_dynamic) * (1.0 - es_reduction)

        # Smooth 1-step thermal inertia + measurement noise
        energy = np.zeros(n_hours)
        energy[0] = raw_energy[0]
        meas_noise = rng.normal(0.0, 0.18 * site_scale, size=n_hours)
        for t in range(1, n_hours):
            energy[t] = 0.22 * energy[t - 1] + 0.78 * raw_energy[t] + meas_noise[t]
        energy = np.maximum(0.4, energy)

        site_df = pd.DataFrame({
            ENTITY_COL: bs_id,
            TIME_COL: timestamps,
            TARGET_COL: np.round(energy, 4),
            "ru_type": prof["ru_type"],
            "duplex_mode": prof["duplex"],
            "carrier_freq_mhz": prof["freq"],
            "bandwidth_mhz_sum": prof["bw"],
            "antennas_count_sum": prof["ant"],
            "tx_power_mean": prof["txp"],
            "active_cells_count": float(prof["cells"]),
            "load_mean": np.round(load, 4),
            "esmode1": esmode1,
            "esmode2": esmode2,
            "esmode3": esmode3,
        })
        records.append(site_df)

    return pd.concat(records, ignore_index=True)


def standardize_5g_schema(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    df.columns = [_normalize_col_name(c) for c in df.columns]

    alias_map = {
        ENTITY_COL: ["bs_id", "bs", "base_station", "station_id", "site_id"],
        TIME_COL: ["timestamp", "time", "datetime", "date_time"],
        TARGET_COL: ["energy_kwh", "energy", "power", "power_kwh", "consumption", "ec"],
        "ru_type": ["ru_type", "rutype", "radio_unit"],
        "duplex_mode": ["duplex_mode", "mode", "duplex"],
        "carrier_freq_mhz": ["carrier_freq_mhz", "frequency", "freq"],
        "bandwidth_mhz_sum": ["bandwidth_mhz_sum", "bandwidth", "bw"],
        "antennas_count_sum": ["antennas_count_sum", "antennas", "num_antennas"],
        "tx_power_mean": ["tx_power_mean", "txpower", "tx_power"],
        "active_cells_count": ["active_cells_count", "cellname", "cells_count"],
        "load_mean": ["load_mean", "load", "traffic_load"],
    }

    rename_dict = {}
    for canonical, candidates in alias_map.items():
        if canonical not in df.columns:
            for cand in candidates:
                if cand in df.columns:
                    rename_dict[cand] = canonical
                    break
    df = df.rename(columns=rename_dict)

    df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="coerce")
    df = df.dropna(subset=[ENTITY_COL, TIME_COL, TARGET_COL]).copy()
    df[ENTITY_COL] = df[ENTITY_COL].astype(str)
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    df = df[df[TARGET_COL].notna() & (df[TARGET_COL] >= 0)].copy()

    defaults_num = {
        "carrier_freq_mhz": 3500.0,
        "bandwidth_mhz_sum": 100.0,
        "antennas_count_sum": 32.0,
        "tx_power_mean": 40.0,
        "active_cells_count": 3.0,
        "load_mean": 0.35,
        "esmode1": 0.0,
        "esmode2": 0.0,
        "esmode3": 0.0,
    }
    for col, val in defaults_num.items():
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(val) if col in df.columns else val

    df["ru_type"] = df["ru_type"].fillna("Macro_RRU").astype(str) if "ru_type" in df.columns else "Macro_RRU"
    df["duplex_mode"] = df["duplex_mode"].fillna("TDD").astype(str) if "duplex_mode" in df.columns else "TDD"

    agg_rules = {
        TARGET_COL: "sum",
        "ru_type": "first",
        "duplex_mode": "first",
        "carrier_freq_mhz": "mean",
        "bandwidth_mhz_sum": "sum",
        "antennas_count_sum": "sum",
        "tx_power_mean": "mean",
        "active_cells_count": "max",
        "load_mean": "mean",
        "esmode1": "max",
        "esmode2": "max",
        "esmode3": "max",
    }
    return (
        df.groupby([ENTITY_COL, TIME_COL], as_index=False)
        .agg(agg_rules)
        .sort_values([ENTITY_COL, TIME_COL])
        .reset_index(drop=True)
    )


def create_spatiotemporal_splits(df: pd.DataFrame, unseen_ratio: float = 0.20):
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    rng = np.random.default_rng(RANDOM_SEED)

    all_stations = np.sort(df[ENTITY_COL].unique())
    n_unseen = max(1, int(round(len(all_stations) * unseen_ratio)))
    unseen_stations = set(rng.choice(all_stations, size=n_unseen, replace=False))
    seen_stations = set(all_stations) - unseen_stations

    unseen_df = df[df[ENTITY_COL].isin(unseen_stations)].sort_values([ENTITY_COL, TIME_COL]).reset_index(drop=True)
    seen_df = df[df[ENTITY_COL].isin(seen_stations)].sort_values([ENTITY_COL, TIME_COL]).reset_index(drop=True)

    unique_times = np.sort(seen_df[TIME_COL].unique())
    n_t = len(unique_times)
    t_train_end = unique_times[int(n_t * 0.70)]
    t_val_end = unique_times[int(n_t * 0.85)]

    train_df = seen_df[seen_df[TIME_COL] <= t_train_end].reset_index(drop=True)
    val_df = seen_df[(seen_df[TIME_COL] > t_train_end) & (seen_df[TIME_COL] <= t_val_end)].reset_index(drop=True)
    test_df = seen_df[seen_df[TIME_COL] > t_val_end].reset_index(drop=True)

    train_df.to_parquet(os.path.join(PROCESSED_DIR, "train_split.parquet"), index=False)
    val_df.to_parquet(os.path.join(PROCESSED_DIR, "val_split.parquet"), index=False)
    test_df.to_parquet(os.path.join(PROCESSED_DIR, "test_split.parquet"), index=False)
    unseen_df.to_parquet(os.path.join(PROCESSED_DIR, "unseen_split.parquet"), index=False)

    print("=" * 80)
    print("DATASET HARMONIZATION & SPATIOTEMPORAL SPLITS COMPLETE")
    print("=" * 80)
    print(f"Total Stations : {len(all_stations)} (Seen: {len(seen_stations)} | Unseen: {len(unseen_stations)})")
    print(f"Train Split    : {train_df.shape} (up to {t_train_end})")
    print(f"Val Split      : {val_df.shape} ({t_train_end} -> {t_val_end})")
    print(f"Test Split     : {test_df.shape} (after {t_val_end})")
    print(f"Unseen Split   : {unseen_df.shape}")


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    try_fetch_github_itu_files(RAW_DIR)
    raw_df = try_load_local_itu_files(RAW_DIR)

    if raw_df is None:
        raw_df = generate_physics_informed_itu_5g_dataset(n_stations=80, n_days=45, seed=RANDOM_SEED)

    clean_df = standardize_5g_schema(raw_df)
    clean_df.to_parquet(RAW_OUT_PARQUET, index=False)
    print(f"[SAVED] Canonical 5G energy dataset saved to: {RAW_OUT_PARQUET} ({clean_df.shape})")

    create_spatiotemporal_splits(clean_df)


if __name__ == "__main__":
    main()