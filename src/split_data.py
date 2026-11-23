# src/split_data.py — Tasks 4.1 & 4.2: Station-Level (80/20) & Chronological (Train/Val/Test) Split
import os
import json
import numpy as np
import pandas as pd
from src.config import (
    CLEAN_DATA_PATH if False else os.path.join("data", "processed", "clean.parquet"),
    ENTITY_COL,
    TIME_COL,
    RANDOM_SEED,
    SEEN_STATION_RATIO,
    TRAIN_TIME_RATIO,
    VAL_TIME_RATIO,
    TRAIN_END_DATE,
    VAL_END_DATE,
)

SPLITS_DIR = os.path.join("data", "processed", "splits")
STATION_SPLIT_JSON = os.path.join("reports", "station_splits.json")


def run_data_splitting():
    os.makedirs(SPLITS_DIR, exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    if not os.path.exists(CLEAN_DATA_PATH):
        raise FileNotFoundError(f"Clean dataset not found at '{CLEAN_DATA_PATH}'. Run Phase 2 first.")

    df = pd.read_parquet(CLEAN_DATA_PATH)
    df[TIME_COL] = pd.to_datetime(df[TIME_COL])
    df = df.sort_values([ENTITY_COL, TIME_COL]).reset_index(drop=True)

    # -------------------------------------------------------------------------
    # TASK 4.2: Deterministic 80% Seen / 20% Unseen Station Split
    # -------------------------------------------------------------------------
    all_stations = np.array(sorted(df[ENTITY_COL].unique()))
    rng = np.random.default_rng(RANDOM_SEED)
    shuffled_stations = rng.permutation(all_stations)

    n_seen = int(len(shuffled_stations) * SEEN_STATION_RATIO)
    seen_stations = sorted(shuffled_stations[:n_seen].tolist())
    unseen_stations = sorted(shuffled_stations[n_seen:].tolist())

    seen_df = df[df[ENTITY_COL].isin(seen_stations)].copy()
    unseen_df = df[df[ENTITY_COL].isin(unseen_stations)].copy()

    # -------------------------------------------------------------------------
    # TASK 4.1: Chronological Train / Val / Test Split on Seen Stations
    # -------------------------------------------------------------------------
    unique_times = np.sort(seen_df[TIME_COL].unique())
    if TRAIN_END_DATE and VAL_END_DATE:
        train_cutoff = pd.to_datetime(TRAIN_END_DATE)
        val_cutoff = pd.to_datetime(VAL_END_DATE)
    else:
        n_times = len(unique_times)
        train_cutoff = pd.to_datetime(unique_times[int(n_times * TRAIN_TIME_RATIO) - 1])
        val_cutoff = pd.to_datetime(unique_times[int(n_times * (TRAIN_TIME_RATIO + VAL_TIME_RATIO)) - 1])

    train_df = seen_df[seen_df[TIME_COL] <= train_cutoff].reset_index(drop=True)
    val_df = seen_df[(seen_df[TIME_COL] > train_cutoff) & (seen_df[TIME_COL] <= val_cutoff)].reset_index(drop=True)
    test_seen_df = seen_df[seen_df[TIME_COL] > val_cutoff].reset_index(drop=True)
    test_unseen_df = unseen_df.reset_index(drop=True)

    # Save splits to parquet
    train_df.to_parquet(os.path.join(SPLITS_DIR, "train.parquet"), index=False)
    val_df.to_parquet(os.path.join(SPLITS_DIR, "val.parquet"), index=False)
    test_seen_df.to_parquet(os.path.join(SPLITS_DIR, "test_seen.parquet"), index=False)
    test_unseen_df.to_parquet(os.path.join(SPLITS_DIR, "test_unseen.parquet"), index=False)

    # Save exact station ID lists & cutoff timestamps for team reproducibility
    split_metadata = {
        "random_seed": RANDOM_SEED,
        "seen_station_ratio": SEEN_STATION_RATIO,
        "total_stations": len(all_stations),
        "seen_stations_count": len(seen_stations),
        "unseen_stations_count": len(unseen_stations),
        "chronological_cutoffs": {
            "timeline_start": str(pd.to_datetime(unique_times[0])),
            "train_end": str(train_cutoff),
            "val_end": str(val_cutoff),
            "timeline_end": str(pd.to_datetime(unique_times[-1])),
        },
        "row_counts": {
            "train": len(train_df),
            "val": len(val_df),
            "test_seen": len(test_seen_df),
            "test_unseen": len(test_unseen_df),
        },
        "seen_station_ids": seen_stations,
        "unseen_station_ids": unseen_stations,
    }

    with open(STATION_SPLIT_JSON, "w", encoding="utf-8") as f:
        json.dump(split_metadata, f, indent=2)

    print("=" * 72)
    print("DATA SPLITTING SUMMARY (TASKS 4.1 & 4.2)")
    print("=" * 72)
    print(f"Total Stations : {len(all_stations)} -> Seen: {len(seen_stations)} (80%) | Unseen: {len(unseen_stations)} (20%)")
    print(f"Train Period   : {unique_times[0]}  -->  {train_cutoff} ({len(train_df):,} rows)")
    print(f"Val Period     : > {train_cutoff}  -->  {val_cutoff} ({len(val_df):,} rows)")
    print(f"Test Period    : > {val_cutoff}  -->  {unique_times[-1]} ({len(test_seen_df):,} rows)")
    print(f"Unseen Test    : Full timeline across {len(unseen_stations)} unseen stations ({len(test_unseen_df):,} rows)")
    print(f"\n[SAVED] Station IDs & split dates written to: {STATION_SPLIT_JSON}")
    print(f"[SAVED] Parquet splits written under: {SPLITS_DIR}/")


if __name__ == "__main__":
    run_data_splitting()