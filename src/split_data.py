import os
import numpy as np
import pandas as pd

from src.config import ENTITY_COL, TIME_COL, RANDOM_SEED

CLEAN_DATA_PATH = os.path.join("data", "processed", "clean.parquet")
SPLITS_DIR = os.path.join("data", "processed", "splits")


def run_data_splitting(unseen_ratio: float = 0.20):
    os.makedirs(SPLITS_DIR, exist_ok=True)
    df = pd.read_parquet(CLEAN_DATA_PATH)
    df[TIME_COL] = pd.to_datetime(df[TIME_COL])
    df = df.sort_values([ENTITY_COL, TIME_COL]).reset_index(drop=True)

    rng = np.random.default_rng(RANDOM_SEED)
    all_stations = np.sort(df[ENTITY_COL].unique())
    n_unseen = max(1, int(round(len(all_stations) * unseen_ratio)))
    unseen_stations = set(rng.choice(all_stations, size=n_unseen, replace=False))
    seen_stations = set(all_stations) - unseen_stations

    test_unseen = df[df[ENTITY_COL].isin(unseen_stations)].reset_index(drop=True)
    seen_df = df[df[ENTITY_COL].isin(seen_stations)].reset_index(drop=True)

    unique_times = np.sort(seen_df[TIME_COL].unique())
    t_train_end = unique_times[int(len(unique_times) * 0.70)]
    t_val_end = unique_times[int(len(unique_times) * 0.85)]

    train_df = seen_df[seen_df[TIME_COL] <= t_train_end].reset_index(drop=True)
    val_df = seen_df[(seen_df[TIME_COL] > t_train_end) & (seen_df[TIME_COL] <= t_val_end)].reset_index(drop=True)
    test_seen = seen_df[seen_df[TIME_COL] > t_val_end].reset_index(drop=True)

    train_df.to_parquet(os.path.join(SPLITS_DIR, "train.parquet"), index=False)
    val_df.to_parquet(os.path.join(SPLITS_DIR, "val.parquet"), index=False)
    test_seen.to_parquet(os.path.join(SPLITS_DIR, "test_seen.parquet"), index=False)
    test_unseen.to_parquet(os.path.join(SPLITS_DIR, "test_unseen.parquet"), index=False)
    print(f"[SPLITS] Saved train={train_df.shape}, val={val_df.shape}, test_seen={test_seen.shape}, test_unseen={test_unseen.shape}")


if __name__ == "__main__":
    run_data_splitting()