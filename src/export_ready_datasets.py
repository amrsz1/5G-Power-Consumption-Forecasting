import os
import pandas as pd

from src.config import ENTITY_COL, TIME_COL
from src.split_data import run_data_splitting, SPLITS_DIR
from src.feature_engineering import build_all_features
from src.scaling import fit_and_save_scalers, transform_split

READY_DIR = os.path.join("data", "processed", "ready")
WARMUP_HOURS = 168


def export_final_ready_datasets():
    print("=" * 75)
    print("BUILDING & EXPORTING FINAL MODEL-READY DATASETS (MEMBER B DELIVERABLE)")
    print("=" * 75)

    os.makedirs(READY_DIR, exist_ok=True)
    if not os.path.exists(os.path.join(SPLITS_DIR, "train.parquet")):
        run_data_splitting()

    train_raw = pd.read_parquet(os.path.join(SPLITS_DIR, "train.parquet"))
    val_raw = pd.read_parquet(os.path.join(SPLITS_DIR, "val.parquet"))
    test_seen_raw = pd.read_parquet(os.path.join(SPLITS_DIR, "test_seen.parquet"))
    test_unseen_raw = pd.read_parquet(os.path.join(SPLITS_DIR, "test_unseen.parquet"))

    # 1. Train split (drops initial 168h warmup)
    train_feat = build_all_features(train_raw.copy(), drop_initial_lag_nans=True)
    scaler_bundle = fit_and_save_scalers(train_feat)
    train_ready = transform_split(train_feat, bundle=scaler_bundle, scale_target=True)
    train_ready.to_parquet(os.path.join(READY_DIR, "train.parquet"), index=False)
    print(f"[SAVED] train.parquet       -> Shape: {train_ready.shape}")

    # 2. Val split with trailing 168h context from Train (no future leakage)
    val_cutoff = val_raw[TIME_COL].min()
    train_tail = train_raw.groupby(ENTITY_COL, group_keys=False).tail(WARMUP_HOURS)
    val_with_ctx = pd.concat([train_tail, val_raw], ignore_index=True).sort_values([ENTITY_COL, TIME_COL])
    val_feat = build_all_features(val_with_ctx, drop_initial_lag_nans=False)
    val_feat = val_feat[val_feat[TIME_COL] >= val_cutoff].dropna().reset_index(drop=True)
    val_ready = transform_split(val_feat, bundle=scaler_bundle, scale_target=True)
    val_ready.to_parquet(os.path.join(READY_DIR, "val.parquet"), index=False)
    print(f"[SAVED] val.parquet         -> Shape: {val_ready.shape}")

    # 3. Test-Seen split with trailing 168h context from Val/Train
    test_cutoff = test_seen_raw[TIME_COL].min()
    prior_hist = pd.concat([train_raw, val_raw], ignore_index=True).sort_values([ENTITY_COL, TIME_COL])
    prior_tail = prior_hist.groupby(ENTITY_COL, group_keys=False).tail(WARMUP_HOURS)
    test_with_ctx = pd.concat([prior_tail, test_seen_raw], ignore_index=True).sort_values([ENTITY_COL, TIME_COL])
    test_feat = build_all_features(test_with_ctx, drop_initial_lag_nans=False)
    test_feat = test_feat[test_feat[TIME_COL] >= test_cutoff].dropna().reset_index(drop=True)
    test_ready = transform_split(test_feat, bundle=scaler_bundle, scale_target=True)
    test_ready.to_parquet(os.path.join(READY_DIR, "test_seen.parquet"), index=False)
    print(f"[SAVED] test_seen.parquet   -> Shape: {test_ready.shape}")

    # 4. Test-Unseen split (unseen stations, drops initial 168h warmup)
    unseen_feat = build_all_features(test_unseen_raw.copy(), drop_initial_lag_nans=True)
    unseen_ready = transform_split(unseen_feat, bundle=scaler_bundle, scale_target=True)
    unseen_ready.to_parquet(os.path.join(READY_DIR, "test_unseen.parquet"), index=False)
    print(f"[SAVED] test_unseen.parquet -> Shape: {unseen_ready.shape}")


if __name__ == "__main__":
    export_final_ready_datasets()