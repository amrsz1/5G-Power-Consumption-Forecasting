# src/export_ready_datasets.py — Export Final Model-Ready Datasets:
# train.parquet, val.parquet, test.parquet, unseen_stations.parquet
import os
import pandas as pd
from src.config import ENTITY_COL, TIME_COL, TARGET_COL
from src.split_data import run_data_splitting
from src.feature_engineering import build_all_features
from src.scaling import fit_and_save_scalers, transform_split, SCALER_BUNDLE_PATH

SPLITS_DIR = os.path.join("data", "processed", "splits")
READY_DIR = os.path.join("data", "processed", "ready")
SUMMARY_MD = os.path.join("reports", "ready_datasets_summary.md")

# Mapping from internal split names to final standardized deliverable filenames
FINAL_FILE_MAP = {
    "train": "train.parquet",
    "val": "val.parquet",
    "test_seen": "test.parquet",
    "test_unseen": "unseen_stations.parquet",
}


def validate_ready_dataframe(df: pd.DataFrame, split_label: str):
    """Runs strict integrity assertions before exporting final Parquet deliverables."""
    assert len(df) > 0, f"[{split_label}] DataFrame is empty!"
    assert df[TARGET_COL].isnull().sum() == 0, f"[{split_label}] Target '{TARGET_COL}' contains NaNs!"
    assert df.duplicated(subset=[ENTITY_COL, TIME_COL]).sum() == 0, (
        f"[{split_label}] Duplicate ({ENTITY_COL}, {TIME_COL}) keys detected!"
    )
    # Check per-station chronological order
    is_sorted = df.groupby(ENTITY_COL)[TIME_COL].is_monotonic_increasing.all()
    assert is_sorted, f"[{split_label}] Timestamps are not strictly sorted inside each station!"


def export_final_ready_datasets():
    os.makedirs(READY_DIR, exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    # 1. Ensure raw splits exist (run Task 4.1 & 4.2 if needed)
    if not os.path.exists(os.path.join(SPLITS_DIR, "train.parquet")):
        print("[INFO] Base splits not found. Running split_data.py first...")
        run_data_splitting()

    # 2. Build features per split (Tasks 4.3–4.7) & Fit Scaler strictly on Train (Task 4.8)
    print("=" * 75)
    print("BUILDING & EXPORTING FINAL MODEL-READY DATASETS (MEMBER B DELIVERABLE)")
    print("=" * 75)

    train_raw = pd.read_parquet(os.path.join(SPLITS_DIR, "train.parquet"))
    train_feat = build_all_features(train_raw, drop_initial_lag_nans=True)
    scaler_bundle = fit_and_save_scalers(train_feat, scaler_path=SCALER_BUNDLE_PATH)

    summary_rows = []

    for internal_name, out_filename in FINAL_FILE_MAP.items():
        in_path = os.path.join(SPLITS_DIR, f"{internal_name}.parquet")
        if not os.path.exists(in_path):
            raise FileNotFoundError(f"Missing split file: {in_path}")

        if internal_name == "train":
            df_feat = train_feat
        else:
            df_split = pd.read_parquet(in_path)
            # Drop initial warm-up NaNs in evaluation splits for clean tabular & sequence alignment
            df_feat = build_all_features(df_split, drop_initial_lag_nans=True)

        # Apply Train-fitted scaler without refitting
        df_ready = transform_split(df_feat, bundle=scaler_bundle, scale_target=True)
        df_ready = df_ready.sort_values([ENTITY_COL, TIME_COL]).reset_index(drop=True)

        # Strict quality check
        validate_ready_dataframe(df_ready, split_label=out_filename)

        out_path = os.path.join(READY_DIR, out_filename)
        df_ready.to_parquet(out_path, index=False)
        size_mb = os.path.getsize(out_path) / (1024 ** 2)

        print(
            f"[SAVED] {out_filename:<25} -> Shape: {df_ready.shape[0]:>7,} x {df_ready.shape[1]:<2} | "
            f"Stations: {df_ready[ENTITY_COL].nunique():<3} | Size: {size_mb:.2f} MB"
        )

        summary_rows.append({
            "Deliverable File": f"`data/processed/ready/{out_filename}`",
            "Rows": f"{df_ready.shape[0]:,}",
            "Columns": df_ready.shape[1],
            "Stations (`bs_id`)": df_ready[ENTITY_COL].nunique(),
            "Start Time": str(df_ready[TIME_COL].min()),
            "End Time": str(df_ready[TIME_COL].max()),
            "Size (MB)": f"{size_mb:.2f}",
        })

    # Generate concise summary report for Teams C & D
    summary_df = pd.DataFrame(summary_rows)
    md_content = [
        "# Model-Ready Datasets Summary (Member B Final Deliverable)",
        "",
        "All four standardized Parquet datasets have passed chronological sorting, per-station feature engineering, leak-free `StandardScaler` transformation (fit on `train` only), and zero-NaN validation:",
        "",
        summary_df.to_markdown(index=False),
        "",
        "## Usage Notes for Modeling Teams (C & D)",
        "- **Tabular ML Models (LightGBM / XGBoost / CatBoost / Ridge):** Use `energy_kwh` (or `energy_kwh_raw`) as target and exclude `timestamp`, `bs_id`, `energy_kwh_scaled`, and `is_anomaly_candidate` from input features.",
        "- **Deep Learning Models (LSTM / GRU / Transformer):** Feed into `src/windowing.py` to generate `(samples, 48, features)` and `(samples, 24)` tensors.",
    ]

    with open(SUMMARY_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md_content))

    print(f"\n[SAVED] Ready datasets summary written to: {SUMMARY_MD}")


if __name__ == "__main__":
    export_final_ready_datasets()