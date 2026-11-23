# src/data_cleaning.py — Tasks 2.4 to 2.8: Duplicates, Missing Values, Imputation & Outlier Handling
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

INPUT_PATH = os.path.join("data", "processed", "merged_5g_energy.parquet")
OUTPUT_PATH = os.path.join("data", "processed", "cleaned_5g_energy.parquet")
REPORTS_DIR = "reports"

# Thresholds documented for reproducibility
SHORT_GAP_LIMIT = 3        # <= 3 consecutive missing hours -> Forward-Fill (ffill)
MEDIUM_GAP_LIMIT = 12      # 4 to 12 consecutive missing hours -> Linear Interpolation
MAX_BS_MISSING_RATIO = 0.25  # Drop Base Stations missing > 25% of Energy or core features


def plot_missing_map(df: pd.DataFrame, save_path: str):
    """Generates a visual missingness heatmap across Base Stations and columns."""
    bs_missing = df.groupby("BS").apply(lambda g: g.isnull().mean() * 100)
    plt.figure(figsize=(14, max(6, len(bs_missing) * 0.18)))
    sns.heatmap(bs_missing, cmap="YlOrRd", cbar_kws={"label": "Missing %"}, vmin=0, vmax=100)
    plt.title("Missing Values Percentage Map per Base Station & Column")
    plt.xlabel("Features")
    plt.ylabel("Base Station (BS)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def impute_per_station(group: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    """
    Applies tiered time-series imputation per Base Station independently (prevents cross-station leakage):
    - Short gaps (<= 3h): Forward-Fill (ffill)
    - Medium gaps (4h to 12h): Time/Linear Interpolation
    - Remaining edge nulls at start of series: Backward-Fill (bfill) up to SHORT_GAP_LIMIT
    """
    group = group.sort_values("Time").copy()
    for col in numeric_cols:
        if group[col].isnull().any():
            # 1. Forward-fill short gaps (up to 3 consecutive hours)
            group[col] = group[col].ffill(limit=SHORT_GAP_LIMIT)
            # 2. Linear interpolation for medium gaps (up to 12 consecutive hours)
            group[col] = group[col].interpolate(method="linear", limit=MEDIUM_GAP_LIMIT, limit_direction="both")
            # 3. Small leading edge fill if first 1-3 timestamps were missing
            group[col] = group[col].bfill(limit=SHORT_GAP_LIMIT)
    return group


def run_cleaning_pipeline():
    os.makedirs(REPORTS_DIR, exist_ok=True)
    report_lines = []

    def log(msg=""):
        print(msg)
        report_lines.append(msg)

    log("=" * 80)
    log("5G POWER CONSUMPTION — DATA QUALITY, IMPUTATION & OUTLIER REPORT (TASKS 2.4–2.8)")
    log("=" * 80)

    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(f"Merged dataset not found at {INPUT_PATH}. Run merge_pipeline.py first.")

    df = pd.read_parquet(INPUT_PATH)
    initial_rows = len(df)
    initial_bs = df["BS"].nunique()
    log(f"Loaded Merged Dataset: {initial_rows:,} rows | {initial_bs:,} Base Stations")

    # -------------------------------------------------------------------------
    # TASK 2.4: Check & Remove Duplicates
    # -------------------------------------------------------------------------
    log("\n[TASK 2.4] DUPLICATES CHECK & REMOVAL")
    exact_dups = df.duplicated().sum()
    key_dups = df.duplicated(subset=["BS", "Time"]).sum()
    log(f" - Exact full-row duplicates : {exact_dups:,}")
    log(f" - Duplicate (BS, Time) keys : {key_dups:,}")

    df = df.drop_duplicates(subset=["BS", "Time"], keep="first").sort_values(["BS", "Time"]).reset_index(drop=True)
    log(f" - Rows after deduplication  : {len(df):,}")

    # Reindex each BS to a complete hourly grid so hidden time gaps become explicit NaNs
    full_grids = []
    for bs_id, grp in df.groupby("BS"):
        full_time = pd.date_range(grp["Time"].min(), grp["Time"].max(), freq="1h")
        grp_reindexed = grp.set_index("Time").reindex(full_time).rename_axis("Time").reset_index()
        grp_reindexed["BS"] = bs_id
        # Forward/backward fill static BS metadata columns
        for static_col in ["RUType", "Mode", "active_cells_count", "Antennas_sum", "Bandwidth_sum", "TXpower_mean", "Frequency_mean"]:
            if static_col in grp_reindexed.columns:
                grp_reindexed[static_col] = grp_reindexed[static_col].ffill().bfill()
        full_grids.append(grp_reindexed)
    df = pd.concat(full_grids, ignore_index=True)
    log(f" - Rows after hourly grid alignment (exposing time gaps): {len(df):,}")

    # -------------------------------------------------------------------------
    # TASK 2.5: Missing Values Analysis & Missing Map
    # -------------------------------------------------------------------------
    log("\n[TASK 2.5] MISSING VALUES ANALYSIS")
    col_missing = (df.isnull().mean() * 100).round(2)
    log(" - Missing % per column:")
    for col, pct in col_missing.items():
        if pct > 0:
            log(f"      {col:<22}: {pct:.2f}%")

    bs_energy_missing = df.groupby("BS")["Energy"].apply(lambda s: s.isnull().mean())
    log(f" - Base Stations with > 0% missing Energy : {(bs_energy_missing > 0).sum()}")
    log(f" - Base Stations with > {int(MAX_BS_MISSING_RATIO*100)}% missing Energy: {(bs_energy_missing > MAX_BS_MISSING_RATIO).sum()}")

    missing_map_path = os.path.join(REPORTS_DIR, "missing_values_map.png")
    plot_missing_map(df, missing_map_path)
    log(f" - Saved missingness heatmap to: {missing_map_path}")

    # -------------------------------------------------------------------------
    # TASK 2.6: Per-Station Missing Value Imputation & High-Missing Station Drop
    # -------------------------------------------------------------------------
    log("\n[TASK 2.6] PER-STATION MISSING VALUE IMPUTATION")
    valid_bs = bs_energy_missing[bs_energy_missing <= MAX_BS_MISSING_RATIO].index
    dropped_bs = set(df["BS"].unique()) - set(valid_bs)
    df = df[df["BS"].isin(valid_bs)].copy()
    log(f" - Dropped {len(dropped_bs)} Base Stations exceeding {int(MAX_BS_MISSING_RATIO*100)}% missing threshold: {sorted(list(dropped_bs))}")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df = df.groupby("BS", group_keys=False).apply(lambda g: impute_per_station(g, numeric_cols))

    # Drop any residual rows where target 'Energy' still couldn't be imputed (gaps > 12h)
    before_drop_na = len(df)
    df = df.dropna(subset=["Energy"]).reset_index(drop=True)
    log(f" - Residual rows dropped due to long gaps (> {MEDIUM_GAP_LIMIT}h): {before_drop_na - len(df):,}")
    log(f" - Documented Rule: <= {SHORT_GAP_LIMIT}h ffill | 4-{MEDIUM_GAP_LIMIT}h linear interpolation | >{int(MAX_BS_MISSING_RATIO*100)}% missing BS dropped.")

    # -------------------------------------------------------------------------
    # TASK 2.7: Outliers Inspection (Impossible Values + IQR & Z-Score)
    # -------------------------------------------------------------------------
    log("\n[TASK 2.7] OUTLIERS INSPECTION (IMPOSSIBLE VALUES + IQR / Z-SCORE)")
    neg_energy = (df["Energy"] < 0).sum()
    zero_energy = (df["Energy"] == 0).sum()
    log(f" - Impossible negative Energy (< 0) : {neg_energy:,}")
    log(f" - Zero Energy readings (== 0)      : {zero_energy:,}")

    if "load_mean" in df.columns:
        invalid_load = ((df["load_mean"] < 0) | (df["load_mean"] > 1.05)).sum()
        log(f" - Out-of-bounds load_mean (<0 or >1): {invalid_load:,}")

    # Statistical Outliers (IQR & Z-score) per Base Station for Energy
    def flag_stat_outliers(s: pd.Series):
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        iqr_mask = (s < (q1 - 3.0 * iqr)) | (s > (q3 + 3.0 * iqr))
        z_scores = (s - s.mean()) / (s.std() + 1e-8)
        z_mask = z_scores.abs() > 4.0
        return iqr_mask, z_mask

    iqr_flags, z_flags = zip(*[flag_stat_outliers(g["Energy"]) for _, g in df.groupby("BS")])
    df["is_iqr_outlier"] = pd.concat(iqr_flags).sort_index()
    df["is_zscore_outlier"] = pd.concat(z_flags).sort_index()
    log(f" - Statistical extreme points (3x IQR)  : {df['is_iqr_outlier'].sum():,} ({df['is_iqr_outlier'].mean()*100:.2f}%)")
    log(f" - Statistical extreme points (|Z| > 4) : {df['is_zscore_outlier'].sum():,} ({df['is_zscore_outlier'].mean()*100:.2f}%)")

    # -------------------------------------------------------------------------
    # TASK 2.8: Outlier Decision (Remove Physical Errors, Preserve True Anomalies)
    # -------------------------------------------------------------------------
    log("\n[TASK 2.8] OUTLIER HANDLING DECISION")
    rows_before_outlier_clean = len(df)
    # Remove strictly impossible physical sensor errors (negative energy, invalid load > 1.05 or < 0)
    valid_mask = df["Energy"] >= 0
    if "load_mean" in df.columns:
        valid_mask &= df["load_mean"].between(0.0, 1.05, inclusive="both") | df["load_mean"].isna()

    df = df[valid_mask].reset_index(drop=True)
    removed_errors = rows_before_outlier_clean - len(df)

    # Preserve high statistical spikes (true traffic/power anomalies) and expose boolean flag for Anomaly Detection module
    df["is_anomaly_candidate"] = (df["is_iqr_outlier"] | df["is_zscore_outlier"]).astype(int)
    df = df.drop(columns=["is_iqr_outlier", "is_zscore_outlier"])

    log(f" - Removed physically impossible sensor errors : {removed_errors:,} rows")
    log(f" - Preserved genuine statistical anomalies     : {df['is_anomaly_candidate'].sum():,} rows (flagged in 'is_anomaly_candidate')")
    log(f" - Final Clean Dataset Shape                   : {df.shape[0]:,} rows x {df.shape[1]} columns | {df['BS'].nunique()} Base Stations")

    # Save cleaned dataset & documented report
    df.to_parquet(OUTPUT_PATH, index=False)
    report_txt_path = os.path.join(REPORTS_DIR, "data_cleaning_report.txt")
    with open(report_txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print(f"\n[SAVED] Clean dataset written to: {OUTPUT_PATH}")
    print(f"[SAVED] Cleaning report written to: {report_txt_path}")


if __name__ == "__main__":
    run_cleaning_pipeline()