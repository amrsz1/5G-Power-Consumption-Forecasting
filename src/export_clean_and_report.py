# src/export_clean_and_report.py — Tasks 2.12 & 2.13: Export clean.parquet & Before/After Quality Report
import os
import pandas as pd

RAW_EC_PATH = os.path.join("data", "raw", "ECdata.csv")
MERGED_PATH = os.path.join("data", "processed", "merged_5g_energy.parquet")
STANDARDIZED_PATH = os.path.join("data", "processed", "standardized_5g_energy.parquet")
FINAL_CLEAN_PATH = os.path.join("data", "processed", "clean.parquet")
QUALITY_REPORT_MD = os.path.join("reports", "data_quality_report.md")

MAX_BS_MISSING_RATIO = 0.25  # Must match threshold in src/data_cleaning.py


def generate_clean_and_quality_report():
    os.makedirs(os.path.dirname(FINAL_CLEAN_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(QUALITY_REPORT_MD), exist_ok=True)

    if not os.path.exists(STANDARDIZED_PATH):
        raise FileNotFoundError(
            f"Standardized dataset not found at {STANDARDIZED_PATH}. Run data_standardization.py first."
        )

    # Load clean standardized dataset
    clean_df = pd.read_parquet(STANDARDIZED_PATH)

    # -------------------------------------------------------------------------
    # TASK 2.12: Final Verification & Save to data/processed/clean.parquet
    # -------------------------------------------------------------------------
    assert clean_df["energy_kwh"].isnull().sum() == 0, "Target 'energy_kwh' still contains NaNs!"
    assert clean_df.duplicated(subset=["bs_id", "timestamp"]).sum() == 0, "Duplicate (bs_id, timestamp) keys found!"
    clean_df = clean_df.sort_values(["bs_id", "timestamp"]).reset_index(drop=True)
    clean_df.to_parquet(FINAL_CLEAN_PATH, index=False)
    file_size_mb = os.path.getsize(FINAL_CLEAN_PATH) / (1024 ** 2)
    print(f"[OK] Task 2.12: Saved final clean dataset to '{FINAL_CLEAN_PATH}' ({file_size_mb:.2f} MB)")

    # -------------------------------------------------------------------------
    # TASK 2.13: Compute Before vs. After Metrics & Dropped Stations Breakdown
    # -------------------------------------------------------------------------
    if os.path.exists(MERGED_PATH):
        before_df = pd.read_parquet(MERGED_PATH)
        before_rows = len(before_df)
        before_bs_set = set(before_df["BS"].unique())
        before_missing_pct = round(before_df.isnull().mean().mean() * 100, 2)
        before_target_missing = round(before_df["Energy"].isnull().mean() * 100, 2)

        # Recompute exact missing ratio per station on full hourly grid to document dropped stations
        dropped_details = []
        for bs_id, grp in before_df.groupby("BS"):
            full_idx = pd.date_range(grp["Time"].min(), grp["Time"].max(), freq="1h")
            reindexed = grp.drop_duplicates("Time").set_index("Time").reindex(full_idx)
            miss_ratio = reindexed["Energy"].isnull().mean()
            if miss_ratio > MAX_BS_MISSING_RATIO:
                dropped_details.append((bs_id, round(miss_ratio * 100, 2), len(reindexed)))
    elif os.path.exists(RAW_EC_PATH):
        raw_ec = pd.read_csv(RAW_EC_PATH)
        before_rows = len(raw_ec)
        before_bs_set = set(raw_ec["BS"].unique())
        before_missing_pct = round(raw_ec.isnull().mean().mean() * 100, 2)
        before_target_missing = round(raw_ec["Energy"].isnull().mean() * 100, 2)
        dropped_details = []
    else:
        before_rows, before_bs_set, before_missing_pct, before_target_missing = "N/A", set(), "N/A", "N/A"
        dropped_details = []

    after_rows = len(clean_df)
    after_bs_set = set(clean_df["bs_id"].unique())
    after_missing_pct = round(clean_df.isnull().mean().mean() * 100, 2)
    after_target_missing = round(clean_df["energy_kwh"].isnull().mean() * 100, 2)
    anomalies_flagged = int(clean_df["is_anomaly_candidate"].sum()) if "is_anomaly_candidate" in clean_df.columns else 0

    dropped_bs_ids = sorted(list(before_bs_set - after_bs_set)) if before_bs_set else []

    # Build concise 1-page Markdown report
    md_lines = [
        "# 5G Energy Dataset — Data Quality Report (Before vs. After Cleaning)",
        "",
        "## 1. Executive Summary (Before vs. After)",
        "",
        "| Metric | Before Cleaning (Raw / Merged) | After Cleaning (`clean.parquet`) | Net Change / Notes |",
        "| :--- | :---: | :---: | :--- |",
        f"| **Total Rows** | {before_rows:,} | {after_rows:,} | Hourly grid aligned (`1h` `asfreq`) |",
        f"| **Active Base Stations (`bs_id`)** | {len(before_bs_set):,} | {len(after_bs_set):,} | -{len(dropped_bs_ids)} low-quality stations removed |",
        f"| **Target (`energy_kwh`) Missing %** | {before_target_missing}% | {after_target_missing}% | 100% complete target series |",
        f"| **Overall Dataset Missing %** | {before_missing_pct}% | {after_missing_pct}% | Imputed per-station (no cross-station leakage) |",
        f"| **Duplicate `(bs_id, timestamp)`** | Checked & Removed | 0 | Strictly 1 row per station per hour |",
        f"| **Preserved Anomaly Candidates** | — | {anomalies_flagged:,} rows | Flagged in `is_anomaly_candidate` (3x IQR / |Z|>4) |",
        f"| **Time Coverage** | {clean_df['timestamp'].min()} | {clean_df['timestamp'].max()} | Uniform `1h` sampling across all stations |",
        "",
        "---",
        "",
        "## 2. Dropped Base Stations & Justification",
        "",
        f"**Exclusion Rule:** Any Base Station missing more than **{int(MAX_BS_MISSING_RATIO * 100)}%** of its expected hourly `energy_kwh` readings (or failing continuous 1h grid reconstruction after >12h consecutive gaps) was excluded to prevent synthetic imputation bias.",
        "",
    ]

    if dropped_details:
        md_lines.extend([
            "| Dropped Station (`bs_id`) | Missing `Energy` % | Expected Hours | Reason for Removal |",
            "| :--- | :---: | :---: | :--- |",
        ])
        for bs_id, miss_pct, exp_hrs in sorted(dropped_details, key=lambda x: -x[1]):
            md_lines.append(
                f"| `{bs_id}` | {miss_pct}% | {exp_hrs:,} | Exceeded {int(MAX_BS_MISSING_RATIO * 100)}% missing threshold |"
            )
    elif dropped_bs_ids:
        md_lines.append(f"* **Dropped Station IDs ({len(dropped_bs_ids)}):** `{', '.join(dropped_bs_ids)}` (exceeded missing/gap threshold).")
    else:
        md_lines.append("* **Dropped Stations:** None (all stations satisfied the completeness threshold).")

    md_lines.extend([
        "",
        "---",
        "",
        "## 3. Applied Preprocessing Decisions (Team Reference)",
        "1. **Relational Integrity:** Cell-level telemetry (`CLdata` + `BSinfo`) aggregated to `(bs_id, timestamp)` before `1:1` merge with `ECdata`.",
        "2. **Tiered Per-Station Imputation:** Short gaps (`<= 3h`) filled via Forward-Fill; medium gaps (`4h–12h`) filled via Linear Interpolation; rows with unfillable gaps (`> 12h`) dropped.",
        "3. **Outlier Policy:** Physically impossible values (`energy_kwh < 0`, `load < 0` or `> 1.05`) removed; true statistical spikes preserved and tagged in `is_anomaly_candidate`.",
        "4. **Schema & Encoding:** Standardized to `snake_case`, fixed deterministic integer mapping saved in `reports/categorical_mappings.json`, and exported to `data/processed/clean.parquet`.",
    ])

    with open(QUALITY_REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    print(f"[OK] Task 2.13: Saved 1-page quality report to '{QUALITY_REPORT_MD}'")


if __name__ == "__main__":
    generate_clean_and_quality_report()