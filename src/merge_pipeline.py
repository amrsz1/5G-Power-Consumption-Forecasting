# src/merge_pipeline.py — Safe Relational Merge Pipeline (BSinfo + CLdata + ECdata + PSdata)
import os
import pandas as pd
from src.time_preprocessing import standardize_datetime_column

RAW_DIR = os.path.join("data", "raw")
PROCESSED_DIR = os.path.join("data", "processed")


def deduplicate_check(df: pd.DataFrame, subset: list[str], table_name: str) -> pd.DataFrame:
    """Checks and removes exact duplicate keys to prevent row explosion during merges."""
    dup_count = df.duplicated(subset=subset).sum()
    if dup_count > 0:
        print(f"   [WARNING] {table_name}: Found {dup_count:,} duplicate rows on {subset}. Keeping first.")
        df = df.drop_duplicates(subset=subset, keep="first").reset_index(drop=True)
    else:
        print(f"   [OK] {table_name}: Zero duplicate keys on {subset}.")
    return df


def aggregate_cell_to_bs_level(cl_bs_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates cell-level telemetry & hardware specs up to the Base Station + Timestamp level
    so that joining with ECdata is strictly 1-to-1 on ['BS', 'Time'].
    """
    agg_dict = {
        "CellName": ("CellName", "count"),
        "load_mean": ("load", "mean"),
        "load_sum": ("load", "sum"),
        "load_max": ("load", "max"),
    }

    # Add Energy Saving Modes (ESMode1..6) if present
    for i in range(1, 7):
        col = f"ESMode{i}"
        if col in cl_bs_df.columns:
            agg_dict[f"{col}_mean"] = (col, "mean")
            agg_dict[f"{col}_sum"] = (col, "sum")

    # Add static hardware specs from BSinfo if merged
    for hw_col, func in [
        ("Antennas", "sum"),
        ("Bandwidth", "sum"),
        ("TXpower", "mean"),
        ("Frequency", "mean"),
        ("RUType", "first"),
        ("Mode", "first"),
    ]:
        if hw_col in cl_bs_df.columns:
            agg_dict[f"{hw_col}_{func}" if func != "first" else hw_col] = (hw_col, func)

    bs_level_df = (
        cl_bs_df.groupby(["BS", "Time"], as_index=False)
        .agg(**agg_dict)
        .rename(columns={"CellName": "active_cells_count"})
    )
    return bs_level_df


def build_merged_dataset(save_output: bool = True) -> pd.DataFrame:
    """Executes the full safe merge pipeline with strict row-count assertions."""
    print("=" * 70)
    print("STARTING SAFE RELATIONAL MERGE PIPELINE")
    print("=" * 70)

    # 1. Load raw tables
    bs_info = pd.read_csv(os.path.join(RAW_DIR, "BSinfo.csv"))
    cl_data = pd.read_csv(os.path.join(RAW_DIR, "CLdata.csv"))
    ec_data = pd.read_csv(os.path.join(RAW_DIR, "ECdata.csv"))

    ps_path = os.path.join(RAW_DIR, "PSdata.csv")
    ps_data = pd.read_csv(ps_path) if os.path.exists(ps_path) else None

    print(f"Raw Shapes -> BSinfo: {bs_info.shape} | CLdata: {cl_data.shape} | ECdata: {ec_data.shape}")

    # 2. Standardize timestamps & sort chronologically
    cl_data = standardize_datetime_column(cl_data, time_col="Time")
    ec_data = standardize_datetime_column(ec_data, time_col="Time")
    if ps_data is not None and "Time" in ps_data.columns:
        ps_data = standardize_datetime_column(ps_data, time_col="Time")

    # 3. Deduplicate keys before any merge
    bs_info = deduplicate_check(bs_info, subset=["BS", "CellName"], table_name="BSinfo")
    cl_data = deduplicate_check(cl_data, subset=["BS", "CellName", "Time"], table_name="CLdata")
    ec_data = deduplicate_check(ec_data, subset=["BS", "Time"], table_name="ECdata")

    # 4. Merge CLdata + BSinfo (Many-to-One on ['BS', 'CellName'])
    cl_rows_before = len(cl_data)
    cl_merged = pd.merge(
        cl_data,
        bs_info,
        on=["BS", "CellName"],
        how="left",
        validate="many_to_one",
    )
    assert len(cl_merged) == cl_rows_before, (
        f"Row explosion detected after BSinfo merge! {cl_rows_before} -> {len(cl_merged)}"
    )
    print(f"[OK] Step 1 (CLdata + BSinfo): Row count preserved at {len(cl_merged):,}")

    # 5. Aggregate cell-level features to ['BS', 'Time'] level
    bs_features = aggregate_cell_to_bs_level(cl_merged)
    print(f"[OK] Step 2 (Aggregated to BS + Time): Shape = {bs_features.shape}")

    # 6. Merge ECdata + Aggregated BS Features (One-to-One on ['BS', 'Time'])
    ec_rows_before = len(ec_data)
    master_df = pd.merge(
        ec_data,
        bs_features,
        on=["BS", "Time"],
        how="left",
        validate="one_to_one",
    )
    assert len(master_df) == ec_rows_before, (
        f"Row explosion detected after ECdata merge! {ec_rows_before} -> {len(master_df)}"
    )
    print(f"[OK] Step 3 (ECdata + BS Features): Row count preserved at {len(master_df):,}")

    # 7. Optional: Merge PSdata if it contains additional BS+Time features (not test placeholder)
    if ps_data is not None and set(["BS", "Time"]).issubset(ps_data.columns):
        extra_cols = [c for c in ps_data.columns if c not in master_df.columns and c not in ["w"]]
        if extra_cols:
            ps_clean = deduplicate_check(ps_data[["BS", "Time"] + extra_cols], ["BS", "Time"], "PSdata")
            master_df = pd.merge(
                master_df,
                ps_clean,
                on=["BS", "Time"],
                how="left",
                validate="one_to_one",
            )
            assert len(master_df) == ec_rows_before, "Row explosion detected after PSdata merge!"
            print(f"[OK] Step 4 (PSdata extra features merged): Shape = {master_df.shape}")
        else:
            print("[INFO] PSdata identified as test/submission template (no extra training features merged).")

    # Final chronological sort
    master_df = master_df.sort_values(by=["BS", "Time"]).reset_index(drop=True)

    if save_output:
        os.makedirs(PROCESSED_DIR, exist_ok=True)
        out_parquet = os.path.join(PROCESSED_DIR, "merged_5g_energy.parquet")
        master_df.to_parquet(out_parquet, index=False)
        print(f"\n[SAVED] Clean merged dataset saved to: {out_parquet}")
        print(f"Final Master Shape: {master_df.shape[0]:,} rows x {master_df.shape[1]} columns")

    return master_df


if __name__ == "__main__":
    build_merged_dataset(save_output=True)