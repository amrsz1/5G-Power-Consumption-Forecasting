# src/eda_initial_check.py — Zero-Dependency CSV Inspection Script
import os
import csv
from datetime import datetime

RAW_DIR = os.path.join("data", "raw")
REPORT_PATH = os.path.join("reports", "initial_data_summary.txt")
FILES = ["BSinfo.csv", "CLdata.csv", "ECdata.csv", "PSdata.csv"]


def infer_type(values):
    non_empty = [v.strip() for v in values if v is not None and v.strip() != ""]
    if not non_empty:
        return "empty"
    sample = non_empty[:200]
    try:
        for v in sample:
            int(v)
        return "int"
    except ValueError:
        pass
    try:
        for v in sample:
            float(v)
        return "float"
    except ValueError:
        return "string"


def parse_time(ts_str):
    for fmt in ("%m/%d/%Y %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%m/%d/%Y %H:%M:%S"):
        try:
            return datetime.strptime(ts_str.strip(), fmt)
        except ValueError:
            continue
    return None


def inspect_datasets():
    os.makedirs("reports", exist_ok=True)
    lines = []

    def log(msg=""):
        print(msg)
        lines.append(msg)

    log("=" * 75)
    log("5G POWER CONSUMPTION DATASET — INITIAL INSPECTION REPORT")
    log("=" * 75)

    bs_sets = {}

    for fname in FILES:
        fpath = os.path.join(RAW_DIR, fname)
        log(f"\n{'-' * 75}")
        log(f"FILE: {fname}")
        log(f"{'-' * 75}")

        if not os.path.exists(fpath):
            log(f"[ERROR] File not found at: {fpath}")
            continue

        size_mb = os.path.getsize(fpath) / (1024 ** 2)
        with open(fpath, mode="r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            headers = next(reader, [])
            rows = list(reader)

        n_rows = len(rows)
        n_cols = len(headers)
        log(f"1. Shape: {n_rows:,} rows x {n_cols} columns | File Size: {size_mb:.2f} MB")

        # Column stats
        log("\n2. Columns, Inferred Types & Missing Values:")
        log(f"{'Column':<15} {'Type':<10} {'Non-Null':<12} {'Nulls':<10} {'Unique':<10}")
        col_data = list(zip(*rows)) if rows else [[] for _ in headers]

        for idx, col_name in enumerate(headers):
            vals = col_data[idx] if idx < len(col_data) else []
            null_cnt = sum(1 for v in vals if v is None or v.strip() == "" or v.strip().lower() == "nan")
            non_null = n_rows - null_cnt
            uniq_cnt = len(set(v.strip() for v in vals if v is not None and v.strip() != ""))
            dtype = infer_type(vals)
            log(f"{col_name:<15} {dtype:<10} {non_null:<12,} {null_cnt:<10,} {uniq_cnt:<10,}")

        # BS & Cell counts
        if "BS" in headers:
            bs_idx = headers.index("BS")
            bs_unique = set(r[bs_idx].strip() for r in rows if len(r) > bs_idx and r[bs_idx].strip())
            bs_sets[fname] = bs_unique
            log(f"\n3. Unique Base Stations (BS): {len(bs_unique):,}")

            if "CellName" in headers:
                cell_idx = headers.index("CellName")
                cell_pairs = set(
                    (r[bs_idx].strip(), r[cell_idx].strip())
                    for r in rows if len(r) > max(bs_idx, cell_idx)
                )
                log(f"   Unique Cells (BS + CellName): {len(cell_pairs):,}")

        # Time range
        if "Time" in headers:
            t_idx = headers.index("Time")
            raw_times = [r[t_idx].strip() for r in rows if len(r) > t_idx and r[t_idx].strip()]
            parsed = [dt for dt in (parse_time(t) for t in raw_times) if dt is not None]
            if parsed:
                t_min, t_max = min(parsed), max(parsed)
                log(f"\n4. Time Range:")
                log(f"   Start Time        : {t_min}")
                log(f"   End Time          : {t_max}")
                log(f"   Duration          : {t_max - t_min}")
                log(f"   Unique Timestamps : {len(set(parsed)):,}")

        # Head (first 5 rows)
        log("\n5. First 5 Rows (head):")
        log(" | ".join(headers))
        for r in rows[:5]:
            log(" | ".join(r))

    if len(bs_sets) > 1:
        log(f"\n{'=' * 75}")
        log("CROSS-TABLE BASE STATION (BS) CONSISTENCY CHECK")
        log(f"{'=' * 75}")
        for name, bset in bs_sets.items():
            log(f" - {name}: {len(bset)} unique BS IDs")
        if "ECdata.csv" in bs_sets and "BSinfo.csv" in bs_sets:
            diff = bs_sets["ECdata.csv"] - bs_sets["BSinfo.csv"]
            log(f" - BS in ECdata missing from BSinfo: {len(diff)}")

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\n[SAVED] Report written to: {REPORT_PATH}")


if __name__ == "__main__":
    inspect_datasets()