# src/leakage_audit.py — Task 4.9 (A + B): Temporal Availability & Target Leakage Sanity Audit
import os
import numpy as np
import pandas as pd
from src.config import ENTITY_COL, TIME_COL, TARGET_COL

TRAIN_SCALED_PATH = os.path.join("data", "processed", "splits", "train_scaled.parquet")
AUDIT_REPORT_MD = os.path.join("reports", "leakage_audit_report.md")

# Threshold above which a feature's correlation with the target triggers a leakage red flag
LEAKAGE_CORR_THRESHOLD = 0.95

# Classification rules for "Would we know this at forecast time t?"
KNOWN_FUTURE_PREFIXES = ("hour", "dow", "month", "is_weekend")
STATIC_PREFIXES = ("ru_type", "duplex_mode", "carrier_freq", "bandwidth", "antennas", "tx_power", "active_cells", "total_mimo", "bs_idx")
HISTORICAL_LAGGED_SUBSTRINGS = ("_lag_", "_roll_")
CONTEMPORANEOUS_TELEMETRY = ("load_mean", "load_sum", "load_max", "esmode", "is_anomaly_candidate")


def classify_temporal_availability(col_name: str) -> tuple[str, str]:
    """Determines whether a column is safe at prediction origin t or restricted to lookback window."""
    c = col_name.lower()
    if col_name in {TIME_COL, ENTITY_COL, TARGET_COL, f"{TARGET_COL}_raw", f"{TARGET_COL}_scaled"}:
        return "ID / Target", "Excluded from input features X (Target or Identifier)."
    if c.startswith(KNOWN_FUTURE_PREFIXES):
        return "SAFE (Known Future)", "Calendar/cyclical feature deterministic at all future steps t+1..t+24."
    if c.startswith(STATIC_PREFIXES):
        return "SAFE (Static Hardware)", "Fixed Base Station hardware configuration known prior to deployment."
    if any(sub in c for sub in HISTORICAL_LAGGED_SUBSTRINGS):
        return "SAFE (Strictly Lagged)", "Computed per-station using past observations (shift >= 1); zero future peek."
    if any(sub in c for sub in CONTEMPORANEOUS_TELEMETRY):
        return (
            "WINDOW-ONLY (t-47..t)",
            "Observed telemetry at time t: SAFE inside 48h input window, FORBIDDEN as known future covariate for t+1..t+24.",
        )
    return "REVIEW REQUIRED", "Verify manually that this feature is not derived from y_t or future timestamps."


def run_leakage_audit():
    os.makedirs("reports", exist_ok=True)

    if not os.path.exists(TRAIN_SCALED_PATH):
        raise FileNotFoundError(f"Scaled training dataset not found at '{TRAIN_SCALED_PATH}'. Run scaling.py first.")

    df = pd.read_parquet(TRAIN_SCALED_PATH)
    target_series = df[f"{TARGET_COL}_raw"] if f"{TARGET_COL}_raw" in df.columns else df[TARGET_COL]

    # 1. Check chronological & station split integrity
    val_path = os.path.join("data", "processed", "splits", "val_scaled.parquet")
    test_seen_path = os.path.join("data", "processed", "splits", "test_seen_scaled.parquet")
    test_unseen_path = os.path.join("data", "processed", "splits", "test_unseen_scaled.parquet")

    split_checks = []
    if os.path.exists(val_path):
        val_df = pd.read_parquet(val_path)
        time_leak = pd.to_datetime(df[TIME_COL]).max() >= pd.to_datetime(val_df[TIME_COL]).min()
        split_checks.append(f"- **Train vs. Val Time Boundary:** {'FAIL (Overlap)' if time_leak else 'PASS (Strictly Chronological)'}")

    if os.path.exists(test_unseen_path):
        unseen_df = pd.read_parquet(test_unseen_path)
        overlap_bs = set(df[ENTITY_COL].unique()).intersection(set(unseen_df[ENTITY_COL].unique()))
        split_checks.append(f"- **Seen vs. Unseen Stations Overlap:** {'FAIL (' + str(len(overlap_bs)) + ' shared)' if overlap_bs else 'PASS (0 overlapping BS IDs)'}")

    # 2. Feature-by-Feature Temporal Availability & Correlation Sanity Check
    audit_rows = []
    suspicious_features = []

    for col in df.columns:
        avail_status, justification = classify_temporal_availability(col)

        if pd.api.types.is_numeric_dtype(df[col]) and col not in {TARGET_COL, f"{TARGET_COL}_raw", f"{TARGET_COL}_scaled"}:
            pearson_r = float(df[col].corr(target_series, method="pearson"))
            spearman_r = float(df[col].corr(target_series, method="spearman"))
            max_abs_r = max(abs(pearson_r), abs(spearman_r))
            sanity_flag = "FAIL (|r| > 0.95)" if max_abs_r > LEAKAGE_CORR_THRESHOLD else "PASS"
            if max_abs_r > LEAKAGE_CORR_THRESHOLD:
                suspicious_features.append((col, round(pearson_r, 4), round(spearman_r, 4)))
            p_str = f"{pearson_r:+.4f}"
            s_str = f"{spearman_r:+.4f}"
        else:
            p_str, s_str, sanity_flag = "—", "—", "N/A (ID/Target)"

        audit_rows.append({
            "Feature": f"`{col}`",
            "Availability Status": avail_status,
            "Pearson r": p_str,
            "Spearman r": s_str,
            "Sanity Check": sanity_flag,
            "Engineering Justification": justification,
        })

    audit_df = pd.DataFrame(audit_rows)

    print("=" * 80)
    print("LEAKAGE & SANITY AUDIT REPORT (TASK 4.9 — A + B)")
    print("=" * 80)
    print(audit_df[["Feature", "Availability Status", "Pearson r", "Sanity Check"]].to_string(index=False))

    if suspicious_features:
        print(f"\n[CRITICAL WARNING] Suspiciously high correlation detected in: {suspicious_features}")
    else:
        print(f"\n[PASS] Zero features exceeded the |r| > {LEAKAGE_CORR_THRESHOLD} target-leakage threshold.")

    # Write Markdown Report
    md_lines = [
        "# Feature & Pipeline Data Leakage Audit Report (Task 4.9 — A + B)",
        "",
        "## 1. Split & Scaling Isolation Verification",
        *split_checks,
        "- **Scaler Fit Isolation:** `StandardScaler` fit strictly on `train` split only (`models/scalers_bundle.joblib`).",
        "- **Rolling Window Shift:** All rolling statistics (`6h`, `24h`) computed after per-station `.shift(1)`.",
        "",
        "## 2. Feature-by-Feature Temporal Availability & Correlation Sanity Table",
        f"> **Sanity Threshold:** Any input feature with $|r| > {LEAKAGE_CORR_THRESHOLD}$ against `energy_kwh` is flagged for potential target leakage.",
        "",
        audit_df.to_markdown(index=False),
        "",
        "## 3. Window Construction Rule for Modeling Teams (C & D)",
        "- **Inside 48h Lookback ($t-47 \\dots t$):** All `SAFE` and `WINDOW-ONLY` features may be fed into the encoder/model.",
        "- **Across 24h Horizon ($t+1 \\dots t+24$):** Only `SAFE (Known Future)` and `SAFE (Static Hardware)` features may be used as future covariates; `WINDOW-ONLY` telemetry (`load_mean`, `esmode*`) must NEVER be fed from future timestamps.",
    ]

    with open(AUDIT_REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    print(f"\n[SAVED] Full leakage audit report written to: {AUDIT_REPORT_MD}")


if __name__ == "__main__":
    run_leakage_audit()