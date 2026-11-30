import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_SEED

METADATA_PARQUET = os.path.join("data", "processed", "clean.parquet")
ANOMALY_DIR = os.path.join("reports", "anomaly_detection")
RESULTS_DIR = "results"

RESIDUAL_EVENTS_CSV = os.path.join(ANOMALY_DIR, "task_9_3_detected_anomaly_events.csv")
IF_EVENTS_CSV = os.path.join(ANOMALY_DIR, "task_9_4_isolation_forest_events.csv")
COMPARISON_CSV = os.path.join(ANOMALY_DIR, "task_9_4_detector_comparison.csv")
COMPARISON_PNG = os.path.join(ANOMALY_DIR, "task_9_4_iforest_vs_residual_comparison.png")


def select_core_features(df: pd.DataFrame):
    exclude_cols = {
        "bs_id",
        "timestamp",
        "time",
        "datetime",
        "date",
        "split",
        "ru_type",
        "duplex_mode",
        "cell_id",
    }
    numeric_cols = [
        c
        for c in df.columns
        if c not in exclude_cols and pd.api.types.is_numeric_dtype(df[c])
    ]
    # Keep core physical/operational features (up to 16 primary columns)
    priority_keywords = [
        "energy",
        "power",
        "load",
        "traffic",
        "prb",
        "throughput",
        "user",
        "ue",
        "temp",
        "bandwidth",
        "antenna",
        "hour",
        "sin",
        "cos",
    ]
    prioritized = [
        c for c in numeric_cols if any(kw in c.lower() for kw in priority_keywords)
    ]
    selected = prioritized if len(prioritized) >= 4 else numeric_cols[:16]
    return selected


def assign_splits_if_missing(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    if "split" in df.columns:
        return df

    # Reconstruct unseen stations from residual events or hold out 20% stations deterministically
    unseen_bs = set()
    if os.path.exists(RESIDUAL_EVENTS_CSV):
        ev = pd.read_csv(RESIDUAL_EVENTS_CSV)
        unseen_bs = set(ev[ev["split"] == "test_unseen"]["bs_id"].astype(str).unique())

    all_bs = sorted(df["bs_id"].astype(str).unique().tolist())
    if not unseen_bs:
        rng = np.random.RandomState(RANDOM_SEED)
        unseen_bs = set(rng.choice(all_bs, size=max(1, int(0.2 * len(all_bs))), replace=False))

    t_series = pd.to_datetime(df[time_col])
    t_min, t_max = t_series.min(), t_series.max()
    total_hours = (t_max - t_min).total_seconds() / 3600.0
    t_val_start = t_min + pd.Timedelta(hours=0.75 * total_hours)
    t_test_start = t_min + pd.Timedelta(hours=0.90 * total_hours)

    is_unseen = df["bs_id"].astype(str).isin(unseen_bs)
    splits = np.where(
        is_unseen,
        "test_unseen",
        np.where(
            t_series >= t_test_start,
            "test_seen",
            np.where(t_series >= t_val_start, "val", "train"),
        ),
    )
    df = df.copy()
    df["split"] = splits
    return df


def main():
    os.makedirs(ANOMALY_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    df = pd.read_parquet(METADATA_PARQUET)
    time_col = next(
        (c for c in ["timestamp", "time", "datetime"] if c in df.columns), df.columns[1]
    )
    df[time_col] = pd.to_datetime(df[time_col])
    df["bs_id"] = df["bs_id"].astype(str)
    df = assign_splits_if_missing(df, time_col)

    core_cols = select_core_features(df)
    print(f"Selected {len(core_cols)} core features for Isolation Forest:\n  {core_cols}")

    # One-hot encode hardware categorical columns if present
    cat_cols = [c for c in ["ru_type", "duplex_mode"] if c in df.columns]
    X_df = pd.get_dummies(df[core_cols + cat_cols], columns=cat_cols, drop_first=False)
    X_df = X_df.replace([np.inf, -np.inf], np.nan).fillna(X_df.median(numeric_only=True))

    train_mask = (df["split"] == "train").values
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_df.values[train_mask])
    X_all = scaler.transform(X_df.values)

    # Fit Isolation Forest strictly on normal training data (contamination matched to ~1.5% val baseline)
    iso_forest = IsolationForest(
        n_estimators=200,
        max_samples="auto",
        contamination=0.015,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    iso_forest.fit(X_train)

    raw_preds = iso_forest.predict(X_all)  # -1 = anomaly, 1 = normal
    anomaly_scores = -iso_forest.decision_function(X_all)  # Higher = more anomalous

    df["if_is_anomaly"] = raw_preds == -1
    df["if_anomaly_score"] = np.round(anomaly_scores, 4)

    # Load Residual Detector alerts from Task 9.3 for direct comparison
    res_ev = pd.read_csv(RESIDUAL_EVENTS_CSV) if os.path.exists(RESIDUAL_EVENTS_CSV) else pd.DataFrame()
    if not res_ev.empty:
        res_ev["bs_id"] = res_ev["bs_id"].astype(str)
        res_ev["ts_norm"] = pd.to_datetime(res_ev["timestamp"]).dt.floor("h")

    target_col = next(
        (c for c in core_cols if "energy" in c.lower() or "power" in c.lower()),
        core_cols[0],
    )

    comp_rows = []
    if_events_list = []

    for sp in ["val", "test_seen", "test_unseen"]:
        sub = df[df["split"] == sp].copy()
        sub["ts_norm"] = sub[time_col].dt.floor("h")

        if_flagged = sub[sub["if_is_anomaly"]].copy()
        if not if_flagged.empty:
            out_ev = pd.DataFrame(
                {
                    "split": sp,
                    "bs_id": if_flagged["bs_id"].values,
                    "ru_type": if_flagged["ru_type"].astype(str).values if "ru_type" in if_flagged.columns else "Unknown",
                    "timestamp": if_flagged["ts_norm"].astype(str).values,
                    "target_value": np.round(if_flagged[target_col].values, 4),
                    "if_anomaly_score": if_flagged["if_anomaly_score"].values,
                }
            )
            if_events_list.append(out_ev)

        if_pairs = set(zip(if_flagged["bs_id"], if_flagged["ts_norm"]))
        res_sub = res_ev[res_ev["split"] == sp] if not res_ev.empty else pd.DataFrame()
        res_pairs = set(zip(res_sub["bs_id"], res_sub["ts_norm"])) if not res_sub.empty else set()

        overlap = len(if_pairs & res_pairs)
        union = len(if_pairs | res_pairs)
        jaccard = (overlap / union * 100.0) if union > 0 else 0.0

        # Check contextual sensitivity: fraction of alerts occurring during off-peak night hours (00:00 - 06:00)
        if_night_pct = (
            float((if_flagged["ts_norm"].dt.hour < 6).mean() * 100.0)
            if len(if_flagged) > 0
            else 0.0
        )
        res_night_pct = (
            float((res_sub["ts_norm"].dt.hour < 6).mean() * 100.0)
            if len(res_sub) > 0
            else 0.0
        )

        comp_rows.append(
            {
                "split": sp,
                "total_station_hours": int(len(sub)),
                "iforest_alerts": int(len(if_pairs)),
                "iforest_rate_pct": round(len(if_pairs) / max(1, len(sub)) * 100.0, 2),
                "residual_alerts": int(len(res_pairs)),
                "residual_rate_pct": round(len(res_pairs) / max(1, len(sub)) * 100.0, 2),
                "shared_alerts_overlap": int(overlap),
                "jaccard_agreement_pct": round(jaccard, 2),
                "iforest_night_alerts_pct": round(if_night_pct, 2),
                "residual_night_alerts_pct": round(res_night_pct, 2),
            }
        )

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(COMPARISON_CSV, index=False)
    comp_df.to_csv(os.path.join(RESULTS_DIR, "task_9_4_detector_comparison.csv"), index=False)

    if if_events_list:
        all_if_df = pd.concat(if_events_list, ignore_index=True)
        all_if_df.to_csv(IF_EVENTS_CSV, index=False)
        all_if_df.to_csv(os.path.join(RESULTS_DIR, "task_9_4_iforest_events.csv"), index=False)

    print("\n" + "=" * 96)
    print("TASK 9.4: ISOLATION FOREST (CORE FEATURES) VS. HYBRID RESIDUAL DETECTOR COMPARISON")
    print("=" * 96)
    print(comp_df.to_string(index=False))
    print(f"\n[SAVED] Comparison CSV -> {COMPARISON_CSV}")
    print(f"[SAVED] Isolation Forest Events -> {IF_EVENTS_CSV}")

    # Plot 2-Panel Comparison Chart
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    # Panel A: Alert Rate (%) across Splits (Isolation Forest vs Residual Detector)
    splits = comp_df["split"].tolist()
    x = np.arange(len(splits))
    b1 = axes[0].bar(x - 0.18, comp_df["iforest_rate_pct"], width=0.35, color="#756bb1", label="Isolation Forest (Core Features)")
    b2 = axes[0].bar(x + 0.18, comp_df["residual_rate_pct"], width=0.35, color="#e6550d", label="Hybrid Residual Detector (Ours)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(splits)
    axes[0].set_ylabel("Flagged Anomaly Rate (%)")
    axes[0].set_title("A. Flagged Anomaly Rate Across Dataset Splits", fontweight="bold")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2.0, h + 0.04, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5)

    # Panel B: Hourly Distribution of Flagged Alerts on test_unseen (Contextual Sensitivity)
    unseen_if = df[(df["split"] == "test_unseen") & (df["if_is_anomaly"])]
    unseen_res = res_ev[res_ev["split"] == "test_unseen"] if not res_ev.empty else pd.DataFrame()

    hours = np.arange(24)
    if_hourly = unseen_if[time_col].dt.hour.value_counts().reindex(hours, fill_value=0).values
    res_hourly = (
        unseen_res["ts_norm"].dt.hour.value_counts().reindex(hours, fill_value=0).values
        if not unseen_res.empty
        else np.zeros(24)
    )

    axes[1].plot(hours, if_hourly, marker="o", color="#756bb1", linewidth=2, label="Isolation Forest (Point Outliers)")
    axes[1].plot(hours, res_hourly, marker="s", color="#e6550d", linewidth=2, label="Hybrid Residual Detector (Contextual)")
    axes[1].set_xticks(np.arange(0, 24, 2))
    axes[1].set_xlabel("Hour of Day (00:00 – 23:00)")
    axes[1].set_ylabel("Number of Flagged Alerts (test_unseen)")
    axes[1].set_title("B. Diurnal Sensitivity: Point Outliers vs. Temporal Context", fontweight="bold")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.35)

    plt.suptitle("Phase 9 — Task 9.4: Isolation Forest Baseline vs. Hybrid Residual Detector", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(COMPARISON_PNG, dpi=220)
    plt.close()
    print(f"[SAVED] Comparison Chart -> {COMPARISON_PNG}")


if __name__ == "__main__":
    main()