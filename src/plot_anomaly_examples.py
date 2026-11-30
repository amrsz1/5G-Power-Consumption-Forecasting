import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.config import RANDOM_SEED
from src.anomaly_detector import load_calibrated_thresholds, get_bounds_for_ru
from src.synthetic_anomaly_injection import inject_synthetic_anomalies

METADATA_PARQUET = os.path.join("data", "processed", "clean.parquet")
ANOMALY_DIR = os.path.join("reports", "anomaly_detection")

RESIDUALS_NPZ = os.path.join(ANOMALY_DIR, "normal_residuals_all_splits.npz")
THRESHOLDS_JSON = os.path.join(ANOMALY_DIR, "calibrated_thresholds.json")

EXAMPLES_PNG = os.path.join(ANOMALY_DIR, "task_9_7_anomaly_examples_annotated.png")
GALLERY_PNG = os.path.join(ANOMALY_DIR, "task_9_7_anomaly_types_gallery.png")


def plot_single_window_case(
    ax_top,
    ax_bot,
    steps: np.ndarray,
    timestamps: pd.DatetimeIndex,
    y_actual: np.ndarray,
    y_pred: np.ndarray,
    low_bound: float,
    high_bound: float,
    mu: float,
    sd: float,
    title: str,
):
    residuals = y_actual - y_pred
    z_scores = (residuals - mu) / sd
    is_spike = residuals > high_bound
    is_drop = residuals < low_bound
    is_anom = is_spike | is_drop

    upper_band = y_pred + high_bound
    lower_band = np.maximum(0.0, y_pred + low_bound)

    # Top subplot: Actual vs Forecast + Normal Tolerance Band + Flagged Anomalies
    ax_top.fill_between(
        steps,
        lower_band,
        upper_band,
        color="#2ca02c",
        alpha=0.14,
        label="Normal Band (Forecast ±3σ)",
    )
    ax_top.plot(
        steps,
        y_pred,
        color="#2ca02c",
        linestyle="--",
        linewidth=2.0,
        label="Hybrid Model Forecast",
    )
    ax_top.plot(
        steps,
        y_actual,
        color="#1f77b4",
        linewidth=2.1,
        marker="o",
        markersize=3.5,
        label="Observed Energy (kWh)",
    )

    if np.any(is_spike):
        s_idx = np.where(is_spike)[0]
        ax_top.scatter(
            steps[s_idx],
            y_actual[s_idx],
            color="#d62728",
            s=95,
            zorder=6,
            edgecolors="black",
            linewidths=0.8,
            label="Flagged Spike (+3σ Breach)",
        )
        for idx in s_idx:
            ax_top.annotate(
                f"SPIKE\nZ=+{z_scores[idx]:.1f}",
                xy=(steps[idx], y_actual[idx]),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=7.5,
                fontweight="bold",
                color="#b30000",
            )

    if np.any(is_drop):
        d_idx = np.where(is_drop)[0]
        ax_top.scatter(
            steps[d_idx],
            y_actual[d_idx],
            color="#9467bd",
            marker="v",
            s=105,
            zorder=6,
            edgecolors="black",
            linewidths=0.8,
            label="Flagged Drop (-3σ Breach)",
        )
        for idx in d_idx:
            ax_top.annotate(
                f"DROP\nZ={z_scores[idx]:.1f}",
                xy=(steps[idx], y_actual[idx]),
                xytext=(0, -18),
                textcoords="offset points",
                ha="center",
                fontsize=7.5,
                fontweight="bold",
                color="#54278f",
            )

    ax_top.set_title(title, fontweight="bold", fontsize=10.5)
    ax_top.set_ylabel("Energy (kWh)")
    ax_top.grid(True, linestyle="--", alpha=0.35)
    ax_top.legend(loc="upper right", fontsize=7.5, ncol=2)

    # Bottom subplot: Residual Timeline with Threshold Cutoffs
    bar_colors = np.where(
        is_spike,
        "#d62728",
        np.where(is_drop, "#9467bd", "#7f7f7f"),
    )
    ax_bot.bar(steps, residuals, color=bar_colors, alpha=0.85, width=0.65)
    ax_bot.axhline(high_bound, color="#d62728", linestyle="--", linewidth=1.2, label=f"+3σ ({high_bound:+.2f})")
    ax_bot.axhline(low_bound, color="#9467bd", linestyle="--", linewidth=1.2, label=f"-3σ ({low_bound:+.2f})")
    ax_bot.axhline(0.0, color="black", linewidth=0.9)

    hour_labels = [ts.strftime("%H:%M") for ts in timestamps]
    ax_bot.set_xticks(steps[::2])
    ax_bot.set_xticklabels(hour_labels[::2], rotation=25, ha="right", fontsize=8)
    ax_bot.set_ylabel("Residual (kWh)")
    ax_bot.set_xlabel("Forecast Horizon Timestamp (HH:MM)")
    ax_bot.grid(True, linestyle="--", alpha=0.35)


def main():
    os.makedirs(ANOMALY_DIR, exist_ok=True)

    archive = np.load(RESIDUALS_NPZ, allow_pickle=True)
    thresholds_cfg = load_calibrated_thresholds(THRESHOLDS_JSON)
    by_ru = thresholds_cfg["by_ru_type"]
    global_th = thresholds_cfg["global_validation_thresholds"]

    meta_df = pd.read_parquet(METADATA_PARQUET)[["bs_id", "ru_type"]].drop_duplicates(subset=["bs_id"])
    station_ru_map = dict(zip(meta_df["bs_id"].astype(str), meta_df["ru_type"].astype(str)))

    y_actual = archive["test_unseen_actual"]
    y_pred = archive["test_unseen_pred"]
    bs_ids = archive["test_unseen_bs_ids"].astype(str)
    start_times = archive["test_unseen_start_times"].astype(str)
    residuals = y_actual - y_pred

    n_win, horizon = y_actual.shape
    steps = np.arange(1, horizon + 1)

    # 1. Select top natural/organic anomaly examples from unseen test stations
    max_abs_z = np.zeros(n_win, dtype=np.float32)
    has_spike = np.zeros(n_win, dtype=bool)
    has_drop = np.zeros(n_win, dtype=bool)

    for i in range(n_win):
        ru = station_ru_map.get(bs_ids[i], "Unknown")
        low, high, mu, sd = get_bounds_for_ru(by_ru.get(ru, global_th), method="3sigma")
        r_row = residuals[i]
        max_abs_z[i] = np.max(np.abs((r_row - mu) / sd))
        has_spike[i] = np.any(r_row > high)
        has_drop[i] = np.any(r_row < low)

    # Pick 3 distinct stations: strongest Spike, strongest Drop, and strongest Mixed/Multi-hour deviation
    selected_indices = []
    used_stations = set()

    for cand_mask in [has_spike, has_drop, (has_spike | has_drop)]:
        cand_idx = np.where(cand_mask)[0]
        ordered = cand_idx[np.argsort(-max_abs_z[cand_idx])]
        for idx in ordered:
            if bs_ids[idx] not in used_stations:
                selected_indices.append(int(idx))
                used_stations.add(bs_ids[idx])
                break

    # Fallback if fewer than 3 unique stations had threshold breaches
    if len(selected_indices) < 3:
        for idx in np.argsort(-max_abs_z):
            if int(idx) not in selected_indices:
                selected_indices.append(int(idx))
            if len(selected_indices) == 3:
                break

    fig, axes = plt.subplots(
        nrows=3,
        ncols=2,
        figsize=(16, 11.5),
        gridspec_kw={"width_ratios": [2.2, 1.3]},
    )

    case_labels = [
        "Case 1: High-Magnitude Power Spike Anomaly",
        "Case 2: Sudden Power Drop / Under-Consumption Anomaly",
        "Case 3: Multi-Hour Deviation on Unseen Station",
    ]

    for row_i, w_idx in enumerate(selected_indices):
        bs = bs_ids[w_idx]
        ru = station_ru_map.get(bs, "Unknown")
        low, high, mu, sd = get_bounds_for_ru(by_ru.get(ru, global_th), method="3sigma")
        ts_seq = pd.date_range(pd.to_datetime(start_times[w_idx]), periods=horizon, freq="h")
        title_str = f"{case_labels[row_i]} — Station: {bs} ({ru}) | Date: {ts_seq[0].strftime('%Y-%m-%d')}"

        plot_single_window_case(
            ax_top=axes[row_i, 0],
            ax_bot=axes[row_i, 1],
            steps=steps,
            timestamps=ts_seq,
            y_actual=y_actual[w_idx],
            y_pred=y_pred[w_idx],
            low_bound=low,
            high_bound=high,
            mu=mu,
            sd=sd,
            title=title_str,
        )

    plt.suptitle(
        "Phase 9 — Task 9.7: Annotated Anomaly Detection Examples on Unseen 5G Base Stations",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(EXAMPLES_PNG, dpi=220)
    plt.close()
    print(f"[SAVED] Annotated Unseen Anomaly Examples -> {EXAMPLES_PNG}")

    # 2. Generate 3-Category Visual Gallery (Point vs. Contextual vs. Collective)
    y_inj, _, anom_type = inject_synthetic_anomalies(
        y_actual=y_actual,
        start_times=start_times,
        bs_ids=bs_ids,
        station_ru_map=station_ru_map,
        thresholds_cfg=thresholds_cfg,
        point_ratio=0.01,
        contextual_ratio=0.01,
        collective_ratio=0.01,
        seed=RANDOM_SEED,
    )

    fig2, axes2 = plt.subplots(
        nrows=3,
        ncols=2,
        figsize=(16, 11.5),
        gridspec_kw={"width_ratios": [2.2, 1.3]},
    )

    cat_specs = [
        ("point", "A. Point Anomaly Example (Isolated Single-Hour Hardware Spike)"),
        ("contextual", "B. Contextual Anomaly Example (Abnormal Nighttime Power Surge)"),
        ("collective", "C. Collective Anomaly Example (6-Hour Contiguous Cell Degradation)"),
    ]

    for row_i, (cat_key, cat_title) in enumerate(cat_specs):
        cat_wins = np.where((anom_type == cat_key).any(axis=1))[0]
        w_idx = int(cat_wins[0])
        bs = bs_ids[w_idx]
        ru = station_ru_map.get(bs, "Unknown")
        low, high, mu, sd = get_bounds_for_ru(by_ru.get(ru, global_th), method="3sigma")
        ts_seq = pd.date_range(pd.to_datetime(start_times[w_idx]), periods=horizon, freq="h")

        plot_single_window_case(
            ax_top=axes2[row_i, 0],
            ax_bot=axes2[row_i, 1],
            steps=steps,
            timestamps=ts_seq,
            y_actual=y_inj[w_idx],
            y_pred=y_pred[w_idx],
            low_bound=low,
            high_bound=high,
            mu=mu,
            sd=sd,
            title=f"{cat_title} — {bs} ({ru})",
        )

    plt.suptitle(
        "Phase 9 — Task 9.7: Visual Gallery of Detected Point, Contextual & Collective Anomalies",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(GALLERY_PNG, dpi=220)
    plt.close()
    print(f"[SAVED] Anomaly Categories Gallery -> {GALLERY_PNG}")


if __name__ == "__main__":
    main()