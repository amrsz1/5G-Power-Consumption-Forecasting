import os
from typing import Dict, List, Optional, Union
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.energy_simulator import load_simulation_context, simulate, MODE_NAMES
from src.savings_calculator import calculate_savings
from src.load_warning_system import estimate_predicted_load_pct

SIM_DIR = os.path.join("reports", "energy_simulator")
RESULTS_DIR = "results"

SLEEP_REC_CSV = os.path.join(SIM_DIR, "task_10_6_recommended_sleep_schedules.csv")
SLEEP_RU_SUMMARY_CSV = os.path.join(SIM_DIR, "task_10_6_sleep_recommendations_by_ru.csv")
SLEEP_PNG = os.path.join(SIM_DIR, "task_10_6_optimal_sleep_windows.png")


def recommend_sleep_hours(
    station: str,
    context: Optional[dict] = None,
    window_index: int = 0,
    window_duration: int = 5,
    tariff_per_kwh: float = 2.35,
    co2_factor_kg_per_kwh: float = 0.45,
    currency: str = "EGP",
) -> Dict[str, Union[str, int, float, List[int]]]:
    """
    Identify the lowest-load hours and optimal contiguous sleep window for a 5G
    base station over the next 24 hours, select the safest high-saving PS mode,
    and compute the expected kWh, cost, and CO2 savings.
    """
    if context is None:
        context = load_simulation_context()

    station_str = str(station)
    bs_mask = np.where(context["bs_ids"] == station_str)[0]
    if len(bs_mask) == 0:
        raise ValueError(f"Station '{station_str}' not found in simulation context.")

    sel_idx = int(bs_mask[min(window_index, len(bs_mask) - 1)])
    baseline_kwh = context["y_pred"][sel_idx].astype(np.float32)
    all_bs_actual = context["y_actual"][bs_mask]
    st_min = float(np.percentile(all_bs_actual, 2))
    st_max = float(np.percentile(all_bs_actual, 98))

    load_pct = estimate_predicted_load_pct(baseline_kwh, st_min, st_max)
    base_time = pd.to_datetime(context["start_times"][sel_idx])
    horizon = len(baseline_kwh)
    timestamps = pd.date_range(base_time, periods=horizon, freq="h")
    hours = timestamps.hour.values
    ru_type = context["station_ru_map"].get(station_str, "Unknown")

    # 1. Rank individual hours from lowest predicted load to highest
    sorted_step_idx = np.argsort(load_pct)
    lowest_k_idx = sorted_step_idx[: max(1, min(window_duration, horizon))]
    lowest_hours_sorted = sorted([int(hours[i]) for i in lowest_k_idx])
    lowest_hours_str = ", ".join([f"{h:02d}:00" for h in lowest_hours_sorted])

    # 2. Find optimal contiguous sleep window of length `window_duration`
    dur = max(1, min(window_duration, horizon))
    best_avg_load = float("inf")
    best_peak_load = float("inf")
    best_start_hr = int(hours[0])
    best_end_hr = int(hours[min(dur - 1, horizon - 1)])

    for i in range(horizon):
        idx_slice = [(i + k) % horizon for k in range(dur)]
        avg_l = float(np.mean(load_pct[idx_slice]))
        peak_l = float(np.max(load_pct[idx_slice]))
        if avg_l < best_avg_load:
            best_avg_load = avg_l
            best_peak_load = peak_l
            best_start_hr = int(hours[idx_slice[0]])
            best_end_hr = int(hours[idx_slice[-1]])

    # 3. Automatically select optimal PS Mode based on window peak load
    if best_peak_load <= 22.0:
        rec_mode_id = 3  # Deep Carrier / Cell Sleep
    elif best_peak_load <= 35.0:
        rec_mode_id = 2  # Antenna / Channel Muting
    else:
        rec_mode_id = 1  # OFDM Symbol Micro-Sleep

    # 4. Simulate the recommended schedule and quantify savings
    sim_out = simulate(
        station=station_str,
        mode=rec_mode_id,
        start_hour=best_start_hr,
        end_hour=best_end_hr,
        context=context,
        window_index=window_index,
        enforce_qos_guard=True,
    )
    sav_out = calculate_savings(
        sim_result=sim_out,
        tariff_per_kwh=tariff_per_kwh,
        co2_factor_kg_per_kwh=co2_factor_kg_per_kwh,
        currency=currency,
    )

    return {
        "station": station_str,
        "ru_type": ru_type,
        "lowest_load_hours": lowest_hours_str,
        "recommended_window": f"{best_start_hr:02d}:00 - {best_end_hr:02d}:00",
        "start_hour": best_start_hr,
        "end_hour": best_end_hr,
        "window_avg_load_pct": round(best_avg_load, 2),
        "window_peak_load_pct": round(best_peak_load, 2),
        "recommended_mode_id": rec_mode_id,
        "recommended_mode": MODE_NAMES[rec_mode_id],
        "baseline_kwh": sav_out["baseline_kwh"],
        "saved_kwh": sav_out["saved_kwh"],
        "saving_pct": sav_out["saving_pct"],
        "daily_saved_cost": sav_out["saved_cost"],
        "daily_saved_co2_kg": sav_out["saved_co2_kg"],
    }


def main():
    os.makedirs(SIM_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    ctx = load_simulation_context()
    unique_bs = sorted(np.unique(ctx["bs_ids"]).tolist())

    rec_rows = []
    for bs in unique_bs:
        rec_rows.append(
            recommend_sleep_hours(
                station=bs,
                context=ctx,
                window_index=0,
                window_duration=5,
                tariff_per_kwh=2.35,
                co2_factor_kg_per_kwh=0.45,
                currency="EGP",
            )
        )

    rec_df = pd.DataFrame(rec_rows)
    rec_df.to_csv(SLEEP_REC_CSV, index=False)
    rec_df.to_csv(os.path.join(RESULTS_DIR, "task_10_6_sleep_recommendations.csv"), index=False)

    # Summarize optimal sleep recommendations by Hardware RU Type
    ru_summary = (
        rec_df.groupby("ru_type", as_index=False)
        .agg(
            stations=("station", "count"),
            most_common_window=("recommended_window", lambda s: s.mode().iloc[0]),
            avg_window_load_pct=("window_avg_load_pct", "mean"),
            deep_sleep_stations=("recommended_mode_id", lambda s: int((s == 3).sum())),
            antenna_muting_stations=("recommended_mode_id", lambda s: int((s == 2).sum())),
            total_daily_saved_kwh=("saved_kwh", "sum"),
            avg_saving_pct=("saving_pct", "mean"),
            total_daily_saved_cost_egp=("daily_saved_cost", "sum"),
            total_daily_saved_co2_kg=("daily_saved_co2_kg", "sum"),
        )
        .round(2)
    )
    ru_summary.to_csv(SLEEP_RU_SUMMARY_CSV, index=False)
    ru_summary.to_csv(os.path.join(RESULTS_DIR, "task_10_6_sleep_summary_by_ru.csv"), index=False)

    print("=" * 96)
    print("TASK 10.6: OPTIMAL SLEEP HOURS & AUTOMATED SCHEDULE RECOMMENDATIONS BY RU TYPE")
    print("=" * 96)
    print(ru_summary.to_string(index=False))

    print("\n" + "=" * 96)
    print("SAMPLE STATION-LEVEL SLEEP WINDOW RECOMMENDATIONS (FIRST 10 STATIONS)")
    print("=" * 96)
    cols_show = [
        "station",
        "ru_type",
        "lowest_load_hours",
        "recommended_window",
        "window_avg_load_pct",
        "recommended_mode",
        "saved_kwh",
        "saving_pct",
    ]
    print(rec_df[cols_show].head(10).to_string(index=False))
    print(f"\n[SAVED] Full Sleep Recommendations -> {SLEEP_REC_CSV}")
    print(f"[SAVED] RU Summary -> {SLEEP_RU_SUMMARY_CSV}")

    # Plot 2-Panel Sleep Hours Recommendation Chart
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.2))

    # Panel A: Frequency of Recommended Sleep Hours Across All 80 Stations
    hour_counts = np.zeros(24, dtype=int)
    for _, row in rec_df.iterrows():
        for h_str in row["lowest_load_hours"].split(","):
            hr = int(h_str.strip().split(":")[0])
            hour_counts[hr] += 1

    hrs = np.arange(24)
    bar_colors = ["#2ca02c" if count >= 25 else "#6baed6" for count in hour_counts]
    axes[0].bar(hrs, hour_counts, color=bar_colors, width=0.72)
    axes[0].set_xticks(np.arange(0, 24, 2))
    axes[0].set_xlabel("Hour of Day (00:00 – 23:00)")
    axes[0].set_ylabel("Number of Base Stations Selecting Hour")
    axes[0].set_title("A. Distribution of Lowest-Load Sleep Hours Across 80 Stations", fontweight="bold", fontsize=10)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Mode Selection Breakdown by RU Type
    ru_list = sorted(rec_df["ru_type"].unique().tolist())
    m3_counts = [int(((rec_df["ru_type"] == r) & (rec_df["recommended_mode_id"] == 3)).sum()) for r in ru_list]
    m2_counts = [int(((rec_df["ru_type"] == r) & (rec_df["recommended_mode_id"] == 2)).sum()) for r in ru_list]
    m1_counts = [int(((rec_df["ru_type"] == r) & (rec_df["recommended_mode_id"] == 1)).sum()) for r in ru_list]

    x = np.arange(len(ru_list))
    axes[1].bar(x, m3_counts, width=0.5, color="#2ca02c", label="Mode 3: Deep Carrier Sleep")
    axes[1].bar(x, m2_counts, bottom=m3_counts, width=0.5, color="#1f77b4", label="Mode 2: Antenna Muting")
    axes[1].bar(x, m1_counts, bottom=np.array(m3_counts) + np.array(m2_counts), width=0.5, color="#ff7f0e", label="Mode 1: Symbol Micro-Sleep")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(ru_list, rotation=15, ha="right")
    axes[1].set_ylabel("Number of Base Stations")
    axes[1].set_title("B. Recommended PS Mode Assignment by Hardware Type", fontweight="bold", fontsize=10)
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    plt.suptitle("Phase 10 — Task 10.6: Automated Sleep Window & Mode Recommendation Engine", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(SLEEP_PNG, dpi=220)
    plt.close()
    print(f"[SAVED] Sleep Recommendations Chart -> {SLEEP_PNG}")
        
def recommend_sleep_window(
    station: str,
    context: Optional[dict] = None,
    window_index: int = 0,
    window_duration: int = 5,
    tariff_per_kwh: float = 2.35,
    co2_factor_kg_per_kwh: float = 0.45,
    currency: str = "EGP",
) -> Dict[str, Union[str, int, float, List[int]]]:
    """Compatibility wrapper returning recommended_start_hour, recommended_end_hour, and recommended_mode."""
    res = recommend_sleep_hours(
        station=station,
        context=context,
        window_index=window_index,
        window_duration=window_duration,
        tariff_per_kwh=tariff_per_kwh,
        co2_factor_kg_per_kwh=co2_factor_kg_per_kwh,
        currency=currency,
    )
    res["recommended_start_hour"] = res["start_hour"]
    res["recommended_end_hour"] = res["end_hour"]
    res["recommended_mode"] = res["recommended_mode_id"]
    return res

if __name__ == "__main__":
    main()