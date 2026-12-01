import os
from typing import Dict, Optional, Union
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

METADATA_PARQUET = os.path.join("data", "processed", "clean.parquet")
ANOMALY_RESIDUALS_NPZ = os.path.join("reports", "anomaly_detection", "normal_residuals_all_splits.npz")
SIM_DIR = os.path.join("reports", "energy_simulator")
RESULTS_DIR = "results"

SIM_CASES_CSV = os.path.join(SIM_DIR, "task_10_3_simulation_scenarios.csv")
SIM_PNG = os.path.join(SIM_DIR, "task_10_3_energy_saving_simulation.png")

MODE_NAMES = {
    0: "Mode 0: Active (Normal)",
    1: "Mode 1: Symbol Micro-Sleep",
    2: "Mode 2: Antenna/Channel Muting",
    3: "Mode 3: Deep Carrier/Cell Sleep",
}

# Hardware-aware reduction factors per PS mode
REDUCTION_TABLE = {
    "Massive_MIMO_AAU": {0: 0.00, 1: 0.20, 2: 0.38, 3: 0.68},
    "Macro_RRU_High":   {0: 0.00, 1: 0.18, 2: 0.28, 3: 0.62},
    "Macro_RRU_Low":    {0: 0.00, 1: 0.16, 2: 0.24, 3: 0.58},
    "Micro_Cell":       {0: 0.00, 1: 0.14, 2: 0.18, 3: 0.52},
    "Unknown":          {0: 0.00, 1: 0.16, 2: 0.25, 3: 0.60},
}


def load_simulation_context() -> dict:
    meta_df = pd.read_parquet(METADATA_PARQUET)[["bs_id", "ru_type"]].drop_duplicates(subset=["bs_id"])
    station_ru_map = dict(zip(meta_df["bs_id"].astype(str), meta_df["ru_type"].astype(str)))

    if not os.path.exists(ANOMALY_RESIDUALS_NPZ):
        raise FileNotFoundError(
            f"{ANOMALY_RESIDUALS_NPZ} not found. Run python -m src.compute_residuals first."
        )
    archive = np.load(ANOMALY_RESIDUALS_NPZ, allow_pickle=True)

    # Combine test_unseen and test_seen forecast windows for simulation lookup
    y_pred = np.concatenate([archive["test_unseen_pred"], archive["test_seen_pred"]], axis=0)
    y_actual = np.concatenate([archive["test_unseen_actual"], archive["test_seen_actual"]], axis=0)
    bs_ids = np.concatenate([archive["test_unseen_bs_ids"], archive["test_seen_bs_ids"]], axis=0).astype(str)
    start_times = np.concatenate([archive["test_unseen_start_times"], archive["test_seen_start_times"]], axis=0).astype(str)

    # Compute per-station 75th percentile energy as QoS high-load safety threshold
    station_q75 = {}
    for bs in np.unique(bs_ids):
        station_q75[bs] = float(np.percentile(y_actual[bs_ids == bs], 75))

    return {
        "y_pred": y_pred,
        "y_actual": y_actual,
        "bs_ids": bs_ids,
        "start_times": start_times,
        "station_ru_map": station_ru_map,
        "station_q75": station_q75,
    }


def is_hour_in_window(hour: int, start_hour: int, end_hour: int) -> bool:
    """Support both same-day windows (e.g., 1 to 5) and overnight wrap-around (e.g., 23 to 5)."""
    if start_hour <= end_hour:
        return start_hour <= hour <= end_hour
    return (hour >= start_hour) or (hour <= end_hour)


def simulate(
    station: str,
    mode: Union[int, str],
    start_hour: int,
    end_hour: int,
    context: Optional[dict] = None,
    window_index: int = 0,
    enforce_qos_guard: bool = True,
) -> Dict[str, Union[str, int, float, np.ndarray]]:
    """
    Simulate 24-hour energy consumption for a 5G base station under a given
    Power Saving mode between start_hour and end_hour.

    Returns a dictionary containing:
      - baseline: 24-step forecasted baseline consumption (kWh)
      - with_saving: 24-step energy consumption after applying PS policy (kWh)
      - summary metrics (total_baseline_kwh, total_with_saving_kwh, saved_kwh, saving_pct)
    """
    if context is None:
        context = load_simulation_context()

    # Normalize mode input (accept integer 0..3 or string name)
    if isinstance(mode, str):
        mode_lower = mode.lower()
        if "deep" in mode_lower or "3" in mode_lower:
            mode_id = 3
        elif "antenna" in mode_lower or "muting" in mode_lower or "2" in mode_lower:
            mode_id = 2
        elif "symbol" in mode_lower or "micro" in mode_lower or "1" in mode_lower:
            mode_id = 1
        else:
            mode_id = 0
    else:
        mode_id = int(np.clip(int(mode), 0, 3))

    station_str = str(station)
    bs_mask = np.where(context["bs_ids"] == station_str)[0]
    if len(bs_mask) == 0:
        raise ValueError(f"Station '{station_str}' not found in available evaluation windows.")

    sel_idx = int(bs_mask[min(window_index, len(bs_mask) - 1)])
    baseline = context["y_pred"][sel_idx].astype(np.float32).copy()
    ru_type = context["station_ru_map"].get(station_str, "Unknown")
    q75_limit = context["station_q75"].get(station_str, float(np.percentile(baseline, 75)))

    base_time = pd.to_datetime(context["start_times"][sel_idx])
    horizon = len(baseline)
    timestamps = pd.date_range(base_time, periods=horizon, freq="h")
    hours = timestamps.hour.values

    reduction_map = REDUCTION_TABLE.get(ru_type, REDUCTION_TABLE["Unknown"])
    target_reduction = reduction_map[mode_id]

    with_saving = baseline.copy()
    applied_modes = np.zeros(horizon, dtype=np.int32)
    qos_throttled_hours = 0

    for step in range(horizon):
        hr = int(hours[step])
        if is_hour_in_window(hr, int(start_hour), int(end_hour)) and mode_id > 0:
            # QoS Safety Guard: prevent deep sleep during high predicted traffic load
            if enforce_qos_guard and baseline[step] > q75_limit and mode_id >= 2:
                # Fallback to lightweight Symbol Micro-Sleep (Mode 1) to protect user throughput
                eff_reduction = reduction_map[1]
                applied_modes[step] = 1
                qos_throttled_hours += 1
            else:
                eff_reduction = target_reduction
                applied_modes[step] = mode_id

            with_saving[step] = baseline[step] * (1.0 - eff_reduction)

    total_base = float(np.sum(baseline))
    total_saved_state = float(np.sum(with_saving))
    saved_kwh = total_base - total_saved_state
    saving_pct = (saved_kwh / max(total_base, 1e-6)) * 100.0

    return {
        "station": station_str,
        "ru_type": ru_type,
        "requested_mode": MODE_NAMES[mode_id],
        "window_hours": f"{int(start_hour):02d}:00 - {int(end_hour):02d}:00",
        "timestamps": timestamps.astype(str).tolist(),
        "hours": hours,
        "Baseline": np.round(baseline, 4),
        "With-saving": np.round(with_saving, 4),
        "applied_modes": applied_modes,
        "total_baseline_kwh": round(total_base, 4),
        "total_with_saving_kwh": round(total_saved_state, 4),
        "saved_kwh": round(saved_kwh, 4),
        "saving_pct": round(saving_pct, 2),
        "qos_throttled_hours": int(qos_throttled_hours),
    }


def main():
    os.makedirs(SIM_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    ctx = load_simulation_context()
    # Pick representative stations across different RU hardware types
    sample_stations = []
    for target_ru in ["Massive_MIMO_AAU", "Macro_RRU_High", "Macro_RRU_Low", "Micro_Cell"]:
        for bs in np.unique(ctx["bs_ids"]):
            if ctx["station_ru_map"].get(bs) == target_ru:
                sample_stations.append(bs)
                break

    scenarios = [
        (sample_stations[0], 3, 0, 5),   # Deep Sleep overnight (00:00 - 05:00) on Massive MIMO
        (sample_stations[0], 2, 22, 6),  # Antenna Muting extended night (22:00 - 06:00) on Massive MIMO
        (sample_stations[1], 3, 1, 5),   # Deep Sleep (01:00 - 05:00) on Macro RRU High
        (sample_stations[2], 2, 0, 6),   # Antenna Muting (00:00 - 06:00) on Macro RRU Low
        (sample_stations[3], 1, 0, 23),  # 24h Symbol Micro-Sleep on Micro Cell
    ]

    rows = []
    sim_outputs = []
    for st, md, sh, eh in scenarios:
        res = simulate(station=st, mode=md, start_hour=sh, end_hour=eh, context=ctx)
        sim_outputs.append(res)
        rows.append(
            {
                "station": res["station"],
                "ru_type": res["ru_type"],
                "requested_mode": res["requested_mode"],
                "active_window": res["window_hours"],
                "total_baseline_kwh": res["total_baseline_kwh"],
                "total_with_saving_kwh": res["total_with_saving_kwh"],
                "saved_kwh": res["saved_kwh"],
                "saving_pct": res["saving_pct"],
                "qos_throttled_hours": res["qos_throttled_hours"],
            }
        )

    sim_df = pd.DataFrame(rows)
    sim_df.to_csv(SIM_CASES_CSV, index=False)
    sim_df.to_csv(os.path.join(RESULTS_DIR, "task_10_3_simulation_scenarios.csv"), index=False)

    print("=" * 96)
    print("TASK 10.3: ENERGY SAVING POLICY SIMULATOR RESULTS (Baseline vs. With-saving)")
    print("=" * 96)
    print(sim_df.to_string(index=False))
    print(f"\n[SAVED] Simulation Scenarios CSV -> {SIM_CASES_CSV}")

    # Plot 2-Panel Simulation Visualization
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.3))

    # Panel A: 24-Hour Trajectory (Baseline vs With-Saving) for Massive MIMO Deep Sleep
    demo = sim_outputs[0]
    steps = np.arange(1, len(demo["Baseline"]) + 1)
    hr_labels = [f"{int(h):02d}:00" for h in demo["hours"]]

    axes[0].plot(steps, demo["Baseline"], color="#1f77b4", marker="o", linewidth=2.2, label="Baseline Forecast (kWh)")
    axes[0].plot(steps, demo["With-saving"], color="#2ca02c", marker="s", linestyle="--", linewidth=2.2, label="With-Saving Policy (kWh)")
    axes[0].fill_between(
        steps,
        demo["With-saving"],
        demo["Baseline"],
        color="#2ca02c",
        alpha=0.18,
        label=f"Saved Energy ({demo['saved_kwh']:.2f} kWh / -{demo['saving_pct']:.1f}%)",
    )
    axes[0].set_xticks(steps[::2])
    axes[0].set_xticklabels(hr_labels[::2], rotation=25, ha="right", fontsize=8.5)
    axes[0].set_xlabel("Time of Day (24-Hour Horizon)")
    axes[0].set_ylabel("Energy Consumption (kWh)")
    axes[0].set_title(
        f"A. 24h Simulation: {demo['station']} ({demo['ru_type']}) | {demo['requested_mode']}",
        fontweight="bold",
        fontsize=10,
    )
    axes[0].legend(fontsize=8.5)
    axes[0].grid(True, linestyle="--", alpha=0.35)

    # Panel B: Baseline vs With-Saving Total Daily Energy Across Scenarios
    sc_labels = [f"{r['ru_type']}\n({r['active_window']})" for r in rows]
    x = np.arange(len(rows))
    b1 = axes[1].bar(x - 0.18, sim_df["total_baseline_kwh"], width=0.35, color="#7f7f7f", label="Baseline Daily Energy (kWh)")
    b2 = axes[1].bar(x + 0.18, sim_df["total_with_saving_kwh"], width=0.35, color="#2ca02c", label="With-Saving Daily Energy (kWh)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(sc_labels, rotation=15, ha="right", fontsize=8)
    axes[1].set_ylabel("Total 24h Energy (kWh)")
    axes[1].set_title("B. Daily Energy Reduction Across Hardware & Policy Scenarios", fontweight="bold", fontsize=10)
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for idx_b, bar in enumerate(b2):
        h = bar.get_height()
        pct = sim_df.loc[idx_b, "saving_pct"]
        axes[1].text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"-{pct:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1b7837")

    plt.suptitle("Phase 10 — Task 10.3: 5G Base Station Energy Saving Simulator", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(SIM_PNG, dpi=220)
    plt.close()
    print(f"[SAVED] Energy Saving Simulation Chart -> {SIM_PNG}")


if __name__ == "__main__":
    main()