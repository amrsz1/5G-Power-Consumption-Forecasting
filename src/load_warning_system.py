import os
from typing import Dict, List, Optional, Union
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.energy_simulator import (
    load_simulation_context,
    is_hour_in_window,
    MODE_NAMES,
)

SIM_DIR = os.path.join("reports", "energy_simulator")
RESULTS_DIR = "results"

WARNINGS_CSV = os.path.join(SIM_DIR, "task_10_5_load_warning_audit.csv")
WARNINGS_PNG = os.path.join(SIM_DIR, "task_10_5_load_warning_guardrail.png")


def estimate_predicted_load_pct(
    baseline_kwh: np.ndarray,
    station_min_kwh: float,
    station_max_kwh: float,
) -> np.ndarray:
    """
    Map forecasted energy trajectory (kWh) to normalized predicted traffic load (%)
    bounded between [5%, 100%] using hardware dynamic power range.
    """
    denom = max(station_max_kwh - station_min_kwh, 1e-4)
    norm = (baseline_kwh - station_min_kwh) / denom
    return np.clip(norm * 100.0, 5.0, 100.0)


def find_best_safe_window(
    hours: np.ndarray,
    load_pct: np.ndarray,
    window_duration: int = 5,
) -> str:
    """Find the contiguous off-peak window with the lowest average predicted traffic load."""
    n = len(hours)
    dur = max(1, min(window_duration, n))
    best_avg = float("inf")
    best_start, best_end = int(hours[0]), int(hours[min(dur - 1, n - 1)])

    for i in range(n):
        idx_slice = [(i + k) % n for k in range(dur)]
        avg_l = float(np.mean(load_pct[idx_slice]))
        if avg_l < best_avg:
            best_avg = avg_l
            best_start = int(hours[idx_slice[0]])
            best_end = int(hours[idx_slice[-1]])

    return f"{best_start:02d}:00 - {best_end:02d}:00 (Avg Load: {best_avg:.1f}%)"


def check_load_warning(
    station: str,
    requested_mode: int,
    start_hour: int,
    end_hour: int,
    context: Optional[dict] = None,
    window_index: int = 0,
    warning_threshold_pct: float = 35.0,
    critical_threshold_pct: float = 65.0,
) -> Dict[str, Union[str, int, float, bool, List[str], np.ndarray]]:
    """
    Evaluate predicted traffic load inside [start_hour, end_hour] before applying
    an energy-saving mode. Emits SAFE, WARNING, or CRITICAL alerts and recommends
    a safe fallback mode and optimal off-peak window when load is high.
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
    timestamps = pd.date_range(base_time, periods=len(baseline_kwh), freq="h")
    hours = timestamps.hour.values
    ru_type = context["station_ru_map"].get(station_str, "Unknown")

    in_win_mask = np.array([is_hour_in_window(int(h), int(start_hour), int(end_hour)) for h in hours], dtype=bool)
    selected_loads = load_pct[in_win_mask]
    selected_hours = hours[in_win_mask]

    peak_load = float(np.max(selected_loads)) if len(selected_loads) > 0 else 0.0
    mean_load = float(np.mean(selected_loads)) if len(selected_loads) > 0 else 0.0
    high_load_hours = [f"{int(h):02d}:00" for h, l in zip(selected_hours, selected_loads) if l > warning_threshold_pct]

    mode_id = int(np.clip(int(requested_mode), 0, 3))

    if peak_load > critical_threshold_pct and mode_id >= 1:
        severity = "CRITICAL"
        warning_triggered = True
        recommended_mode = 0
        alert_msg = (
            f"CRITICAL LOAD ALERT: Peak predicted load reaches {peak_load:.1f}% (> {critical_threshold_pct:.0f}%). "
            f"Blocked {MODE_NAMES[mode_id]} to prevent QoS degradation; enforced Mode 0 (Full Active)."
        )
    elif peak_load > warning_threshold_pct and mode_id >= 2:
        severity = "WARNING"
        warning_triggered = True
        recommended_mode = 1
        alert_msg = (
            f"HIGH LOAD WARNING: Peak predicted load is {peak_load:.1f}% (> {warning_threshold_pct:.0f}%). "
            f"Downgraded from {MODE_NAMES[mode_id]} to Mode 1 (Symbol Micro-Sleep)."
        )
    else:
        severity = "SAFE"
        warning_triggered = False
        recommended_mode = mode_id
        alert_msg = (
            f"SAFE TO ACTIVATE: Peak predicted load is {peak_load:.1f}% (<= {warning_threshold_pct:.0f}%). "
            f"{MODE_NAMES[mode_id]} approved without QoS risk."
        )

    duration_hrs = int(np.sum(in_win_mask))
    safe_alt_window = find_best_safe_window(hours, load_pct, window_duration=max(1, duration_hrs))

    return {
        "station": station_str,
        "ru_type": ru_type,
        "selected_window": f"{int(start_hour):02d}:00 - {int(end_hour):02d}:00",
        "requested_mode": MODE_NAMES[mode_id],
        "recommended_mode": MODE_NAMES[recommended_mode],
        "warning_triggered": warning_triggered,
        "severity": severity,
        "window_mean_load_pct": round(mean_load, 2),
        "window_peak_load_pct": round(peak_load, 2),
        "high_load_hours_count": len(high_load_hours),
        "high_load_hours": ", ".join(high_load_hours) if high_load_hours else "None",
        "recommended_safe_window": safe_alt_window,
        "alert_message": alert_msg,
        "hours": hours,
        "load_pct": np.round(load_pct, 2),
        "in_win_mask": in_win_mask,
    }


def main():
    os.makedirs(SIM_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    ctx = load_simulation_context()
    unique_bs = sorted(np.unique(ctx["bs_ids"]).tolist())

    # Test contrasting scheduling scenarios (Daytime Peak vs Evening Transition vs Night Off-Peak)
    audit_scenarios = [
        (unique_bs[0], 3, 12, 16),  # Daytime peak window -> expects CRITICAL block
        (unique_bs[0], 3, 1, 5),    # Deep night off-peak -> expects SAFE approval
        (unique_bs[1], 2, 18, 22),  # Evening high load -> expects WARNING downgrade to Mode 1
        (unique_bs[2], 3, 13, 17),  # Afternoon peak -> expects CRITICAL block
        (unique_bs[3], 2, 0, 5),    # Overnight window -> expects SAFE approval
    ]

    rows = []
    outputs = []
    for st, md, sh, eh in audit_scenarios:
        res = check_load_warning(station=st, requested_mode=md, start_hour=sh, end_hour=eh, context=ctx)
        outputs.append(res)
        rows.append(
            {
                "station": res["station"],
                "ru_type": res["ru_type"],
                "selected_window": res["selected_window"],
                "requested_mode": res["requested_mode"],
                "severity": res["severity"],
                "warning_triggered": res["warning_triggered"],
                "window_mean_load_pct": res["window_mean_load_pct"],
                "window_peak_load_pct": res["window_peak_load_pct"],
                "recommended_mode": res["recommended_mode"],
                "recommended_safe_window": res["recommended_safe_window"],
            }
        )

    audit_df = pd.DataFrame(rows)
    audit_df.to_csv(WARNINGS_CSV, index=False)
    audit_df.to_csv(os.path.join(RESULTS_DIR, "task_10_5_load_warnings.csv"), index=False)

    print("=" * 96)
    print("TASK 10.5: PREDICTED TRAFFIC LOAD WARNING & QOS GUARDRAIL AUDIT")
    print("=" * 96)
    print(audit_df.to_string(index=False))

    print("\n" + "=" * 96)
    print("SAMPLE OPERATOR ALERT MESSAGES")
    print("=" * 96)
    for out in outputs[:3]:
        print(f"[{out['severity']}] {out['station']} ({out['selected_window']}): {out['alert_message']}")
        if out["warning_triggered"]:
            print(f"   -> Suggested Safe Window: {out['recommended_safe_window']}")

    # Plot 2-Panel Load Warning Guardrail Visualization
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.3))

    # Panel A: High-Load Blocked Window (12:00 - 16:00) vs Safe Night Window (01:00 - 05:00)
    crit_case = outputs[0]
    safe_case = outputs[1]
    steps = np.arange(1, len(crit_case["load_pct"]) + 1)
    hr_labels = [f"{int(h):02d}:00" for h in crit_case["hours"]]

    axes[0].plot(steps, crit_case["load_pct"], color="#1f77b4", marker="o", linewidth=2.2, label="Predicted Traffic Load (%)")
    axes[0].axhline(65.0, color="#d62728", linestyle="--", linewidth=1.4, label="Critical Threshold (65%)")
    axes[0].axhline(35.0, color="#ff7f0e", linestyle="-.", linewidth=1.4, label="Warning Threshold (35%)")

    # Shade blocked window in red and safe window in green
    for idx_s in np.where(crit_case["in_win_mask"])[0]:
        axes[0].axvspan(steps[idx_s] - 0.5, steps[idx_s] + 0.5, color="#d62728", alpha=0.18)
    for idx_s in np.where(safe_case["in_win_mask"])[0]:
        axes[0].axvspan(steps[idx_s] - 0.5, steps[idx_s] + 0.5, color="#2ca02c", alpha=0.18)

    axes[0].set_xticks(steps[::2])
    axes[0].set_xticklabels(hr_labels[::2], rotation=25, ha="right", fontsize=8.5)
    axes[0].set_ylim(0, 110)
    axes[0].set_xlabel("Time of Day (24-Hour Horizon)")
    axes[0].set_ylabel("Predicted Traffic Load (%)")
    axes[0].set_title(f"A. QoS Guardrail: Blocked Peak (Red) vs. Safe Sleep (Green) — {crit_case['station']}", fontweight="bold", fontsize=9.8)
    axes[0].legend(fontsize=8, loc="upper left")
    axes[0].grid(True, linestyle="--", alpha=0.35)

    # Panel B: Peak Window Load Across Audited Scenarios
    sc_names = [f"{r['station']}\n({r['selected_window']})" for r in rows]
    peaks = audit_df["window_peak_load_pct"].values
    bar_colors = [
        "#d62728" if s == "CRITICAL" else ("#ff7f0e" if s == "WARNING" else "#2ca02c")
        for s in audit_df["severity"]
    ]
    x = np.arange(len(rows))
    bars = axes[1].bar(x, peaks, width=0.5, color=bar_colors)
    axes[1].axhline(65.0, color="#d62728", linestyle="--", linewidth=1.3, label="Critical Block (65%)")
    axes[1].axhline(35.0, color="#ff7f0e", linestyle="-.", linewidth=1.3, label="Warning Downgrade (35%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(sc_names, rotation=15, ha="right", fontsize=8)
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel("Peak Predicted Load in Window (%)")
    axes[1].set_title("B. Automated Severity Classification Across Schedule Scenarios", fontweight="bold", fontsize=9.8)
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for idx_b, bar in enumerate(bars):
        h = bar.get_height()
        sev = audit_df.loc[idx_b, "severity"]
        axes[1].text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{h:.1f}%\n[{sev}]", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    plt.suptitle("Phase 10 — Task 10.5: High-Load Early Warning & QoS Protection System", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(WARNINGS_PNG, dpi=220)
    plt.close()
    print(f"\n[SAVED] Load Warning Guardrail Chart -> {WARNINGS_PNG}")


if __name__ == "__main__":
    main()