import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.energy_simulator import load_simulation_context, simulate, REDUCTION_TABLE
from src.savings_calculator import calculate_savings
from src.load_warning_system import check_load_warning

METADATA_PARQUET = os.path.join("data", "processed", "clean.parquet")
SIM_DIR = os.path.join("reports", "energy_simulator")
RESULTS_DIR = "results"

AUDIT_CSV = os.path.join(SIM_DIR, "task_10_7_sanity_audit_report.csv")
EDA_VS_SIM_CSV = os.path.join(SIM_DIR, "task_10_7_eda_vs_simulator_consistency.csv")
AUDIT_PNG = os.path.join(SIM_DIR, "task_10_7_eda_vs_simulator_audit.png")


def main():
    os.makedirs(SIM_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    df_eda = pd.read_parquet(METADATA_PARQUET)
    time_col = next((c for c in ["timestamp", "time", "datetime"] if c in df_eda.columns), df_eda.columns[1])
    energy_col = next((c for c in df_eda.columns if "energy" in c.lower()), "energy_kwh")
    df_eda["hour"] = pd.to_datetime(df_eda[time_col]).dt.hour

    ctx = load_simulation_context()
    checks = []

    # -------------------------------------------------------------------------
    # CHECK 1: Hardware Power Ranking Consistency (EDA Empirical vs Simulator)
    # -------------------------------------------------------------------------
    eda_ru_means = df_eda.groupby("ru_type")[energy_col].mean().to_dict()
    sim_ru_means = {}
    for ru in eda_ru_means.keys():
        ru_mask = np.array([ctx["station_ru_map"].get(bs) == ru for bs in ctx["bs_ids"]])
        if np.any(ru_mask):
            sim_ru_means[ru] = float(np.mean(ctx["y_pred"][ru_mask]))

    expected_order = ["Massive_MIMO_AAU", "Macro_RRU_High", "Macro_RRU_Low", "Micro_Cell"]
    present_order = [r for r in expected_order if r in sim_ru_means and r in eda_ru_means]
    eda_vals_ordered = [eda_ru_means[r] for r in present_order]
    sim_vals_ordered = [sim_ru_means[r] for r in present_order]

    eda_monotonic = all(eda_vals_ordered[i] > eda_vals_ordered[i + 1] for i in range(len(eda_vals_ordered) - 1))
    sim_monotonic = all(sim_vals_ordered[i] > sim_vals_ordered[i + 1] for i in range(len(sim_vals_ordered) - 1))
    max_rel_diff_pct = float(
        np.max([abs(s - e) / max(e, 1e-6) * 100.0 for s, e in zip(sim_vals_ordered, eda_vals_ordered)])
    )

    checks.append(
        {
            "check_id": "CHK-01",
            "audit_dimension": "Hardware RU Power Hierarchy (EDA vs Simulator)",
            "expected_rule": "Massive_MIMO > Macro_High > Macro_Low > Micro_Cell",
            "observed_evidence": f"EDA: {[round(v, 2) for v in eda_vals_ordered]} | Sim: {[round(v, 2) for v in sim_vals_ordered]} (Max gap: {max_rel_diff_pct:.1f}%)",
            "status": "PASS" if (eda_monotonic and sim_monotonic and max_rel_diff_pct < 15.0) else "FAIL",
        }
    )

    # -------------------------------------------------------------------------
    # CHECK 2: Monotonic Energy Savings Across PS Modes (0 < 1 < 2 <= 3)
    # -------------------------------------------------------------------------
    test_bs = sorted(np.unique(ctx["bs_ids"]).tolist())[0]
    mode_savings = []
    for m in [0, 1, 2, 3]:
        out_m = simulate(station=test_bs, mode=m, start_hour=1, end_hour=5, context=ctx, enforce_qos_guard=False)
        mode_savings.append(out_m["saved_kwh"])

    modes_monotonic = (
        (mode_savings[0] == 0.0)
        and (mode_savings[0] < mode_savings[1] < mode_savings[2] <= mode_savings[3])
    )
    checks.append(
        {
            "check_id": "CHK-02",
            "audit_dimension": "Monotonic Mode Savings Ordering",
            "expected_rule": "Saved(Mode 0)=0 < Mode 1 < Mode 2 <= Mode 3",
            "observed_evidence": f"Saved kWh by mode [0..3]: {[round(v, 3) for v in mode_savings]}",
            "status": "PASS" if modes_monotonic else "FAIL",
        }
    )

    # -------------------------------------------------------------------------
    # CHECK 3: Physical Bounds & Energy Conservation Across All 80 Stations
    # -------------------------------------------------------------------------
    all_non_negative = True
    all_bounded_below_base = True
    max_hourly_reduction_pct = 0.0

    for bs in sorted(np.unique(ctx["bs_ids"]).tolist()):
        out_s = simulate(station=bs, mode=3, start_hour=0, end_hour=5, context=ctx, enforce_qos_guard=True)
        b_arr = np.asarray(out_s["Baseline"])
        s_arr = np.asarray(out_s["With-saving"])
        if np.any(s_arr < 0.0):
            all_non_negative = False
        if np.any(s_arr > b_arr + 1e-5):
            all_bounded_below_base = False
        hr_red = np.max((b_arr - s_arr) / np.maximum(b_arr, 1e-6) * 100.0)
        max_hourly_reduction_pct = max(max_hourly_reduction_pct, float(hr_red))

    checks.append(
        {
            "check_id": "CHK-03",
            "audit_dimension": "Physical Bounds & Residual Standby Power",
            "expected_rule": "0 <= With-saving <= Baseline & Max hourly cut <= 70% (SSB anchor kept)",
            "observed_evidence": f"NonNeg={all_non_negative}, Bounded={all_bounded_below_base}, MaxHourlyCut={max_hourly_reduction_pct:.1f}%",
            "status": "PASS" if (all_non_negative and all_bounded_below_base and max_hourly_reduction_pct <= 70.0) else "FAIL",
        }
    )

    # -------------------------------------------------------------------------
    # CHECK 4: Diurnal Trough Alignment with EDA Hourly Curve
    # -------------------------------------------------------------------------
    eda_hourly = df_eda.groupby("hour")[energy_col].mean()
    eda_min_hour = int(eda_hourly.idxmin())
    eda_max_hour = int(eda_hourly.idxmax())
    night_window_hours = {0, 1, 2, 3, 4, 5}
    diurnal_aligned = (eda_min_hour in night_window_hours) and (eda_max_hour not in night_window_hours)

    checks.append(
        {
            "check_id": "CHK-04",
            "audit_dimension": "Diurnal Off-Peak Alignment with EDA",
            "expected_rule": "EDA minimum energy hour falls inside [00:00-05:00] sleep window",
            "observed_evidence": f"EDA Min Hour={eda_min_hour:02d}:00 ({eda_hourly[eda_min_hour]:.2f} kWh) | Peak Hour={eda_max_hour:02d}:00 ({eda_hourly[eda_max_hour]:.2f} kWh)",
            "status": "PASS" if diurnal_aligned else "FAIL",
        }
    )

    # -------------------------------------------------------------------------
    # CHECK 5: QoS Guardrail Blocks Daytime Peak Sleep & Approves Night Sleep
    # -------------------------------------------------------------------------
    warn_day = check_load_warning(station=test_bs, requested_mode=3, start_hour=12, end_hour=16, context=ctx)
    warn_night = check_load_warning(station=test_bs, requested_mode=3, start_hour=1, end_hour=5, context=ctx)
    qos_valid = bool(warn_day["warning_triggered"]) and (not bool(warn_night["warning_triggered"]))

    checks.append(
        {
            "check_id": "CHK-05",
            "audit_dimension": "QoS High-Load Guardrail Consistency",
            "expected_rule": "Daytime peak (12-16h) triggers warning; Night trough (01-05h) is SAFE",
            "observed_evidence": f"Day Severity={warn_day['severity']} (Peak={warn_day['window_peak_load_pct']}%) | Night Severity={warn_night['severity']} (Peak={warn_night['window_peak_load_pct']}%)",
            "status": "PASS" if qos_valid else "FAIL",
        }
    )

    # -------------------------------------------------------------------------
    # CHECK 6: Financial & Carbon Accounting Linearity
    # -------------------------------------------------------------------------
    sim_sample = simulate(station=test_bs, mode=3, start_hour=0, end_hour=5, context=ctx)
    sav_sample = calculate_savings(sim_sample, tariff_per_kwh=2.50, co2_factor_kg_per_kwh=0.45)
    cost_err = abs(sav_sample["saved_cost"] - sav_sample["saved_kwh"] * 2.50)
    co2_err = abs(sav_sample["saved_co2_kg"] - sav_sample["saved_kwh"] * 0.45)
    accounting_ok = (cost_err < 0.02) and (co2_err < 0.01)

    checks.append(
        {
            "check_id": "CHK-06",
            "audit_dimension": "Financial & Carbon Accounting Precision",
            "expected_rule": "Exact linear scaling with tariff & emission factor inputs",
            "observed_evidence": f"Saved={sav_sample['saved_kwh']} kWh -> Cost={sav_sample['saved_cost']} EGP, CO2={sav_sample['saved_co2_kg']} kg",
            "status": "PASS" if accounting_ok else "FAIL",
        }
    )

    audit_df = pd.DataFrame(checks)
    audit_df.to_csv(AUDIT_CSV, index=False)
    audit_df.to_csv(os.path.join(RESULTS_DIR, "task_10_7_sanity_audit_report.csv"), index=False)

    # Export EDA vs Simulator Comparison Table by RU Type
    comp_rows = []
    for ru in present_order:
        comp_rows.append(
            {
                "ru_type": ru,
                "eda_mean_kwh": round(eda_ru_means[ru], 4),
                "simulator_baseline_mean_kwh": round(sim_ru_means[ru], 4),
                "relative_deviation_pct": round(abs(sim_ru_means[ru] - eda_ru_means[ru]) / eda_ru_means[ru] * 100.0, 2),
                "max_mode3_reduction_pct": round(REDUCTION_TABLE[ru][3] * 100.0, 1),
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(EDA_VS_SIM_CSV, index=False)
    comp_df.to_csv(os.path.join(RESULTS_DIR, "task_10_7_eda_vs_simulator_consistency.csv"), index=False)

    print("=" * 96)
    print("TASK 10.7: SIMULATOR LOGICAL & PHYSICAL SANITY AUDIT (EDA CONSISTENCY)")
    print("=" * 96)
    print(audit_df[["check_id", "audit_dimension", "status", "observed_evidence"]].to_string(index=False))

    print("\n" + "=" * 96)
    print("EDA EMPIRICAL MEAN VS. SIMULATOR BASELINE MEAN BY RU TYPE")
    print("=" * 96)
    print(comp_df.to_string(index=False))

    # Plot 2-Panel EDA vs Simulator Consistency Figure
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    # Panel A: EDA Empirical Mean vs Simulator Baseline Mean by RU Hardware
    x = np.arange(len(comp_df))
    b1 = axes[0].bar(x - 0.18, comp_df["eda_mean_kwh"], width=0.35, color="#1f77b4", label="EDA Empirical Mean (kWh)")
    b2 = axes[0].bar(x + 0.18, comp_df["simulator_baseline_mean_kwh"], width=0.35, color="#ff7f0e", label="Simulator Baseline Mean (kWh)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(comp_df["ru_type"], rotation=15, ha="right")
    axes[0].set_ylabel("Mean Hourly Energy (kWh)")
    axes[0].set_title("A. Hardware Energy Hierarchy: EDA vs. Simulator Baseline", fontweight="bold", fontsize=10)
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2.0, h + 0.15, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)

    # Panel B: Normalized Diurnal Shape (EDA Hourly Curve vs Simulator Baseline Curve)
    eda_norm = (eda_hourly.values - eda_hourly.values.min()) / (eda_hourly.values.max() - eda_hourly.values.min())
    # Compute hourly mean from simulator baseline windows
    sim_hr_sum = np.zeros(24)
    sim_hr_cnt = np.zeros(24)
    for idx_w in range(len(ctx["y_pred"])):
        bt = pd.to_datetime(ctx["start_times"][idx_w])
        hrs_w = (pd.date_range(bt, periods=ctx["y_pred"].shape[1], freq="h")).hour.values
        for step_h, hr_val in enumerate(hrs_w):
            sim_hr_sum[hr_val] += ctx["y_pred"][idx_w, step_h]
            sim_hr_cnt[hr_val] += 1
    sim_hourly = sim_hr_sum / np.maximum(sim_hr_cnt, 1)
    sim_norm = (sim_hourly - sim_hourly.min()) / (sim_hourly.max() - sim_hourly.min())

    hrs = np.arange(24)
    axes[1].plot(hrs, eda_norm, color="#1f77b4", marker="o", linewidth=2.2, label="EDA Empirical Diurnal Curve (Normalized)")
    axes[1].plot(hrs, sim_norm, color="#2ca02c", marker="s", linestyle="--", linewidth=2.2, label="Simulator Forecast Curve (Normalized)")
    axes[1].axvspan(0, 5, color="#2ca02c", alpha=0.14, label="Recommended Sleep Window (00:00-05:00)")
    axes[1].set_xticks(np.arange(0, 24, 2))
    axes[1].set_xlabel("Hour of Day (00:00 – 23:00)")
    axes[1].set_ylabel("Normalized Energy Profile [0 – 1]")
    axes[1].set_title("B. Diurnal Cycle Alignment: EDA vs. Simulator", fontweight="bold", fontsize=10)
    axes[1].legend(fontsize=8.2)
    axes[1].grid(True, linestyle="--", alpha=0.35)

    plt.suptitle("Phase 10 — Task 10.7: Physical & Logical Sanity Audit (EDA Consistency)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(AUDIT_PNG, dpi=220)
    plt.close()
    print(f"\n[SAVED] Audit Report -> {AUDIT_CSV}")
    print(f"[SAVED] EDA vs Simulator Chart -> {AUDIT_PNG}")


if __name__ == "__main__":
    main()