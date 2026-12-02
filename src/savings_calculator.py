import os
from typing import Dict, List, Union
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.energy_simulator import load_simulation_context, simulate

SIM_DIR = os.path.join("reports", "energy_simulator")
RESULTS_DIR = "results"

SAVINGS_CSV = os.path.join(SIM_DIR, "task_10_4_energy_cost_carbon_savings.csv")
FLEET_SUMMARY_CSV = os.path.join(SIM_DIR, "task_10_4_fleet_annual_projection.csv")
SAVINGS_PNG = os.path.join(SIM_DIR, "task_10_4_cost_and_carbon_savings.png")


def calculate_savings(
    sim_result: Dict[str, Union[str, int, float, np.ndarray]],
    tariff_per_kwh: float = 2.35,
    co2_factor_kg_per_kwh: float = 0.45,
    currency: str = "EGP",
) -> Dict[str, Union[str, int, float]]:
    """
    Calculate Energy (kWh), Financial Cost, and Carbon Emission (kg CO2) savings
    from a simulation output dictionary using user-supplied tariff and emission factor.
    """
    baseline_arr = np.asarray(sim_result["Baseline"], dtype=np.float64)
    saving_arr = np.asarray(sim_result["With-saving"], dtype=np.float64)

    baseline_kwh = float(np.sum(baseline_arr))
    with_saving_kwh = float(np.sum(saving_arr))
    saved_kwh = max(0.0, baseline_kwh - with_saving_kwh)
    saving_pct = (saved_kwh / max(baseline_kwh, 1e-8)) * 100.0

    # Financial cost calculations
    baseline_cost = baseline_kwh * float(tariff_per_kwh)
    with_saving_cost = with_saving_kwh * float(tariff_per_kwh)
    saved_cost = saved_kwh * float(tariff_per_kwh)

    # Carbon footprint calculations (kg CO2)
    baseline_co2_kg = baseline_kwh * float(co2_factor_kg_per_kwh)
    with_saving_co2_kg = with_saving_kwh * float(co2_factor_kg_per_kwh)
    saved_co2_kg = saved_kwh * float(co2_factor_kg_per_kwh)

    # Annualized 365-day projection per base station
    annual_saved_kwh = saved_kwh * 365.0
    annual_saved_cost = saved_cost * 365.0
    annual_saved_co2_tons = (saved_co2_kg * 365.0) / 1000.0
    # ~21.77 kg CO2 absorbed per mature tree per year
    equivalent_trees = (saved_co2_kg * 365.0) / 21.77

    return {
        "station": sim_result["station"],
        "ru_type": sim_result["ru_type"],
        "requested_mode": sim_result["requested_mode"],
        "active_window": sim_result["window_hours"],
        "tariff_input": float(tariff_per_kwh),
        "currency": currency,
        "co2_factor_input": float(co2_factor_kg_per_kwh),
        "baseline_kwh": round(baseline_kwh, 4),
        "with_saving_kwh": round(with_saving_kwh, 4),
        "saved_kwh": round(saved_kwh, 4),
        "saving_pct": round(saving_pct, 2),
        "baseline_cost": round(baseline_cost, 2),
        "with_saving_cost": round(with_saving_cost, 2),
        "saved_cost": round(saved_cost, 2),
        "baseline_co2_kg": round(baseline_co2_kg, 3),
        "with_saving_co2_kg": round(with_saving_co2_kg, 3),
        "saved_co2_kg": round(saved_co2_kg, 3),
        "annual_saved_kwh": round(annual_saved_kwh, 2),
        "annual_saved_mwh": round(annual_saved_kwh / 1000.0, 3),
        "annual_saved_cost": round(annual_saved_cost, 2),
        "annual_saved_co2_tons": round(annual_saved_co2_tons, 3),
        "equivalent_trees_yr": round(equivalent_trees, 1),
    }


def evaluate_policy_across_fleet(
    context: dict,
    mode: int = 3,
    start_hour: int = 0,
    end_hour: int = 5,
    tariff_per_kwh: float = 2.35,
    co2_factor_kg_per_kwh: float = 0.45,
    currency: str = "EGP",
) -> pd.DataFrame:
    """Evaluate savings across all unique test stations (80 stations) under a unified policy."""
    rows: List[dict] = []
    for bs in sorted(np.unique(context["bs_ids"]).tolist()):
        sim_out = simulate(
            station=bs,
            mode=mode,
            start_hour=start_hour,
            end_hour=end_hour,
            context=context,
            window_index=0,
            enforce_qos_guard=True,
        )
        rows.append(
            calculate_savings(
                sim_result=sim_out,
                tariff_per_kwh=tariff_per_kwh,
                co2_factor_kg_per_kwh=co2_factor_kg_per_kwh,
                currency=currency,
            )
        )
    return pd.DataFrame(rows)


def main():
    os.makedirs(SIM_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Default configurable inputs (commercial electricity tariff & grid CO2 emission factor)
    TARIFF_PER_KWH = 2.35          # EGP per kWh (configurable input)
    CO2_FACTOR_KG_KWH = 0.45       # kg CO2 per kWh (configurable grid emission factor)
    CURRENCY = "EGP"

    ctx = load_simulation_context()

    # Evaluate Mode 3 (Deep Carrier Sleep 00:00 - 05:00) across all 80 test base stations
    fleet_df = evaluate_policy_across_fleet(
        context=ctx,
        mode=3,
        start_hour=0,
        end_hour=5,
        tariff_per_kwh=TARIFF_PER_KWH,
        co2_factor_kg_per_kwh=CO2_FACTOR_KG_KWH,
        currency=CURRENCY,
    )
    fleet_df.to_csv(SAVINGS_CSV, index=False)
    fleet_df.to_csv(os.path.join(RESULTS_DIR, "task_10_4_station_savings.csv"), index=False)

    # Summarize by RU Hardware Type + Total Fleet
    ru_summary = (
        fleet_df.groupby("ru_type", as_index=False)
        .agg(
            stations=("station", "count"),
            daily_baseline_kwh=("baseline_kwh", "sum"),
            daily_saved_kwh=("saved_kwh", "sum"),
            avg_saving_pct=("saving_pct", "mean"),
            daily_saved_cost=("saved_cost", "sum"),
            daily_saved_co2_kg=("saved_co2_kg", "sum"),
            annual_saved_mwh=("annual_saved_mwh", "sum"),
            annual_saved_cost=("annual_saved_cost", "sum"),
            annual_saved_co2_tons=("annual_saved_co2_tons", "sum"),
        )
    )

    total_row = pd.DataFrame(
        [
            {
                "ru_type": "TOTAL_FLEET (80 BS)",
                "stations": int(ru_summary["stations"].sum()),
                "daily_baseline_kwh": round(float(ru_summary["daily_baseline_kwh"].sum()), 2),
                "daily_saved_kwh": round(float(ru_summary["daily_saved_kwh"].sum()), 2),
                "avg_saving_pct": round(float(fleet_df["saving_pct"].mean()), 2),
                "daily_saved_cost": round(float(ru_summary["daily_saved_cost"].sum()), 2),
                "daily_saved_co2_kg": round(float(ru_summary["daily_saved_co2_kg"].sum()), 2),
                "annual_saved_mwh": round(float(ru_summary["annual_saved_mwh"].sum()), 2),
                "annual_saved_cost": round(float(ru_summary["annual_saved_cost"].sum()), 2),
                "annual_saved_co2_tons": round(float(ru_summary["annual_saved_co2_tons"].sum()), 2),
            }
        ]
    )
    summary_all = pd.concat([ru_summary.round(2), total_row], ignore_index=True)
    summary_all.to_csv(FLEET_SUMMARY_CSV, index=False)
    summary_all.to_csv(os.path.join(RESULTS_DIR, "task_10_4_fleet_savings_summary.csv"), index=False)

    print("=" * 96)
    print(
        f"TASK 10.4: ENERGY, COST & CARBON SAVINGS SUMMARY "
        f"(Tariff = {TARIFF_PER_KWH} {CURRENCY}/kWh | CO2 Factor = {CO2_FACTOR_KG_KWH} kg/kWh)"
    )
    print("=" * 96)
    print(summary_all.to_string(index=False))
    print(f"\n[SAVED] Per-Station Savings CSV -> {SAVINGS_CSV}")
    print(f"[SAVED] Fleet Summary CSV -> {FLEET_SUMMARY_CSV}")

    # Plot 2-Panel Economic & Environmental Impact Chart
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    plot_df = ru_summary.sort_values(by="annual_saved_cost", ascending=False)
    x = np.arange(len(plot_df))

    # Panel A: Annual Financial Savings by RU Type
    b1 = axes[0].bar(x, plot_df["annual_saved_cost"] / 1000.0, width=0.52, color="#1f77b4")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(plot_df["ru_type"], rotation=15, ha="right")
    axes[0].set_ylabel(f"Annual Cost Savings (Thousand {CURRENCY} / Year)")
    axes[0].set_title(
        f"A. Annual Cost Reduction by RU Hardware (@ {TARIFF_PER_KWH} {CURRENCY}/kWh)",
        fontweight="bold",
        fontsize=10,
    )
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    for bar in b1:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2.0, h + 1.0, f"{h:.1f}K", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel B: Annual Carbon Footprint Reduction (Metric Tons CO2) by RU Type
    b2 = axes[1].bar(x, plot_df["annual_saved_co2_tons"], width=0.52, color="#2ca02c")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(plot_df["ru_type"], rotation=15, ha="right")
    axes[1].set_ylabel("Annual CO₂ Reduction (Metric Tons / Year)")
    axes[1].set_title(
        f"B. Annual Carbon Abatement (@ {CO2_FACTOR_KG_KWH} kg CO₂/kWh)",
        fontweight="bold",
        fontsize=10,
    )
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for bar in b2:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2.0, h + 0.3, f"{h:.1f} t", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.suptitle("Phase 10 — Task 10.4: Financial & Carbon Savings Calculator (80 5G Stations)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(SAVINGS_PNG, dpi=220)
    plt.close()
    print(f"[SAVED] Cost & Carbon Savings Chart -> {SAVINGS_PNG}")


if __name__ == "__main__":
    main()