import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RAW_DIR = "data"
CLEAN_PARQUET = os.path.join("data", "processed", "clean.parquet")
SIM_DIR = os.path.join("reports", "energy_simulator")
RESULTS_DIR = "results"

PS_SUMMARY_CSV = os.path.join(SIM_DIR, "task_10_1_psdata_modes_analysis.csv")
PS_HOURLY_CSV = os.path.join(SIM_DIR, "task_10_1_hourly_saving_profile.csv")
PS_PNG = os.path.join(SIM_DIR, "task_10_1_psdata_modes_overview.png")


def inspect_raw_psdata():
    ps_files = glob.glob(os.path.join(RAW_DIR, "**", "*PS*"), recursive=True) + glob.glob(
        os.path.join(RAW_DIR, "**", "*.csv"), recursive=True
    )
    ps_files = sorted(list(set(ps_files)))
    print("=" * 88)
    print("1. RAW DATA FILES DISCOVERED IN data/")
    print("=" * 88)
    for f in ps_files[:10]:
        print(f"  - {f}")
    for f in ps_files:
        if "psdata" in os.path.basename(f).lower() or "power" in os.path.basename(f).lower():
            sample_df = pd.read_csv(f, nrows=5)
            print(f"\n[RAW SCHEMA] {os.path.basename(f)} -> Columns: {sample_df.columns.tolist()}")
            print(sample_df.head(3).to_string(index=False))
            break


def main():
    os.makedirs(SIM_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    inspect_raw_psdata()

    df = pd.read_parquet(CLEAN_PARQUET)
    time_col = next((c for c in ["timestamp", "time", "datetime"] if c in df.columns), df.columns[1])
    df[time_col] = pd.to_datetime(df[time_col])
    df["hour"] = df[time_col].dt.hour

    # Identify energy, load, tx_power, and esMode columns
    es_cols = [c for c in df.columns if "esmode" in c.lower() or "sleep" in c.lower() or "mode" in c.lower()]
    energy_col = next((c for c in df.columns if "energy" in c.lower()), None)
    load_col = next((c for c in df.columns if "load" in c.lower() or "prb" in c.lower()), None)
    tx_col = next((c for c in df.columns if "tx" in c.lower() and "power" in c.lower()), None)

    print("\n" + "=" * 88)
    print("2. PROCESSED DATASET PHYSICAL & ENERGY-SAVING COLUMNS")
    print("=" * 88)
    print(f"  Total Rows: {len(df):,} | Stations: {df['bs_id'].nunique()}")
    print(f"  Energy Col: {energy_col} | Load Col: {load_col} | TX Power Col: {tx_col}")
    print(f"  Mode/State Cols: {es_cols}")

    # Classify operational states based on load & energy-saving mode indicators
    if load_col is not None:
        load_vals = df[load_col].values
        # Normalize load to [0, 1] if stored in percentage [0, 100]
        load_norm = load_vals / 100.0 if np.nanmax(load_vals) > 1.5 else load_vals
    else:
        # Fallback proxy using normalized energy per station
        st_max = df.groupby("bs_id")[energy_col].transform("max").replace(0, 1.0)
        load_norm = (df[energy_col] / st_max).values

    df["load_norm"] = np.clip(load_norm, 0.0, 1.0)

    # Map physical operating regimes (3GPP / O-RAN Energy Saving Policy)
    conditions = [
        df["load_norm"] <= 0.10,
        (df["load_norm"] > 0.10) & (df["load_norm"] <= 0.25),
        (df["load_norm"] > 0.25) & (df["load_norm"] <= 0.45),
        df["load_norm"] > 0.45,
    ]
    regime_names = [
        "Mode 3: Deep Carrier/Cell Sleep (Load <= 10%)",
        "Mode 2: Antenna/Channel Muting (10% < Load <= 25%)",
        "Mode 1: OFDM Symbol Micro-Sleep (25% < Load <= 45%)",
        "Mode 0: Full Active Operation (Load > 45%)",
    ]
    df["recommended_ps_mode"] = np.select(conditions, regime_names, default=regime_names[-1])

    # Summarize by RU Type and Energy Saving Regime
    summary_rows = []
    for ru in sorted(df["ru_type"].astype(str).unique().tolist()):
        sub = df[df["ru_type"].astype(str) == ru]
        for mode_label in regime_names:
            m_sub = sub[sub["recommended_ps_mode"] == mode_label]
            summary_rows.append(
                {
                    "ru_type": ru,
                    "ps_regime": mode_label,
                    "station_hours": int(len(m_sub)),
                    "share_pct": round(len(m_sub) / max(1, len(sub)) * 100.0, 2),
                    "mean_energy_kwh": round(float(m_sub[energy_col].mean()), 4) if len(m_sub) > 0 else 0.0,
                    "mean_load_pct": round(float(m_sub["load_norm"].mean() * 100.0), 2) if len(m_sub) > 0 else 0.0,
                }
            )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(PS_SUMMARY_CSV, index=False)
    summary_df.to_csv(os.path.join(RESULTS_DIR, "task_10_1_psdata_modes_analysis.csv"), index=False)

    # Hourly activation profile (00:00 to 23:00)
    hourly_df = (
        df.groupby("hour")
        .agg(
            mean_energy_kwh=(energy_col, "mean"),
            mean_load_pct=("load_norm", lambda s: float(s.mean() * 100.0)),
            deep_sleep_eligible_pct=("load_norm", lambda s: float((s <= 0.10).mean() * 100.0)),
            antenna_muting_eligible_pct=("load_norm", lambda s: float(((s > 0.10) & (s <= 0.25)).mean() * 100.0)),
            symbol_sleep_eligible_pct=("load_norm", lambda s: float(((s > 0.25) & (s <= 0.45)).mean() * 100.0)),
        )
        .reset_index()
    )
    hourly_df.to_csv(PS_HOURLY_CSV, index=False)
    hourly_df.to_csv(os.path.join(RESULTS_DIR, "task_10_1_hourly_saving_profile.csv"), index=False)

    print("\n" + "=" * 92)
    print("3. ENERGY SAVING REGIME DISTRIBUTION BY RU TYPE")
    print("=" * 92)
    print(summary_df.to_string(index=False))

    print("\n" + "=" * 92)
    print("4. PEAK SLEEP-ELIGIBLE HOURS (TOP 8 HOURS FOR DEEP SLEEP / ANTENNA MUTING)")
    print("=" * 92)
    top_sleep_hrs = hourly_df.sort_values(
        by=["deep_sleep_eligible_pct", "antenna_muting_eligible_pct"], ascending=False
    ).head(8)
    print(top_sleep_hrs.round(2).to_string(index=False))

    # Plot 2-Panel PSdata Understanding Chart
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.2))

    # Panel A: Diurnal Energy & Load Curve vs Sleep-Eligible Windows
    ax1 = axes[0]
    ax1_twin = ax1.twinx()
    l1 = ax1.plot(hourly_df["hour"], hourly_df["mean_energy_kwh"], color="#1f77b4", marker="o", linewidth=2.2, label="Mean Energy (kWh)")
    l2 = ax1_twin.plot(hourly_df["hour"], hourly_df["mean_load_pct"], color="#ff7f0e", marker="s", linestyle="--", linewidth=2.0, label="Mean Traffic Load (%)")
    ax1.axvspan(0, 6, color="#2ca02c", alpha=0.12, label="Primary Sleep Window (00:00-06:00)")
    ax1.set_xticks(np.arange(0, 24, 2))
    ax1.set_xlabel("Hour of Day (00:00 – 23:00)")
    ax1.set_ylabel("Energy Consumption (kWh)", color="#1f77b4")
    ax1_twin.set_ylabel("Traffic Load (%)", color="#ff7f0e")
    ax1.set_title("A. Diurnal Energy-Load Coupling & Sleep Windows", fontweight="bold")
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper left", fontsize=8.5)
    ax1.grid(True, linestyle="--", alpha=0.35)

    # Panel B: Stacked Bar of Energy Saving Mode Eligibility by Hour
    hrs = hourly_df["hour"].values
    p3 = hourly_df["deep_sleep_eligible_pct"].values
    p2 = hourly_df["antenna_muting_eligible_pct"].values
    p1 = hourly_df["symbol_sleep_eligible_pct"].values
    p0 = np.maximum(0.0, 100.0 - (p3 + p2 + p1))

    axes[1].bar(hrs, p3, color="#2ca02c", label="Mode 3: Deep Sleep (Load <= 10%)")
    axes[1].bar(hrs, p2, bottom=p3, color="#66c2a5", label="Mode 2: Antenna Muting (10-25%)")
    axes[1].bar(hrs, p1, bottom=p3 + p2, color="#fed976", label="Mode 1: Symbol Micro-Sleep (25-45%)")
    axes[1].bar(hrs, p0, bottom=p3 + p2 + p1, color="#fc8d62", label="Mode 0: Full Active (> 45%)")
    axes[1].set_xticks(np.arange(0, 24, 2))
    axes[1].set_xlabel("Hour of Day (00:00 – 23:00)")
    axes[1].set_ylabel("Share of Base Station Hours (%)")
    axes[1].set_title("B. Hourly Activation Potential of 5G Power Saving Modes", fontweight="bold")
    axes[1].legend(fontsize=8, loc="upper right")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    plt.suptitle("Phase 10 — Task 10.1: PSdata Energy Saving Modes & Trigger Analysis", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PS_PNG, dpi=220)
    plt.close()
    print(f"\n[SAVED] PSdata Overview Chart -> {PS_PNG}")


if __name__ == "__main__":
    main()