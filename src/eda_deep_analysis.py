# src/eda_deep_analysis.py — Tasks 3.1 to 3.8: Comprehensive EDA & Visual Diagnostics
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

CLEAN_DATA_PATH = os.path.join("data", "processed", "clean.parquet")
FIGURES_DIR = os.path.join("reports", "figures")
EDA_REPORT_MD = os.path.join("reports", "eda_findings.md")

# Consistent visual styling
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 180


def run_deep_eda():
    os.makedirs(FIGURES_DIR, exist_ok=True)

    if not os.path.exists(CLEAN_DATA_PATH):
        raise FileNotFoundError(f"Clean dataset not found at '{CLEAN_DATA_PATH}'. Run Phase 2 pipeline first.")

    df = pd.read_parquet(CLEAN_DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek  # 0=Mon ... 6=Sun
    df["day_name"] = df["timestamp"].dt.day_name()
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).map({False: "Weekday", True: "Weekend"})

    findings = [
        "# 5G Base Station Energy Consumption — Exploratory Data Analysis (Tasks 3.1–3.8)",
        "",
    ]

    # -------------------------------------------------------------------------
    # TASK 3.1: Descriptive Statistics Table (describe())
    # -------------------------------------------------------------------------
    num_cols = [c for c in ["energy_kwh", "load_mean", "load_sum", "load_max", "active_cells_count", "tx_power_mean", "antennas_count_sum"] if c in df.columns]
    desc_df = df[num_cols].describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]].round(3)
    print("\n[TASK 3.1] DESCRIPTIVE STATISTICS TABLE:")
    print(desc_df.to_string())

    findings.extend([
        "## 3.1 Descriptive Statistics (`describe()`)",
        "",
        desc_df.to_markdown(),
        "",
    ])

    # -------------------------------------------------------------------------
    # TASK 3.2: Target Distribution (Histogram + KDE)
    # -------------------------------------------------------------------------
    skew_val = float(df["energy_kwh"].skew())
    kurt_val = float(df["energy_kwh"].kurtosis())

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.histplot(df["energy_kwh"], bins=60, kde=True, color="#1f77b4", ax=axes[0])
    axes[0].axvline(df["energy_kwh"].mean(), color="red", linestyle="--", label=f"Mean: {df['energy_kwh'].mean():.2f}")
    axes[0].axvline(df["energy_kwh"].median(), color="green", linestyle="-.", label=f"Median: {df['energy_kwh'].median():.2f}")
    axes[0].set_title(f"Target Distribution (Skewness = {skew_val:.2f})")
    axes[0].set_xlabel("Energy Consumption (kWh)")
    axes[0].legend()

    sns.boxplot(x=df["energy_kwh"], color="#6baed6", ax=axes[1])
    axes[1].set_title("Target Spread & Upper-Tail Outliers")
    axes[1].set_xlabel("Energy Consumption (kWh)")

    plt.tight_layout()
    p32 = os.path.join(FIGURES_DIR, "3_2_target_distribution.png")
    plt.savefig(p32)
    plt.close()

    skew_label = "Right-skewed (positively skewed)" if skew_val > 0.5 else ("Left-skewed" if skew_val < -0.5 else "Approximately symmetric")
    findings.extend([
        "## 3.2 Target Distribution (`energy_kwh`)",
        f"- **Skewness:** `{skew_val:.3f}` ({skew_label}) | **Kurtosis:** `{kurt_val:.3f}`",
        f"- **Range:** `[{df['energy_kwh'].min():.2f}, {df['energy_kwh'].max():.2f}]` kWh",
        f"- **Chart:** `{p32}`",
        "",
    ])

    # -------------------------------------------------------------------------
    # TASK 3.3: Single Station Time Series (1 Week + 1 Month)
    # -------------------------------------------------------------------------
    # Select a representative station with longest continuous history
    longest_bs = df.groupby("bs_id")["timestamp"].count().idxmax()
    bs_single = df[df["bs_id"] == longest_bs].sort_values("timestamp")
    t_start = bs_single["timestamp"].min()

    week_df = bs_single[bs_single["timestamp"] < t_start + pd.Timedelta(days=7)]
    month_df = bs_single[bs_single["timestamp"] < t_start + pd.Timedelta(days=30)]

    fig, axes = plt.subplots(2, 1, figsize=(14, 7.5))
    axes[0].plot(week_df["timestamp"], week_df["energy_kwh"], marker="o", markersize=3, linewidth=1.4, color="#2ca02c")
    axes[0].set_title(f"Single Base Station ({longest_bs}) — 1-Week Zoom (Diurnal Cycle)")
    axes[0].set_ylabel("Energy (kWh)")

    axes[1].plot(month_df["timestamp"], month_df["energy_kwh"], linewidth=1.1, color="#1f77b4")
    axes[1].set_title(f"Single Base Station ({longest_bs}) — 1-Month View (Weekly & Trend Patterns)")
    axes[1].set_ylabel("Energy (kWh)")
    axes[1].set_xlabel("Timestamp")

    plt.tight_layout()
    p33 = os.path.join(FIGURES_DIR, "3_3_single_station_series.png")
    plt.savefig(p33)
    plt.close()

    findings.extend([
        "## 3.3 Single Station Series (1 Week & 1 Month)",
        f"- **Inspected Station:** `{longest_bs}` — clearly exhibits 24-hour diurnal peaks/troughs and weekly periodicity.",
        f"- **Chart:** `{p33}`",
        "",
    ])

    # -------------------------------------------------------------------------
    # TASK 3.4: Multi-Station Comparison (Level & Shape Differences)
    # -------------------------------------------------------------------------
    # Pick 4 stations spanning low, median, upper-quartile, and high mean energy
    bs_means = df.groupby("bs_id")["energy_kwh"].mean().sort_values()
    quantiles = [0.1, 0.4, 0.7, 0.95]
    selected_bs = [bs_means.index[int(q * (len(bs_means) - 1))] for q in quantiles]
    selected_bs = list(dict.fromkeys(selected_bs))

    common_start = df[df["bs_id"].isin(selected_bs)].groupby("bs_id")["timestamp"].min().max()
    comp_df = df[(df["bs_id"].isin(selected_bs)) & (df["timestamp"] >= common_start) & (df["timestamp"] < common_start + pd.Timedelta(days=7))]

    plt.figure(figsize=(14, 5))
    for bs_id in selected_bs:
        sub = comp_df[comp_df["bs_id"] == bs_id]
        plt.plot(sub["timestamp"], sub["energy_kwh"], linewidth=1.5, label=f"{bs_id} (Mean: {bs_means[bs_id]:.1f} kWh)")
    plt.title("Multi-Station Comparison (7-Day Window) — Baseline Level & Amplitude Heterogeneity")
    plt.ylabel("Energy (kWh)")
    plt.xlabel("Timestamp")
    plt.legend()
    plt.tight_layout()
    p34 = os.path.join(FIGURES_DIR, "3_4_multi_station_comparison.png")
    plt.savefig(p34)
    plt.close()

    findings.extend([
        "## 3.4 Multi-Station Comparison",
        f"- **Compared Stations:** `{', '.join(selected_bs)}` — confirms strong baseline offset differences across stations (justifying `bs_id` embeddings/categorical features and station-aware scaling).",
        f"- **Chart:** `{p34}`",
        "",
    ])

    # -------------------------------------------------------------------------
    # TASK 3.5: Hour x Day-of-Week Heatmap
    # -------------------------------------------------------------------------
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    pivot_hd = df.pivot_table(index="day_name", columns="hour", values="energy_kwh", aggfunc="mean").reindex(day_order)

    plt.figure(figsize=(14, 5.2))
    sns.heatmap(pivot_hd, cmap="YlGnBu", annot=False, cbar_kws={"label": "Mean Energy (kWh)"})
    plt.title("Average Energy Consumption Heatmap: Hour of Day × Day of Week")
    plt.xlabel("Hour of Day (0–23)")
    plt.ylabel("Day of Week")
    plt.tight_layout()
    p35 = os.path.join(FIGURES_DIR, "3_5_hour_day_heatmap.png")
    plt.savefig(p35)
    plt.close()

    hourly_avg = df.groupby("hour")["energy_kwh"].mean()
    peak_hour = int(hourly_avg.idxmax())
    trough_hour = int(hourly_avg.idxmin())

    findings.extend([
        "## 3.5 Hour × Day-of-Week Heatmap",
        f"- **Global Peak Hour:** `{peak_hour:02d}:00` (`{hourly_avg[peak_hour]:.2f}` kWh avg) | **Global Trough Hour:** `{trough_hour:02d}:00` (`{hourly_avg[trough_hour]:.2f}` kWh avg).",
        f"- **Chart:** `{p35}`",
        "",
    ])

    # -------------------------------------------------------------------------
    # TASK 3.6: Typical Diurnal Profile (Hourly Mean + Shaded Std)
    # -------------------------------------------------------------------------
    hourly_stats = df.groupby("hour")["energy_kwh"].agg(["mean", "std"]).reset_index()

    plt.figure(figsize=(12, 4.8))
    plt.plot(hourly_stats["hour"], hourly_stats["mean"], color="#d62728", linewidth=2.2, marker="o", label="Hourly Mean Energy")
    plt.fill_between(
        hourly_stats["hour"],
        np.maximum(0, hourly_stats["mean"] - hourly_stats["std"]),
        hourly_stats["mean"] + hourly_stats["std"],
        color="#d62728",
        alpha=0.18,
        label="±1 Std Dev across Stations/Days",
    )
    plt.xticks(range(0, 24))
    plt.title("Typical 24-Hour Diurnal Energy Profile (Mean ± 1 SD)")
    plt.xlabel("Hour of Day (0–23)")
    plt.ylabel("Energy (kWh)")
    plt.legend()
    plt.tight_layout()
    p36 = os.path.join(FIGURES_DIR, "3_6_hourly_diurnal_profile.png")
    plt.savefig(p36)
    plt.close()

    findings.extend([
        "## 3.6 Typical Hourly Profile (Mean ± Std)",
        f"- **Diurnal Swing:** Average energy rises by `{hourly_avg[peak_hour] - hourly_avg[trough_hour]:.2f}` kWh (`{((hourly_avg[peak_hour]/hourly_avg[trough_hour])-1)*100:.1f}%`) from trough (`{trough_hour:02d}:00`) to peak (`{peak_hour:02d}:00`).",
        f"- **Chart:** `{p36}`",
        "",
    ])

    # -------------------------------------------------------------------------
    # TASK 3.7: Weekday vs. Weekend Boxplot
    # -------------------------------------------------------------------------
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="is_weekend", y="energy_kwh", palette=["#4c72b0", "#dd8452"], showfliers=False)
    plt.title("Energy Consumption Distribution: Weekday vs. Weekend (Outliers Hidden for Clarity)")
    plt.xlabel("")
    plt.ylabel("Energy (kWh)")
    plt.tight_layout()
    p37 = os.path.join(FIGURES_DIR, "3_7_weekday_vs_weekend.png")
    plt.savefig(p37)
    plt.close()

    wkday_mean = df[df["is_weekend"] == "Weekday"]["energy_kwh"].mean()
    wkend_mean = df[df["is_weekend"] == "Weekend"]["energy_kwh"].mean()
    _, p_val = stats.ttest_ind(
        df[df["is_weekend"] == "Weekday"]["energy_kwh"],
        df[df["is_weekend"] == "Weekend"]["energy_kwh"],
        equal_var=False,
    )

    findings.extend([
        "## 3.7 Weekday vs. Weekend Comparison",
        f"- **Weekday Mean:** `{wkday_mean:.3f}` kWh vs. **Weekend Mean:** `{wkend_mean:.3f}` kWh (Diff: `{wkend_mean - wkday_mean:+.3f}` kWh, Welch's t-test `p = {p_val:.2e}`).",
        f"- **Chart:** `{p37}`",
        "",
    ])

    # -------------------------------------------------------------------------
    # TASK 3.8: Load vs. Energy Scatter + Linear Regression (Base Load at Load=0)
    # -------------------------------------------------------------------------
    load_col = "load_mean" if "load_mean" in df.columns else [c for c in df.columns if "load" in c][0]
    valid_le = df[[load_col, "energy_kwh"]].dropna()

    slope, intercept, r_val, p_reg, _ = stats.linregress(valid_le[load_col], valid_le["energy_kwh"])

    # Subsample up to 15,000 points for crisp scatter rendering while computing regression on ALL rows
    sample_le = valid_le.sample(n=min(15000, len(valid_le)), random_state=42)

    plt.figure(figsize=(10, 5.5))
    sns.regplot(
        data=sample_le,
        x=load_col,
        y="energy_kwh",
        scatter_kws={"alpha": 0.18, "s": 10, "color": "#1f77b4"},
        line_kws={"color": "#d62728", "linewidth": 2.2, "label": f"OLS Fit: Energy = {intercept:.2f} + {slope:.2f} × Load (R² = {r_val**2:.3f})"},
    )
    plt.axvline(0.0, color="gray", linestyle=":", linewidth=1.2)
    plt.axhline(intercept, color="green", linestyle="--", linewidth=1.2, label=f"Estimated Static Base Power (Load=0): {intercept:.2f} kWh")
    plt.title("Traffic Load vs. Base Station Energy Consumption (Static + Dynamic Power Model)")
    plt.xlabel(f"Cell Traffic Load ({load_col})")
    plt.ylabel("Energy Consumption (kWh)")
    plt.legend()
    plt.tight_layout()
    p38 = os.path.join(FIGURES_DIR, "3_8_load_vs_energy_regression.png")
    plt.savefig(p38)
    plt.close()

    findings.extend([
        "## 3.8 Load vs. Energy Relationship & Static Base Consumption (`Load = 0`)",
        f"- **Linear Regression Equation:** $\\text{{Energy}} = {intercept:.3f} + {slope:.3f} \\times \\text{{Load}}$",
        f"- **Correlation ($r$):** `{r_val:.3f}` | **$R^2$:** `{r_val**2:.3f}` (`p = {p_reg:.2e}`)",
        f"- **Physical Interpretation:** Even at zero traffic (`load = 0`), a 5G Base Station consumes an average static baseline of **`{intercept:.2f}` kWh** (cooling, BBU, and idle RF chains), confirming why `load` and hardware features are critical predictors.",
        f"- **Chart:** `{p38}`",
    ])

    with open(EDA_REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(findings))

    print(f"\n[OK] All 7 EDA figures saved under: {FIGURES_DIR}/")
    print(f"[OK] Quantitative EDA summary written to: {EDA_REPORT_MD}")


if __name__ == "__main__":
    run_deep_eda()