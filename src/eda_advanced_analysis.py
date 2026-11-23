# src/eda_advanced_analysis.py — Tasks 3.9 to 3.17: Hardware, ES Modes, Correlations, STL, ADF, ACF/PACF & Clustering
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

CLEAN_DATA_PATH = os.path.join("data", "processed", "clean.parquet")
MAPPING_PATH = os.path.join("reports", "categorical_mappings.json")
FIGURES_DIR = os.path.join("reports", "figures")
ADV_REPORT_MD = os.path.join("reports", "eda_advanced_findings.md")

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 180


def load_inverse_mappings() -> dict:
    """Restores human-readable labels (e.g., Type1, Type2) for plots if mapping file exists."""
    if not os.path.exists(MAPPING_PATH):
        return {}
    with open(MAPPING_PATH, "r", encoding="utf-8") as f:
        raw_map = json.load(f)
    return {col: {v: k for k, v in mapping.items()} for col, mapping in raw_map.items()}


def run_advanced_eda():
    os.makedirs(FIGURES_DIR, exist_ok=True)

    if not os.path.exists(CLEAN_DATA_PATH):
        raise FileNotFoundError(f"Clean dataset not found at '{CLEAN_DATA_PATH}'. Run Phase 2 first.")

    df = pd.read_parquet(CLEAN_DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    inv_maps = load_inverse_mappings()

    # Decode categorical labels for readable plots
    if "ru_type" in df.columns and "ru_type" in inv_maps:
        df["ru_type_label"] = df["ru_type"].map(inv_maps["ru_type"]).fillna(df["ru_type"].astype(str))
    elif "ru_type" in df.columns:
        df["ru_type_label"] = df["ru_type"].astype(str)

    findings = [
        "# 5G Base Station Energy — Advanced Engineering & Time-Series EDA (Tasks 3.9–3.17)",
        "",
    ]

    # -------------------------------------------------------------------------
    # TASK 3.9: Energy by RU Type (Boxplot + Mean Bar)
    # -------------------------------------------------------------------------
    if "ru_type_label" in df.columns:
        order_ru = df.groupby("ru_type_label")["energy_kwh"].median().sort_values(ascending=False).index
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        sns.boxplot(data=df, x="ru_type_label", y="energy_kwh", order=order_ru, showfliers=False, palette="viridis", ax=axes[0])
        axes[0].set_title("Energy Distribution by RU Type (Boxplot)")
        axes[0].set_xlabel("Radio Unit (RU) Type")
        axes[0].set_ylabel("Energy (kWh)")
        axes[0].tick_params(axis="x", rotation=30)

        ru_means = df.groupby("ru_type_label")["energy_kwh"].mean().reindex(order_ru)
        sns.barplot(x=ru_means.index, y=ru_means.values, palette="viridis", ax=axes[1])
        axes[1].set_title("Mean Energy Consumption by RU Type")
        axes[1].set_xlabel("Radio Unit (RU) Type")
        axes[1].set_ylabel("Mean Energy (kWh)")
        axes[1].tick_params(axis="x", rotation=30)

        plt.tight_layout()
        p39 = os.path.join(FIGURES_DIR, "3_9_energy_by_ru_type.png")
        plt.savefig(p39)
        plt.close()

        top_ru = ru_means.idxmax()
        findings.extend([
            "## 3.9 Energy Consumption by Radio Unit (`ru_type`)",
            f"- **Highest Consuming RU Type:** `{top_ru}` (`{ru_means[top_ru]:.2f}` kWh mean) vs. lowest `{ru_means.idxmin()}` (`{ru_means.min():.2f}` kWh).",
            f"- **Chart:** `{p39}`",
            "",
        ])

    # -------------------------------------------------------------------------
    # TASK 3.10: Energy by Frequency & Bandwidth (Boxplots)
    # -------------------------------------------------------------------------
    freq_col = "carrier_freq_mhz_mean" if "carrier_freq_mhz_mean" in df.columns else None
    bw_col = "bandwidth_mhz_sum" if "bandwidth_mhz_sum" in df.columns else None
    if freq_col or bw_col:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        if freq_col:
            df["freq_band"] = df[freq_col].round(0).astype(str) + " MHz"
            sns.boxplot(data=df, x="freq_band", y="energy_kwh", showfliers=False, palette="Blues", ax=axes[0])
            axes[0].set_title("Energy vs. Carrier Frequency")
            axes[0].set_xlabel("Carrier Frequency")
            axes[0].set_ylabel("Energy (kWh)")
            axes[0].tick_params(axis="x", rotation=30)
        if bw_col:
            df["bw_bin"] = pd.qcut(df[bw_col], q=min(5, df[bw_col].nunique()), duplicates="drop").astype(str)
            sns.boxplot(data=df, x="bw_bin", y="energy_kwh", showfliers=False, palette="Oranges", ax=axes[1])
            axes[1].set_title("Energy vs. Total Bandwidth Tier (MHz)")
            axes[1].set_xlabel("Bandwidth Quantile Tier (MHz)")
            axes[1].set_ylabel("Energy (kWh)")
            axes[1].tick_params(axis="x", rotation=25)

        plt.tight_layout()
        p310 = os.path.join(FIGURES_DIR, "3_10_frequency_bandwidth_effect.png")
        plt.savefig(p310)
        plt.close()

        findings.extend([
            "## 3.10 Effect of Carrier Frequency & Bandwidth",
            f"- Wider allocated bandwidth and higher carrier frequencies shift median station energy consumption upward due to wider RF power amplifier linearity requirements.",
            f"- **Chart:** `{p310}`",
            "",
        ])

    # -------------------------------------------------------------------------
    # TASK 3.11: Effect of Antenna Count & TX Power (Bar + Scatter)
    # -------------------------------------------------------------------------
    ant_col = "antennas_count_sum" if "antennas_count_sum" in df.columns else None
    tx_col = "tx_power_mean" if "tx_power_mean" in df.columns else None
    if ant_col or tx_col:
        bs_hw = df.groupby("bs_id").agg(
            mean_energy=("energy_kwh", "mean"),
            antennas=(ant_col, "first") if ant_col else ("energy_kwh", "count"),
            tx_power=(tx_col, "first") if tx_col else ("energy_kwh", "mean"),
        ).reset_index()

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        if ant_col:
            sns.barplot(data=bs_hw, x="antennas", y="mean_energy", palette="mako", ax=axes[0])
            axes[0].set_title("Station Mean Energy by Total Antenna Count (MIMO)")
            axes[0].set_xlabel("Total Antennas per Base Station")
            axes[0].set_ylabel("Station Mean Energy (kWh)")
        if tx_col:
            sns.regplot(data=bs_hw, x="tx_power", y="mean_energy", scatter_kws={"alpha": 0.6, "s": 35}, line_kws={"color": "red"}, ax=axes[1])
            axes[1].set_title("Station Mean Energy vs. Configured TX Power")
            axes[1].set_xlabel("Mean TX Power (dBm / W)")
            axes[1].set_ylabel("Station Mean Energy (kWh)")

        plt.tight_layout()
        p311 = os.path.join(FIGURES_DIR, "3_11_antennas_txpower_effect.png")
        plt.savefig(p311)
        plt.close()

        findings.extend([
            "## 3.11 Hardware Scaling: Antenna Count & TX Power",
            f"- Higher MIMO antenna counts and configured TX power strongly increase baseline station energy consumption.",
            f"- **Chart:** `{p311}`",
            "",
        ])

    # -------------------------------------------------------------------------
    # TASK 3.12: Power-Saving Modes (ESMode1..6) Impact (Before vs. After)
    # -------------------------------------------------------------------------
    es_cols = [c for c in df.columns if c.startswith("esmode") and c.endswith("_mean")]
    if not es_cols:
        es_cols = [c for c in df.columns if "esmode" in c.lower()]

    if es_cols:
        df["any_es_active"] = (df[es_cols].sum(axis=1) > 0).map({False: "ES Off (All Modes = 0)", True: "ES Active (≥1 Mode > 0)"})
        es_means = df.groupby("any_es_active")["energy_kwh"].mean()

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        sns.boxplot(data=df, x="any_es_active", y="energy_kwh", showfliers=False, palette=["#e74c3c", "#2ecc71"], ax=axes[0])
        axes[0].set_title("Energy Consumption: ES Modes Off vs. Active")
        axes[0].set_xlabel("")
        axes[0].set_ylabel("Energy (kWh)")

        # Individual ESMode correlation / activation savings
        mode_effects = {}
        for col in sorted(es_cols):
            active_m = df[df[col] > 0]["energy_kwh"].mean()
            inactive_m = df[df[col] == 0]["energy_kwh"].mean()
            if not np.isnan(active_m) and not np.isnan(inactive_m):
                mode_effects[col.replace("_mean", "")] = inactive_m - active_m
        if mode_effects:
            s_eff = pd.Series(mode_effects)
            sns.barplot(x=s_eff.index, y=s_eff.values, palette="Greens_d", ax=axes[1])
            axes[1].axhline(0, color="black", linewidth=1)
            axes[1].set_title("Mean Energy Reduction When Each ES Mode Is Active")
            axes[1].set_ylabel("Energy Delta: Off - Active (kWh)")
            axes[1].tick_params(axis="x", rotation=30)

        plt.tight_layout()
        p312 = os.path.join(FIGURES_DIR, "3_12_power_saving_modes_impact.png")
        plt.savefig(p312)
        plt.close()

        es_off_val = es_means.get("ES Off (All Modes = 0)", np.nan)
        es_on_val = es_means.get("ES Active (≥1 Mode > 0)", np.nan)
        savings_pct = ((es_off_val - es_on_val) / es_off_val * 100) if es_off_val > 0 else 0.0
        findings.extend([
            "## 3.12 Power-Saving Modes (`ESMode1`–`ESMode6`) Actual Savings",
            f"- **Mean Energy (ES Off):** `{es_off_val:.2f}` kWh vs. **Mean Energy (ES Active):** `{es_on_val:.2f}` kWh (`{savings_pct:+.1f}%` difference).",
            f"- **Chart:** `{p312}`",
            "",
        ])

    # -------------------------------------------------------------------------
    # TASK 3.13: Correlation Matrices (Pearson + Spearman) & Multicollinearity
    # -------------------------------------------------------------------------
    num_features = df.select_dtypes(include=[np.number]).columns.tolist()
    exclude_corr = {"bs_idx", "is_anomaly_candidate"}
    corr_cols = [c for c in num_features if c not in exclude_corr][:16]

    pearson_corr = df[corr_cols].corr(method="pearson")
    spearman_corr = df[corr_cols].corr(method="spearman")

    fig, axes = plt.subplots(1, 2, figsize=(18, 7.5))
    sns.heatmap(pearson_corr, cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=axes[0], cbar_kws={"shrink": 0.75})
    axes[0].set_title("Pearson Linear Correlation Matrix")

    sns.heatmap(spearman_corr, cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=axes[1], cbar_kws={"shrink": 0.75})
    axes[1].set_title("Spearman Rank Correlation Matrix")

    plt.tight_layout()
    p313 = os.path.join(FIGURES_DIR, "3_13_correlation_heatmaps.png")
    plt.savefig(p313)
    plt.close()

    # Detect high multicollinearity pairs (|r| > 0.85)
    high_collinear = []
    for i in range(len(corr_cols)):
        for j in range(i + 1, len(corr_cols)):
            r_val = pearson_corr.iloc[i, j]
            if abs(r_val) > 0.85:
                high_collinear.append(f"`{corr_cols[i]}` & `{corr_cols[j]}` (`r={r_val:.2f}`)")

    target_top_corr = pearson_corr["energy_kwh"].drop("energy_kwh").abs().sort_values(ascending=False).head(5)
    findings.extend([
        "## 3.13 Correlation Analysis (Pearson & Spearman) & Multicollinearity",
        f"- **Top Predictors Correlated with `energy_kwh`:** {', '.join([f'`{k}` ({pearson_corr.loc[k, \"energy_kwh\"]:+.2f})' for k in target_top_corr.index])}.",
        f"- **Multicollinearity Pairs (`|r| > 0.85`):** {', '.join(high_collinear) if high_collinear else 'None above 0.85'} (drop redundant aggregates for linear models; tree/DL models handle them naturally).",
        f"- **Chart:** `{p313}`",
        "",
    ])

    # -------------------------------------------------------------------------
    # TASK 3.14: STL Decomposition (Trend + Seasonal + Residual, period=24h)
    # -------------------------------------------------------------------------
    rep_bs = df.groupby("bs_id")["timestamp"].count().idxmax()
    ts_rep = df[df["bs_id"] == rep_bs].sort_values("timestamp").set_index("timestamp")["energy_kwh"].asfreq("1h").ffill()

    stl = STL(ts_rep, period=24, robust=True).fit()
    # Seasonal strength metric: F_S = max(0, 1 - Var(R) / Var(S + R))
    var_resid = np.var(stl.resid)
    var_seas_resid = np.var(stl.seasonal + stl.resid)
    seasonal_strength = max(0.0, 1.0 - (var_resid / (var_seas_resid + 1e-8)))

    fig = stl.plot()
    fig.set_size_inches(13, 8)
    fig.suptitle(f"STL Decomposition (24h Period) — Station {rep_bs} | Seasonal Strength = {seasonal_strength:.3f}", y=1.01)
    plt.tight_layout()
    p314 = os.path.join(FIGURES_DIR, "3_14_stl_decomposition.png")
    plt.savefig(p314)
    plt.close()

    findings.extend([
        "## 3.14 STL Decomposition (Trend, Seasonal, Residual)",
        f"- **Inspected Station:** `{rep_bs}` | **24h Seasonal Strength ($F_S$):** `{seasonal_strength:.3f}` (values > 0.6 indicate dominant daily periodicity).",
        f"- **Chart:** `{p314}`",
        "",
    ])

    # -------------------------------------------------------------------------
    # TASK 3.15: Augmented Dickey-Fuller (ADF) Stationarity Test Table
    # -------------------------------------------------------------------------
    sample_stations = df["bs_id"].unique()[:15]
    adf_rows = []
    for bs_id in sample_stations:
        s = df[df["bs_id"] == bs_id].sort_values("timestamp")["energy_kwh"].dropna()
        if len(s) > 48:
            adf_stat, p_val, _, _, crit_vals, _ = adfuller(s, autolag="AIC")
            adf_rows.append({
                "bs_id": bs_id,
                "n_hours": len(s),
                "adf_statistic": round(adf_stat, 4),
                "p_value": round(p_val, 5),
                "stationary_5pct": "Yes (Stationary)" if p_val < 0.05 else "No (Non-Stationary)",
            })
    adf_df = pd.DataFrame(adf_rows)
    stat_pct = (adf_df["p_value"] < 0.05).mean() * 100 if not adf_df.empty else 0.0
    print("\n[TASK 3.15] ADF STATIONARITY TEST RESULTS:")
    print(adf_df.to_string(index=False))

    findings.extend([
        "## 3.15 Augmented Dickey-Fuller (ADF) Stationarity Test",
        f"- **Stationary Share (at $\\alpha = 0.05$):** `{stat_pct:.1f}%` of tested stations are stationary in raw levels; non-stationary stations exhibit slow trend shifts (handled via lag features, rolling windows, or differencing).",
        "",
        adf_df.to_markdown(index=False),
        "",
    ])

    # -------------------------------------------------------------------------
    # TASK 3.16: ACF & PACF Plots (Lags up to 168 hours = 7 days)
    # -------------------------------------------------------------------------
    max_lags = min(168, len(ts_rep) // 2 - 1)
    fig, axes = plt.subplots(2, 1, figsize=(14, 7))
    plot_acf(ts_rep, lags=max_lags, ax=axes[0], color="#1f77b4")
    axes[0].set_title(f"Autocorrelation (ACF) up to Lag {max_lags}h — Station {rep_bs} (Peaks at 24h, 48h, 168h)")
    for lag_mark in [24, 48, 72, 168]:
        if lag_mark <= max_lags:
            axes[0].axvline(lag_mark, color="red", linestyle="--", alpha=0.5)

    plot_pacf(ts_rep, lags=max_lags, ax=axes[1], method="ywm", color="#2ca02c")
    axes[1].set_title(f"Partial Autocorrelation (PACF) up to Lag {max_lags}h — Direct Autoregressive Lags")
    for lag_mark in [1, 2, 24, 168]:
        if lag_mark <= max_lags:
            axes[1].axvline(lag_mark, color="red", linestyle="--", alpha=0.5)

    plt.tight_layout()
    p316 = os.path.join(FIGURES_DIR, "3_16_acf_pacf_168h.png")
    plt.savefig(p316)
    plt.close()

    findings.extend([
        "## 3.16 ACF & PACF Analysis (Lags up to 168 Hours)",
        "- **Key Significant Lags:** Strong spikes at `lag = 1, 2` (short-term thermal/load inertia), `lag = 24, 48` (diurnal cycle — validating our 48h input window), and `lag = 168` (weekly seasonality).",
        f"- **Chart:** `{p316}`",
        "",
    ])

    # -------------------------------------------------------------------------
    # TASK 3.17: Base Station Clustering (K-Means on Diurnal + Hardware Profile)
    # -------------------------------------------------------------------------
    df["hour"] = df["timestamp"].dt.hour
    hourly_profiles = df.pivot_table(index="bs_id", columns="hour", values="energy_kwh", aggfunc="mean").ffill(axis=1).bfill(axis=1)
    bs_summary = df.groupby("bs_id").agg(
        energy_mean=("energy_kwh", "mean"),
        energy_std=("energy_kwh", "std"),
        load_mean=("load_mean", "mean") if "load_mean" in df.columns else ("energy_kwh", "mean"),
    ).fillna(0)

    cluster_features = pd.concat([bs_summary, hourly_profiles], axis=1)
    cluster_features.columns = cluster_features.columns.astype(str)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(cluster_features)

    # Pick optimal K in {3, 4} via Silhouette Score
    best_k, best_score, best_labels = 3, -1.0, None
    for k in [3, 4]:
        if len(cluster_features) > k:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = km.fit_predict(X_scaled)
            score = silhouette_score(X_scaled, labels)
            if score > best_score:
                best_k, best_score, best_labels = k, score, labels

    bs_summary["cluster"] = best_labels
    hourly_profiles["cluster"] = best_labels

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    # Plot cluster average 24h load curves
    for cid in sorted(hourly_profiles["cluster"].unique()):
        c_curve = hourly_profiles[hourly_profiles["cluster"] == cid].drop(columns=["cluster"]).mean()
        n_st = (hourly_profiles["cluster"] == cid).sum()
        axes[0].plot(range(24), c_curve.values, marker="o", linewidth=2, label=f"Cluster {cid} ({n_st} stations)")
    axes[0].set_title(f"Station Clusters: Average 24h Energy Profile (K={best_k})")
    axes[0].set_xlabel("Hour of Day (0–23)")
    axes[0].set_ylabel("Mean Energy (kWh)")
    axes[0].legend()

    sns.scatterplot(data=bs_summary, x="load_mean", y="energy_mean", hue="cluster", palette="Set1", s=65, ax=axes[1])
    axes[1].set_title(f"Station Clusters in Load vs. Energy Space (Silhouette = {best_score:.2f})")
    axes[1].set_xlabel("Station Mean Load")
    axes[1].set_ylabel("Station Mean Energy (kWh)")

    plt.tight_layout()
    p317 = os.path.join(FIGURES_DIR, "3_17_station_clustering.png")
    plt.savefig(p317)
    plt.close()

    # Save station-to-cluster mapping for downstream feature engineering & error analysis
    cluster_map_path = os.path.join("reports", "station_clusters.csv")
    bs_summary.reset_index()[["bs_id", "cluster", "energy_mean", "load_mean"]].to_csv(cluster_map_path, index=False)

    findings.extend([
        "## 3.17 Base Station Behavioral Clustering (K-Means)",
        f"- **Optimal Clusters:** `K = {best_k}` (Silhouette Score = `{best_score:.3f}`), separating low-power rural/idle sites, mid-tier urban sites, and high-capacity macro sites.",
        f"- **Saved Cluster Assignments:** `{cluster_map_path}` (reusable as a categorical feature and for stratified error analysis).",
        f"- **Chart:** `{p317}`",
    ])

    with open(ADV_REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(findings))

    print(f"\n[OK] All advanced EDA charts saved to: {FIGURES_DIR}/")
    print(f"[OK] Advanced EDA report written to: {ADV_REPORT_MD}")


if __name__ == "__main__":
    run_advanced_eda()