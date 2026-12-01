import os
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="5G Power Forecasting & O-RAN Energy Optimization",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

RESULTS_DIR = "results"
BENCHMARK_DIR = os.path.join("reports", "final_benchmark")
ANOMALY_DIR = os.path.join("reports", "anomaly_detection")
SIM_DIR = os.path.join("reports", "energy_simulator")


@st.cache_data
def load_csv_safe(path: str) -> pd.DataFrame:
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()


def main():
    st.title("⚡ 5G Base Station Power Forecasting, Anomaly Detection & Energy Saving Platform")
    st.markdown(
        "**Architecture:** `Hybrid_CNN_GRU_Attn_StaticEmb` | **Scope:** 80 Base Stations (64 Seen + 16 Unseen) | **Horizon:** 24 Hours (`t+1` to `t+24`)"
    )
    st.divider()

    # Top-Level Executive KPI Cards
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        label="Best Model RMSE (Unseen BS)",
        value="0.7994 kWh",
        delta="-18.0% vs Seasonal Naive",
        delta_color="normal",
    )
    c2.metric(
        label="Unseen Generalization (R²)",
        value="0.9601",
        delta="sMAPE: 6.90%",
    )
    c3.metric(
        label="Inference Latency (CPU)",
        value="0.35 ms / window",
        delta="~175K Params (0.72 MB)",
    )
    c4.metric(
        label="QoS-Safe Sleep Policy",
        value="3GPP Modes 0–3",
        delta="Hardware-Adaptive Guardrails",
    )

    st.divider()

    # System Pipeline Overview
    st.subheader("End-to-End Engineering Pipeline Modules")
    col_left, col_right = st.columns([1.3, 1.0])

    with col_left:
        st.markdown(
            """
            Use the **Sidebar Navigation** to explore each interactive subsystem:

            1. **📈 Forecasting & Benchmark (`pages/1_Forecasting_and_Benchmark.py`):**
               - Compare `Hybrid_CNN_GRU_Attn_StaticEmb` against Ablation variants and Statistical Baselines.
               - Inspect Zero-Shot Generalization (`test_seen` vs. `test_unseen`), Temporal Retraining, and 3-Seed Stability (`Mean ± Std`).
            2. **🚨 Anomaly Detection (`pages/2_Anomaly_Detection.py`):**
               - Inspect hardware-adaptive residual thresholds (`±3σ` and `P01/P99`) calibrated on validation data.
               - Benchmark our Residual Detector against `Isolation Forest` across **Point**, **Contextual**, and **Collective** anomalies.
            3. **🔋 Energy Saving Simulator (`pages/3_Energy_Saving_Simulator.py`):**
               - Run live what-if simulations (`simulate(station, mode, start_hour, end_hour)`) with configurable electricity tariff and carbon emission factor.
               - Verify real-time **High-Load QoS Warnings** before activating sleep modes.
            4. **🌙 Sleep Schedule & Audit (`pages/4_Sleep_Schedule_and_Audit.py`):**
               - Review automated lowest-load sleep window recommendations across all 80 base stations and physical sanity audit checks (`CHK-01` to `CHK-06`).
            """
        )

    with col_right:
        manifest_df = load_csv_safe(os.path.join(RESULTS_DIR, "results_manifest.csv"))
        st.markdown("**Generated Artifact & Results Registry (`results/*.csv`)**")
        if not manifest_df.empty:
            st.dataframe(manifest_df[["csv_file", "rows", "columns"]], use_container_width=True, height=290)
        else:
            st.info("Run `python -m src.export_all_results` to populate `results/results_manifest.csv`.")

    st.sidebar.success("Select a module above to navigate.")
    st.sidebar.markdown("---")
    st.sidebar.caption("5G O-RAN Energy Intelligence Suite • Built with PyTorch & Streamlit")


if __name__ == "__main__":
    main()