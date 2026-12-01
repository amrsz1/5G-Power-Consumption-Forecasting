import os
import pandas as pd
import streamlit as st

from src.dashboard_resources import load_forecasting_bundle, load_anomaly_resources

st.set_page_config(
    page_title="5G Power Forecasting & O-RAN Energy Optimization",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

RESULTS_DIR = "results"


@st.cache_data
def load_csv_safe(path: str) -> pd.DataFrame:
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()


def main():
    # Warm up cached model & anomaly resources once via @st.cache_resource
    model_bundle = load_forecasting_bundle()
    anom_bundle = load_anomaly_resources()

    st.title("⚡ 5G Base Station Power Forecasting, Anomaly Detection & Energy Saving Platform")
    st.markdown(
        f"**Active Model:** `Hybrid_CNN_GRU_Attn_StaticEmb` | "
        f"**Device:** `{str(model_bundle['device']).upper()}` | "
        f"**Parameters:** `{model_bundle['total_params']:,}` (`{model_bundle['disk_size_mb']} MB`)"
    )
    st.divider()

    # Executive KPI Cards
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        label="Best Model RMSE (Unseen BS)",
        value="0.7994 kWh",
        delta="-18.0% vs Seasonal Naive",
    )
    c2.metric(
        label="Unseen Generalization (R²)",
        value="0.9601",
        delta="sMAPE: 6.90%",
    )
    c3.metric(
        label="Cached Checkpoint Footprint",
        value=f"{model_bundle['disk_size_mb']} MB",
        delta=f"Loaded in {model_bundle['load_time_ms']} ms",
    )
    c4.metric(
        label="Monitored 5G Stations",
        value=f"{len(anom_bundle['station_ru_map'])} Stations",
        delta="64 Seen + 16 Unseen",
    )

    st.divider()

    col_left, col_right = st.columns([1.3, 1.0])

    with col_left:
        st.subheader("End-to-End Engineering Pipeline Modules")
        st.markdown(
            """
            Use the **Sidebar Navigation** to explore each interactive subsystem:

            1. **📈 Forecasting & Benchmark (`pages/1_Forecasting_and_Benchmark.py`):**
               - Run **Live 24-Hour Inference** on any seen or unseen base station using the `@st.cache_resource` PyTorch model.
               - Inspect Model Selection, Seen vs. Unseen Generalization, Temporal Retraining, and 3-Seed Stability.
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
        st.subheader("Generated Results Registry (`results/*.csv`)")
        if not manifest_df.empty:
            st.dataframe(manifest_df[["csv_file", "rows", "columns"]], use_container_width=True, height=290)
        else:
            st.info("Run `python -m src.export_all_results` to populate `results/results_manifest.csv`.")

    st.sidebar.success("Model & Thresholds Cached (@st.cache_resource)")
    st.sidebar.caption(f"Checkpoint: `{os.path.basename(model_bundle['checkpoint_path'])}`")


if __name__ == "__main__":
    main()