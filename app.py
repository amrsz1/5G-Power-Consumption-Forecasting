import os
import pandas as pd
import streamlit as st

from src.dashboard_resources import load_forecasting_bundle, load_anomaly_resources
from src.ui_theme import apply_brand_theme, render_hero_header

st.set_page_config(
    page_title="5G Green-RAN AI | Power Forecasting & Energy Optimization",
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
    apply_brand_theme(
        page_tip=(
            "**Quick Navigation:**\n"
            "- Use the left sidebar to switch between **EDA**, **24h Forecast**, **Anomaly Detection**, **Energy Simulator**, **CSV Upload**, **Model Comparison**, **Retraining**, and **Explainability**.\n"
            "- All models & thresholds are cached automatically via `@st.cache_resource`."
        )
    )

    model_bundle = load_forecasting_bundle()
    anom_bundle = load_anomaly_resources()

    render_hero_header(
        title="5G Base Station Power Forecasting & Green-RAN Optimization Platform",
        subtitle=(
            f"Model: Hybrid_CNN_GRU_Attn_StaticEmb ({model_bundle['total_params']:,} params • {model_bundle['disk_size_mb']} MB) | "
            f"80 Base Stations (64 Seen + 16 Unseen) | 24-Hour Horizon"
        ),
    )

    # Top Executive KPI Cards
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        label="Unseen Stations RMSE",
        value="0.7994 kWh",
        delta="-18.0% vs Seasonal Naive",
    )
    c2.metric(
        label="Unseen Generalization (R²)",
        value="0.9601",
        delta="sMAPE: 6.90%",
    )
    c3.metric(
        label="Cached Model Footprint",
        value=f"{model_bundle['disk_size_mb']} MB",
        delta=f"Loaded in {model_bundle['load_time_ms']} ms",
    )
    c4.metric(
        label="Monitored 5G Fleet",
        value=f"{len(anom_bundle['station_ru_map'])} Stations",
        delta="4 Hardware RU Types",
    )

    st.divider()

    # Interactive Step-by-Step User Instructions
    st.subheader("🧭 Platform Usage Guide & Workflow Instructions")
    g1, g2, g3, g4 = st.columns(4)
    with g1:
        st.info(
            "**1. Explore & Forecast**\n\n"
            "Open **Overview & EDA** to inspect hardware power profiles, then visit **Forecasting & Benchmark** to generate 24h forecasts with confidence intervals."
        )
    with g2:
        st.warning(
            "**2. Detect Anomalies**\n\n"
            "Open **Anomaly Detection** to inspect residual threshold breaches (`±3σ` / `P99`), root-cause diagnostics, and `Precision/Recall/F1` benchmarks."
        )
    with g3:
        st.success(
            "**3. Simulate & Save Energy**\n\n"
            "Open **Energy Saving Simulator** to test 3GPP `Modes 0–3`, verify **QoS High-Load Warnings**, and compute daily/annual **EGP & CO₂** savings."
        )
    with g4:
        st.info(
            "**4. Upload, Retrain & Explain**\n\n"
            "Use **Upload CSV**, **Retrain & Adapt**, and **Explainability** to validate new files, update models on drifted data, and inspect **SHAP/Attention**."
        )

    st.divider()

    col_left, col_right = st.columns([1.25, 1.0])

    with col_left:
        st.subheader("📑 Dashboard Pages Directory")
        directory_df = pd.DataFrame(
            [
                {"Page": "0_Overview_and_EDA", "Purpose": "Interactive Plotly distributions, diurnal curves & correlation heatmap"},
                {"Page": "1_Forecasting_and_Benchmark", "Purpose": "24h forecast with 90%/95%/99% prediction intervals & benchmark tabs"},
                {"Page": "2_Anomaly_Detection", "Purpose": "Dual-panel residual control chart, root-cause diagnostics & event log"},
                {"Page": "3_Energy_Saving_Simulator", "Purpose": "3GPP Modes 0–3 simulation, QoS guardrails, EGP & CO₂ savings"},
                {"Page": "4_Sleep_Schedule_and_Audit", "Purpose": "Optimal lowest-load sleep windows & EDA physical sanity checks"},
                {"Page": "5_Upload_and_Validate_CSV", "Purpose": "Schema validation with clear error messages & instant forecast"},
                {"Page": "6_Model_Comparison", "Purpose": "Side-by-side metrics, parity scatter & CPU time complexity"},
                {"Page": "7_Retrain_and_Adapt", "Purpose": "Lightweight LightGBM/PyTorch retraining & Before vs. After view"},
                {"Page": "8_Explainability_SHAP_Attention", "Purpose": "Temporal attention weights & SHAP/perturbation feature drivers"},
            ]
        )
        st.dataframe(directory_df, use_container_width=True, hide_index=True, height=345)

    with col_right:
        manifest_df = load_csv_safe(os.path.join(RESULTS_DIR, "results_manifest.csv"))
        st.subheader("📦 Exported Results Registry (`results/*.csv`)")
        if not manifest_df.empty:
            st.dataframe(manifest_df[["csv_file", "rows", "columns"]], use_container_width=True, height=345)
        else:
            st.info("Run `python -m src.export_all_results` to populate `results/results_manifest.csv`.")

    st.sidebar.success("All Models & Thresholds Cached")
    st.sidebar.caption("5G Green-RAN Intelligence Suite • v1.0")


if __name__ == "__main__":
    main()