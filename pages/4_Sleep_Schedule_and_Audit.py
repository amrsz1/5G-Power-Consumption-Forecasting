import os
import pandas as pd
import streamlit as st
from src.ui_theme import apply_brand_theme

st.set_page_config(page_title="Sleep Schedule & Audit", page_icon="🌙", layout="wide")
apply_brand_theme("""**Sleep Schedule & Audit Guide:**
- Review automated lowest-load sleep windows across all 80 base stations.
- Inspect the **EDA Sanity Audit (`CHK-01` to `CHK-06`)** verifying physical consistency.""")


SIM_DIR = os.path.join("reports", "energy_simulator")
RESULTS_DIR = "results"

st.title("🌙 Automated Sleep Window Recommendations & Physical Sanity Audit")
st.markdown("Fleet-wide optimal lowest-load sleep schedules and empirical EDA consistency checks (`CHK-01` to `CHK-06`).")

tab1, tab2 = st.tabs(["Optimal Sleep Schedules (80 Stations)", "EDA Logical Sanity Audit"])

with tab1:
    ru_sum = os.path.join(RESULTS_DIR, "task_10_6_sleep_summary_by_ru.csv")
    rec_all = os.path.join(RESULTS_DIR, "task_10_6_sleep_recommendations.csv")
    rec_png = os.path.join(SIM_DIR, "task_10_6_optimal_sleep_windows.png")
    if os.path.exists(ru_sum):
        st.subheader("Sleep Policy Summary by Hardware RU Type")
        st.dataframe(pd.read_csv(ru_sum), use_container_width=True)
    if os.path.exists(rec_all):
        st.subheader("Station-by-Station Recommended Sleep Hours")
        st.dataframe(pd.read_csv(rec_all), use_container_width=True)
    if os.path.exists(rec_png):
        st.image(rec_png, caption="Distribution of Lowest-Load Sleep Hours & Mode Assignments", use_container_width=True)

with tab2:
    aud_csv = os.path.join(RESULTS_DIR, "task_10_7_sanity_audit_report.csv")
    aud_png = os.path.join(SIM_DIR, "task_10_7_eda_vs_simulator_audit.png")
    if os.path.exists(aud_csv):
        st.subheader("Automated Physical & Logical Sanity Audit Checks")
        st.dataframe(pd.read_csv(aud_csv), use_container_width=True)
    if os.path.exists(aud_png):
        st.image(aud_png, caption="EDA Empirical Consistency vs. Simulator Baseline", use_container_width=True)