import os
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Anomaly Detection", page_icon="🚨", layout="wide")

ANOMALY_DIR = os.path.join("reports", "anomaly_detection")
RESULTS_DIR = "results"

st.title("🚨 Residual-Based Anomaly Detection & Diagnostics")
st.markdown("Hardware-adaptive anomaly detection (`Residual = Actual - Predicted`) benchmarked against Isolation Forest.")

tab1, tab2, tab3 = st.tabs(
    ["Calibrated Thresholds & Events", "Precision / Recall / F1 Benchmark", "Annotated Visual Examples"]
)

with tab1:
    th_csv = os.path.join(RESULTS_DIR, "task_9_2_calibrated_thresholds.csv")
    if os.path.exists(th_csv):
        st.subheader("Validation-Calibrated Thresholds by RU Hardware Type")
        st.dataframe(pd.read_csv(th_csv), use_container_width=True)

    ev_csv = os.path.join(RESULTS_DIR, "task_9_3_anomaly_events.csv")
    if os.path.exists(ev_csv):
        st.subheader("Detected Anomaly Event Log (Sample Top 50)")
        ev_df = pd.read_csv(ev_csv)
        st.dataframe(ev_df.head(50), use_container_width=True)

with tab2:
    ov_csv = os.path.join(RESULTS_DIR, "task_9_6_precision_recall_f1_overall.csv")
    tp_csv = os.path.join(RESULTS_DIR, "task_9_6_precision_recall_f1_by_type.csv")
    ev_png = os.path.join(ANOMALY_DIR, "task_9_6_precision_recall_f1_comparison.png")
    if os.path.exists(ov_csv):
        st.subheader("Overall Precision, Recall, F1-Score & PR-AUC")
        st.dataframe(pd.read_csv(ov_csv), use_container_width=True)
    if os.path.exists(tp_csv):
        st.subheader("Breakdown by Anomaly Category (Point, Contextual, Collective)")
        st.dataframe(pd.read_csv(tp_csv), use_container_width=True)
    if os.path.exists(ev_png):
        st.image(ev_png, caption="Hybrid Residual Detector vs. Isolation Forest", use_container_width=True)

with tab3:
    ex_png = os.path.join(ANOMALY_DIR, "task_9_7_anomaly_examples_annotated.png")
    gal_png = os.path.join(ANOMALY_DIR, "task_9_7_anomaly_types_gallery.png")
    if os.path.exists(ex_png):
        st.image(ex_png, caption="Annotated Unseen Station Anomalies", use_container_width=True)
    if os.path.exists(gal_png):
        st.image(gal_png, caption="Point, Contextual & Collective Anomaly Gallery", use_container_width=True)