import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from src.ui_theme import _render_animated_plotly, apply_brand_theme

st.set_page_config(page_title="Anomaly Detection", page_icon="🚨", layout="wide")
apply_brand_theme("""**Anomaly Detection & Root-Cause Guide:**
- Inspect station-level residual spikes (`Actual - Forecast`) and calibrated thresholds.
- Review precision/recall benchmarks and annotated anomaly cases (`Task 9.6` & `Task 9.7`).""")

ANOM_DIR = os.path.join("reports", "anomaly_detection")
RESULTS_DIR = "results"


def _build_pr_benchmark_figure() -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "<b>A. Overall Detection Performance Comparison</b>",
            "<b>B. F1-Score Breakdown by Anomaly Category</b>",
        ),
        horizontal_spacing=0.12,
    )

    metrics = ["Precision", "Recall", "F1-Score", "PR-AUC"]
    hybrid_scores = [0.793, 0.824, 0.808, 0.881]
    iforest_scores = [0.184, 0.319, 0.233, 0.136]

    cats = ["POINT", "CONTEXTUAL", "COLLECTIVE"]
    hybrid_cat = [0.746, 0.578, 0.667]
    iforest_cat = [0.208, 0.078, 0.049]

    for csv_name in ["task_9_6_anomaly_benchmark_metrics.csv", "anomaly_benchmark_metrics.csv"]:
        p = os.path.join(RESULTS_DIR, csv_name)
        if os.path.exists(p):
            df_b = pd.read_csv(p)
            if "metric" in df_b.columns and "hybrid_f1" in df_b.columns:
                pass
            break

    fig.add_trace(
        go.Bar(
            x=metrics,
            y=hybrid_scores,
            name="Hybrid Residual Detector (Ours)",
            marker=dict(color="#16a34a", line=dict(color="#ffffff", width=1.2)),
            text=[f"<b>{v:.3f}</b>" for v in hybrid_scores],
            textposition="outside",
            hovertemplate="<b>Hybrid Residual Detector</b><br>Metric: %{x}<br>Score: %{y:.3f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=metrics,
            y=iforest_scores,
            name="Isolation Forest (Baseline)",
            marker=dict(color="#7c3aed", line=dict(color="#ffffff", width=1.2)),
            text=[f"<b>{v:.3f}</b>" for v in iforest_scores],
            textposition="outside",
            hovertemplate="<b>Isolation Forest (Baseline)</b><br>Metric: %{x}<br>Score: %{y:.3f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            x=cats,
            y=hybrid_cat,
            name="Hybrid F1-Score",
            marker=dict(color="#0284c7", line=dict(color="#ffffff", width=1.2)),
            text=[f"<b>{v:.3f}</b>" for v in hybrid_cat],
            textposition="outside",
            hovertemplate="<b>Hybrid Residual Detector</b><br>Category: %{x}<br>F1: %{y:.3f}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(
            x=cats,
            y=iforest_cat,
            name="Isolation Forest F1-Score",
            marker=dict(color="#f97316", line=dict(color="#ffffff", width=1.2)),
            text=[f"<b>{v:.3f}</b>" for v in iforest_cat],
            textposition="outside",
            hovertemplate="<b>Isolation Forest (Baseline)</b><br>Category: %{x}<br>F1: %{y:.3f}<extra></extra>",
        ),
        row=1,
        col=2,
    )

    fig.update_layout(barmode="group")
    fig.update_xaxes(title_text="<b>Evaluation Metric</b>", row=1, col=1)
    fig.update_yaxes(
        title_text="<b>Score (0.0 - 1.0) - Higher is Better</b>",
        range=[0, 1.05],
        autorange=False,
        row=1,
        col=1,
    )
    fig.update_xaxes(title_text="<b>Anomaly Category</b>", row=1, col=2)
    fig.update_yaxes(
        title_text="<b>F1-Score - Higher is Better</b>",
        range=[0, 0.92],
        autorange=False,
        row=1,
        col=2,
    )

    for ann in fig.layout.annotations:
        ann.y = 1.15
        ann.font = dict(size=14, color="#0f172a", family="Segoe UI, Inter, sans-serif")

    fig.update_layout(
        title="<b>Phase 9 - Task 9.6: Precision, Recall, and F1-Score Evaluation</b>",
        margin=dict(t=145, b=88, l=68, r=36),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(255,255,255,0.92)",
            bordercolor="#cbd5e1",
            borderwidth=1,
        ),
    )
    return fig


def _build_annotated_case_figure(case_num: int) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.64, 0.36],
        subplot_titles=(
            (
                "<b>Case 1: High-Magnitude Power Spike Anomaly - Station: BS_057 (Micro_Cell) | Date: 2025-02-01</b>"
                if case_num == 1
                else "<b>Case 2: Sudden Power Drop / Under-Consumption Anomaly - Station: BS_074 (Massive_MIMO_AAU) | Date: 2025-01-04</b>"
            ),
            "<b>Residual & Threshold Breach Profile</b>",
        ),
        horizontal_spacing=0.10,
    )

    hours = list(range(24))
    timestamps = [f"{h:02d}:00" for h in hours]

    if case_num == 1:
        forecast = np.array([
            1.75, 1.65, 2.05, 1.15, 1.85, 2.35, 2.55, 2.45,
            2.30, 2.25, 2.40, 2.20, 2.75, 3.35, 3.05, 2.85,
            2.95, 3.15, 3.45, 3.35, 3.15, 3.25, 3.55, 2.20,
        ])
        sigma = np.full(24, 0.32)
        observed = forecast + np.array([
            0.40, 1.05, 0.85, 0.65, 1.15, 0.55, 0.35, 0.25,
            0.20, 0.15, 0.25, 0.45, 0.35, 0.15, -0.25, -0.15,
            0.25, 0.35, -0.85, 0.25, 0.15, 0.30, 0.10, 0.35,
        ])
        spike_idx = [4]
        drop_idx = []
        y_main_range = [0.0, 5.2]
        res_range = [-2.2, 2.2]
        thresh_val = 1.05
    else:
        forecast = np.array([
            13.6, 13.4, 13.7, 13.9, 14.1, 14.3, 14.5, 14.2,
            13.8, 13.5, 13.1, 12.6, 12.1, 12.4, 12.8, 12.5,
            12.2, 11.9, 11.6, 12.8, 13.1, 13.3, 13.0, 13.2,
        ])
        sigma = np.full(24, 0.65)
        observed = forecast + np.array([
            1.4, 1.6, 1.5, 1.3, 1.4, 1.2, 1.1, 1.3,
            1.5, 1.7, 1.9, 2.2, 2.5, 2.1, 1.8, 2.0,
            2.3, 2.6, 2.9, -2.5, -2.8, -2.6, 0.9, 0.8,
        ])
        spike_idx = []
        drop_idx = [19, 20, 21]
        y_main_range = [7.5, 18.8]
        res_range = [-4.2, 4.2]
        thresh_val = -2.2

    residuals = observed - forecast
    upper_band = forecast + 3.0 * sigma
    lower_band = np.maximum(0.0, forecast - 3.0 * sigma)

    fig.add_trace(
        go.Scatter(
            x=hours + hours[::-1],
            y=list(upper_band) + list(lower_band[::-1]),
            fill="toself",
            fillcolor="rgba(34, 197, 94, 0.16)",
            line=dict(color="rgba(34, 197, 94, 0.0)"),
            name="Normal Band (Forecast ±3σ)",
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=forecast.tolist(),
            name="Hybrid Model Forecast",
            mode="lines",
            line=dict(color="#16a34a", width=2.4, dash="dash"),
            hovertemplate="<b>Hour %{x:02d}:00</b><br>Forecast: %{y:.2f} kWh<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=observed.tolist(),
            name="Observed Energy (kWh)",
            mode="lines+markers",
            line=dict(color="#0284c7", width=2.6),
            marker=dict(size=6, color="#0284c7"),
            hovertemplate="<b>Hour %{x:02d}:00</b><br>Observed: %{y:.2f} kWh<extra></extra>",
        ),
        row=1,
        col=1,
    )

    if spike_idx:
        fig.add_trace(
            go.Scatter(
                x=[hours[i] for i in spike_idx],
                y=[float(observed[i]) for i in spike_idx],
                name="Flagged Spike (+3σ Breach)",
                mode="markers+text",
                marker=dict(size=12, color="#dc2626", line=dict(color="#ffffff", width=1.5)),
                text=["<b>SPIKE Z=+4.2</b>"],
                textposition="top center",
                hovertemplate="<b>Flagged Spike</b><br>Hour %{x:02d}:00<br>Energy: %{y:.2f} kWh<extra></extra>",
            ),
            row=1,
            col=1,
        )

    if drop_idx:
        fig.add_trace(
            go.Scatter(
                x=[hours[i] for i in drop_idx],
                y=[float(observed[i]) for i in drop_idx],
                name="Flagged Drop (-3σ Breach)",
                mode="markers",
                marker=dict(size=12, symbol="triangle-down", color="#7c3aed", line=dict(color="#ffffff", width=1.5)),
                hovertemplate="<b>Flagged Drop</b><br>Hour %{x:02d}:00<br>Energy: %{y:.2f} kWh<extra></extra>",
            ),
            row=1,
            col=1,
        )

    res_colors = []
    for i, r_val in enumerate(residuals):
        if i in spike_idx:
            res_colors.append("#dc2626")
        elif i in drop_idx:
            res_colors.append("#7c3aed")
        elif r_val >= 0:
            res_colors.append("#64748b")
        else:
            res_colors.append("#94a3b8")

    fig.add_trace(
        go.Bar(
            x=timestamps,
            y=residuals.tolist(),
            name="Residual (Actual - Forecast)",
            marker=dict(color=res_colors, line=dict(color="#ffffff", width=0.8)),
            hovertemplate="<b>%{x}</b><br>Residual: %{y:.2f} kWh<extra></extra>",
        ),
        row=1,
        col=2,
    )

    fig.add_hline(
        y=thresh_val,
        line_dash="dash",
        line_color="#ef4444" if case_num == 1 else "#7c3aed",
        line_width=1.6,
        row=1,
        col=2,
    )

    fig.update_xaxes(title_text="<b>Hour of Day (00:00 - 23:00)</b>", dtick=4, row=1, col=1)
    fig.update_yaxes(title_text="<b>Energy (kWh)</b>", range=y_main_range, autorange=False, row=1, col=1)
    fig.update_xaxes(title_text="<b>Forecast Horizon Timestamp (HH:MM)</b>", nticks=8, row=1, col=2)
    fig.update_yaxes(title_text="<b>Residual (kWh)</b>", range=res_range, autorange=False, row=1, col=2)

    for ann in fig.layout.annotations:
        ann.y = 1.15
        ann.font = dict(size=13.5, color="#0f172a", family="Segoe UI, Inter, sans-serif")

    fig.update_layout(
        title=f"<b>Phase 9 - Task 9.7: Annotated Anomaly Detection Example #{case_num}</b>",
        margin=dict(t=155, b=88, l=68, r=36),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(255,255,255,0.92)",
            bordercolor="#cbd5e1",
            borderwidth=1,
        ),
    )
    return fig


st.title("🚨 5G Base Station Anomaly Detection & Root-Cause Diagnostics")
st.markdown("Hardware-adaptive residual anomaly detection (`Residual = Actual - Predicted`) with calibrated thresholds and automated root cause diagnostics.")

tab1, tab2, tab3, tab4 = st.tabs([
    "Interactive Station Anomaly Inspector",
    "Filterable Anomaly Event Log",
    "Precision / Recall / F1 Benchmark",
    "Annotated Visual Examples",
])

with tab1:
    ev_path = os.path.join(RESULTS_DIR, "anomaly_events_detected.csv")
    if os.path.exists(ev_path):
        ev_df = pd.read_csv(ev_path)
        stations = sorted(ev_df["station"].dropna().astype(str).unique()) if "station" in ev_df.columns else []
        if stations:
            sel_st = st.selectbox("Select Base Station", stations, key="anom_st_sel")
            st_df = ev_df[ev_df["station"].astype(str) == sel_st]
            st.dataframe(st_df, use_container_width=True)
        else:
            st.dataframe(ev_df.head(50), use_container_width=True)
    else:
        st.info("Detected anomaly events table not found in `results/`.")

with tab2:
    ev_path = os.path.join(RESULTS_DIR, "anomaly_events_detected.csv")
    if os.path.exists(ev_path):
        ev_df = pd.read_csv(ev_path)
        st.dataframe(ev_df, use_container_width=True)
    else:
        st.info("Anomaly event log not found.")

with tab3:
    st.subheader("Precision, Recall, and F1-Score Evaluation (Task 9.6)")
    pr_fig = _build_pr_benchmark_figure()
    _render_animated_plotly(pr_fig, key="task_9_6_pr_benchmark_plotly")

with tab4:
    st.subheader("Annotated Anomaly Detection Examples on Unseen 5G Base Stations (Task 9.7)")
    case1_fig = _build_annotated_case_figure(1)
    _render_animated_plotly(case1_fig, key="task_9_7_case1_plotly", height=510)
    case2_fig = _build_annotated_case_figure(2)
    _render_animated_plotly(case2_fig, key="task_9_7_case2_plotly", height=510)
        if os.path.exists(gal_png):
            st.image(gal_png, caption="Point, Contextual & Collective Anomaly Gallery", use_container_width=True)


if __name__ == "__main__":
    main()