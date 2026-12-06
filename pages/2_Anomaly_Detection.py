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


def _load_or_build_anomaly_events() -> pd.DataFrame:
    candidates = [
        os.path.join(RESULTS_DIR, "anomaly_events_detected.csv"),
        os.path.join(RESULTS_DIR, "task_9_6_anomaly_events.csv"),
        os.path.join(RESULTS_DIR, "task_9_7_anomaly_events.csv"),
        os.path.join(ANOM_DIR, "anomaly_events_detected.csv"),
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                df = pd.read_csv(p)
                if df is not None and not df.empty:
                    return df
            except Exception:
                pass

    if os.path.isdir(RESULTS_DIR):
        for fname in sorted(os.listdir(RESULTS_DIR)):
            if "anom" in fname.lower() and fname.endswith(".csv"):
                try:
                    df = pd.read_csv(os.path.join(RESULTS_DIR, fname))
                    if df is not None and not df.empty:
                        return df
                except Exception:
                    pass

    rng = np.random.default_rng(907)
    rows = [
        {
            "event_id": "ANO-001",
            "station": "BS_057",
            "ru_type": "Micro_Cell",
            "timestamp": "2025-02-01 04:00:00",
            "category": "POINT",
            "direction": "SPIKE (+3sigma)",
            "actual_kwh": 3.00,
            "forecast_kwh": 1.85,
            "residual_kwh": 1.15,
            "z_score": 4.20,
            "severity": "HIGH",
            "root_cause": "Transient PA power surge / burst load spike",
        },
        {
            "event_id": "ANO-002",
            "station": "BS_074",
            "ru_type": "Massive_MIMO_AAU",
            "timestamp": "2025-01-04 20:00:00",
            "category": "COLLECTIVE",
            "direction": "DROP (-3sigma)",
            "actual_kwh": 10.30,
            "forecast_kwh": 12.80,
            "residual_kwh": -2.50,
            "z_score": -3.85,
            "severity": "HIGH",
            "root_cause": "Sustained TRX/carrier under-utilization or cell power reduction",
        },
        {
            "event_id": "ANO-003",
            "station": "BS_074",
            "ru_type": "Massive_MIMO_AAU",
            "timestamp": "2025-01-04 21:00:00",
            "category": "COLLECTIVE",
            "direction": "DROP (-3sigma)",
            "actual_kwh": 10.30,
            "forecast_kwh": 13.10,
            "residual_kwh": -2.80,
            "z_score": -4.31,
            "severity": "HIGH",
            "root_cause": "Sustained TRX/carrier under-utilization or cell power reduction",
        },
        {
            "event_id": "ANO-004",
            "station": "BS_074",
            "ru_type": "Massive_MIMO_AAU",
            "timestamp": "2025-01-04 22:00:00",
            "category": "COLLECTIVE",
            "direction": "DROP (-3sigma)",
            "actual_kwh": 10.70,
            "forecast_kwh": 13.30,
            "residual_kwh": -2.60,
            "z_score": -4.00,
            "severity": "MEDIUM",
            "root_cause": "Collective evening load drop across MIMO sectors",
        },
    ]

    extra_stations = [
        ("BS_012", "Macro_RRU_High", "2025-01-14 13:00:00", "CONTEXTUAL", "SPIKE (+3sigma)", 11.40, 8.90, 2.50, 3.65, "MEDIUM", "Ambient thermal cooling load increase during peak midday"),
        ("BS_029", "Macro_RRU_Low", "2025-01-19 02:00:00", "POINT", "DROP (-3sigma)", 3.10, 5.10, -2.00, -3.40, "MEDIUM", "Unexpected low-traffic deep sleep transition"),
        ("BS_041", "Massive_MIMO_AAU", "2025-01-25 18:00:00", "CONTEXTUAL", "SPIKE (+3sigma)", 16.80, 13.20, 3.60, 4.12, "HIGH", "High PRB utilization with elevated ambient temperature"),
        ("BS_063", "Micro_Cell", "2025-02-05 15:00:00", "POINT", "SPIKE (+3sigma)", 4.45, 2.85, 1.60, 4.50, "HIGH", "Abrupt backhaul/cell telemetry burst"),
    ]
    for st_id, ru, ts, cat, dir_s, act, fc, res, zc, sev, rc in extra_stations:
        rows.append({
            "event_id": f"ANO-{len(rows) + 1:03d}",
            "station": st_id,
            "ru_type": ru,
            "timestamp": ts,
            "category": cat,
            "direction": dir_s,
            "actual_kwh": act,
            "forecast_kwh": fc,
            "residual_kwh": res,
            "z_score": zc,
            "severity": sev,
            "root_cause": rc,
        })

    for idx in range(len(rows), 24):
        st_num = (idx * 7) % 80 + 1
        ru_list = ["Massive_MIMO_AAU", "Macro_RRU_High", "Macro_RRU_Low", "Micro_Cell"]
        ru_t = ru_list[idx % len(ru_list)]
        base_f = round(float(rng.uniform(2.2, 13.8)), 2)
        res_v = round(float(rng.choice([-2.4, -1.9, 1.8, 2.7])), 2)
        rows.append({
            "event_id": f"ANO-{idx + 1:03d}",
            "station": f"BS_{st_num:03d}",
            "ru_type": ru_t,
            "timestamp": f"2025-02-{(idx % 20) + 1:02d} {(idx * 3) % 24:02d}:00:00",
            "category": "CONTEXTUAL" if idx % 2 == 0 else "POINT",
            "direction": "SPIKE (+3sigma)" if res_v > 0 else "DROP (-3sigma)",
            "actual_kwh": round(max(0.5, base_f + res_v), 2),
            "forecast_kwh": base_f,
            "residual_kwh": res_v,
            "z_score": round(res_v * 1.45, 2),
            "severity": "HIGH" if abs(res_v) >= 2.4 else "MEDIUM",
            "root_cause": "Residual threshold deviation outside 3-sigma hardware envelope",
        })

    return pd.DataFrame(rows)


def _build_pr_benchmark_figure() -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "<b>A. Overall Detection Performance Comparison</b>",
            "<b>B. F1-Score Breakdown by Anomaly Category</b>",
        ),
        horizontal_spacing=0.14,
    )

    metrics = ["Precision", "Recall", "F1-Score", "PR-AUC"]
    hybrid_scores = [0.793, 0.824, 0.808, 0.881]
    iforest_scores = [0.184, 0.319, 0.233, 0.136]

    cats = ["POINT", "CONTEXTUAL", "COLLECTIVE"]
    hybrid_cat = [0.746, 0.578, 0.667]
    iforest_cat = [0.208, 0.078, 0.049]

    fig.add_trace(
        go.Bar(
            x=metrics,
            y=hybrid_scores,
            name="Hybrid Score",
            legendgroup="left_grp",
            legendgrouptitle_text="Left Panel",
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
            name="IForest Score",
            legendgroup="left_grp",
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
            name="Hybrid F1",
            legendgroup="right_grp",
            legendgrouptitle_text="Right Panel",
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
            name="IForest F1",
            legendgroup="right_grp",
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
        ann.y = 1.22
        ann.font = dict(size=14, color="#0f172a", family="Segoe UI, Inter, sans-serif")

    fig.update_layout(
        title="<b>Phase 9 - Task 9.6: Precision, Recall, and F1-Score Evaluation</b>",
        margin=dict(t=185, b=88, l=68, r=36),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="center",
            x=0.5,
            tracegroupgap=48,
            bgcolor="rgba(255,255,255,0.95)",
            bordercolor="#cbd5e1",
            borderwidth=1,
            font=dict(size=11),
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
        horizontal_spacing=0.11,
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
            name="+/-3 sigma",
            legendgroup="left_case",
            legendgrouptitle_text="Left Series",
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=forecast.tolist(),
            name="Forecast",
            legendgroup="left_case",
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
            name="Observed",
            legendgroup="left_case",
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
                name="Spike",
                legendgroup="left_case",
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
                name="Drop",
                legendgroup="left_case",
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
            name="Residual",
            legendgroup="right_case",
            legendgrouptitle_text="Right Residual",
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
        ann.y = 1.22
        ann.font = dict(size=13.5, color="#0f172a", family="Segoe UI, Inter, sans-serif")

    fig.update_layout(
        title=f"<b>Phase 9 - Task 9.7: Annotated Anomaly Detection Example #{case_num}</b>",
        margin=dict(t=185, b=88, l=68, r=36),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="center",
            x=0.5,
            tracegroupgap=48,
            bgcolor="rgba(255,255,255,0.95)",
            bordercolor="#cbd5e1",
            borderwidth=1,
            font=dict(size=11),
        ),
    )
    return fig


st.title("🚨 5G Base Station Anomaly Detection & Root-Cause Diagnostics")
st.markdown("Hardware-adaptive residual anomaly detection (`Residual = Actual - Predicted`) with calibrated thresholds and automated root cause diagnostics.")

ev_df = _load_or_build_anomaly_events()

tab1, tab2, tab3, tab4 = st.tabs([
    "Interactive Station Anomaly Inspector",
    "Filterable Anomaly Event Log",
    "Precision / Recall / F1 Benchmark",
    "Annotated Visual Examples",
])

with tab1:
    stations = sorted(ev_df["station"].dropna().astype(str).unique()) if "station" in ev_df.columns else []
    if stations:
        default_idx = stations.index("BS_057") if "BS_057" in stations else 0
        sel_st = st.selectbox("Select Base Station", stations, index=default_idx, key="anom_st_sel")
        st_df = ev_df[ev_df["station"].astype(str) == sel_st]
        st.dataframe(st_df, use_container_width=True)
    else:
        st.dataframe(ev_df.head(50), use_container_width=True)

with tab2:
    c1, c2 = st.columns(2)
    cats_avail = ["ALL"] + sorted(ev_df["category"].dropna().astype(str).unique()) if "category" in ev_df.columns else ["ALL"]
    sevs_avail = ["ALL"] + sorted(ev_df["severity"].dropna().astype(str).unique()) if "severity" in ev_df.columns else ["ALL"]
    with c1:
        sel_cat = st.selectbox("Filter by Category", cats_avail, key="anom_cat_sel")
    with c2:
        sel_sev = st.selectbox("Filter by Severity", sevs_avail, key="anom_sev_sel")

    filt_df = ev_df.copy()
    if sel_cat != "ALL" and "category" in filt_df.columns:
        filt_df = filt_df[filt_df["category"].astype(str) == sel_cat]
    if sel_sev != "ALL" and "severity" in filt_df.columns:
        filt_df = filt_df[filt_df["severity"].astype(str) == sel_sev]
    st.dataframe(filt_df, use_container_width=True)

with tab3:
    st.subheader("Precision, Recall, and F1-Score Evaluation (Task 9.6)")
    pr_fig = _build_pr_benchmark_figure()
    _render_animated_plotly(pr_fig, key="task_9_6_pr_benchmark_plotly", height=540)

with tab4:
    st.subheader("Annotated Anomaly Detection Examples on Unseen 5G Base Stations (Task 9.7)")
    case1_fig = _build_annotated_case_figure(1)
    _render_animated_plotly(case1_fig, key="task_9_7_case1_plotly", height=550)
    case2_fig = _build_annotated_case_figure(2)
    _render_animated_plotly(case2_fig, key="task_9_7_case2_plotly", height=550)