import os
import re
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from src.ui_theme import _render_animated_plotly, apply_brand_theme

st.set_page_config(page_title="Sleep Schedule & Audit", page_icon="🌙", layout="wide")
apply_brand_theme("""**Sleep Schedule & Audit Guide:**
- Review automated lowest-load sleep windows across all 80 base stations.
- Inspect the **EDA Sanity Audit (`CHK-01` to `CHK-06`)** verifying physical consistency.""")

SIM_DIR = os.path.join("reports", "energy_simulator")
RESULTS_DIR = "results"


def _build_sleep_plotly_figure(rec_df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "<b>A. Distribution of Lowest-Load Sleep Hours Across Stations</b>",
            "<b>B. Recommended PS Mode Assignment by Hardware Type</b>",
        ),
        horizontal_spacing=0.12,
    )

    hour_counts = {h: 0 for h in range(24)}
    hours_col = "lowest_load_hours" if "lowest_load_hours" in rec_df.columns else None

    for _, row in rec_df.iterrows():
        raw_hours = str(row[hours_col]) if hours_col and pd.notna(row[hours_col]) else ""
        found_hours = set()
        for tok in re.findall(r"\b([01]?\d|2[0-3])(?::\d{2})?\b", raw_hours):
            h_int = int(tok)
            if 0 <= h_int <= 23:
                found_hours.add(h_int)
        for h_int in found_hours:
            hour_counts[h_int] += 1

    hours_x = list(range(24))
    hours_y = [hour_counts[h] for h in hours_x]
    max_left_y = max(hours_y) if hours_y else 10

    hour_colors = [
        "#0d9488" if v >= 50 else ("#0284c7" if v >= 20 else ("#38bdf8" if v > 0 else "#cbd5e1"))
        for v in hours_y
    ]

    fig.add_trace(
        go.Bar(
            x=hours_x,
            y=hours_y,
            name="Stations Selecting Hour",
            marker=dict(color=hour_colors, line=dict(color="#ffffff", width=1.2)),
            text=[f"<b>{v}</b>" if v > 0 else "" for v in hours_y],
            textposition="outside",
            hovertemplate="<b>Hour %{x:02d}:00</b><br>Stations: %{y}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    ru_col = "ru_type" if "ru_type" in rec_df.columns else None
    mode_col = "recommended_mode" if "recommended_mode" in rec_df.columns else None
    max_right_y = 10

    if ru_col and mode_col:
        ru_order = ["Macro_RRU_High", "Macro_RRU_Low", "Massive_MIMO_AAU", "Micro_Cell"]
        present_rus = [r for r in ru_order if r in rec_df[ru_col].astype(str).unique()]
        extra_rus = [r for r in rec_df[ru_col].astype(str).unique() if r not in present_rus]
        all_rus = present_rus + extra_rus

        stacked_totals = [
            int((rec_df[ru_col].astype(str) == r_name).sum())
            for r_name in all_rus
        ]
        if stacked_totals:
            max_right_y = max(stacked_totals)

        modes = sorted(rec_df[mode_col].dropna().astype(str).unique())
        mode_colors = {
            "Mode 1": "#f97316",
            "Mode 2": "#0284c7",
            "Mode 3": "#10b981",
        }
        fallback_colors = ["#f97316", "#0284c7", "#10b981", "#8b5cf6"]

        for idx, m_name in enumerate(modes):
            m_key = next((k for k in mode_colors if k.lower() in m_name.lower()), None)
            m_color = mode_colors[m_key] if m_key else fallback_colors[idx % len(fallback_colors)]
            y_vals = []
            for r_name in all_rus:
                cnt = int(((rec_df[ru_col].astype(str) == r_name) & (rec_df[mode_col].astype(str) == m_name)).sum())
                y_vals.append(cnt)

            fig.add_trace(
                go.Bar(
                    x=all_rus,
                    y=y_vals,
                    name=m_name,
                    marker=dict(color=m_color, line=dict(color="#ffffff", width=1.2)),
                    text=[f"<b>{v}</b>" if v > 0 else "" for v in y_vals],
                    textposition="inside",
                    insidetextanchor="middle",
                    hovertemplate=f"<b>{m_name}</b><br>Hardware: %{{x}}<br>Stations: %{{y}}<extra></extra>",
                ),
                row=1,
                col=2,
            )

        fig.update_layout(barmode="stack")

    fig.update_xaxes(title_text="<b>Hour of Day (00:00 - 23:00)</b>", dtick=2, row=1, col=1)
    fig.update_yaxes(
        title_text="<b>Number of Base Stations</b>",
        range=[0, max_left_y * 1.18],
        autorange=False,
        row=1,
        col=1,
    )
    fig.update_xaxes(title_text="<b>Hardware RU Type</b>", row=1, col=2)
    fig.update_yaxes(
        title_text="<b>Number of Base Stations</b>",
        range=[0, max_right_y * 1.18],
        autorange=False,
        row=1,
        col=2,
    )

    for ann in fig.layout.annotations:
        ann.y = 1.15
        ann.font = dict(size=14, color="#0f172a", family="Segoe UI, Inter, sans-serif")

    fig.update_layout(
        title="<b>Phase 10 - Task 10.6: Automated Sleep Window & Mode Recommendation Engine</b>",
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


st.title("🌙 Automated Sleep Window Recommendations & Physical Sanity Audit")
st.markdown("Fleet-wide optimal lowest-load sleep schedules and empirical EDA consistency checks (`CHK-01` to `CHK-06`).")

tab1, tab2 = st.tabs(["Optimal Sleep Schedules (80 Stations)", "EDA Logical Sanity Audit"])

with tab1:
    ru_sum = os.path.join(RESULTS_DIR, "task_10_6_sleep_summary_by_ru.csv")
    rec_all = os.path.join(RESULTS_DIR, "task_10_6_sleep_recommendations.csv")
    sum_df = pd.read_csv(ru_sum) if os.path.exists(ru_sum) else None
    rec_df = pd.read_csv(rec_all) if os.path.exists(rec_all) else None

    if sum_df is not None:
        st.subheader("Sleep Policy Summary by Hardware RU Type")
        st.dataframe(sum_df, use_container_width=True)
    if rec_df is not None:
        st.subheader("Station-by-Station Recommended Sleep Hours")
        st.dataframe(rec_df, use_container_width=True)
        st.subheader("Distribution of Lowest-Load Sleep Hours & Mode Assignments")
        sleep_fig = _build_sleep_plotly_figure(rec_df)
        _render_animated_plotly(sleep_fig, key="task_10_6_sleep_plotly")

with tab2:
    aud_csv = os.path.join(RESULTS_DIR, "task_10_7_sanity_audit_report.csv")
    aud_png = os.path.join(SIM_DIR, "task_10_7_eda_vs_simulator_audit.png")
    if os.path.exists(aud_csv):
        st.subheader("Automated Physical & Logical Sanity Audit Checks")
        st.dataframe(pd.read_csv(aud_csv), use_container_width=True)
    if os.path.exists(aud_png):
        st.image(aud_png, caption="EDA Empirical Consistency vs. Simulator Baseline", use_container_width=True)