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


def _build_sleep_plotly_figure(rec_df: pd.DataFrame, sum_df: pd.DataFrame | None = None) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "A. Distribution of Lowest-Load Sleep Hours Across Stations",
            "B. Recommended PS Mode Assignment by Hardware Type",
        ),
        horizontal_spacing=0.12,
    )

    hour_counts = {h: 0 for h in range(24)}
    for _, row in rec_df.iterrows():
        raw_hours = ""
        for col in ["Selected_Hours", "Sleep_Hours", "Lowest_Load_Hours", "Recommended_Hours", "Hours"]:
            if col in rec_df.columns and pd.notna(row[col]):
                raw_hours = str(row[col])
                break
        if not raw_hours:
            for val in row.values:
                s = str(val)
                if re.search(r"\b([01]?\d|2[0-3])\b", s) and ("," in s or "-" in s or ":" in s):
                    raw_hours = s
                    break

        found_hours = set()
        for tok in re.findall(r"\b([01]?\d|2[0-3])(?::\d{2})?\b", raw_hours):
            h_int = int(tok)
            if 0 <= h_int <= 23:
                found_hours.add(h_int)
        for h_int in found_hours:
            hour_counts[h_int] += 1

    hours_x = list(range(24))
    hours_y = [hour_counts[h] for h in hours_x]

    fig.add_trace(
        go.Bar(
            x=hours_x,
            y=hours_y,
            name="Stations Selecting Hour",
            marker_color="#0d9488",
            text=[str(v) if v > 0 else "" for v in hours_y],
            textposition="outside",
            hovertemplate="Hour %{x:02d}:00<br>Stations: %{y}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    ru_col = next((c for c in ["RU_Type", "Hardware_Type", "Hardware_RU", "RU"] if c in rec_df.columns), None)
    mode_col = next((c for c in ["Recommended_Mode", "PS_Mode", "Sleep_Mode", "Mode"] if c in rec_df.columns), None)

    if ru_col and mode_col:
        ru_order = ["Macro_RRU_High", "Macro_RRU_Low", "Massive_MIMO_AAU", "Micro_Cell"]
        present_rus = [r for r in ru_order if r in rec_df[ru_col].astype(str).unique()]
        extra_rus = [r for r in rec_df[ru_col].astype(str).unique() if r not in present_rus]
        all_rus = present_rus + extra_rus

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
                    marker_color=m_color,
                    hovertemplate=f"{m_name}<br>Hardware: %{{x}}<br>Stations: %{{y}}<extra></extra>",
                ),
                row=1,
                col=2,
            )

        fig.update_layout(barmode="stack")

    fig.update_xaxes(title_text="Hour of Day (00:00 - 23:00)", dtick=2, row=1, col=1)
    fig.update_yaxes(title_text="Number of Base Stations", row=1, col=1)
    fig.update_xaxes(title_text="Hardware RU Type", row=1, col=2)
    fig.update_yaxes(title_text="Number of Base Stations", row=1, col=2)
    fig.update_layout(
        title="Phase 10 - Task 10.6: Automated Sleep Window & Mode Recommendation Engine",
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="right", x=1.0),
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
        sleep_fig = _build_sleep_plotly_figure(rec_df, sum_df)
        _render_animated_plotly(sleep_fig, key="task_10_6_sleep_plotly")

with tab2:
    aud_csv = os.path.join(RESULTS_DIR, "task_10_7_sanity_audit_report.csv")
    aud_png = os.path.join(SIM_DIR, "task_10_7_eda_vs_simulator_audit.png")
    if os.path.exists(aud_csv):
        st.subheader("Automated Physical & Logical Sanity Audit Checks")
        st.dataframe(pd.read_csv(aud_csv), use_container_width=True)
    if os.path.exists(aud_png):
        st.image(aud_png, caption="EDA Empirical Consistency vs. Simulator Baseline", use_container_width=True)