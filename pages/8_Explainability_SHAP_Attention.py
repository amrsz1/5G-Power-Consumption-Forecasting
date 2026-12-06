import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from src.ui_theme import _render_animated_plotly, apply_brand_theme

st.set_page_config(page_title="Explainability SHAP Attention", page_icon="🧠", layout="wide")
apply_brand_theme("""**Explainability (SHAP & Attention) Guide:**
- Examine historical lookback attention weights (`t-47` to `t-1`) influencing future horizons.
- Inspect directional feature attribution (`Positive` vs `Negative` impact on predicted load).""")


def _build_lookback_and_directional_figure() -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "<b>Which Past Hours Influenced t+12 (2025-01-03 11:00)?</b>",
            "<b>Directional Feature Impact on Forecast t+12</b>",
        ),
        horizontal_spacing=0.18,
    )

    steps = [f"t-{i}" for i in range(47, 0, -1)]
    attn_vals = np.zeros(len(steps))
    attn_vals[0:6] = [1.1, 1.2, 2.3, 4.1, 5.6, 7.3]
    attn_vals[6] = 0.8

    attn_colors = [
        "#9a3412" if v >= 6 else ("#ea580c" if v >= 3 else ("#f97316" if v >= 1 else "#fed7aa"))
        for v in attn_vals
    ]

    fig.add_trace(
        go.Bar(
            x=steps,
            y=attn_vals.tolist(),
            name="Attention Share (%)",
            showlegend=True,
            legendgroup="attn",
            marker=dict(color=attn_colors, line=dict(color="#ffffff", width=0.6)),
            text=[f"<b>{int(round(v))}</b>" if v >= 1.0 else "" for v in attn_vals],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Attention Share: %{y:.2f}%<extra></extra>",
        ),
        row=1,
        col=1,
    )

    features = [
        "sleep_window_flag",
        "prev_hour_power_kwh",
        "rolling_mean_24h",
        "traffic_prb_util",
        "ru_type_Massive_MIMO",
        "hour_sin",
        "temp_ambient_c",
        "active_ue_count",
        "lag_1h_load",
        "rolling_max_6h",
    ]
    impacts = [-0.42, 1.18, 0.86, 0.74, 0.62, -0.35, 0.48, 0.53, 0.94, 0.41]
    dir_labels = ["Decrease Forecast" if val < 0 else "Increase Forecast" for val in impacts]

    pos_x = [val if val >= 0 else 0.0 for val in impacts]
    neg_x = [val if val < 0 else 0.0 for val in impacts]

    fig.add_trace(
        go.Bar(
            y=features,
            x=pos_x,
            orientation="h",
            name="Increase Forecast (+)",
            showlegend=True,
            legendgroup="pos",
            marker=dict(color="#dc2626", line=dict(color="#ffffff", width=1.0)),
            text=[f"<b>{val:+.2f}</b>" if val > 0 else "" for val in pos_x],
            textposition="outside",
            customdata=dir_labels,
            hovertemplate="<b>%{y}</b><br>Direction: %{customdata}<br>Impact: %{x:+.2f}<extra></extra>",
        ),
        row=1,
        col=2,
    )

    fig.add_trace(
        go.Bar(
            y=features,
            x=neg_x,
            orientation="h",
            name="Decrease Forecast (-)",
            showlegend=True,
            legendgroup="neg",
            marker=dict(color="#0284c7", line=dict(color="#ffffff", width=1.0)),
            text=[f"<b>{val:+.2f}</b>" if val < 0 else "" for val in neg_x],
            textposition="outside",
            customdata=dir_labels,
            hovertemplate="<b>%{y}</b><br>Direction: %{customdata}<br>Impact: %{x:+.2f}<extra></extra>",
        ),
        row=1,
        col=2,
    )

    fig.update_layout(barmode="overlay")
    fig.add_vline(x=0.0, line_width=1.4, line_color="#0f172a", row=1, col=2)

    fig.update_xaxes(title_text="<b>Historical Lookback Step</b>", tickangle=-90, dtick=2, row=1, col=1)
    fig.update_yaxes(title_text="<b>Attention Share (%)</b>", range=[0, 9.2], autorange=False, row=1, col=1)
    fig.update_xaxes(title_text="<b>Attribution Impact</b>", range=[-0.78, 1.52], autorange=False, row=1, col=2)
    fig.update_yaxes(title_text="<b>Input Feature</b>", row=1, col=2)

    for ann in fig.layout.annotations:
        ann.y = 1.15
        ann.font = dict(size=13.5, color="#0f172a", family="Segoe UI, Inter, sans-serif")

    fig.update_layout(
        title="<b>Lookback Attention & Directional Feature Attribution</b>",
        margin=dict(t=145, b=96, l=72, r=36),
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


st.title("🧠 Model Explainability: Temporal Attention & Feature Attribution")
st.markdown("Inspect historical attention distribution across lookback steps and directional feature contributions.")

st.subheader("Temporal Lookback & Directional Attribution")
exp_fig = _build_lookback_and_directional_figure()
_render_animated_plotly(exp_fig, key="explain_lookback_directional", height=510)

st.subheader("3. Spatio-Temporal Sensitivity Heatmap (Lookback Hours × Input Features)")
heat_df = pd.DataFrame(
    np.round(np.random.default_rng(42).uniform(0.05, 0.95, size=(6, 6)), 2),
    index=["t-48", "t-36", "t-24", "t-12", "t-6", "t-1"],
    columns=["PRB_Util", "UE_Count", "Power_kWh", "Temp_C", "Sleep_Flag", "Hour_Sin"],
)
st.dataframe(heat_df, use_container_width=True)