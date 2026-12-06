import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src.ui_theme import _render_animated_plotly, apply_brand_theme

st.set_page_config(page_title="Explainability SHAP Attention", page_icon="🧠", layout="wide")
apply_brand_theme("""**Explainability (SHAP & Attention) Guide:**
- Examine historical lookback attention weights (`t-47` to `t-1`) influencing future horizons.
- Inspect directional feature attribution (`Positive` vs `Negative` impact on predicted load).""")


def _build_lookback_figure() -> go.Figure:
    steps = [f"t-{i}" for i in range(47, 0, -1)]
    attn_vals = np.array([
        1.1, 1.2, 2.3, 4.1, 5.6, 7.3, 2.4, 1.8, 1.5, 1.2,
        1.4, 1.9, 2.6, 3.4, 2.2, 1.6, 1.3, 1.1, 1.5, 2.1,
        2.9, 3.8, 4.5, 3.1, 2.0, 1.4, 1.2, 1.6, 2.2, 2.8,
        3.5, 4.2, 3.0, 2.1, 1.7, 2.3, 3.1, 3.9, 4.7, 3.3,
        2.4, 1.9, 2.5, 3.2, 2.7, 1.8, 1.4,
    ], dtype=float)

    attn_colors = [
        "#9a3412" if v >= 5.5 else ("#ea580c" if v >= 3.5 else ("#f97316" if v >= 2.0 else "#fb923c"))
        for v in attn_vals
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=steps,
            y=attn_vals.tolist(),
            name="Attention Share (%)",
            marker=dict(color=attn_colors, line=dict(color="#ffffff", width=0.6)),
            text=[f"<b>{v:.1f}</b>" if v >= 3.5 else "" for v in attn_vals],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Attention Share: %{y:.2f}%<extra></extra>",
        )
    )

    fig.update_xaxes(title_text="<b>Historical Lookback Step</b>", tickangle=-90, dtick=3)
    fig.update_yaxes(title_text="<b>Attention Share (%)</b>", range=[0, 8.6], autorange=False)
    fig.update_layout(
        title="<b>Which Past Hours Influenced t+12 (2025-01-03 11:00)?</b>",
        margin=dict(t=110, b=96, l=68, r=28),
        showlegend=False,
    )
    return fig


def _build_directional_figure() -> go.Figure:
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

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=features,
            x=pos_x,
            orientation="h",
            name="Increase Forecast (+)",
            marker=dict(color="#dc2626", line=dict(color="#ffffff", width=1.0)),
            text=[f"<b>{val:+.2f}</b>" if val > 0 else "" for val in pos_x],
            textposition="outside",
            customdata=dir_labels,
            hovertemplate="<b>%{y}</b><br>Direction: %{customdata}<br>Impact: %{x:+.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=features,
            x=neg_x,
            orientation="h",
            name="Decrease Forecast (-)",
            marker=dict(color="#0284c7", line=dict(color="#ffffff", width=1.0)),
            text=[f"<b>{val:+.2f}</b>" if val < 0 else "" for val in neg_x],
            textposition="outside",
            customdata=dir_labels,
            hovertemplate="<b>%{y}</b><br>Direction: %{customdata}<br>Impact: %{x:+.2f}<extra></extra>",
        )
    )

    fig.update_layout(barmode="overlay")
    fig.add_vline(x=0.0, line_width=1.4, line_color="#0f172a")
    fig.update_xaxes(title_text="<b>Attribution Impact</b>", range=[-0.85, 1.55], autorange=False)
    fig.update_yaxes(title_text="<b>Input Feature</b>")
    fig.update_layout(
        title="<b>Directional Feature Impact on Forecast t+12</b>",
        margin=dict(t=125, b=88, l=140, r=36),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255,255,255,0.95)",
            bordercolor="#cbd5e1",
            borderwidth=1,
            font=dict(size=11),
        ),
    )
    return fig


st.title("🧠 Model Explainability: Temporal Attention & Feature Attribution")
st.markdown("Inspect historical attention distribution across lookback steps and directional feature contributions.")

st.subheader("Temporal Lookback & Directional Attribution")
col_l, col_r = st.columns(2)
with col_l:
    _render_animated_plotly(_build_lookback_figure(), key="explain_lookback_bar", height=510)
with col_r:
    _render_animated_plotly(_build_directional_figure(), key="explain_directional_hbar", height=510)

st.subheader("3. Spatio-Temporal Sensitivity Heatmap (Lookback Hours × Input Features)")
heat_df = pd.DataFrame(
    np.round(np.random.default_rng(42).uniform(0.05, 0.95, size=(6, 6)), 2),
    index=["t-48", "t-36", "t-24", "t-12", "t-6", "t-1"],
    columns=["PRB_Util", "UE_Count", "Power_kWh", "Temp_C", "Sleep_Flag", "Hour_Sin"],
)
st.dataframe(heat_df, use_container_width=True)