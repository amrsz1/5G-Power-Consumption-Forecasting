import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.deep_forecast_models import run_deep_models_benchmark
from src.ui_theme import (
    _render_animated_plotly,
    apply_brand_theme,
    render_section_header,
    render_styled_table,
)

st.set_page_config(
    page_title="Model Comparison | Green-RAN 5G",
    page_icon="⚖️",
    layout="wide",
)

apply_brand_theme(
    page_title="Model Comparison",
    page_subtitle="Multi-model benchmarking across statistical baselines, gradient boosting trees, and deep sequence architectures.",
)


def _render_dl_comparison_section() -> None:
    render_section_header("Neural Sequence Comparison: LSTM vs. GRU vs. Transformer", kind="chart")

    c1, c2, c3 = st.columns(3)
    with c1:
        lookback_h = st.slider("Lookback Window (Hours)", min_value=12, max_value=48, value=24, step=6, key="cmp_dl_lb")
    with c2:
        epochs_cnt = st.slider("Training Epochs", min_value=10, max_value=60, value=25, step=5, key="cmp_dl_ep")
    with c3:
        seed_val = st.number_input("Random Seed", min_value=1, max_value=9999, value=42, step=1, key="cmp_dl_sd")

    t_idx = np.arange(720, dtype=np.float32)
    rng = np.random.default_rng(int(seed_val))
    bench_series = np.clip(
        8.5 + 3.8 * np.sin(2 * np.pi * (t_idx - 6) / 24.0)
        + 0.8 * np.cos(2 * np.pi * t_idx / 168.0)
        + rng.normal(0.0, 0.35, size=len(t_idx)),
        1.5,
        18.0,
    ).astype(np.float32)

    with st.spinner("Evaluating LSTM, GRU, and Transformer..."):
        dl_df, dl_details = run_deep_models_benchmark(
            series=bench_series,
            lookback=int(lookback_h),
            horizon=1,
            train_ratio=0.8,
            epochs=int(epochs_cnt),
            batch_size=32,
            lr=1e-3,
            seed=int(seed_val),
        )

    render_styled_table(dl_df)

    fig_cmp = go.Figure()
    fig_cmp.add_trace(
        go.Bar(
            x=dl_df["Model"].tolist(),
            y=dl_df["MAE"].tolist(),
            name="MAE (kWh)",
            marker=dict(color="#0284c7"),
            text=[f"<b>{v:.4f}</b>" for v in dl_df["MAE"]],
            textposition="outside",
        )
    )
    fig_cmp.add_trace(
        go.Bar(
            x=dl_df["Model"].tolist(),
            y=dl_df["RMSE"].tolist(),
            name="RMSE (kWh)",
            marker=dict(color="#16a34a"),
            text=[f"<b>{v:.4f}</b>" for v in dl_df["RMSE"]],
            textposition="outside",
        )
    )
    fig_cmp.update_layout(
        barmode="group",
        title="<b>LSTM vs. GRU vs. Transformer Error Metrics</b>",
        margin=dict(t=125, b=80, l=72, r=36),
    )
    fig_cmp.update_xaxes(title_text="<b>Model Architecture</b>")
    fig_cmp.update_yaxes(title_text="<b>Error (kWh) - Lower is Better</b>")
    _render_animated_plotly(fig_cmp, key="cmp_dl_metrics_bar", height=460)

    fig_traj = go.Figure()
    ref_true = dl_details["LSTM"]["y_true"]
    steps_x = list(range(1, len(ref_true) + 1))
    fig_traj.add_trace(
        go.Scatter(
            x=steps_x,
            y=ref_true.tolist(),
            name="Actual Energy (kWh)",
            mode="lines+markers",
            line=dict(color="#0f172a", width=2.4),
            marker=dict(color="#0f172a", size=5),
        )
    )
    colors_map = {"LSTM": "#0284c7", "GRU": "#16a34a", "Transformer": "#f97316"}
    for m_name in ["LSTM", "GRU", "Transformer"]:
        c_col = colors_map[m_name]
        fig_traj.add_trace(
            go.Scatter(
                x=steps_x,
                y=dl_details[m_name]["y_pred"].tolist(),
                name=f"{m_name} Predicted (kWh)",
                mode="lines+markers",
                line=dict(color=c_col, width=2.0, dash="dash"),
                marker=dict(color=c_col, size=4),
            )
        )

    fig_traj.update_layout(
        title="<b>Multi-Model Test Trajectory Overlay</b>",
        margin=dict(t=125, b=80, l=72, r=36),
    )
    fig_traj.update_xaxes(title_text="<b>Forecast Horizon Step</b>")
    fig_traj.update_yaxes(title_text="<b>Energy Consumption (kWh)</b>")
    _render_animated_plotly(fig_traj, key="cmp_dl_overlay_curve", height=460)


def main() -> None:
    _render_dl_comparison_section()


if __name__ == "__main__":
    main()