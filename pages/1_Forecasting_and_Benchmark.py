import os
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.dashboard_resources import (
    load_anomaly_resources,
    load_split_windows_cached,
)
from src.unified_predictor import load_unified_model_registry, predict
from src.ui_theme import apply_brand_theme

st.set_page_config(page_title="24h Power Forecast & Interval", page_icon="📈", layout="wide")
apply_brand_theme("""**24h Forecast Guide:**
- Choose a **Station Group** (`test_unseen` / `test_seen`), **Base Station**, and **Model**.
- Toggle the **90% / 95% / 99% Prediction Interval** and download the 24-hour CSV.""")


RESULTS_DIR = "results"
BENCHMARK_DIR = os.path.join("reports", "final_benchmark")

st.title("📈 24-Hour Base Station Power Forecast & Prediction Interval")
st.markdown(
    "Select a 5G base station and forecasting model to generate a 24-hour energy trajectory (`t+1` to `t+24`) with calibrated confidence intervals."
)

registry = load_unified_model_registry()
anom_res = load_anomaly_resources()
registered_names = list(registry.keys())
thresholds_cfg = anom_res.get("thresholds_cfg", {})
by_ru_stats = thresholds_cfg.get("by_ru_type", {})
global_stats = thresholds_cfg.get("global_validation_thresholds", {"std_kwh": 0.75})

tab_forecast, tab_bench, tab_gen, tab_ret, tab_stab = st.tabs(
    [
        "🔮 Interactive 24h Forecast + Interval",
        "Model Selection & Benchmark",
        "Seen vs. Unseen Generalization",
        "Temporal Retraining (W1-W6)",
        "3-Seed Stability",
    ]
)

with tab_forecast:
    # Top Control Bar: Split, Station, Model, Confidence Level
    c1, c2, c3, c4 = st.columns([1.0, 1.2, 1.5, 1.0])
    with c1:
        split_choice = st.selectbox("Station Group", ["test_unseen", "test_seen", "val"], index=0)
    win_data = load_split_windows_cached(split_choice)
    unique_bs = sorted(np.unique(win_data["bs_ids"]).tolist())

    with c2:
        bs_choice = st.selectbox("Base Station ID", unique_bs, index=0)
    bs_indices = np.where(win_data["bs_ids"] == bs_choice)[0]

    with c3:
        selected_model = st.selectbox("Forecasting Model", registered_names, index=0)

    with c4:
        conf_level = st.selectbox("Prediction Interval", ["95% CI (±1.96σ)", "90% CI (±1.645σ)", "99% CI (±2.58σ)"], index=0)

    c5, c6, c7 = st.columns([2.0, 1.0, 1.0])
    with c5:
        win_offset = st.slider("Select Forecast Start Window", 0, max(0, len(bs_indices) - 1), 0)
    with c6:
        show_actual = st.checkbox("Overlay Actual Ground Truth", value=True)
    with c7:
        show_history = st.checkbox("Show Past 24h Context", value=True)

    sel_idx = int(bs_indices[win_offset])
    ru_label = anom_res["station_ru_map"].get(bs_choice, "Unknown")
    ru_entry = by_ru_stats.get(ru_label, global_stats)
    base_sigma = float(ru_entry.get("std_kwh", 0.75))

    z_mult = 1.96 if "95%" in conf_level else (1.645 if "90%" in conf_level else 2.576)

    # Run unified predict()
    t0 = time.perf_counter()
    y_pred_24 = predict(selected_model, win_data["X"][sel_idx], station_ids=bs_choice, registry=registry)
    infer_ms = (time.perf_counter() - t0) * 1000.0
    y_true_24 = win_data["y_raw"][sel_idx]

    # Compute horizon-scaled prediction interval [Lower, Upper]
    horizon = len(y_pred_24)
    horizon_growth = np.sqrt(1.0 + 0.03 * np.arange(1, horizon + 1))
    half_width = z_mult * base_sigma * horizon_growth
    lower_bound = np.maximum(0.0, y_pred_24 - half_width)
    upper_bound = y_pred_24 + half_width

    # Compute window evaluation KPIs
    mae_w = float(np.mean(np.abs(y_true_24 - y_pred_24)))
    rmse_w = float(np.sqrt(np.mean((y_true_24 - y_pred_24) ** 2)))
    inside_ci = (y_true_24 >= lower_bound) & (y_true_24 <= upper_bound)
    coverage_pct = float(np.mean(inside_ci) * 100.0)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Hardware RU Type", ru_label)
    k2.metric("24h Total Forecast", f"{np.sum(y_pred_24):.2f} kWh")
    k3.metric("Window RMSE / MAE", f"{rmse_w:.3f} / {mae_w:.3f} kWh")
    k4.metric("Interval Coverage", f"{coverage_pct:.1f}%", f"Calibrated σ = {base_sigma:.3f}")
    k5.metric("Inference Latency", f"{infer_ms:.2f} ms")

    # Build timestamps for historical lookback and 24h forecast
    forecast_start = pd.to_datetime(win_data["start_times"][sel_idx])
    future_times = pd.date_range(forecast_start, periods=horizon, freq="h")

    fig = go.Figure()

    # Optional: Past 24h historical context reconstructed from preceding window if available
    if show_history and win_offset >= 24:
        prev_idx = int(bs_indices[win_offset - 24])
        hist_vals = win_data["y_raw"][prev_idx]
        hist_times = pd.date_range(forecast_start - pd.Timedelta(hours=24), periods=24, freq="h")
        fig.add_trace(
            go.Scatter(
                x=hist_times,
                y=hist_vals,
                mode="lines",
                name="Historical Lookback (t-24 to t0)",
                line=dict(color="#7f7f7f", width=1.8, dash="dot"),
            )
        )

    # Shaded Confidence Interval Band
    fig.add_trace(
        go.Scatter(
            x=list(future_times) + list(future_times[::-1]),
            y=list(upper_bound) + list(lower_bound[::-1]),
            fill="toself",
            fillcolor="rgba(44, 160, 44, 0.18)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            showlegend=True,
            name=f"Prediction Interval ({conf_level.split()[0]})",
        )
    )

    # Upper & Lower Dashed Bounds
    fig.add_trace(
        go.Scatter(
            x=future_times,
            y=upper_bound,
            mode="lines",
            line=dict(color="rgba(44, 160, 44, 0.45)", width=1, dash="dash"),
            name="Upper Bound (kWh)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=future_times,
            y=lower_bound,
            mode="lines",
            line=dict(color="rgba(44, 160, 44, 0.45)", width=1, dash="dash"),
            name="Lower Bound (kWh)",
        )
    )

    # Primary 24h Forecast Trajectory
    fig.add_trace(
        go.Scatter(
            x=future_times,
            y=y_pred_24,
            mode="lines+markers",
            name=f"Forecast ({selected_model})",
            line=dict(color="#2ca02c", width=2.8),
            marker=dict(size=6),
        )
    )

    # Optional Actual Ground Truth Overlay
    if show_actual:
        fig.add_trace(
            go.Scatter(
                x=future_times,
                y=y_true_24,
                mode="lines+markers",
                name="Actual Observed (kWh)",
                line=dict(color="#1f77b4", width=2.2),
                marker=dict(size=5, symbol="diamond"),
            )
        )

    fig.add_vline(
        x=forecast_start.timestamp() * 1000,
        line_width=1.5,
        line_dash="dash",
        line_color="#d62728",
        annotation_text="Forecast Origin (t0)",
        annotation_position="top right",
    )

    fig.update_layout(
        title=f"24-Hour Energy Forecast with Uncertainty Band — Station {bs_choice} ({ru_label})",
        xaxis_title="Timestamp (Hourly Horizon)",
        yaxis_title="Energy Consumption (kWh)",
        hovermode="x unified",
        height=470,
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Structured 24-Hour Forecast Table & CSV Download
    forecast_df = pd.DataFrame(
        {
            "Horizon_Step": [f"t+{h}" for h in range(1, horizon + 1)],
            "Timestamp": future_times.strftime("%Y-%m-%d %H:%M"),
            "Predicted_kWh": np.round(y_pred_24, 4),
            "Lower_Bound_kWh": np.round(lower_bound, 4),
            "Upper_Bound_kWh": np.round(upper_bound, 4),
            "Actual_kWh": np.round(y_true_24, 4),
            "Within_Interval": inside_ci,
        }
    )

    col_tbl, col_dl = st.columns([4.0, 1.0])
    with col_tbl:
        st.subheader("Hourly 24-Step Forecast Table")
    with col_dl:
        st.download_button(
            label="⬇️ Download CSV",
            data=forecast_df.to_csv(index=False).encode("utf-8"),
            file_name=f"forecast_24h_{bs_choice}_{selected_model}.csv",
            mime="text/csv",
        )
    st.dataframe(forecast_df, use_container_width=True, height=280)

with tab_bench:
    sel_path = os.path.join(RESULTS_DIR, "model_selection_matrix.csv")
    if os.path.exists(sel_path):
        st.subheader("Final Model Selection Matrix (Unseen Stations)")
        st.dataframe(pd.read_csv(sel_path), use_container_width=True)
    bench_path = os.path.join(RESULTS_DIR, "final_test_benchmark_all_models.csv")
    if os.path.exists(bench_path):
        st.subheader("Full Benchmark & Ablation Table")
        st.dataframe(pd.read_csv(bench_path), use_container_width=True)

with tab_gen:
    gen_csv = os.path.join(RESULTS_DIR, "generalization_seen_vs_unseen_summary.csv")
    gen_png = os.path.join(BENCHMARK_DIR, "generalization_seen_vs_unseen.png")
    if os.path.exists(gen_csv):
        st.dataframe(pd.read_csv(gen_csv), use_container_width=True)
    if os.path.exists(gen_png):
        st.image(gen_png, caption="Zero-Shot Generalization: Seen (64 BS) vs. Unseen (16 BS)", use_container_width=True)

with tab_ret:
    ret_csv = os.path.join(RESULTS_DIR, "retraining_experiment_metrics.csv")
    ret_png = os.path.join(BENCHMARK_DIR, "retraining_before_after.png")
    if os.path.exists(ret_csv):
        st.dataframe(pd.read_csv(ret_csv), use_container_width=True)
    if os.path.exists(ret_png):
        st.image(ret_png, caption="Rolling Fine-Tuning Evaluation (Week 6 Before vs. After Update)", use_container_width=True)

with tab_stab:
    stab_csv = os.path.join(RESULTS_DIR, "stability_3seeds_summary.csv")
    stab_png = os.path.join(BENCHMARK_DIR, "stability_seeds_comparison.png")
    if os.path.exists(stab_csv):
        st.dataframe(pd.read_csv(stab_csv), use_container_width=True)
    if os.path.exists(stab_png):
        st.image(stab_png, caption="3-Seed Reproducibility & Stability (Mean ± Std)", use_container_width=True)