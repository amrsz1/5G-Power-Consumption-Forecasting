import os
import time
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.dashboard_resources import (
    load_anomaly_resources,
    load_split_windows_cached,
)
from src.unified_predictor import load_unified_model_registry, predict
from src.ui_theme import apply_brand_theme

st.set_page_config(page_title="Model Comparison & Complexity", page_icon="⚖️", layout="wide")
apply_brand_theme("""**Model Comparison Guide:**
- Multi-select models in the sidebar to compare **RMSE, MAE, sMAPE, R²** and **CPU Latency**.
- Inspect the **Accuracy vs. Latency Pareto chart** and parity scatter plot.""")


RESULTS_DIR = "results"

THEORETICAL_COMPLEXITY = {
    "Hybrid_CNN_GRU_Attn_StaticEmb": {
        "architecture_family": "Deep Learning (1D-CNN + BiGRU + Attention + Static Emb)",
        "time_complexity": "O(T·C² + T·H² + T²·d)",
        "parameters": "~175,400",
        "memory_mb": 0.72,
    },
    "Ablation_No_CNN": {
        "architecture_family": "Deep Learning Ablation (BiGRU + Attention + Static Emb)",
        "time_complexity": "O(T·H² + T²·d)",
        "parameters": "~158,200",
        "memory_mb": 0.65,
    },
    "Ablation_No_Embedding": {
        "architecture_family": "Deep Learning Ablation (1D-CNN + BiGRU + Attention)",
        "time_complexity": "O(T·C² + T·H² + T²·d)",
        "parameters": "~171,100",
        "memory_mb": 0.70,
    },
    "Ablation_No_Attention": {
        "architecture_family": "Deep Learning Ablation (1D-CNN + BiGRU + Static Emb)",
        "time_complexity": "O(T·C² + T·H²)",
        "parameters": "~164,800",
        "memory_mb": 0.68,
    },
    "LightGBM_MultiStep": {
        "architecture_family": "Gradient Boosted Decision Trees (24 Direct Regressors)",
        "time_complexity": "O(H_out · N_trees · Depth)",
        "parameters": "2,880 Trees (31 leaves)",
        "memory_mb": 3.40,
    },
    "Baseline_SeasonalNaive_24h": {
        "architecture_family": "Statistical Periodic Lag (y_{t-24+h})",
        "time_complexity": "O(H_out)",
        "parameters": "0 (Non-parametric)",
        "memory_mb": 0.00,
    },
    "Baseline_Persistence_LastHour": {
        "architecture_family": "Statistical Last-Value Carry-Forward (y_t)",
        "time_complexity": "O(1)",
        "parameters": "0 (Non-parametric)",
        "memory_mb": 0.00,
    },
}


def compute_metrics_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denom = np.maximum((np.abs(y_true) + np.abs(y_pred)) / 2.0, 1e-6)
    smape = float(np.mean(np.abs(err) / denom) * 100.0)
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (ss_res / max(ss_tot, 1e-8))
    return {
        "RMSE (kWh)": round(rmse, 4),
        "MAE (kWh)": round(mae, 4),
        "sMAPE (%)": round(smape, 2),
        "R²": round(r2, 4),
    }


def main():
    st.title("⚖️ Multi-Model Comparison: Metrics, Actual vs. Predicted & Time Complexity")
    st.markdown(
        "Side-by-side accuracy, trajectory alignment, scatter diagnostics, and live CPU inference latency across all forecasting architectures."
    )

    registry = load_unified_model_registry()
    anom_res = load_anomaly_resources()
    registered_names = list(registry.keys())

    # Sidebar Controls
    with st.sidebar:
        st.header("Comparison Controls")
        split_choice = st.selectbox("Evaluation Split", ["test_unseen", "test_seen", "val"], index=0)
        win_data = load_split_windows_cached(split_choice)
        unique_bs = sorted(np.unique(win_data["bs_ids"]).tolist())

        selected_bs = st.selectbox("Target Base Station", unique_bs, index=0)
        bs_indices = np.where(win_data["bs_ids"] == selected_bs)[0]
        win_idx_offset = st.slider("24h Window Index (for Overlay)", 0, max(0, len(bs_indices) - 1), 0)

        default_models = [m for m in registered_names if m in [
            "Hybrid_CNN_GRU_Attn_StaticEmb",
            "LightGBM_MultiStep",
            "Baseline_SeasonalNaive_24h",
            "Baseline_Persistence_LastHour",
        ]]
        selected_models = st.multiselect(
            "Select Models to Compare",
            options=registered_names,
            default=default_models if default_models else registered_names,
        )

    if not selected_models:
        st.warning("Please select at least one model in the sidebar to run the comparison.")
        return

    ru_type = anom_res["station_ru_map"].get(selected_bs, "Unknown")
    st.info(f"**Active Evaluation Target:** Station `{selected_bs}` (`{ru_type}`) | **Split:** `{split_choice}` ({len(bs_indices)} rolling 24h windows)")

    # Run live batch evaluation & timing across all windows of the selected station
    X_bs = win_data["X"][bs_indices]
    y_true_bs = win_data["y_raw"][bs_indices]

    live_rows = []
    preds_by_model = {}

    for m_name in selected_models:
        # Warmup single pass
        _ = predict(m_name, X_bs[0], station_ids=selected_bs, registry=registry)

        # Timed batch inference across all station windows
        t0 = time.perf_counter()
        y_pred_bs = predict(m_name, X_bs, station_ids=[selected_bs] * len(X_bs), registry=registry)
        total_ms = (time.perf_counter() - t0) * 1000.0
        per_window_ms = total_ms / max(len(X_bs), 1)

        preds_by_model[m_name] = y_pred_bs
        m_scores = compute_metrics_dict(y_true_bs, y_pred_bs)
        comp_meta = THEORETICAL_COMPLEXITY.get(
            m_name,
            {
                "architecture_family": "Registered Model",
                "time_complexity": "O(T)",
                "parameters": "N/A",
                "memory_mb": 0.5,
            },
        )

        live_rows.append(
            {
                "Model": m_name,
                "Architecture Family": comp_meta["architecture_family"],
                **m_scores,
                "Latency / Window (ms)": round(per_window_ms, 3),
                "Batch Time (ms)": round(total_ms, 2),
                "Time Complexity": comp_meta["time_complexity"],
                "Parameters": comp_meta["parameters"],
                "Disk Size (MB)": comp_meta["memory_mb"],
            }
        )

    comp_df = pd.DataFrame(live_rows).sort_values("RMSE (kWh)", ascending=True).reset_index(drop=True)

    # -------------------------------------------------------------------------
    # SECTION 1: Unified Metrics & Complexity Table
    # -------------------------------------------------------------------------
    st.subheader(f"1. Live Station Metrics & Computational Complexity Table ({selected_bs})")
    st.dataframe(comp_df, use_container_width=True)

    with st.expander("📄 View Full Dataset-Wide Benchmark Table (All 80 Stations from Phase 8)"):
        global_bench_path = os.path.join(RESULTS_DIR, "final_test_benchmark_all_models.csv")
        if os.path.exists(global_bench_path):
            st.dataframe(pd.read_csv(global_bench_path), use_container_width=True)
        else:
            st.caption("Global benchmark CSV not found in `results/final_test_benchmark_all_models.csv`.")

    st.divider()

    # -------------------------------------------------------------------------
    # SECTION 2: Actual vs. Predicted Visualizations (24h Overlay + Scatter)
    # -------------------------------------------------------------------------
    st.subheader("2. Actual vs. Predicted Alignment Across Models")
    col_ts, col_sc = st.columns([1.25, 1.0])

    with col_ts:
        start_ts = pd.to_datetime(win_data["start_times"][bs_indices[win_idx_offset]])
        horizon = y_true_bs.shape[1]
        ts_axis = pd.date_range(start_ts, periods=horizon, freq="h")

        fig_overlay = go.Figure()
        fig_overlay.add_trace(
            go.Scatter(
                x=ts_axis,
                y=y_true_bs[win_idx_offset],
                mode="lines+markers",
                name="Actual Ground Truth (kWh)",
                line=dict(color="#111111", width=3.0),
                marker=dict(size=6, symbol="diamond"),
            )
        )

        palette = px.colors.qualitative.Set1
        for idx_m, m_name in enumerate(selected_models):
            fig_overlay.add_trace(
                go.Scatter(
                    x=ts_axis,
                    y=preds_by_model[m_name][win_idx_offset],
                    mode="lines+markers",
                    name=m_name,
                    line=dict(width=2.1, color=palette[idx_m % len(palette)]),
                    marker=dict(size=4.5),
                )
            )

        fig_overlay.update_layout(
            title=f"A. 24-Hour Trajectory Overlay (Window #{win_idx_offset} — {start_ts.strftime('%Y-%m-%d %H:%M')})",
            xaxis_title="Forecast Horizon Timestamp",
            yaxis_title="Energy Consumption (kWh)",
            hovermode="x unified",
            height=450,
            margin=dict(l=20, r=20, t=45, b=20),
        )
        st.plotly_chart(fig_overlay, use_container_width=True)

    with col_sc:
        scatter_frames = []
        rng = np.random.RandomState(42)
        for m_name in selected_models:
            yt_flat = y_true_bs.ravel()
            yp_flat = preds_by_model[m_name].ravel()
            if len(yt_flat) > 1200:
                idx_sub = rng.choice(len(yt_flat), size=1200, replace=False)
                yt_flat = yt_flat[idx_sub]
                yp_flat = yp_flat[idx_sub]
            scatter_frames.append(
                pd.DataFrame({"Actual (kWh)": yt_flat, "Predicted (kWh)": yp_flat, "Model": m_name})
            )
        sc_df = pd.concat(scatter_frames, ignore_index=True)

        min_v = float(min(sc_df["Actual (kWh)"].min(), sc_df["Predicted (kWh)"].min()))
        max_v = float(max(sc_df["Actual (kWh)"].max(), sc_df["Predicted (kWh)"].max()))

        fig_sc = px.scatter(
            sc_df,
            x="Actual (kWh)",
            y="Predicted (kWh)",
            color="Model",
            opacity=0.5,
            title="B. Actual vs. Predicted Parity Scatter (All Station Windows)",
        )
        fig_sc.add_trace(
            go.Scatter(
                x=[min_v, max_v],
                y=[min_v, max_v],
                mode="lines",
                name="Ideal Fit (y = x)",
                line=dict(color="black", dash="dash", width=1.6),
            )
        )
        fig_sc.update_layout(height=450, margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig_sc, use_container_width=True)

    st.divider()

    # -------------------------------------------------------------------------
    # SECTION 3: Time Complexity & Accuracy-Latency Trade-off
    # -------------------------------------------------------------------------
    st.subheader("3. Time Complexity & Accuracy-vs-Latency Trade-Off")
    col_c1, col_c2 = st.columns(2)

    with col_c1:
        fig_pareto = px.scatter(
            comp_df,
            x="Latency / Window (ms)",
            y="RMSE (kWh)",
            color="Model",
            size="Disk Size (MB)",
            size_max=28,
            text="Model",
            hover_data=["MAE (kWh)", "R²", "Time Complexity", "Parameters"],
            title="A. Accuracy vs. Inference Latency Pareto Trade-Off (Lower-Left is Best)",
        )
        fig_pareto.update_traces(textposition="top center", textfont_size=10)
        fig_pareto.update_layout(height=430, margin=dict(l=20, r=20, t=45, b=20), showlegend=False)
        st.plotly_chart(fig_pareto, use_container_width=True)

    with col_c2:
        fig_lat = px.bar(
            comp_df.sort_values("Latency / Window (ms)", ascending=True),
            x="Latency / Window (ms)",
            y="Model",
            orientation="h",
            color="RMSE (kWh)",
            color_continuous_scale="Tealgrn_r",
            text="Latency / Window (ms)",
            title="B. Measured CPU Inference Latency per 24h Window (ms)",
        )
        fig_lat.update_traces(texttemplate="%{text:.3f} ms", textposition="outside")
        fig_lat.update_layout(height=430, margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig_lat, use_container_width=True)


if __name__ == "__main__":
    main()