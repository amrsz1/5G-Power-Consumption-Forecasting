import os
import time
import numpy as np
import pandas as pd
import streamlit as st

from src.dashboard_resources import (
    load_anomaly_resources,
    load_split_windows_cached,
)
from src.unified_predictor import load_unified_model_registry, predict

st.set_page_config(page_title="Forecasting & Benchmark", page_icon="📈", layout="wide")

RESULTS_DIR = "results"
BENCHMARK_DIR = os.path.join("reports", "final_benchmark")

st.title("📈 24-Hour Power Forecasting & Model Benchmark")
st.markdown("Unified `predict(model_name, X, station_id)` interface across Deep Learning, LightGBM, and Baselines.")

registry = load_unified_model_registry()
anom_res = load_anomaly_resources()
registered_names = list(registry.keys())

tab_live, tab1, tab2, tab3, tab4 = st.tabs(
    [
        "⚡ Unified Live Inference",
        "Model Selection & Benchmark",
        "Seen vs. Unseen Generalization",
        "Temporal Retraining (W1-W6)",
        "3-Seed Stability",
    ]
)

with tab_live:
    col_ctrl1, col_ctrl2, col_ctrl3, col_ctrl4 = st.columns(4)
    with col_ctrl1:
        split_choice = st.selectbox("Dataset Split", ["test_unseen", "test_seen", "val"], index=0)
    win_data = load_split_windows_cached(split_choice)
    unique_bs = sorted(np.unique(win_data["bs_ids"]).tolist())

    with col_ctrl2:
        bs_choice = st.selectbox("Select Base Station", unique_bs, index=0)
    bs_indices = np.where(win_data["bs_ids"] == bs_choice)[0]

    with col_ctrl3:
        primary_model = st.selectbox("Primary Model", registered_names, index=0)

    with col_ctrl4:
        compare_model = st.selectbox(
            "Comparison Model",
            registered_names,
            index=min(1, len(registered_names) - 1),
        )

    win_offset = st.slider("Forecast Window Index", 0, max(0, len(bs_indices) - 1), 0)
    sel_idx = int(bs_indices[win_offset])

    t0 = time.perf_counter()
    y_pred_primary = predict(primary_model, win_data["X"][sel_idx], station_ids=bs_choice, registry=registry)
    lat_primary = (time.perf_counter() - t0) * 1000.0

    y_pred_compare = predict(compare_model, win_data["X"][sel_idx], station_ids=bs_choice, registry=registry)
    y_true_kwh = win_data["y_raw"][sel_idx]

    rmse_p = float(np.sqrt(np.mean((y_true_kwh - y_pred_primary) ** 2)))
    rmse_c = float(np.sqrt(np.mean((y_true_kwh - y_pred_compare) ** 2)))
    ru_label = anom_res["station_ru_map"].get(bs_choice, "Unknown")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Hardware RU Type", ru_label)
    m2.metric(f"{primary_model[:18]} RMSE", f"{rmse_p:.4f} kWh")
    m3.metric(f"{compare_model[:18]} RMSE", f"{rmse_c:.4f} kWh")
    m4.metric("Unified predict() Latency", f"{lat_primary:.2f} ms")

    ts_seq = pd.date_range(pd.to_datetime(win_data["start_times"][sel_idx]), periods=len(y_pred_primary), freq="h")
    plot_df = pd.DataFrame(
        {
            "Timestamp": ts_seq.strftime("%Y-%m-%d %H:%M"),
            "Actual Energy (kWh)": np.round(y_true_kwh, 4),
            f"{primary_model} (kWh)": np.round(y_pred_primary, 4),
            f"{compare_model} (kWh)": np.round(y_pred_compare, 4),
        }
    ).set_index("Timestamp")
    st.line_chart(plot_df, use_container_width=True)

with tab1:
    sel_path = os.path.join(RESULTS_DIR, "model_selection_matrix.csv")
    if os.path.exists(sel_path):
        st.subheader("Final Model Selection Matrix (Unseen Stations)")
        st.dataframe(pd.read_csv(sel_path), use_container_width=True)
    bench_path = os.path.join(RESULTS_DIR, "final_test_benchmark_all_models.csv")
    if os.path.exists(bench_path):
        st.subheader("Full Benchmark & Ablation Table")
        st.dataframe(pd.read_csv(bench_path), use_container_width=True)

with tab2:
    gen_csv = os.path.join(RESULTS_DIR, "generalization_seen_vs_unseen_summary.csv")
    gen_png = os.path.join(BENCHMARK_DIR, "generalization_seen_vs_unseen.png")
    if os.path.exists(gen_csv):
        st.dataframe(pd.read_csv(gen_csv), use_container_width=True)
    if os.path.exists(gen_png):
        st.image(gen_png, caption="Zero-Shot Generalization: Seen (64 BS) vs. Unseen (16 BS)", use_container_width=True)

with tab3:
    ret_csv = os.path.join(RESULTS_DIR, "retraining_experiment_metrics.csv")
    ret_png = os.path.join(BENCHMARK_DIR, "retraining_before_after.png")
    if os.path.exists(ret_csv):
        st.dataframe(pd.read_csv(ret_csv), use_container_width=True)
    if os.path.exists(ret_png):
        st.image(ret_png, caption="Rolling Fine-Tuning Evaluation (Week 6 Before vs. After Update)", use_container_width=True)

with tab4:
    stab_csv = os.path.join(RESULTS_DIR, "stability_3seeds_summary.csv")
    stab_png = os.path.join(BENCHMARK_DIR, "stability_seeds_comparison.png")
    if os.path.exists(stab_csv):
        st.dataframe(pd.read_csv(stab_csv), use_container_width=True)
    if os.path.exists(stab_png):
        st.image(stab_png, caption="3-Seed Reproducibility & Stability (Mean ± Std)", use_container_width=True)