import os
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Forecasting & Benchmark", page_icon="📈", layout="wide")

RESULTS_DIR = "results"
BENCHMARK_DIR = os.path.join("reports", "final_benchmark")

st.title("📈 24-Hour Power Forecasting & Model Benchmark")
st.markdown("Evaluation of `Hybrid_CNN_GRU_Attn_StaticEmb` across accuracy, generalization, retraining, and multi-seed stability.")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Model Selection & Benchmark", "Seen vs. Unseen Generalization", "Temporal Retraining (W1-W6)", "3-Seed Stability"]
)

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