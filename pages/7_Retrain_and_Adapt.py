import os
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import torch

from src.csv_validator import validate_uploaded_csv
from src.dashboard_resources import load_forecasting_bundle
from src.unified_predictor import load_unified_model_registry
from src.live_retrainer import (
    build_windows_from_uploaded_df,
    generate_drifted_week_df,
    retrain_lightgbm_incremental,
    finetune_hybrid_pytorch,
)
from src.ui_theme import apply_brand_theme

st.set_page_config(page_title="Incremental Model Retraining", page_icon="🔄", layout="wide")
apply_brand_theme("""**Incremental Retraining Guide:**
- Upload new data (≥ 84 rows) or use the built-in **Simulated Drift Week**.
- Run **LightGBM Incremental** or **PyTorch Fine-Tune** to compare Before vs. After error.""")


ADAPTED_MODELS_DIR = os.path.join("models", "adapted")


def main():
    st.title("🔄 Lightweight Model Retraining & Domain Adaptation")
    st.markdown(
        "Upload new 5G base station data (or load a simulated regime-shift dataset), trigger **LightGBM incremental adaptation** or **PyTorch fine-tuning**, and inspect **Before vs. After** accuracy."
    )

    bundle = load_forecasting_bundle()
    registry = load_unified_model_registry()

    # -------------------------------------------------------------------------
    # STEP 1: Data Source Selection (Upload CSV or Load Simulated Drift Week)
    # -------------------------------------------------------------------------
    st.subheader("Step 1: Provide New Adaptation Data (Minimum 96 Hourly Rows Recommended)")
    col_src, col_dl = st.columns([3.0, 1.0])
    with col_src:
        data_mode = st.radio(
            "Select New Data Source:",
            ["Upload New CSV File", "Use Built-in Simulated Drift Week (168 Hours)"],
            horizontal=True,
        )
    with col_dl:
        demo_df = generate_drifted_week_df(n_hours=168)
        st.download_button(
            label="⬇️ Download Drift CSV",
            data=demo_df.to_csv(index=False).encode("utf-8"),
            file_name="new_week_drifted_station.csv",
            mime="text/csv",
        )

    if data_mode == "Upload New CSV File":
        uploaded = st.file_uploader("Upload new 5G station `.csv` file (≥ 96 rows per station)", type=["csv"])
        if uploaded is None:
            st.info("Upload a `.csv` file above or switch to **Use Built-in Simulated Drift Week** to test live retraining.")
            st.stop()
        try:
            raw_df = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"❌ Could not read CSV file: `{exc}`")
            st.stop()
    else:
        raw_df = demo_df
        st.info("Loaded built-in 7-day (`168h`) dataset for `BS_DRIFT_01` simulating a +22% traffic & power regime shift.")

    # Validate uploaded data (need at least 48h lookback + 24h horizon + 10 rolling windows = 82h)
    val_out = validate_uploaded_csv(raw_df, min_history_hours=82)
    for w_msg in val_out["warnings"]:
        st.warning(f"⚠️ {w_msg}")

    if not val_out["is_valid"]:
        st.error("❌ **Uploaded CSV Failed Validation:**")
        for err in val_out["errors"]:
            st.markdown(f"- 🔴 {err}")
        st.stop()

    clean_df = val_out["df_clean"]
    X_all, y_sc_all, y_raw_all, st_all, ts_all = build_windows_from_uploaded_df(
        df_clean=clean_df,
        scaler_bundle=bundle["scaler_bundle"],
        num_features=bundle["num_features"],
        station_to_idx=bundle["station_to_idx"],
    )

    if len(X_all) < 6:
        st.error(
            f"❌ Insufficient rolling windows constructed ({len(X_all)} windows). "
            "Please provide at least 84 consecutive hourly rows for at least one base station."
        )
        st.stop()

    # Chronological 70% Adaptation / 30% Hold-out Evaluation Split
    split_idx = max(3, int(0.70 * len(X_all)))
    X_adapt, y_sc_adapt, st_adapt = X_all[:split_idx], y_sc_all[:split_idx], st_all[:split_idx]
    X_eval, y_raw_eval, st_eval = X_all[split_idx:], y_raw_all[split_idx:], st_all[split_idx:]
    ts_eval = ts_all[split_idx:]

    st.success(
        f"✅ Constructed **{len(X_all)}** rolling 24h windows -> **{len(X_adapt)}** Adaptation Windows (70%) | **{len(X_eval)}** Hold-Out Evaluation Windows (30%)."
    )

    st.divider()

    # -------------------------------------------------------------------------
    # STEP 2: Retraining Configuration & Execution
    # -------------------------------------------------------------------------
    st.subheader("Step 2: Configure & Run Lightweight Retraining")
    c1, c2, c3 = st.columns([1.4, 1.0, 1.0])
    with c1:
        engine_choice = st.selectbox(
            "Select Adaptation Engine",
            [
                "LightGBM Multi-Step Incremental (Fast GBDT)",
                "PyTorch Hybrid Fine-Tune (Frozen CNN + GRU/Attn Update)",
            ],
            index=0,
        )
    with c2:
        if "LightGBM" in engine_choice:
            param_val = st.slider("Boosting Trees (`n_estimators`)", min_value=50, max_value=300, value=140, step=10)
        else:
            param_val = st.slider("Fine-Tuning Epochs", min_value=2, max_value=15, value=6, step=1)
    with c3:
        lr_val = st.select_slider(
            "Learning Rate",
            options=[1e-4, 3e-4, 5e-4, 1e-3, 0.05, 0.07, 0.10],
            value=0.07 if "LightGBM" in engine_choice else 3e-4,
        )

    if st.button("🚀 Run Lightweight Retraining & Evaluate Before vs. After", type="primary"):
        with st.spinner("Running incremental retraining and evaluating hold-out windows..."):
            if "LightGBM" in engine_choice:
                res = retrain_lightgbm_incremental(
                    X_adapt=X_adapt,
                    y_adapt_scaled=y_sc_adapt,
                    st_adapt=st_adapt,
                    X_eval=X_eval,
                    y_eval_raw=y_raw_eval,
                    st_eval=st_eval,
                    registry=registry,
                    n_estimators=int(param_val),
                    learning_rate=float(lr_val),
                )
            else:
                res = finetune_hybrid_pytorch(
                    X_adapt=X_adapt,
                    y_adapt_scaled=y_sc_adapt,
                    st_adapt=st_adapt,
                    X_eval=X_eval,
                    y_eval_raw=y_raw_eval,
                    st_eval=st_eval,
                    registry=registry,
                    epochs=int(param_val),
                    lr=float(lr_val),
                )
            st.session_state["retrain_result"] = res
            st.session_state["retrain_ts_eval"] = ts_eval

    # -------------------------------------------------------------------------
    # STEP 3: Before vs. After Retraining Results Display
    # -------------------------------------------------------------------------
    if "retrain_result" in st.session_state:
        res = st.session_state["retrain_result"]
        ts_eval_saved = st.session_state["retrain_ts_eval"]

        st.divider()
        st.subheader(f"Step 3: Before vs. After Retraining Results ({res['method_name']})")

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("RMSE Before Retrain", f"{res['rmse_before']:.4f} kWh")
        k2.metric(
            "RMSE After Retrain",
            f"{res['rmse_after']:.4f} kWh",
            delta=f"{-res['rmse_improvement_pct']:+.1f}% Error",
            delta_color="inverse",
        )
        k3.metric("MAE Before Retrain", f"{res['mae_before']:.4f} kWh")
        k4.metric(
            "MAE After Retrain",
            f"{res['mae_after']:.4f} kWh",
            delta=f"{-res['mae_improvement_pct']:+.1f}% Error",
            delta_color="inverse",
        )
        k5.metric("Adaptation Wall-Time", f"{res['train_time_sec']:.2f} sec", f"Eval Windows: {len(res['y_true'])}")

        # Dual Plotly Chart: Trajectory Overlay + Bar Metrics Comparison
        fig = make_subplots(
            rows=1,
            cols=2,
            column_widths=[0.65, 0.35],
            subplot_titles=(
                "A. Hold-Out 24h Trajectory: Actual vs. Before & After Retrain",
                "B. Error Reduction Summary (RMSE & MAE)",
            ),
        )

        w_idx = 0
        start_t = pd.to_datetime(ts_eval_saved[w_idx])
        horizon_t = pd.date_range(start_t, periods=res["y_true"].shape[1], freq="h")

        fig.add_trace(
            go.Scatter(
                x=horizon_t,
                y=res["y_true"][w_idx],
                mode="lines+markers",
                name="Actual Observed (kWh)",
                line=dict(color="#111111", width=2.8),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=horizon_t,
                y=res["y_before"][w_idx],
                mode="lines+markers",
                name="Before Retrain (Stale)",
                line=dict(color="#d62728", width=2.2, dash="dash"),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=horizon_t,
                y=res["y_after"][w_idx],
                mode="lines+markers",
                name="After Retrain (Adapted)",
                line=dict(color="#2ca02c", width=2.6),
            ),
            row=1,
            col=1,
        )

        # Panel B: Bar Chart Before vs After
        fig.add_trace(
            go.Bar(
                x=["RMSE (kWh)", "MAE (kWh)"],
                y=[res["rmse_before"], res["mae_before"]],
                name="Before Retrain",
                marker_color="#d62728",
                text=[f"{res['rmse_before']:.3f}", f"{res['mae_before']:.3f}"],
                textposition="outside",
            ),
            row=1,
            col=2,
        )
        fig.add_trace(
            go.Bar(
                x=["RMSE (kWh)", "MAE (kWh)"],
                y=[res["rmse_after"], res["mae_after"]],
                name="After Retrain",
                marker_color="#2ca02c",
                text=[f"{res['rmse_after']:.3f}", f"{res['mae_after']:.3f}"],
                textposition="outside",
            ),
            row=1,
            col=2,
        )

        fig.update_yaxes(title_text="Energy (kWh)", row=1, col=1)
        fig.update_yaxes(title_text="Error (kWh)", row=1, col=2)
        fig.update_layout(height=440, barmode="group", hovermode="x unified", margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig, use_container_width=True)

        # Save Adapted Artifact Button
        if st.button("💾 Save Adapted Model Checkpoint to `models/adapted/`"):
            os.makedirs(ADAPTED_MODELS_DIR, exist_ok=True)
            if "LightGBM" in res["method_name"]:
                out_p = os.path.join(ADAPTED_MODELS_DIR, "lightgbm_adapted_latest.joblib")
                joblib.dump(res["adapted_artifact"], out_p)
            else:
                out_p = os.path.join(ADAPTED_MODELS_DIR, "hybrid_finetuned_latest.pt")
                torch.save(res["adapted_artifact"].state_dict(), out_p)
            st.success(f"Saved adapted model checkpoint to `{out_p}`.")


if __name__ == "__main__":
    main()