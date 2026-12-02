import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.dashboard_resources import (
    load_forecasting_bundle,
    load_anomaly_resources,
    load_split_windows_cached,
)
from src.unified_predictor import load_unified_model_registry, predict
from src.explainability_engine import (
from src.ui_theme import apply_brand_theme
    extract_hybrid_temporal_attention,
    compute_shap_or_perturbation_attribution,
    get_feature_names,
)

st.set_page_config(page_title="Model Explainability (SHAP & Attention)", page_icon="🧠", layout="wide")
apply_brand_theme("""**Explainability Guide:**
- Pick any forecast horizon step (`t+1` to `t+24`) in the sidebar.
- Inspect **Temporal Attention** over past hours and **SHAP / Feature Attribution** drivers.""")



def main():
    st.title("🧠 Forecast Explainability: Temporal Attention & SHAP Feature Attribution")
    st.markdown(
        "Inspect **why** the model made a specific 24-hour energy forecast—examining **temporal attention across past hours** and **SHAP / feature contributions**."
    )

    bundle = load_forecasting_bundle()
    anom_res = load_anomaly_resources()
    registry = load_unified_model_registry()

    # Sidebar / Top Controls
    with st.sidebar:
        st.header("Explainability Target")
        split_choice = st.selectbox("Station Group", ["test_unseen", "test_seen", "val"], index=0)
        win_data = load_split_windows_cached(split_choice)
        unique_bs = sorted(np.unique(win_data["bs_ids"]).tolist())

        bs_choice = st.selectbox("Base Station ID", unique_bs, index=0)
        bs_indices = np.where(win_data["bs_ids"] == bs_choice)[0]

        win_offset = st.slider("Forecast Window Index", 0, max(0, len(bs_indices) - 1), 0)
        target_hour_step = st.slider("Target Forecast Hour (`t+1` to `t+24`)", min_value=1, max_value=24, value=12) - 1

    sel_idx = int(bs_indices[win_offset])
    X_win = win_data["X"][sel_idx]
    y_true = win_data["y_raw"][sel_idx]
    ru_type = anom_res["station_ru_map"].get(bs_choice, "Unknown")

    y_pred_24 = predict("Hybrid_CNN_GRU_Attn_StaticEmb", X_win, station_ids=bs_choice, registry=registry)
    start_ts = pd.to_datetime(win_data["start_times"][sel_idx])
    future_ts = pd.date_range(start_ts, periods=len(y_pred_24), freq="h")
    selected_ts_str = future_ts[target_hour_step].strftime("%Y-%m-%d %H:%M")

    # Extract Temporal Attention & SHAP / Feature Attributions
    attn_res = extract_hybrid_temporal_attention(
        bundle=bundle,
        X_window=X_win,
        station_id=bs_choice,
        target_horizon_step=target_hour_step,
    )
    shap_res = compute_shap_or_perturbation_attribution(
        registry=registry,
        X_window=X_win,
        station_id=bs_choice,
        target_horizon_step=target_hour_step,
    )

    # Top KPI Summary Row
    lookback_len = X_win.shape[0]
    lag_labels = [f"t-{lookback_len - 1 - i}" if i < lookback_len - 1 else "t0" for i in range(lookback_len)]
    top_lag_idx = int(np.argmax(attn_res["temporal_weights"]))
    top_feat_idx = int(np.argmax(np.abs(shap_res["attributions"])))

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Station & Hardware", f"{bs_choice}", ru_type)
    k2.metric(
        f"Forecast at t+{target_hour_step + 1}",
        f"{y_pred_24[target_hour_step]:.3f} kWh",
        f"Actual: {y_true[target_hour_step]:.3f} kWh",
    )
    k3.metric(
        "Peak Historical Attention Lag",
        f"{lag_labels[top_lag_idx]}",
        f"Weight: {attn_res['temporal_weights'][top_lag_idx] * 100.0:.1f}%",
    )
    k4.metric(
        "Top Driving Feature",
        f"{shap_res['feature_names'][top_feat_idx]}",
        f"Impact: {shap_res['attributions'][top_feat_idx]:+.3f}",
    )

    st.divider()

    # -------------------------------------------------------------------------
    # ROW 1: Temporal Attention Profile + SHAP / Feature Attribution Bar
    # -------------------------------------------------------------------------
    col_attn, col_shap = st.columns(2)

    with col_attn:
        st.subheader(f"1. Temporal Attention Across Lookback ({attn_res['source_method']})")
        attn_df = pd.DataFrame(
            {
                "Lookback_Step": lag_labels,
                "Attention_Weight_Pct": np.round(attn_res["temporal_weights"] * 100.0, 3),
            }
        )
        fig_attn = px.bar(
            attn_df,
            x="Lookback_Step",
            y="Attention_Weight_Pct",
            color="Attention_Weight_Pct",
            color_continuous_scale="Blues",
            labels={"Lookback_Step": "Historical Lookback Step", "Attention_Weight_Pct": "Attention Share (%)"},
            title=f"Which Past Hours Influenced t+{target_hour_step + 1} ({selected_ts_str})?",
        )
        fig_attn.update_layout(height=430, margin=dict(l=20, r=20, t=45, b=20), showlegend=False)
        st.plotly_chart(fig_attn, use_container_width=True)

    with col_shap:
        st.subheader(f"2. Feature Attribution ({shap_res['method'].split('(')[0].strip()})")
        attr_df = pd.DataFrame(
            {
                "Feature": shap_res["feature_names"],
                "Contribution": np.round(shap_res["attributions"], 4),
                "Abs_Contribution": np.abs(shap_res["attributions"]),
            }
        ).sort_values("Abs_Contribution", ascending=True)

        attr_df["Direction"] = np.where(attr_df["Contribution"] >= 0, "Increases Power (+)", "Decreases Power (-)")

        fig_shap = px.bar(
            attr_df,
            x="Contribution",
            y="Feature",
            orientation="h",
            color="Direction",
            color_discrete_map={"Increases Power (+)": "#d62728", "Decreases Power (-)": "#1f77b4"},
            labels={"Contribution": "Attribution Impact", "Feature": "Input Feature"},
            title=f"Directional Feature Impact on Forecast t+{target_hour_step + 1}",
        )
        fig_shap.add_vline(x=0.0, line_width=1.2, line_color="black")
        fig_shap.update_layout(height=430, margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig_shap, use_container_width=True)

    st.divider()

    # -------------------------------------------------------------------------
    # ROW 2: Spatio-Temporal Saliency Heatmap (Lookback Hours x Features)
    # -------------------------------------------------------------------------
    st.subheader("3. Spatio-Temporal Sensitivity Heatmap (Lookback Hours × Input Features)")
    sal_mat = attn_res["saliency_matrix"].T  # (F, T)
    f_names = get_feature_names(X_win.shape[-1])

    fig_hm = go.Figure(
        data=go.Heatmap(
            z=sal_mat,
            x=lag_labels,
            y=f_names,
            colorscale="Viridis",
            colorbar=dict(title="Saliency"),
        )
    )
    fig_hm.update_layout(
        title=f"Joint Time-Feature Activation Map for {bs_choice} at Horizon Step t+{target_hour_step + 1}",
        xaxis_title="Historical Lookback Window (t-47 to t0)",
        yaxis_title="Model Input Features",
        height=420,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    st.plotly_chart(fig_hm, use_container_width=True)


if __name__ == "__main__":
    main()