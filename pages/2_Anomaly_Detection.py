import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.dashboard_resources import (
    load_anomaly_resources,
    load_split_windows_cached,
)
from src.unified_predictor import load_unified_model_registry, predict
from src.ui_theme import apply_brand_theme

st.set_page_config(page_title="Anomaly Detection & Diagnostics", page_icon="🚨", layout="wide")
apply_brand_theme("""**Anomaly Inspector Guide:**
- Select a station and switch between **±3σ** and **P01/P99** calibrated thresholds.
- Enable **Inject Synthetic Test Anomaly** to preview live spike/drop root-cause diagnostics.""")


ANOMALY_DIR = os.path.join("reports", "anomaly_detection")
RESULTS_DIR = "results"


def diagnose_anomaly_cause(residual: float, z_score: float, hour: int, ru_type: str) -> str:
    """Provide domain-specific 5G RAN root-cause diagnosis for an anomalous residual."""
    if residual > 0:
        if 0 <= hour <= 5:
            return f"Nighttime power surge on {ru_type}: sleep mode failed to engage or stuck PA bias."
        if abs(z_score) >= 4.5:
            return f"Severe power spike (Z={z_score:+.1f}): cooling fan fault, PA thermal runaway, or sudden traffic burst."
        return f"Moderate upward residual (Z={z_score:+.1f}): unscheduled carrier activation or interference retry surge."
    else:
        if 8 <= hour <= 22:
            return f"Daytime power drop (Z={z_score:+.1f}) on {ru_type}: suspected TRX/cell outage, feeder disconnection, or sleeping cell."
        return f"Off-peak power drop (Z={z_score:+.1f}): aggressive micro-sleep transition or partial RU shutdown."


def main():
    st.title("🚨 5G Base Station Anomaly Detection & Root-Cause Diagnostics")
    st.markdown(
        "Hardware-adaptive residual anomaly detection (`Residual = Actual - Predicted`) with calibrated thresholds and automated root-cause diagnostics."
    )

    anom_res = load_anomaly_resources()
    registry = load_unified_model_registry()
    thresholds_cfg = anom_res.get("thresholds_cfg", {})
    by_ru_stats = thresholds_cfg.get("by_ru_type", {})
    global_stats = thresholds_cfg.get("global_validation_thresholds", {"std_kwh": 0.75, "upper_3sigma": 2.25, "lower_3sigma": -2.25})

    tab_inspect, tab_log, tab_bench, tab_gallery = st.tabs(
        [
            "🔍 Interactive Station Anomaly Inspector",
            "📋 Filterable Anomaly Event Log",
            "📊 Precision / Recall / F1 Benchmark",
            "🖼️ Annotated Visual Examples",
        ]
    )

    # -------------------------------------------------------------------------
    # TAB 1: Interactive Station Anomaly Inspector
    # -------------------------------------------------------------------------
    with tab_inspect:
        c1, c2, c3, c4 = st.columns([1.0, 1.2, 1.2, 1.0])
        with c1:
            split_choice = st.selectbox("Station Group", ["test_unseen", "test_seen", "val"], index=0)
        win_data = load_split_windows_cached(split_choice)
        unique_bs = sorted(np.unique(win_data["bs_ids"]).tolist())

        with c2:
            bs_choice = st.selectbox("Base Station ID", unique_bs, index=0)
        bs_indices = np.where(win_data["bs_ids"] == bs_choice)[0]

        with c3:
            thresh_mode = st.selectbox("Threshold Calibration Method", ["3-Sigma (±3σ)", "Quantile (P01 / P99)"], index=0)

        with c4:
            inject_demo = st.checkbox("Inject Synthetic Test Anomaly", value=False)

        win_offset = st.slider("Select 24h Window Index", 0, max(0, len(bs_indices) - 1), 0)
        sel_idx = int(bs_indices[win_offset])

        ru_label = anom_res["station_ru_map"].get(bs_choice, "Unknown")
        ru_entry = by_ru_stats.get(ru_label, global_stats)

        if "3-Sigma" in thresh_mode:
            upper_th = float(ru_entry.get("upper_3sigma", 2.25))
            lower_th = float(ru_entry.get("lower_3sigma", -2.25))
        else:
            upper_th = float(ru_entry.get("p99_kwh", 2.10))
            lower_th = float(ru_entry.get("p01_kwh", -2.10))

        sigma_val = max(float(ru_entry.get("std_kwh", 0.75)), 1e-4)

        y_pred = predict("Hybrid_CNN_GRU_Attn_StaticEmb", win_data["X"][sel_idx], station_ids=bs_choice, registry=registry)
        y_actual = win_data["y_raw"][sel_idx].copy()

        # Optional synthetic anomaly injection to verify live detector response
        if inject_demo and len(y_actual) >= 18:
            y_actual[4] += 3.8 * sigma_val
            y_actual[15] -= 3.6 * sigma_val

        residuals = y_actual - y_pred
        z_scores = residuals / sigma_val
        start_ts = pd.to_datetime(win_data["start_times"][sel_idx])
        ts_seq = pd.date_range(start_ts, periods=len(y_actual), freq="h")

        is_spike = residuals > upper_th
        is_drop = residuals < lower_th
        is_anom = is_spike | is_drop

        # KPI Cards
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Hardware RU Type", ru_label)
        k2.metric("Calibrated Bounds", f"[{lower_th:+.2f}, {upper_th:+.2f}] kWh")
        k3.metric("Anomalies in Window", f"{int(is_anom.sum())} / 24 hrs")
        k4.metric("Max Residual", f"{float(np.max(np.abs(residuals))):.3f} kWh")
        k5.metric("Window Status", "ALERT" if np.any(is_anom) else "NORMAL")

        # Dual-Panel Plotly Figure: Power Trajectory + Residual Control Chart
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.10,
            row_heights=[0.58, 0.42],
            subplot_titles=(
                f"A. Actual vs. Predicted Energy Consumption — {bs_choice} ({ru_label})",
                "B. Residual Control Chart (Residual = Actual - Predicted) with Calibrated Thresholds",
            ),
        )

        fig.add_trace(
            go.Scatter(x=ts_seq, y=y_pred, mode="lines", name="Expected Baseline (kWh)", line=dict(color="#2ca02c", width=2.2, dash="dash")),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=ts_seq, y=y_actual, mode="lines+markers", name="Observed Energy (kWh)", line=dict(color="#1f77b4", width=2.2), marker=dict(size=5)),
            row=1,
            col=1,
        )

        if np.any(is_spike):
            fig.add_trace(
                go.Scatter(
                    x=ts_seq[is_spike],
                    y=y_actual[is_spike],
                    mode="markers",
                    name="POWER_SPIKE",
                    marker=dict(color="#d62728", size=13, symbol="triangle-up", line=dict(color="black", width=1)),
                ),
                row=1,
                col=1,
            )

        if np.any(is_drop):
            fig.add_trace(
                go.Scatter(
                    x=ts_seq[is_drop],
                    y=y_actual[is_drop],
                    mode="markers",
                    name="POWER_DROP",
                    marker=dict(color="#9467bd", size=13, symbol="triangle-down", line=dict(color="black", width=1)),
                ),
                row=1,
                col=1,
            )

        # Residual subplot
        bar_colors = ["#d62728" if s else ("#9467bd" if d else "#6baed6") for s, d in zip(is_spike, is_drop)]
        fig.add_trace(
            go.Bar(x=ts_seq, y=residuals, name="Residual (kWh)", marker_color=bar_colors, opacity=0.85),
            row=2,
            col=1,
        )
        fig.add_hline(y=upper_th, line_dash="dash", line_color="#d62728", annotation_text=f"Upper ({upper_th:+.2f})", row=2, col=1)
        fig.add_hline(y=lower_th, line_dash="dash", line_color="#9467bd", annotation_text=f"Lower ({lower_th:+.2f})", row=2, col=1)
        fig.add_hline(y=0.0, line_width=1, line_color="gray", row=2, col=1)

        fig.update_yaxes(title_text="Energy (kWh)", row=1, col=1)
        fig.update_yaxes(title_text="Residual (kWh)", row=2, col=1)
        fig.update_layout(height=580, hovermode="x unified", margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig, use_container_width=True)

        # Detailed Diagnostics Table for Flagged Hours in this Window
        if np.any(is_anom):
            st.subheader("🚨 Detected Anomaly Diagnostics in Selected Window")
            diag_rows = []
            for idx_h in np.where(is_anom)[0]:
                ts_item = ts_seq[idx_h]
                res_v = float(residuals[idx_h])
                z_v = float(z_scores[idx_h])
                a_type = "POWER_SPIKE" if res_v > 0 else "POWER_DROP"
                sev = "CRITICAL" if abs(z_v) >= 4.0 else "WARNING"
                diag_rows.append(
                    {
                        "Timestamp": ts_item.strftime("%Y-%m-%d %H:%M"),
                        "Anomaly_Type": a_type,
                        "Severity": sev,
                        "Actual_kWh": round(float(y_actual[idx_h]), 4),
                        "Predicted_kWh": round(float(y_pred[idx_h]), 4),
                        "Residual_kWh": round(res_v, 4),
                        "Z_Score": round(z_v, 2),
                        "Probable_Root_Cause": diagnose_anomaly_cause(res_v, z_v, ts_item.hour, ru_label),
                    }
                )
            st.dataframe(pd.DataFrame(diag_rows), use_container_width=True)
        else:
            st.success("No residual threshold violations detected in this 24-hour window. Enable 'Inject Synthetic Test Anomaly' above to preview live alert diagnostics.")

    # -------------------------------------------------------------------------
    # TAB 2: Filterable Anomaly Event Log
    # -------------------------------------------------------------------------
    with tab_log:
        th_csv = os.path.join(RESULTS_DIR, "task_9_2_calibrated_thresholds.csv")
        if os.path.exists(th_csv):
            st.subheader("Validation-Calibrated Thresholds by RU Hardware Type")
            st.dataframe(pd.read_csv(th_csv), use_container_width=True)

        ev_csv = os.path.join(RESULTS_DIR, "task_9_3_anomaly_events.csv")
        if os.path.exists(ev_csv):
            st.subheader("Detected Anomaly Event Log (Filterable)")
            ev_df = pd.read_csv(ev_csv)
            fc1, fc2, fc3 = st.columns(3)
            with fc1:
                ru_opts = ["All"] + sorted(ev_df["ru_type"].dropna().unique().tolist()) if "ru_type" in ev_df.columns else ["All"]
                sel_ru = st.selectbox("Filter by RU Type", ru_opts)
            with fc2:
                type_col = next((c for c in ["anomaly_type", "direction", "type"] if c in ev_df.columns), None)
                type_opts = ["All"] + sorted(ev_df[type_col].dropna().unique().tolist()) if type_col else ["All"]
                sel_type = st.selectbox("Filter by Anomaly Direction", type_opts)
            with fc3:
                sev_col = next((c for c in ["severity", "level"] if c in ev_df.columns), None)
                sev_opts = ["All"] + sorted(ev_df[sev_col].dropna().unique().tolist()) if sev_col else ["All"]
                sel_sev = st.selectbox("Filter by Severity", sev_opts)

            filtered_ev = ev_df.copy()
            if sel_ru != "All" and "ru_type" in filtered_ev.columns:
                filtered_ev = filtered_ev[filtered_ev["ru_type"] == sel_ru]
            if sel_type != "All" and type_col:
                filtered_ev = filtered_ev[filtered_ev[type_col] == sel_type]
            if sel_sev != "All" and sev_col:
                filtered_ev = filtered_ev[filtered_ev[sev_col] == sel_sev]

            st.caption(f"Showing {len(filtered_ev):,} matching anomaly events.")
            st.dataframe(filtered_ev.head(200), use_container_width=True, height=340)
            st.download_button(
                label="⬇️ Download Filtered Anomaly Log (CSV)",
                data=filtered_ev.to_csv(index=False).encode("utf-8"),
                file_name="filtered_5g_anomaly_events.csv",
                mime="text/csv",
            )

    # -------------------------------------------------------------------------
    # TAB 3: Precision / Recall / F1 Benchmark
    # -------------------------------------------------------------------------
    with tab_bench:
        ov_csv = os.path.join(RESULTS_DIR, "task_9_6_precision_recall_f1_overall.csv")
        tp_csv = os.path.join(RESULTS_DIR, "task_9_6_precision_recall_f1_by_type.csv")
        ev_png = os.path.join(ANOMALY_DIR, "task_9_6_precision_recall_f1_comparison.png")
        if os.path.exists(ov_csv):
            st.subheader("Overall Precision, Recall, F1-Score & PR-AUC")
            st.dataframe(pd.read_csv(ov_csv), use_container_width=True)
        if os.path.exists(tp_csv):
            st.subheader("Breakdown by Anomaly Category (Point, Contextual, Collective)")
            st.dataframe(pd.read_csv(tp_csv), use_container_width=True)
        if os.path.exists(ev_png):
            st.image(ev_png, caption="Hybrid Residual Detector vs. Isolation Forest", use_container_width=True)

    # -------------------------------------------------------------------------
    # TAB 4: Annotated Visual Examples
    # -------------------------------------------------------------------------
    with tab_gallery:
        ex_png = os.path.join(ANOMALY_DIR, "task_9_7_anomaly_examples_annotated.png")
        gal_png = os.path.join(ANOMALY_DIR, "task_9_7_anomaly_types_gallery.png")
        if os.path.exists(ex_png):
            st.image(ex_png, caption="Annotated Unseen Station Anomalies", use_container_width=True)
        if os.path.exists(gal_png):
            st.image(gal_png, caption="Point, Contextual & Collective Anomaly Gallery", use_container_width=True)


if __name__ == "__main__":
    main()