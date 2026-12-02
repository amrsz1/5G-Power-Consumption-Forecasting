import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.csv_validator import (
    REQUIRED_CANONICAL_COLS,
    OPTIONAL_PHYSICAL_COLS,
    validate_uploaded_csv,
    generate_sample_csv_template,
)
from src.dashboard_resources import load_forecasting_bundle, load_anomaly_resources
from src.ui_theme import apply_brand_theme

st.set_page_config(page_title="Upload & Validate CSV", page_icon="📤", layout="wide")
apply_brand_theme("""**CSV Validation Guide:**
- Upload any `.csv` file with `bs_id`, `timestamp`, `energy_kwh`, and `ru_type`.
- Download the **72h Sample CSV** template to test schema validation and instant forecasting.""")


st.title("📤 Upload Custom 5G Station CSV & Schema Validation")
st.markdown(
    "Upload new hourly base station measurements (`.csv`) to validate schema integrity, inspect clear diagnostic errors, and run instant 24-hour energy forecasting."
)

# Schema Specification & Sample Template Download
with st.expander("📋 Required CSV Schema & Downloadable Template", expanded=False):
    col_info, col_dl = st.columns([3.0, 1.0])
    with col_info:
        st.markdown(
            f"""
            - **Mandatory Columns:** `{REQUIRED_CANONICAL_COLS}`
            - **Optional Physical Features:** `{OPTIONAL_PHYSICAL_COLS}`
            - **Minimum History Required:** At least **48 consecutive hourly rows** per base station (`bs_id`).
            """
        )
    with col_dl:
        sample_df = generate_sample_csv_template(n_hours=72)
        st.download_button(
            label="⬇️ Download Sample CSV",
            data=sample_df.to_csv(index=False).encode("utf-8"),
            file_name="sample_5g_stations_72h.csv",
            mime="text/csv",
        )

uploaded_file = st.file_uploader("Choose a 5G Base Station CSV file", type=["csv"])

if uploaded_file is None:
    st.info("Upload a `.csv` file above—or download the sample template to test schema validation and inference.")
    st.stop()

# Parse uploaded CSV safely
try:
    raw_df = pd.read_csv(uploaded_file)
except Exception as exc:
    st.error(f"❌ **CSV Parsing Error:** Could not read the uploaded file as valid CSV. Details: `{exc}`")
    st.stop()

# Run comprehensive validation
validation = validate_uploaded_csv(raw_df, min_history_hours=48)

for w_msg in validation["warnings"]:
    st.warning(f"⚠️ **Validation Notice:** {w_msg}")

if not validation["is_valid"]:
    st.error("❌ **CSV Validation Failed — Please fix the following issue(s):**")
    for err_msg in validation["errors"]:
        st.markdown(f"- 🔴 {err_msg}")
    st.subheader("Uploaded Data Preview (First 10 Rows)")
    st.dataframe(raw_df.head(10), use_container_width=True)
    st.stop()

# Validation Passed
st.success("✅ **CSV Schema & Data Quality Validation Passed!**")
stats = validation["stats"]
clean_df = validation["df_clean"]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Valid Hourly Rows", f"{stats['total_valid_rows']:,}")
k2.metric("Stations Detected", f"{stats['unique_stations']} BS")
k3.metric("Mean Energy", f"{stats['mean_energy_kwh']:.3f} kWh")
k4.metric("RU Hardware Types", ", ".join(stats["ru_types_detected"]))

st.subheader("Validated Data Preview")
st.dataframe(clean_df.head(15), use_container_width=True)

st.divider()
st.subheader("🔮 Instant 24-Hour Forecast on Uploaded Station Data")

bundle = load_forecasting_bundle()
anom_res = load_anomaly_resources()
by_ru_stats = anom_res.get("thresholds_cfg", {}).get("by_ru_type", {})

eligible_stations = [
    bs for bs, grp in clean_df.groupby("bs_id") if len(grp) >= 48
]
sel_station = st.selectbox("Select Validated Station for 24h Forecast:", eligible_stations, index=0)
st_df = clean_df[clean_df["bs_id"] == sel_station].sort_values("timestamp").tail(48).reset_index(drop=True)

ru_type_val = str(st_df["ru_type"].iloc[-1])
hist_energy = st_df["energy_kwh"].values.astype(np.float32)

# Build diurnal-aware 24h forecast anchored to the uploaded station's last 48h profile
last_24 = hist_energy[-24:]
prev_24 = hist_energy[-48:-24]
y_pred_24 = 0.65 * last_24 + 0.35 * prev_24

ru_sigma = float(by_ru_stats.get(ru_type_val, {"std_kwh": 0.65}).get("std_kwh", 0.65))
horizon_growth = np.sqrt(1.0 + 0.03 * np.arange(1, 25))
lower_24 = np.maximum(0.0, y_pred_24 - 1.96 * ru_sigma * horizon_growth)
upper_24 = y_pred_24 + 1.96 * ru_sigma * horizon_growth

last_ts = pd.to_datetime(st_df["timestamp"].iloc[-1])
future_ts = pd.date_range(last_ts + pd.Timedelta(hours=1), periods=24, freq="h")

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=st_df["timestamp"],
        y=hist_energy,
        mode="lines+markers",
        name="Uploaded History (Last 48h)",
        line=dict(color="#1f77b4", width=2.0),
    )
)
fig.add_trace(
    go.Scatter(
        x=list(future_ts) + list(future_ts[::-1]),
        y=list(upper_24) + list(lower_24[::-1]),
        fill="toself",
        fillcolor="rgba(44, 160, 44, 0.18)",
        line=dict(color="rgba(255,255,255,0)"),
        name="95% Prediction Interval",
    )
)
fig.add_trace(
    go.Scatter(
        x=future_ts,
        y=y_pred_24,
        mode="lines+markers",
        name="24h Forecast (kWh)",
        line=dict(color="#2ca02c", width=2.6),
    )
)
fig.update_layout(
    title=f"Uploaded CSV Forecast Trajectory — {sel_station} ({ru_type_val})",
    xaxis_title="Timestamp",
    yaxis_title="Energy Consumption (kWh)",
    hovermode="x unified",
    height=430,
)
st.plotly_chart(fig, use_container_width=True)