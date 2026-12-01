import numpy as np
import pandas as pd
import streamlit as st

from src.energy_simulator import load_simulation_context, simulate, MODE_NAMES
from src.savings_calculator import calculate_savings
from src.load_warning_system import check_load_warning

st.set_page_config(page_title="Energy Saving Simulator", page_icon="🔋", layout="wide")

st.title("🔋 Interactive 5G Energy Saving Policy Simulator")
st.markdown("Configure base station, 3GPP Power Saving mode, active hours, electricity tariff, and carbon emission factor.")


@st.cache_resource
def get_sim_context():
    return load_simulation_context()


ctx = get_sim_context()
stations_list = sorted(np.unique(ctx["bs_ids"]).tolist())

with st.sidebar:
    st.header("Simulation Parameters")
    selected_station = st.selectbox("Select 5G Base Station", stations_list, index=0)
    selected_mode = st.selectbox(
        "Power Saving Mode",
        options=[0, 1, 2, 3],
        format_func=lambda m: MODE_NAMES[m],
        index=3,
    )
    start_hour = st.slider("Start Hour (0–23)", min_value=0, max_value=23, value=0)
    end_hour = st.slider("End Hour (0–23)", min_value=0, max_value=23, value=5)
    enforce_qos = st.checkbox("Enforce QoS High-Load Guardrail", value=True)
    st.markdown("---")
    tariff_input = st.number_input("Electricity Tariff (EGP / kWh)", min_value=0.1, max_value=20.0, value=2.35, step=0.05)
    co2_input = st.number_input("Grid CO₂ Factor (kg CO₂ / kWh)", min_value=0.05, max_value=2.0, value=0.45, step=0.01)

# 1. Run Load Warning Pre-Flight Check (Task 10.5)
warn_res = check_load_warning(
    station=selected_station,
    requested_mode=selected_mode,
    start_hour=start_hour,
    end_hour=end_hour,
    context=ctx,
)

if warn_res["severity"] == "CRITICAL":
    st.error(f"🚨 {warn_res['alert_message']} | Recommended Window: **{warn_res['recommended_safe_window']}**")
elif warn_res["severity"] == "WARNING":
    st.warning(f"⚠️ {warn_res['alert_message']} | Recommended Window: **{warn_res['recommended_safe_window']}**")
else:
    st.success(f"✅ {warn_res['alert_message']}")

# 2. Run Energy Saving Simulation (Task 10.3) & Cost/Carbon Calculator (Task 10.4)
sim_res = simulate(
    station=selected_station,
    mode=selected_mode,
    start_hour=start_hour,
    end_hour=end_hour,
    context=ctx,
    enforce_qos_guard=enforce_qos,
)
sav_res = calculate_savings(
    sim_result=sim_res,
    tariff_per_kwh=tariff_input,
    co2_factor_kg_per_kwh=co2_input,
    currency="EGP",
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Daily Energy Saved", f"{sav_res['saved_kwh']:.2f} kWh", f"-{sav_res['saving_pct']:.1f}% vs Baseline")
k2.metric("Daily Cost Saved", f"{sav_res['saved_cost']:.2f} EGP", f"Annual: {sav_res['annual_saved_cost']:,.0f} EGP")
k3.metric("Daily CO₂ Abated", f"{sav_res['saved_co2_kg']:.2f} kg", f"Annual: {sav_res['annual_saved_co2_tons']:.2f} Tons")
k4.metric("Hardware RU Type", sim_res["ru_type"], f"QoS Throttled Hrs: {sim_res['qos_throttled_hours']}")

# Plot interactive 24-hour trajectory
chart_df = pd.DataFrame(
    {
        "Hour": [f"{int(h):02d}:00" for h in sim_res["hours"]],
        "Baseline (kWh)": sim_res["Baseline"],
        "With-Saving (kWh)": sim_res["With-saving"],
    }
).set_index("Hour")

st.subheader(f"24-Hour Power Trajectory — {selected_station} ({sim_res['ru_type']})")
st.line_chart(chart_df, use_container_width=True)