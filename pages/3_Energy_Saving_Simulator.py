from src.ui_theme import CURRENCY_OPTIONS, extract_currency_code
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.energy_simulator import load_simulation_context, simulate, MODE_NAMES
from src.savings_calculator import calculate_savings
from src.load_warning_system import check_load_warning
from src.sleep_recommender import recommend_sleep_window
from src.ui_theme import apply_brand_theme

st.set_page_config(page_title="5G Energy Saving Simulator", page_icon="🔋", layout="wide")
apply_brand_theme("""**Energy Simulator Guide:**
- Select a station, **3GPP Mode (0–3)**, active hours, and local **Tariff / CO₂ factor**.
- Check the top banner for **QoS High-Load Warnings** before applying Deep Sleep.""")



@st.cache_resource(show_spinner="Loading 5G Energy Saving Simulator context...")
def get_sim_context():
    return load_simulation_context()


def build_window_hours_set(start_h: int, end_h: int) -> set:
    if start_h <= end_h:
        return set(range(start_h, end_h + 1))
    return set(range(start_h, 24)).union(set(range(0, end_h + 1)))


def main():
    st.title("🔋 Interactive 5G Energy Saving Policy Simulator")
    st.markdown(
        "Simulate 3GPP Radio Unit sleep modes (`Mode 0–3`), inspect **QoS high-load guardrails**, and quantify daily & annual **Energy, Cost (EGP), and CO₂ savings**."
    )

    ctx = get_sim_context()
    stations_list = sorted(np.unique(ctx["bs_ids"]).tolist())

    # -------------------------------------------------------------------------
    # SIDEBAR / TOP SIMULATION INPUTS
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.header("1. Station & Policy Inputs")
        selected_station = st.selectbox("Select 5G Base Station", stations_list, index=0)

        # Compute optimal sleep recommendation for the chosen station
        rec_info = recommend_sleep_window(station=selected_station, context=ctx)
        st.info(
            f"💡 **Optimal Sleep Window for {selected_station}:** "
            f"`{rec_info['recommended_start_hour']:02d}:00–{rec_info['recommended_end_hour']:02d}:00` "
            f"({MODE_NAMES[rec_info['recommended_mode']]})"
        )
        use_optimal = st.checkbox("Auto-apply Recommended Optimal Window & Mode", value=False)

        if use_optimal:
            selected_mode = int(rec_info["recommended_mode"])
            start_hour = int(rec_info["recommended_start_hour"])
            end_hour = int(rec_info["recommended_end_hour"])
            st.caption(f"Locked to optimal policy: Mode {selected_mode} ({start_hour:02d}:00 to {end_hour:02d}:00)")
        else:
            selected_mode = st.selectbox(
                "3GPP Power Saving Mode",
                options=[0, 1, 2, 3],
                format_func=lambda m: MODE_NAMES[m],
                index=3,
            )
            start_hour = st.slider("Activation Start Hour (0–23)", min_value=0, max_value=23, value=0)
            end_hour = st.slider("Activation End Hour (0–23)", min_value=0, max_value=23, value=5)

        enforce_qos = st.checkbox("Enforce QoS High-Load Guardrail", value=True)

        st.markdown("---")
        st.header("2. Economic & Carbon Inputs")
        tariff_input = st.number_input(
            "Electricity Tariff (EGP / kWh)",
            min_value=0.10,
            max_value=25.00,
            value=2.35,
            step=0.05,
        )
        co2_input = st.number_input(
            "Grid CO₂ Emission Factor (kg / kWh)",
            min_value=0.05,
            max_value=2.00,
            value=0.45,
            step=0.01,
        )
        currency_label = st.selectbox("Currency Label", ["EGP", "USD", "EUR"], index=0)

    # -------------------------------------------------------------------------
    # PRE-FLIGHT QoS HIGH-LOAD WARNING CHECK (Task 10.5)
    # -------------------------------------------------------------------------
    warn_res = check_load_warning(
        station=selected_station,
        requested_mode=selected_mode,
        start_hour=start_hour,
        end_hour=end_hour,
        context=ctx,
    )

    if warn_res["severity"] == "CRITICAL":
        st.error(
            f"🚨 **CRITICAL QoS WARNING:** {warn_res['alert_message']} | "
            f"Recommended Safe Window: **{warn_res['recommended_safe_window']}**"
        )
    elif warn_res["severity"] == "WARNING":
        st.warning(
            f"⚠️ **MODERATE LOAD WARNING:** {warn_res['alert_message']} | "
            f"Recommended Safe Window: **{warn_res['recommended_safe_window']}**"
        )
    else:
        st.success(f"✅ **QoS Status SAFE:** {warn_res['alert_message']}")

    # -------------------------------------------------------------------------
    # RUN SIMULATION & SAVINGS CALCULATION (Tasks 10.3 & 10.4)
    # -------------------------------------------------------------------------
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
        currency=currency_label,
    )

    # Top KPI Metrics Row
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Daily Energy Saved",
        f"{sav_res['saved_kwh']:.2f} kWh",
        f"-{sav_res['saving_pct']:.1f}% vs Baseline ({sav_res['baseline_kwh']:.1f} kWh)",
    )
    k2.metric(
        "Annual Energy Saved",
        f"{sav_res['annual_saved_kwh']:,.0f} kWh",
        f"{sav_res['annual_saved_kwh'] / 1000.0:.2f} MWh / yr",
    )
    k3.metric(
        f"Daily Cost Saved ({currency_label})",
        f"{sav_res['saved_cost']:.2f} {currency_label}",
        f"Annual: {sav_res['annual_saved_cost']:,.0f} {currency_label}",
    )
    k4.metric(
        "Annual CO₂ Abated",
        f"{sav_res['annual_saved_co2_tons']:.2f} Tons",
        f"Daily: {sav_res['saved_co2_kg']:.2f} kg CO₂",
    )
    k5.metric(
        "Hardware RU Type",
        sim_res["ru_type"],
        f"QoS Throttled Hrs: {sim_res['qos_throttled_hours']}",
    )

    st.divider()

    # -------------------------------------------------------------------------
    # INTERACTIVE PLOTLY VISUALS (24h Trajectory + 4-Mode Comparison)
    # -------------------------------------------------------------------------
    col_traj, col_modes = st.columns([1.35, 1.0])

    hours_arr = np.asarray(sim_res["hours"], dtype=int)
    hour_labels = [f"{h:02d}:00" for h in hours_arr]
    base_arr = np.asarray(sim_res["Baseline"], dtype=float)
    save_arr = np.asarray(sim_res["With-saving"], dtype=float)
    active_set = build_window_hours_set(start_hour, end_hour)

    with col_traj:
        st.subheader(f"1. 24-Hour Power Trajectory & Shaded Energy Savings — {selected_station}")
        fig_traj = go.Figure()

        # Baseline trace
        fig_traj.add_trace(
            go.Scatter(
                x=hour_labels,
                y=base_arr,
                mode="lines+markers",
                name="Baseline Power (No Saving)",
                line=dict(color="#1f77b4", width=2.4, dash="dash"),
                marker=dict(size=5),
            )
        )

        # With-saving trace with shaded fill up to Baseline
        fig_traj.add_trace(
            go.Scatter(
                x=hour_labels,
                y=save_arr,
                mode="lines+markers",
                name=f"With-Saving ({MODE_NAMES[selected_mode].split(':')[0]})",
                line=dict(color="#2ca02c", width=2.8),
                marker=dict(size=6),
                fill="tonexty",
                fillcolor="rgba(44, 160, 44, 0.22)",
            )
        )

        fig_traj.update_layout(
            title=f"Active Window: {start_hour:02d}:00 – {end_hour:02d}:00 | Saved: {sav_res['saved_kwh']:.2f} kWh/day",
            xaxis_title="Hour of Day (24h Horizon)",
            yaxis_title="Hourly Energy Consumption (kWh)",
            hovermode="x unified",
            height=440,
            margin=dict(l=20, r=20, t=45, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_traj, use_container_width=True)

    with col_modes:
        st.subheader("2. What-If Comparison Across Modes 0–3")
        mode_comp_rows = []
        for m_idx in [0, 1, 2, 3]:
            s_m = simulate(
                station=selected_station,
                mode=m_idx,
                start_hour=start_hour,
                end_hour=end_hour,
                context=ctx,
                enforce_qos_guard=enforce_qos,
            )
            c_m = calculate_savings(
                sim_result=s_m,
                tariff_per_kwh=tariff_input,
                co2_factor_kg_per_kwh=co2_input,
                currency=currency_label,
            )
            mode_comp_rows.append(
                {
                    "Mode": f"Mode {m_idx}",
                    "Policy Name": MODE_NAMES[m_idx],
                    "Daily Saved (kWh)": round(c_m["saved_kwh"], 2),
                    f"Annual Cost Saved ({currency_label})": round(c_m["annual_saved_cost"], 0),
                    "Annual CO₂ (Tons)": round(c_m["annual_saved_co2_tons"], 2),
                    "QoS Throttled Hrs": s_m["qos_throttled_hours"],
                }
            )
        modes_df = pd.DataFrame(mode_comp_rows)

        fig_bar = px.bar(
            modes_df,
            x="Mode",
            y="Daily Saved (kWh)",
            color="Mode",
            text="Daily Saved (kWh)",
            hover_data=["Policy Name", f"Annual Cost Saved ({currency_label})", "Annual CO₂ (Tons)", "QoS Throttled Hrs"],
            title=f"Daily Energy Saved by Mode ({start_hour:02d}:00–{end_hour:02d}:00)",
        )
        fig_bar.update_traces(texttemplate="%{text:.2f} kWh", textposition="outside")
        fig_bar.update_layout(height=440, margin=dict(l=20, r=20, t=45, b=20), showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)

    st.divider()

    # -------------------------------------------------------------------------
    # HOURLY SCHEDULE BREAKDOWN & CSV EXPORT
    # -------------------------------------------------------------------------
    hourly_saved_kwh = np.maximum(0.0, base_arr - save_arr)
    hourly_table = pd.DataFrame(
        {
            "Hour": hour_labels,
            "Sleep_Window_Active": ["YES" if int(h) in active_set else "NO" for h in hours_arr],
            "Baseline_kWh": np.round(base_arr, 4),
            "With_Saving_kWh": np.round(save_arr, 4),
            "Saved_kWh": np.round(hourly_saved_kwh, 4),
            f"Saved_Cost_{currency_label}": np.round(hourly_saved_kwh * tariff_input, 3),
            "Saved_CO2_kg": np.round(hourly_saved_kwh * co2_input, 3),
        }
    )

    c_hdr, c_btn = st.columns([4.0, 1.0])
    with c_hdr:
        st.subheader("3. Hourly Simulation Breakdown Table")
    with c_btn:
        st.download_button(
            label="⬇️ Download Simulation CSV",
            data=hourly_table.to_csv(index=False).encode("utf-8"),
            file_name=f"simulation_{selected_station}_mode{selected_mode}_{start_hour:02d}to{end_hour:02d}.csv",
            mime="text/csv",
        )
    st.dataframe(hourly_table, use_container_width=True, height=280)


if __name__ == "__main__":
    main()