import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.ui_theme import apply_brand_theme

st.set_page_config(page_title="Overview & Interactive EDA", page_icon="📊", layout="wide")
apply_brand_theme("""**Overview & EDA Guide:**
- Filter stations by **RU Hardware Type** or **Duplex Mode** in the sidebar.
- Hover over any Plotly chart to inspect exact kWh values, quartiles, and diurnal peaks.""")


CLEAN_PARQUET = os.path.join("data", "processed", "clean.parquet")


@st.cache_data(show_spinner="Loading processed 5G dataset for interactive EDA...")
def load_eda_dataframe() -> dict:
    df = pd.read_parquet(CLEAN_PARQUET)
    time_col = next((c for c in ["timestamp", "time", "datetime"] if c in df.columns), df.columns[1])
    energy_col = next((c for c in df.columns if "energy" in c.lower()), "energy_kwh")
    load_col = next((c for c in df.columns if "load" in c.lower() or "prb" in c.lower()), None)

    df[time_col] = pd.to_datetime(df[time_col])
    df["hour"] = df[time_col].dt.hour
    df["day_of_week"] = df[time_col].dt.day_name()
    df["bs_id"] = df["bs_id"].astype(str)
    df["ru_type"] = df["ru_type"].astype(str)
    if "duplex_mode" in df.columns:
        df["duplex_mode"] = df["duplex_mode"].astype(str)

    return {
        "df": df,
        "time_col": time_col,
        "energy_col": energy_col,
        "load_col": load_col,
    }


def main():
    st.title("📊 Dataset Overview & Interactive Exploratory Data Analysis (EDA)")
    st.markdown(
        "Interactive Plotly exploration of 5G base station energy consumption, hardware architectures (`RU Type`), and diurnal traffic dynamics."
    )

    if not os.path.exists(CLEAN_PARQUET):
        st.error(f"Processed dataset not found at `{CLEAN_PARQUET}`.")
        return

    eda_ctx = load_eda_dataframe()
    df = eda_ctx["df"]
    time_col = eda_ctx["time_col"]
    energy_col = eda_ctx["energy_col"]
    load_col = eda_ctx["load_col"]

    # Sidebar Interactive Filters
    with st.sidebar:
        st.header("EDA Filters")
        all_ru = sorted(df["ru_type"].unique().tolist())
        selected_ru = st.multiselect("Filter by RU Hardware Type", options=all_ru, default=all_ru)

        if "duplex_mode" in df.columns:
            all_dup = sorted(df["duplex_mode"].unique().tolist())
            selected_dup = st.multiselect("Filter by Duplex Mode", options=all_dup, default=all_dup)
        else:
            selected_dup = None

    filtered_df = df[df["ru_type"].isin(selected_ru)]
    if selected_dup is not None and "duplex_mode" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["duplex_mode"].isin(selected_dup)]

    if filtered_df.empty:
        st.warning("No records match the selected filters. Please select at least one RU Type.")
        return

    # Top Dataset Overview KPI Cards
    t_min = filtered_df[time_col].min()
    t_max = filtered_df[time_col].max()
    duration_days = max(1, int((t_max - t_min).total_seconds() // 86400))

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Monitored Base Stations", f"{filtered_df['bs_id'].nunique()} BS")
    k2.metric("Total Hourly Records", f"{len(filtered_df):,}")
    k3.metric("Observation Span", f"{duration_days} Days", f"{t_min.strftime('%Y-%m-%d')} to {t_max.strftime('%Y-%m-%d')}")
    k4.metric("Mean Hourly Energy", f"{filtered_df[energy_col].mean():.2f} kWh", f"Max: {filtered_df[energy_col].max():.2f} kWh")

    st.divider()

    # Row 1: Hardware Distribution (Box/Violin) + Diurnal 24h Profile
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("1. Energy Distribution by Hardware RU Type")
        chart_style = st.radio("Distribution View", ["Box Plot", "Violin Plot"], horizontal=True, key="dist_radio")
        # Subsample up to 40,000 points for ultra-fast interactive browser rendering
        sample_dist = filtered_df.sample(n=min(40000, len(filtered_df)), random_state=42)
        color_arg = "duplex_mode" if "duplex_mode" in sample_dist.columns else "ru_type"

        if chart_style == "Box Plot":
            fig_dist = px.box(
                sample_dist,
                x="ru_type",
                y=energy_col,
                color=color_arg,
                points=False,
                labels={"ru_type": "Radio Unit (RU) Type", energy_col: "Hourly Energy (kWh)"},
                title="Hourly Energy Spread Across Radio Architectures",
            )
        else:
            fig_dist = px.violin(
                sample_dist,
                x="ru_type",
                y=energy_col,
                color=color_arg,
                box=True,
                points=False,
                labels={"ru_type": "Radio Unit (RU) Type", energy_col: "Hourly Energy (kWh)"},
                title="Density & Quartiles Across Radio Architectures",
            )
        fig_dist.update_layout(height=430, margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig_dist, use_container_width=True)

    with col2:
        st.subheader("2. 24-Hour Diurnal Energy Profile by RU Type")
        diurnal_df = (
            filtered_df.groupby(["ru_type", "hour"], as_index=False)[energy_col]
            .agg(mean_kwh="mean", std_kwh="std")
            .sort_values(["ru_type", "hour"])
        )
        fig_diurnal = px.line(
            diurnal_df,
            x="hour",
            y="mean_kwh",
            color="ru_type",
            markers=True,
            labels={"hour": "Hour of Day (00:00 – 23:00)", "mean_kwh": "Mean Energy (kWh)", "ru_type": "RU Type"},
            title="Diurnal Cycle: Peak Daytime vs. Off-Peak Sleep Trough (00:00–05:00)",
        )
        fig_diurnal.add_vrect(
            x0=0,
            x1=5,
            fillcolor="green",
            opacity=0.10,
            line_width=0,
            annotation_text="Sleep Window",
            annotation_position="top left",
        )
        fig_diurnal.update_xaxes(dtick=2)
        fig_diurnal.update_layout(height=465, margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig_diurnal, use_container_width=True)

    st.divider()

    # Row 2: Physical Load-to-Power Coupling + Feature Correlation Heatmap
    col3, col4 = st.columns(2)

    with col3:
        st.subheader("3. Physical Load vs. Energy Coupling")
        if load_col is not None:
            scatter_sample = filtered_df.sample(n=min(6000, len(filtered_df)), random_state=42)
            fig_scatter = px.scatter(
                scatter_sample,
                x=load_col,
                y=energy_col,
                color="ru_type",
                opacity=0.45,
                labels={load_col: f"Traffic Load ({load_col})", energy_col: "Energy Consumption (kWh)", "ru_type": "RU Type"},
                title="Static Idle Baseline + Dynamic Load-Proportional Power",
            )
            fig_scatter.update_layout(height=440, margin=dict(l=20, r=20, t=45, b=20))
            st.plotly_chart(fig_scatter, use_container_width=True)
        else:
            st.info("Traffic load column not explicitly present; showing station-level mean energy ranking.")
            st_rank = (
                filtered_df.groupby(["bs_id", "ru_type"], as_index=False)[energy_col]
                .mean()
                .sort_values(energy_col, ascending=False)
                .head(25)
            )
            fig_bar = px.bar(
                st_rank,
                x="bs_id",
                y=energy_col,
                color="ru_type",
                title="Top 25 Base Stations by Mean Hourly Energy (kWh)",
            )
            fig_bar.update_layout(height=440, margin=dict(l=20, r=20, t=45, b=20))
            st.plotly_chart(fig_bar, use_container_width=True)

    with col4:
        st.subheader("4. Operational & Physical Correlation Matrix")
        numeric_cols = [
            c
            for c in filtered_df.columns
            if pd.api.types.is_numeric_dtype(filtered_df[c]) and c not in {"hour"}
        ][:12]
        corr_mat = filtered_df[numeric_cols].corr().round(2)
        fig_corr = px.imshow(
            corr_mat,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="RdBu_r",
            zmin=-1.0,
            zmax=1.0,
            title="Pearson Correlation Heatmap Across Key Features",
        )
        fig_corr.update_layout(height=440, margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig_corr, use_container_width=True)

    # Interactive Station Time-Series Inspector
    st.divider()
    st.subheader("5. Interactive Single-Station Time-Series Inspector")
    bs_options = sorted(filtered_df["bs_id"].unique().tolist())
    sel_bs = st.selectbox("Inspect Full Time-Series for Base Station:", bs_options, index=0)
    bs_df = filtered_df[filtered_df["bs_id"] == sel_bs].sort_values(time_col)

    fig_ts = go.Figure()
    fig_ts.add_trace(
        go.Scatter(
            x=bs_df[time_col],
            y=bs_df[energy_col],
            mode="lines",
            name="Hourly Energy (kWh)",
            line=dict(color="#1f77b4", width=1.6),
        )
    )
    fig_ts.update_layout(
        title=f"Full Historical Energy Consumption Profile — {sel_bs} ({bs_df['ru_type'].iloc[0]})",
        xaxis_title="Timestamp",
        yaxis_title="Energy Consumption (kWh)",
        height=360,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    st.plotly_chart(fig_ts, use_container_width=True)


if __name__ == "__main__":
    main()