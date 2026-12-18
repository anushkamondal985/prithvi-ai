from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Sector & Terrain Analytics | Prithvi AI", layout="wide")

DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "processed"
    / "border_sectors_prototype_2023_2024.csv"
)


@st.cache_data
def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["date"], errors="raise")
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year.astype(str)
    for col in ["heavy_precip_alert", "subzero_frost_alert", "high_wind_alert", "elevation_m"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df


st.title("Terrain, Seasonal & Temporal Hazard Analytics")

try:
    if not DATA_PATH.exists():
        st.error(f"Dataset missing at `{DATA_PATH}`")
        st.stop()

    df = load_data(str(DATA_PATH))
    required = {
        "sector_name",
        "elevation_m",
        "date",
        "subzero_frost_alert",
        "heavy_precip_alert",
        "high_wind_alert",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        st.error(f"CSV is missing required columns: {missing}")
        st.stop()

    zones = sorted(df["border_zone"].dropna().unique().tolist()) if "border_zone" in df.columns else []
    if zones:
        selected_zones = st.multiselect("Filter Border Zones", zones, default=zones)
        if selected_zones:
            df = df[df["border_zone"].isin(selected_zones)].copy()

    if df.empty:
        st.warning("No rows match the selected filters.")
        st.stop()

    st.caption(
        f"Showing {len(df):,} daily records across {df['sector_name'].nunique()} border sectors "
        f"({df['date'].min().date()} to {df['date'].max().date()})."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Records Analyzed", f"{len(df):,}")
    k2.metric("Subzero Frost Days", int(df["subzero_frost_alert"].sum()))
    k3.metric("Heavy Precip Days", int(df["heavy_precip_alert"].sum()))
    k4.metric("High Wind Days", int(df["high_wind_alert"].sum()))

    col1, col2 = st.columns(2)

    sec_agg = (
        df.groupby(["sector_name", "elevation_m"], as_index=False)
        .agg(
            Frost=("subzero_frost_alert", "sum"),
            Precip=("heavy_precip_alert", "sum"),
            Wind=("high_wind_alert", "sum"),
        )
        .sort_values("elevation_m", ascending=False)
    )
    sectors = sec_agg["sector_name"].astype(str).tolist()

    with col1:
        st.subheader("Alerts by Sector (Ordered by Elevation)")
        fig_sec = go.Figure(
            data=[
                go.Bar(name="Frost", x=sectors, y=sec_agg["Frost"].tolist(), marker_color="#38bdf8"),
                go.Bar(name="Precip", x=sectors, y=sec_agg["Precip"].tolist(), marker_color="#f59e0b"),
                go.Bar(name="Wind", x=sectors, y=sec_agg["Wind"].tolist(), marker_color="#ef4444"),
            ]
        )
        fig_sec.update_layout(
            barmode="stack",
            height=420,
            margin=dict(l=10, r=10, t=20, b=10),
            xaxis_title="Sector (Highest to Lowest Elevation)",
            yaxis_title="Alert Days",
            legend_title="Hazard",
        )
        st.plotly_chart(fig_sec, width="stretch")

    with col2:
        st.subheader("Monthly Hazard Alert Rate (%)")
        monthly = (
            df.groupby("month", as_index=False)[
                ["subzero_frost_alert", "heavy_precip_alert", "high_wind_alert"]
            ]
            .mean()
            .sort_values("month")
        )
        months = monthly["month"].astype(int).tolist()
        fig_month = go.Figure(
            data=[
                go.Scatter(
                    name="Frost",
                    x=months,
                    y=(monthly["subzero_frost_alert"] * 100).round(2).tolist(),
                    mode="lines+markers",
                    line=dict(color="#38bdf8"),
                ),
                go.Scatter(
                    name="Precip",
                    x=months,
                    y=(monthly["heavy_precip_alert"] * 100).round(2).tolist(),
                    mode="lines+markers",
                    line=dict(color="#f59e0b"),
                ),
                go.Scatter(
                    name="Wind",
                    x=months,
                    y=(monthly["high_wind_alert"] * 100).round(2).tolist(),
                    mode="lines+markers",
                    line=dict(color="#ef4444"),
                ),
            ]
        )
        fig_month.update_layout(
            height=420,
            margin=dict(l=10, r=10, t=20, b=10),
            xaxis=dict(title="Month (1-12)", dtick=1),
            yaxis_title="Positive Rate (%)",
            legend_title="Hazard",
        )
        st.plotly_chart(fig_month, width="stretch")

    st.subheader("Train (2023) vs. Test (2024) Alert Distribution")
    yearly = df.groupby(["year", "sector_name"], as_index=False)[
        ["subzero_frost_alert", "heavy_precip_alert", "high_wind_alert"]
    ].sum()
    yearly["total_alerts"] = (
        yearly["subzero_frost_alert"]
        + yearly["heavy_precip_alert"]
        + yearly["high_wind_alert"]
    )
    pivot_yr = (
        yearly.pivot(index="sector_name", columns="year", values="total_alerts")
        .reindex(sectors)
        .fillna(0)
    )
    fig_yr = go.Figure()
    for yr, color in [("2023", "#60a5fa"), ("2024", "#f97316")]:
        if yr in pivot_yr.columns:
            fig_yr.add_trace(
                go.Bar(
                    name=yr,
                    x=sectors,
                    y=pivot_yr[yr].tolist(),
                    marker_color=color,
                )
            )
    fig_yr.update_layout(
        barmode="group",
        height=420,
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis_title="Border Sector",
        yaxis_title="Total Alerts",
        legend_title="Year",
    )
    st.plotly_chart(fig_yr, width="stretch")

    with st.expander("View Aggregated Sector Table"):
        st.dataframe(sec_agg, width="stretch", hide_index=True)

except Exception as exc:
    st.error(f"Sector Analytics failed with {type(exc).__name__}: {exc}")
    st.caption(f"Resolved CSV path: `{DATA_PATH}` (exists={DATA_PATH.exists()})")