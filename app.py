import streamlit as st
import pandas as pd
import plotly.express as px
from streamlit_folium import st_folium
from src.gis.spatial import build_sector_geodf, create_border_map

st.set_page_config(
    page_title="Prithvi AI | Border Hazard Intelligence",
    layout="wide",
)


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv("data/processed/border_sectors_prototype_2023_2024.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df


df = load_data()
gdf = build_sector_geodf(df)

st.title("Prithvi AI: Strategic Border & Terrain Hazard Intelligence")
st.caption("Geospatial & Predictive Monitoring Across 10 Indian Border Sectors (2023-2024)")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Monitored Border Sectors", len(gdf))
k2.metric("Subzero Frost Alert Days", int(df["subzero_frost_alert"].sum()))
k3.metric("Heavy Precip Alert Days", int(df["heavy_precip_alert"].sum()))
k4.metric("High Wind Alert Days", int(df["high_wind_alert"].sum()))

st.divider()

selected_sector = st.selectbox(
    "Focus Border Sector",
    gdf.sort_values("total_alerts", ascending=False)["sector_name"].tolist(),
)
sector_meta = gdf[gdf["sector_name"] == selected_sector].iloc[0]

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("State", sector_meta["state"])
m2.metric("Border Zone", sector_meta["border_zone"])
m3.metric("Elevation", f"{sector_meta['elevation_m']:.0f} m")
m4.metric("Terrain Slope", f"{sector_meta['slope_deg']:.1f} deg")
m5.metric("Terrain Hazard Index", f"{sector_meta['terrain_hazard_index']:.2f} / 1.00")

col_map, col_chart = st.columns([1.05, 1.0])

with col_map:
    st.subheader("Interactive Border Sector Map")
    border_map = create_border_map(gdf, selected_sector=selected_sector)
    st_folium(border_map, width=680, height=450)

with col_chart:
    st.subheader(f"Weather & Snowpack Telemetry: {selected_sector}")
    sector_df = df[df["sector_name"] == selected_sector].sort_values("date")
    fig = px.line(
        sector_df,
        x="date",
        y=["temperature_2m_min", "precip_7d_mm", "snow_7d_cm"],
        labels={"value": "Value", "date": "Date", "variable": "Metric"},
    )
    fig.update_layout(height=450, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("All Monitored Sectors Summary")
display_cols = [
    "sector_id",
    "sector_name",
    "state",
    "border_zone",
    "terrain_type",
    "elevation_m",
    "slope_deg",
    "terrain_hazard_index",
    "frost_alerts",
    "precip_alerts",
    "wind_alerts",
    "total_alerts",
]
st.dataframe(
    gdf[display_cols].sort_values("total_alerts", ascending=False),
    use_container_width=True,
    hide_index=True,
)