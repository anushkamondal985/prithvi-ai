import geopandas as gpd
import folium
import pandas as pd

ZONE_COLORS = {
    "LoC_North": "#ef4444",
    "LoC_PirPanjal": "#ef4444",
    "LAC_Western": "#f97316",
    "LAC_Central": "#f97316",
    "LAC_Sikkim": "#f97316",
    "LAC_Eastern": "#f97316",
    "IB_West": "#10b981",
    "IB_Thar": "#eab308",
    "IB_Rann": "#06b6d4",
    "IB_East": "#3b82f6",
}


def build_sector_geodf(df: pd.DataFrame) -> gpd.GeoDataFrame:
    agg = (
        df.groupby(
            [
                "sector_id",
                "sector_name",
                "state",
                "border_zone",
                "terrain_type",
                "latitude",
                "longitude",
                "elevation_m",
                "slope_deg",
            ],
            as_index=False,
        )
        .agg(
            precip_alerts=("heavy_precip_alert", "sum"),
            frost_alerts=("subzero_frost_alert", "sum"),
            wind_alerts=("high_wind_alert", "sum"),
            avg_temp_min=("temperature_2m_min", "mean"),
            max_precip_7d=("precip_7d_mm", "max"),
            max_wind=("wind_speed_10m_max", "max"),
        )
    )
    agg["total_alerts"] = agg["precip_alerts"] + agg["frost_alerts"] + agg["wind_alerts"]
    agg["terrain_hazard_index"] = (
        (agg["elevation_m"] / agg["elevation_m"].max()) * 0.5
        + (agg["slope_deg"] / agg["slope_deg"].max()) * 0.5
    ).round(2)

    return gpd.GeoDataFrame(
        agg,
        geometry=gpd.points_from_xy(agg["longitude"], agg["latitude"]),
        crs="EPSG:4326",
    )


def create_border_map(gdf: gpd.GeoDataFrame, selected_sector: str = None) -> folium.Map:
    m = folium.Map(location=[28.8, 80.5], zoom_start=4.5, tiles="OpenStreetMap")


    dark_css = """
<style>
.leaflet-tile-pane {
    filter: brightness(0.6) invert(1) contrast(2.5) hue-rotate(200deg) saturate(0.3) brightness(0.7);
}
</style>
"""
    m.get_root().header.add_child(folium.Element(dark_css))
    
    

    for _, row in gdf.iterrows():
        is_selected = row["sector_name"] == selected_sector
        ring_color = "#ffffff" if is_selected else ZONE_COLORS.get(row["border_zone"], "#38bdf8")
        radius = 14 if is_selected else max(7, min(18, 6 + (row["total_alerts"] / 45)))

        popup_html = f"""
        <div style="font-family: sans-serif; width: 235px; color: #111;">
            <h4 style="margin: 0 0 6px 0;">{row['sector_name']} ({row['sector_id']})</h4>
            <b>State:</b> {row['state']}<br>
            <b>Zone:</b> {row['border_zone']}<br>
            <b>Terrain:</b> {row['terrain_type']}<br>
            <b>Elevation:</b> {row['elevation_m']} m | <b>Slope:</b> {row['slope_deg']} deg<br>
            <b>Terrain Hazard Index:</b> {row['terrain_hazard_index']}<br>
            <hr style="margin: 6px 0;">
            <b>2023-24 Alerts:</b> Frost: {row['frost_alerts']} | Precip: {row['precip_alerts']} | Wind: {row['wind_alerts']}
        </div>
        """
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=radius,
            color=ring_color,
            weight=3 if is_selected else 1.5,
            fill=True,
            fill_color=ZONE_COLORS.get(row["border_zone"], "#38bdf8"),
            fill_opacity=0.9,
            popup=folium.Popup(popup_html, max_width=260),
            tooltip=f"{row['sector_name']} | Elev: {row['elevation_m']}m | Alerts: {row['total_alerts']}",
        ).add_to(m)

    return m