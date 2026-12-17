import streamlit as st
import pandas as pd
from src.ml.predict import build_model_input, predict_sector_hazards

st.set_page_config(page_title="Tactical Hazard Simulator | Prithvi AI", layout="wide")


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv("data/processed/border_sectors_prototype_2023_2024.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["sector_id", "date"]).reset_index(drop=True)


df = load_data()

st.title("Tactical Hazard Risk Simulator")
st.write(
    "Select a border sector and date, then adjust key weather variables. "
    "The backend automatically injects static terrain attributes, cyclical calendar encodings, "
    "and 1-day lag deltas to assemble all 36 model features."
)

c_sec, c_date = st.columns(2)
sector_names = df["sector_name"].unique().tolist()
selected_sector = c_sec.selectbox("Target Border Sector", sector_names)

sector_df = df[df["sector_name"] == selected_sector].sort_values("date").reset_index(drop=True)
available_dates = sector_df["date"].dt.date.tolist()
default_idx = len(available_dates) - 180
selected_date = c_date.selectbox("Reference Date", available_dates, index=default_idx)

idx = sector_df.index[sector_df["date"].dt.date == selected_date][0]
base_row = sector_df.iloc[idx]
prev_row = sector_df.iloc[max(0, idx - 1)]

st.divider()
st.subheader("Adjust Scenario Weather Inputs")

s1, s2, s3 = st.columns(3)
temp_min = s1.slider(
    "Min Temperature (C)",
    -30.0,
    40.0,
    float(round(base_row["temperature_2m_min"], 1)),
)
temp_max = s1.slider(
    "Max Temperature (C)",
    -20.0,
    55.0,
    float(round(max(base_row["temperature_2m_max"], temp_min + 1.0), 1)),
)

precip_sum = s2.slider(
    "Daily Precipitation (mm)",
    0.0,
    150.0,
    float(round(base_row["precipitation_sum"], 1)),
)
precip_7d = s2.slider(
    "7-Day Rolling Precipitation (mm)",
    0.0,
    350.0,
    float(round(base_row["precip_7d_mm"], 1)),
)

wind_max = s3.slider(
    "Max Wind Speed at 10m (km/h)",
    5.0,
    80.0,
    float(round(base_row["wind_speed_10m_max"], 1)),
)
snow_7d = s3.slider(
    "7-Day Rolling Snowpack (cm)",
    0.0,
    70.0,
    float(round(base_row["snow_7d_cm"], 1)),
)

sector_meta = {
    "sector_id": base_row["sector_id"],
    "sector_name": base_row["sector_name"],
    "state": base_row["state"],
    "border_zone": base_row["border_zone"],
    "terrain_type": base_row["terrain_type"],
    "latitude": float(base_row["latitude"]),
    "longitude": float(base_row["longitude"]),
    "elevation_m": float(base_row["elevation_m"]),
    "slope_deg": float(base_row["slope_deg"]),
}

current_weather = {
    "temperature_2m_max": temp_max,
    "temperature_2m_min": temp_min,
    "precipitation_sum": precip_sum,
    "rain_sum": precip_sum if temp_min > 0 else 0.0,
    "snowfall_sum": round(precip_sum * 0.7, 2) if temp_min <= 0 else 0.0,
    "wind_speed_10m_max": wind_max,
    "precip_7d_mm": precip_7d,
    "snow_7d_cm": snow_7d,
}

prev_weather = {
    "temperature_2m_max": float(prev_row["temperature_2m_max"]),
    "temperature_2m_min": float(prev_row["temperature_2m_min"]),
    "precipitation_sum": float(prev_row["precipitation_sum"]),
    "wind_speed_10m_max": float(prev_row["wind_speed_10m_max"]),
}

input_df = build_model_input(
    sector_meta=sector_meta,
    sim_date=pd.Timestamp(selected_date),
    current_weather=current_weather,
    prev_weather=prev_weather,
)
prediction = predict_sector_hazards(input_df)

st.divider()
st.info(f"Active Inference Engine: **{prediction['source']}**")

r1, r2, r3 = st.columns(3)
for col, key, label in [
    (r1, "heavy_precip", "Heavy Precipitation Risk"),
    (r2, "subzero_frost", "Subzero Frost Risk"),
    (r3, "high_wind", "High Wind Risk"),
]:
    prob_pct = prediction[key]["probability"] * 100
    is_alert = prediction[key]["alert"] == 1
    col.metric(
        label=label,
        value=f"{prob_pct:.1f}%",
        delta="ALERT TRIGGERED" if is_alert else "Normal Conditions",
        delta_color="inverse" if is_alert else "normal",
    )

with st.expander("Inspect Assembled 36-Feature Vector Sent to Model"):
    st.dataframe(input_df, use_container_width=True, hide_index=True)