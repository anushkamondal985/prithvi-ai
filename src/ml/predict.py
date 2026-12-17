import json
import os
import joblib
import numpy as np
import pandas as pd

EXPECTED_36_COLS = [
    "sector_id",
    "sector_name",
    "state",
    "border_zone",
    "terrain_type",
    "latitude",
    "longitude",
    "elevation_m",
    "slope_deg",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "rain_sum",
    "snowfall_sum",
    "wind_speed_10m_max",
    "precip_7d_mm",
    "snow_7d_cm",
    "year",
    "month",
    "day_of_year",
    "doy_sin",
    "doy_cos",
    "month_sin",
    "month_cos",
    "temp_range_c",
    "temp_mean_c",
    "rain_fraction",
    "snow_fraction",
    "temperature_2m_max_lag1",
    "temperature_2m_max_diff1",
    "temperature_2m_min_lag1",
    "temperature_2m_min_diff1",
    "precipitation_sum_lag1",
    "precipitation_sum_diff1",
    "wind_speed_10m_max_lag1",
    "wind_speed_10m_max_diff1",
]

MODEL_PATHS = {
    "heavy_precip": ("heavy_precip_alert", "models/precip_pipeline.joblib"),
    "subzero_frost": ("subzero_frost_alert", "models/frost_pipeline.joblib"),
    "high_wind": ("high_wind_alert", "models/wind_pipeline.joblib"),
}
REPORT_PATH = "models/metrics_report.json"

_CACHE = {}


def _load_artifacts():
    if "loaded" in _CACHE:
        return _CACHE["models"], _CACHE["report"]

    all_present = all(os.path.exists(path) for _, path in MODEL_PATHS.values())
    if not all_present:
        return None, None

    models = {key: joblib.load(path) for key, (_, path) in MODEL_PATHS.items()}
    report = None
    if os.path.exists(REPORT_PATH):
        with open(REPORT_PATH, "r", encoding="utf-8") as f:
            report = json.load(f)

    _CACHE["models"] = models
    _CACHE["report"] = report
    _CACHE["loaded"] = True
    return models, report


def build_model_input(
    sector_meta: dict,
    sim_date: pd.Timestamp,
    current_weather: dict,
    prev_weather: dict,
) -> pd.DataFrame:
    """Reconstructs the exact 36-column feature schema engineered in data_ml_preprocessing.ipynb."""
    row = {**sector_meta, **current_weather}

    row["year"] = int(sim_date.year)
    row["month"] = int(sim_date.month)
    row["day_of_year"] = int(sim_date.dayofyear)
    row["doy_sin"] = float(np.sin(2 * np.pi * row["day_of_year"] / 365.25))
    row["doy_cos"] = float(np.cos(2 * np.pi * row["day_of_year"] / 365.25))
    row["month_sin"] = float(np.sin(2 * np.pi * row["month"] / 12.0))
    row["month_cos"] = float(np.cos(2 * np.pi * row["month"] / 12.0))

    row["temp_range_c"] = float(row["temperature_2m_max"] - row["temperature_2m_min"])
    row["temp_mean_c"] = float(0.5 * (row["temperature_2m_max"] + row["temperature_2m_min"]))

    precip = float(row["precipitation_sum"])
    row["rain_fraction"] = (
        float(np.clip(row["rain_sum"] / max(precip, 1e-6), 0.0, 1.0)) if precip > 0 else 0.0
    )
    row["snow_fraction"] = (
        float(np.clip(row["snowfall_sum"] / max(precip, 1e-6), 0.0, 1.0)) if precip > 0 else 0.0
    )

    for col in [
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum",
        "wind_speed_10m_max",
    ]:
        prev_val = float(prev_weather.get(col, row[col]))
        row[f"{col}_lag1"] = prev_val
        row[f"{col}_diff1"] = float(row[col] - prev_val)

    return pd.DataFrame([row])[EXPECTED_36_COLS]


def predict_sector_hazards(input_df: pd.DataFrame) -> dict:
    """Uses cached sklearn Pipelines + OOF-tuned thresholds if present, else calibrated baselines."""
    models, report = _load_artifacts()

    if models is not None:
        output = {"source": "Trained ML Pipeline (OOF-Tuned Thresholds)"}
        for key, (target_name, _) in MODEL_PATHS.items():
            prob = float(models[key].predict_proba(input_df)[0][1])
            threshold = 0.5
            model_name = "SklearnPipeline"
            if report and target_name in report.get("same_day", {}):
                meta = report["same_day"][target_name]
                threshold = float(meta.get("best_threshold", 0.5))
                model_name = str(meta.get("best_model", model_name))

            output[key] = {
                "alert": int(prob >= threshold),
                "probability": round(prob, 3),
                "threshold": round(threshold, 3),
                "model": model_name,
            }
        return output

    r = input_df.iloc[0]
    p_precip = float(
        np.clip((r["precip_7d_mm"] / 160.0) * 0.7 + (r["precipitation_sum"] / 70.0) * 0.3, 0.01, 0.99)
    )
    p_frost = (
        0.94
        if r["temperature_2m_min"] < 0
        else float(np.clip((5.0 - r["temperature_2m_min"]) / 15.0, 0.02, 0.45))
    )
    p_wind = float(np.clip(r["wind_speed_10m_max"] / 52.0, 0.01, 0.99))

    return {
        "source": "Baseline Heuristic Engine (Awaiting ML Weights)",
        "heavy_precip": {"alert": int(p_precip >= 0.5), "probability": round(p_precip, 3), "threshold": 0.5, "model": "Heuristic"},
        "subzero_frost": {"alert": int(p_frost >= 0.5), "probability": round(p_frost, 3), "threshold": 0.5, "model": "Heuristic"},
        "high_wind": {"alert": int(p_wind >= 0.5), "probability": round(p_wind, 3), "threshold": 0.5, "model": "Heuristic"},
    }