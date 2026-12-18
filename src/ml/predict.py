import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except ImportError:
    HAS_XGB = False

DATA_PATH = "data/processed/border_sectors_prototype_2023_2024.csv"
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
CAT_COLS = ["sector_id", "sector_name", "state", "border_zone", "terrain_type"]

MODEL_PATHS = {
    "heavy_precip": ("heavy_precip_alert", "models/precip_pipeline.joblib"),
    "subzero_frost": ("subzero_frost_alert", "models/frost_pipeline.joblib"),
    "high_wind": ("high_wind_alert", "models/wind_pipeline.joblib"),
}
REPORT_PATH = "models/metrics_report.json"

_CACHE = {}


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], format="%Y-%m-%d", errors="raise")
    out = out.sort_values(["sector_id", "date"]).reset_index(drop=True)

    out["year"] = out["date"].dt.year
    out["month"] = out["date"].dt.month
    out["day_of_year"] = out["date"].dt.dayofyear
    out["doy_sin"] = np.sin(2 * np.pi * out["day_of_year"] / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * out["day_of_year"] / 365.25)
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12.0)

    out["temp_range_c"] = out["temperature_2m_max"] - out["temperature_2m_min"]
    out["temp_mean_c"] = 0.5 * (out["temperature_2m_max"] + out["temperature_2m_min"])
    denom = out["precipitation_sum"].clip(lower=1e-6)
    out["rain_fraction"] = np.where(
        out["precipitation_sum"] > 0, (out["rain_sum"] / denom).clip(0.0, 1.0), 0.0
    )
    out["snow_fraction"] = np.where(
        out["precipitation_sum"] > 0, (out["snowfall_sum"] / denom).clip(0.0, 1.0), 0.0
    )

    for col in [
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum",
        "wind_speed_10m_max",
    ]:
        grp = out.groupby("sector_id")[col]
        prev_val = grp.shift(1).bfill()
        out[f"{col}_lag1"] = prev_val
        out[f"{col}_diff1"] = out[col] - prev_val

    return out


def _make_estimator(model_name: str, scale_pos_weight: float):
    if model_name == "LogisticRegression":
        return (
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
            "LogisticRegression",
        )
    if model_name == "XGBoost" and HAS_XGB:
        return (
            XGBClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=42,
            ),
            "XGBoost",
        )
    return (
        RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42),
        "RandomForest",
    )


def _rebuild_models_in_memory(report: dict | None):
    if not os.path.exists(DATA_PATH):
        return None, {}

    raw_df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    df = _engineer_features(raw_df)
    num_cols = [c for c in EXPECTED_36_COLS if c not in CAT_COLS]
    tr_df = df[df["split"] == "train"]

    models = {}
    used_names = {}
    for key, (target, _) in MODEL_PATHS.items():
        y_tr = tr_df[target].to_numpy()
        spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
        desired = "RandomForest"
        if report and target in report.get("same_day", {}):
            desired = str(report["same_day"][target].get("best_model", desired))

        clf, actual_name = _make_estimator(desired, spw)
        prep = ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]),
                    num_cols,
                ),
                (
                    "cat",
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(sparse_output=False, handle_unknown="ignore")),
                    ]),
                    CAT_COLS,
                ),
            ],
            remainder="drop",
        )
        pipe = Pipeline([("prep", prep), ("clf", clf)])
        pipe.fit(tr_df[EXPECTED_36_COLS], y_tr)
        models[key] = pipe
        used_names[key] = actual_name

    return models, used_names


def _load_artifacts():
    if "loaded" in _CACHE:
        return _CACHE["models"], _CACHE["report"], _CACHE["source"], _CACHE["names"]

    report = None
    if os.path.exists(REPORT_PATH):
        with open(REPORT_PATH, "r", encoding="utf-8") as f:
            report = json.load(f)

    models = None
    source = "Trained ML Pipeline (OOF-Tuned Thresholds)"
    used_names = {}

    if all(os.path.exists(path) for _, path in MODEL_PATHS.values()):
        try:
            models = {key: joblib.load(path) for key, (_, path) in MODEL_PATHS.items()}
            for key, (target, _) in MODEL_PATHS.items():
                if report and target in report.get("same_day", {}):
                    used_names[key] = str(
                        report["same_day"][target].get("best_model", "SklearnPipeline")
                    )
                else:
                    used_names[key] = "SklearnPipeline"
        except Exception as exc:
            print(
                f"[predict.py] joblib.load failed ({type(exc).__name__}: {exc}); "
                "rebuilding in memory."
            )
            models, used_names = _rebuild_models_in_memory(report)
            source = "Trained ML Pipeline (Rebuilt for Cloud Runtime)"
    else:
        models, used_names = _rebuild_models_in_memory(report)
        source = "Trained ML Pipeline (Fitted In-Memory)"

    if models is not None:
        _CACHE["models"] = models
        _CACHE["report"] = report
        _CACHE["source"] = source
        _CACHE["names"] = used_names
        _CACHE["loaded"] = True

    return models, report, source, used_names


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

def _threshold_for_model(report: dict | None, target_name: str, model_name: str) -> float:
    if not report or target_name not in report.get("same_day", {}):
        return 0.5
    meta = report["same_day"][target_name]
    for cand in meta.get("candidates", []):
        if cand.get("model") == model_name:
            return float(cand.get("threshold", 0.5))
    if meta.get("best_model") == model_name:
        return float(meta.get("best_threshold", 0.5))
    return 0.5
def predict_sector_hazards(input_df: pd.DataFrame) -> dict:
    """Uses cached sklearn Pipelines + OOF-tuned thresholds, rebuilding in memory on pickle mismatch."""
    models, report, source, used_names = _load_artifacts()

    if models is not None:
        output = {"source": source}
        for key, (target_name, _) in MODEL_PATHS.items():
            prob = float(models[key].predict_proba(input_df)[0][1])
            threshold = 0.5
            if report and target_name in report.get("same_day", {}):
                actual_model = used_names.get(key, "SklearnPipeline")
                threshold = _threshold_for_model(report, target_name, actual_model)
                output[key] = {
    "alert": int(prob >= threshold),
    "probability": round(prob, 3),
    "threshold": round(threshold, 3),
    "model": actual_model,
}

            output[key] = {
                "alert": int(prob >= threshold),
                "probability": round(prob, 3),
                "threshold": round(threshold, 3),
                "model": used_names.get(key, "SklearnPipeline"),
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