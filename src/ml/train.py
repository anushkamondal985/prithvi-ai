import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except ImportError:
    HAS_XGB = False

DATA_PATH = "data/processed/border_sectors_prototype_2023_2024.csv"
MODELS_DIR = "models"
TARGET_FILES = {
    "heavy_precip_alert": "precip_pipeline.joblib",
    "subzero_frost_alert": "frost_pipeline.joblib",
    "high_wind_alert": "wind_pipeline.joblib",
}
TARGET_COLS = list(TARGET_FILES.keys())
CAT_COLS = ["sector_id", "sector_name", "state", "border_zone", "terrain_type"]
META_COLS = ["date", "split", "data_origin"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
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


def make_preprocessor(num_cols: list) -> ColumnTransformer:
    return ColumnTransformer(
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


def tune_threshold_oof(pipe: Pipeline, X_tr: pd.DataFrame, y_tr: np.ndarray) -> float:
    n_splits = max(2, min(5, int(y_tr.sum())))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_probs = cross_val_predict(pipe, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    prec, rec, thr = precision_recall_curve(y_tr, oof_probs)
    f1s = (2 * prec[:-1] * rec[:-1]) / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    best_i = int(np.argmax(f1s))
    return float(np.clip(thr[best_i], 0.05, 0.95))


def get_candidates(scale_pos_weight: float) -> dict:
    cands = {
        "LogisticRegression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
        ),
    }
    if HAS_XGB:
        cands["XGBoost"] = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )
    return cands


def main() -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)
    raw_df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    df = engineer_features(raw_df)

    feature_cols = [c for c in df.columns if c not in set(TARGET_COLS + META_COLS)]
    num_cols = [c for c in feature_cols if c not in CAT_COLS]
    tr_df = df[df["split"] == "train"]
    te_df = df[df["split"] == "test"]

    report = {
        "data_origin": str(raw_df["data_origin"].iloc[0]),
        "train_rows": int(len(tr_df)),
        "test_rows": int(len(te_df)),
        "feature_count": int(len(feature_cols)),
        "xgboost_included": bool(HAS_XGB),
        "same_day": {},
        "next_day_audit": {},
    }

    for target in TARGET_COLS:
        y_tr = tr_df[target].to_numpy()
        y_te = te_df[target].to_numpy()
        spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))

        candidates = get_candidates(spw)
        results = []
        best_item = None
        best_pipe = None

        for name, clf in candidates.items():
            pipe = Pipeline([("prep", make_preprocessor(num_cols)), ("clf", clf)])
            thr = tune_threshold_oof(pipe, tr_df[feature_cols], y_tr)
            pipe.fit(tr_df[feature_cols], y_tr)

            probs = pipe.predict_proba(te_df[feature_cols])[:, 1]
            preds = (probs >= thr).astype(int)
            cm = confusion_matrix(y_te, preds, labels=[0, 1]).tolist()

            metrics = {
                "model": name,
                "threshold": round(thr, 3),
                "precision": round(float(precision_score(y_te, preds, zero_division=0)), 4),
                "recall": round(float(recall_score(y_te, preds, zero_division=0)), 4),
                "f1": round(float(f1_score(y_te, preds, zero_division=0)), 4),
                "f1_default_05": round(
                    float(f1_score(y_te, (probs >= 0.5).astype(int), zero_division=0)), 4
                ),
                "pr_auc": round(float(average_precision_score(y_te, probs)), 4),
                "roc_auc": round(float(roc_auc_score(y_te, probs)), 4),
                "confusion_matrix": cm,
            }
            results.append(metrics)

            if best_item is None or (metrics["pr_auc"], metrics["f1"]) > (
                best_item["pr_auc"],
                best_item["f1"],
            ):
                best_item = metrics
                best_pipe = pipe

        out_path = os.path.join(MODELS_DIR, TARGET_FILES[target])
        joblib.dump(best_pipe, out_path, compress=3)
        print(
            f"Saved {out_path} | Winner: {best_item['model']} "
            f"| thr={best_item['threshold']} | F1={best_item['f1']} | PR-AUC={best_item['pr_auc']}"
        )

        report["same_day"][target] = {
            "artifact": TARGET_FILES[target],
            "train_positives": int(y_tr.sum()),
            "test_positives": int(y_te.sum()),
            "best_model": best_item["model"],
            "best_threshold": best_item["threshold"],
            "candidates": results,
        }

    # Honest Next-Day (t+1) forecast audit (no threshold leakage)
    df_next = df.copy()
    for t in TARGET_COLS:
        df_next[f"{t}_next"] = df_next.groupby("sector_id")[t].shift(-1)
    df_next = df_next.dropna(subset=[f"{t}_next" for t in TARGET_COLS]).reset_index(drop=True)
    tr_n = df_next[df_next["split"] == "train"]
    te_n = df_next[df_next["split"] == "test"]

    for t in TARGET_COLS:
        y_tr_n = tr_n[f"{t}_next"].astype(int).to_numpy()
        y_te_n = te_n[f"{t}_next"].astype(int).to_numpy()
        audit_pipe = Pipeline([
            ("prep", make_preprocessor(num_cols)),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
                ),
            ),
        ])
        audit_pipe.fit(tr_n[feature_cols], y_tr_n)
        probs_n = audit_pipe.predict_proba(te_n[feature_cols])[:, 1]
        report["next_day_audit"][t] = {
            "model": "RandomForest",
            "train_positives": int(y_tr_n.sum()),
            "test_positives": int(y_te_n.sum()),
            "pr_auc": round(float(average_precision_score(y_te_n, probs_n)), 4),
            "roc_auc": round(float(roc_auc_score(y_te_n, probs_n)), 4),
        }

    report_path = os.path.join(MODELS_DIR, "metrics_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved {report_path}")


if __name__ == "__main__":
    main()