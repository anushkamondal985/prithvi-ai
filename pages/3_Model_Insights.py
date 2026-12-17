import json
import os
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Model Insights & Audit | Prithvi AI", layout="wide")

REPORT_PATH = "models/metrics_report.json"

st.title("Model Evaluation, Threshold Tuning & Forecast Audit")

if not os.path.exists(REPORT_PATH):
    st.warning("models/metrics_report.json not found. Run `python src/ml/train.py` first.")
    st.stop()

with open(REPORT_PATH, "r", encoding="utf-8") as f:
    report = json.load(f)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Train Rows (2023)", report["train_rows"])
c2.metric("Test Rows (2024)", report["test_rows"])
c3.metric("Engineered Features", report["feature_count"])
c4.metric("XGBoost Evaluated", "Yes" if report.get("xgboost_included") else "Fallback (RF + LR)")

st.caption(f"Data origin: `{report['data_origin']}`")
st.divider()

target_labels = {
    "heavy_precip_alert": "Heavy Precipitation Alert",
    "subzero_frost_alert": "Subzero Frost Alert",
    "high_wind_alert": "High Wind Alert",
}

selected_target = st.selectbox(
    "Select Hazard Target to Inspect",
    list(target_labels.keys()),
    format_func=lambda k: target_labels[k],
)
target_data = report["same_day"][selected_target]
cand_df = pd.DataFrame(target_data["candidates"])

m1, m2, m3, m4 = st.columns(4)
m1.metric("Selected Winner", target_data["best_model"])
m2.metric("OOF-Tuned Threshold", f"{target_data['best_threshold']:.3f}")
m3.metric("Train Positives", target_data["train_positives"])
m4.metric("Test Positives", target_data["test_positives"])

col_table, col_cm = st.columns([1.25, 0.9])

with col_table:
    st.subheader("Candidate Model Comparison (2024 Test Split)")
    show_cols = ["model", "threshold", "precision", "recall", "f1_default_05", "f1", "pr_auc", "roc_auc"]
    st.dataframe(cand_df[show_cols], use_container_width=True, hide_index=True)

    fig_cmp = px.bar(
        cand_df,
        x="model",
        y=["f1_default_05", "f1", "pr_auc", "roc_auc"],
        barmode="group",
        labels={"value": "Score", "model": "Model", "variable": "Metric"},
        title="Default 0.50 F1 vs. OOF-Tuned F1, PR-AUC & ROC-AUC",
    )
    fig_cmp.update_layout(yaxis_range=[0, 1.05], height=330)
    st.plotly_chart(fig_cmp, use_container_width=True)

with col_cm:
    st.subheader(f"Confusion Matrix: {target_data['best_model']}")
    winner_row = cand_df[cand_df["model"] == target_data["best_model"]].iloc[0]
    cm = winner_row["confusion_matrix"]
    cm_fig = px.imshow(
        cm,
        text_auto=True,
        x=["Predicted 0", "Predicted 1"],
        y=["Actual 0", "Actual 1"],
        color_continuous_scale="Blues",
        labels={"color": "Count"},
    )
    cm_fig.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(cm_fig, use_container_width=True)

st.divider()
st.subheader("Scientific Audit: Same-Day Classification vs. Next-Day (t+1) Forecasting")
st.info(
    "In this prototype dataset, same-day alerts align sharply with daily weather thresholds. "
    "The audit below shifts each label forward by 1 day within each sector to test genuine "
    "next-day forecasting skill using today's weather features."
)

audit_rows = []
for key, vals in report["next_day_audit"].items():
    same_best = report["same_day"][key]
    same_pr = [c["pr_auc"] for c in same_best["candidates"] if c["model"] == same_best["best_model"]][0]
    audit_rows.append({
        "Hazard": target_labels[key],
        "Same-Day PR-AUC": same_pr,
        "Next-Day (t+1) PR-AUC": vals["pr_auc"],
        "Next-Day (t+1) ROC-AUC": vals["roc_auc"],
        "Test Positives (t+1)": vals["test_positives"],
    })
st.dataframe(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)