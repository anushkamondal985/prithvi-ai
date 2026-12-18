from pathlib import Path
import json
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Satellite Recon | Prithvi AI", layout="wide")

ROOT = Path(__file__).resolve().parents[1]
META_PATH = ROOT / "data" / "satellite" / "satellite_metadata.json"
PRED_PATH = ROOT / "data" / "satellite" / "cnn_predictions.json"

st.title("Sentinel-2 Satellite Reconnaissance & Land-Cover Intel")
st.caption("Cloud-filtered Sentinel-2 L2A (~10 km x 10 km) optical tiles with CNN land-cover composition.")

if not META_PATH.exists():
    st.warning(
        f"Metadata file missing at `{META_PATH}`. "
        "Extract `satellite_chips.zip` into `data/satellite/` and commit it."
    )
    st.stop()

with open(META_PATH, "r", encoding="utf-8") as f:
    records = json.load(f)

preds_by_id = {}
if PRED_PATH.exists():
    with open(PRED_PATH, "r", encoding="utf-8") as f:
        for item in json.load(f):
            preds_by_id[item["sector_id"]] = item

if not records:
    st.warning("No satellite scenes found in satellite_metadata.json.")
    st.stop()

options = [f"{r['sector_id']} | {r['sector_name']}" for r in records]
chosen = st.selectbox("Select Border Sector", options)
rec = records[options.index(chosen)]
pred = preds_by_id.get(rec["sector_id"])

col_img, col_info = st.columns([1.05, 1.0])

with col_img:
    img_path = ROOT / rec["image_file"]
    if img_path.exists():
        st.image(
            str(img_path),
            caption=(
                f"{rec['sector_name']} ({rec['sector_id']}) | "
                f"Acquired {rec['acquisition_date']} | Cloud: {rec['cloud_cover_pct']}%"
            ),
            width="stretch",
        )
    else:
        st.error(f"Image missing at `{img_path}`")

with col_info:
    st.subheader("Scene Metadata")
    m1, m2 = st.columns(2)
    m1.metric("State", rec["state"])
    m2.metric("Border Zone", rec["border_zone"])
    m3, m4 = st.columns(2)
    m3.metric("Coordinates", f"{rec['latitude']:.3f}, {rec['longitude']:.3f}")
    m4.metric("Cloud Cover", f"{rec['cloud_cover_pct']:.2f}%")
    st.caption(f"Scene ID: `{rec['scene_id']}`")

    st.divider()
    st.subheader("CNN Land-Cover Composition")
    if pred:
        p1, p2 = st.columns(2)
        p1.metric("Dominant Class", pred["dominant_class"])
        p2.metric("Patches Analyzed", pred["patch_count"])
        comp_df = pd.DataFrame(pred["land_cover_composition"])
        fig = px.bar(
            comp_df,
            x="share_pct",
            y="class",
            orientation="h",
            labels={"share_pct": "Share of Patches (%)", "class": "EuroSAT Class"},
        )
        fig.update_layout(
            height=280,
            margin=dict(l=10, r=10, t=10, b=10),
            yaxis={"categoryorder": "total ascending"},
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(
            f"Model: `{pred['model']}` | EuroSAT val acc: {pred['eurosat_val_accuracy']*100:.1f}% "
            "(European-trained RGB weights; verify arid/glacial sectors qualitatively.)"
        )
    else:
        st.info(
            "No CNN predictions yet. Place `cnn_predictions.json` inside `data/satellite/` "
            "after running the EuroSAT ResNet-18 cell in Colab."
        )

st.divider()
st.subheader("All 10 Border Sector Chips")
grid_cols = st.columns(5)
for i, r in enumerate(records):
    with grid_cols[i % 5]:
        img_p = ROOT / r["image_file"]
        if img_p.exists():
            cap = f"{r['sector_id']} ({r['cloud_cover_pct']}%)"
            if r["sector_id"] in preds_by_id:
                cap += f" | {preds_by_id[r['sector_id']]['dominant_class']}"
            st.image(str(img_p), caption=cap, width="stretch")