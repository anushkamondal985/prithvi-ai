from pathlib import Path
import json
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Satellite Recon | Prithvi AI", layout="wide")

ROOT = Path(__file__).resolve().parents[1]
SAT_DIR = ROOT / "data" / "satellite"


def _find_file(filename: str) -> Path | None:
    direct = SAT_DIR / filename
    if direct.exists():
        return direct
    if SAT_DIR.exists():
        matches = list(SAT_DIR.rglob(filename))
        if matches:
            return matches[0]
    return None


def _resolve_image_path(rec: dict, meta_dir: Path) -> Path | None:
    raw = str(rec.get("image_file", "")).replace("\\", "/")
    fname = Path(raw).name if raw else f"{rec.get('sector_id', '')}_{rec.get('sector_name', '')}.png"
    candidates = [
        ROOT / raw if raw else None,
        meta_dir / fname,
        SAT_DIR / fname,
    ]
    for c in candidates:
        if c is not None and c.exists() and c.is_file():
            return c
    if SAT_DIR.exists() and fname:
        matches = list(SAT_DIR.rglob(fname))
        if matches:
            return matches[0]
    return None


def _render_image(path: Path, caption: str) -> None:
    try:
        st.image(str(path), caption=caption, width="stretch")
    except TypeError:
        try:
            st.image(str(path), caption=caption, use_container_width=True)
        except TypeError:
            st.image(str(path), caption=caption)


def _render_chart(fig: go.Figure) -> None:
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


st.title("Sentinel-2 Satellite Reconnaissance & Land-Cover Intel")
st.caption("Cloud-filtered Sentinel-2 L2A (~10 km x 10 km) optical tiles with CNN land-cover composition.")

try:
    meta_path = _find_file("satellite_metadata.json")
    if meta_path is None:
        existing = [str(p.relative_to(ROOT)) for p in SAT_DIR.rglob("*")] if SAT_DIR.exists() else []
        st.error(f"`satellite_metadata.json` was not found under `{SAT_DIR}`.")
        st.write("Files currently in `data/satellite/`:", existing if existing else "(folder missing or empty)")
        st.info(
            "Extract `satellite_chips.zip` into `data/satellite/` "
            "(or run `python src/data/fetch_satellite.py`), then commit and push to `main`."
        )
        st.stop()

    meta_dir = meta_path.parent
    with open(meta_path, "r", encoding="utf-8-sig") as f:
        records = json.load(f)

    if not records:
        st.warning(f"`{meta_path}` loaded cleanly but contains 0 scenes.")
        st.stop()

    pred_path = _find_file("cnn_predictions.json")
    preds_by_id = {}
    if pred_path is not None:
        with open(pred_path, "r", encoding="utf-8-sig") as f:
            raw_preds = json.load(f)
        if isinstance(raw_preds, list):
            for item in raw_preds:
                if isinstance(item, dict) and "sector_id" in item:
                    preds_by_id[item["sector_id"]] = item

    options = [f"{r['sector_id']} | {r['sector_name']}" for r in records]
    chosen = st.selectbox("Select Border Sector", options)
    rec = records[options.index(chosen)]
    pred = preds_by_id.get(rec["sector_id"])

    col_img, col_info = st.columns([1.05, 1.0])

    with col_img:
        img_path = _resolve_image_path(rec, meta_dir)
        if img_path is not None:
            _render_image(
                img_path,
                caption=(
                    f"{rec['sector_name']} ({rec['sector_id']}) | "
                    f"Acquired {rec.get('acquisition_date', 'unknown')} | "
                    f"Cloud: {rec.get('cloud_cover_pct', 0)}%"
                ),
            )
        else:
            st.error(f"Image missing for `{rec.get('sector_id')}` (expected `{rec.get('image_file')}`).")

    with col_info:
        st.subheader("Scene Metadata")
        m1, m2 = st.columns(2)
        m1.metric("State", str(rec.get("state", "N/A")))
        m2.metric("Border Zone", str(rec.get("border_zone", "N/A")))
        m3, m4 = st.columns(2)
        m3.metric("Coordinates", f"{float(rec.get('latitude', 0)):.3f}, {float(rec.get('longitude', 0)):.3f}")
        m4.metric("Cloud Cover", f"{float(rec.get('cloud_cover_pct', 0)):.2f}%")
        st.caption(f"Scene ID: `{rec.get('scene_id', 'N/A')}`")

        st.divider()
        st.subheader("CNN Land-Cover Composition")
        if pred:
            dominant = pred.get("dominant_class") or pred.get("top_class", "N/A")
            patch_count = pred.get("patch_count", "N/A")
            p1, p2 = st.columns(2)
            p1.metric("Dominant Class", str(dominant))
            p2.metric("Patches Analyzed", str(patch_count))

            comp = pred.get("land_cover_composition")
            if comp:
                comp_sorted = sorted(comp, key=lambda d: float(d.get("share_pct", 0)))
                fig = go.Figure(
                    go.Bar(
                        x=[float(d["share_pct"]) for d in comp_sorted],
                        y=[str(d["class"]) for d in comp_sorted],
                        orientation="h",
                        marker_color="#38bdf8",
                    )
                )
                fig.update_layout(
                    height=280,
                    margin=dict(l=10, r=10, t=10, b=10),
                    xaxis_title="Share of Patches (%)",
                    yaxis_title="EuroSAT Class",
                )
                _render_chart(fig)
            elif pred.get("top_k"):
                st.dataframe(pd.DataFrame(pred["top_k"]), hide_index=True)

            val_acc = pred.get("eurosat_val_accuracy")
            acc_text = f" | EuroSAT val acc: {float(val_acc) * 100:.1f}%" if val_acc is not None else ""
            st.caption(f"Model: `{pred.get('model', 'ResNet-18 (EuroSAT RGB)')}`{acc_text}")
        else:
            st.info(
                "No CNN predictions yet. Run the EuroSAT ResNet-18 cell in Colab and place "
                "`cnn_predictions.json` inside `data/satellite/`."
            )

    st.divider()
    st.subheader("All Border Sector Chips")
    grid_cols = st.columns(5)
    for i, r in enumerate(records):
        with grid_cols[i % 5]:
            img_p = _resolve_image_path(r, meta_dir)
            if img_p is not None:
                cap = f"{r['sector_id']} ({r.get('cloud_cover_pct', 0)}%)"
                if r["sector_id"] in preds_by_id:
                    dom = preds_by_id[r["sector_id"]].get("dominant_class") or preds_by_id[r["sector_id"]].get("top_class")
                    if dom:
                        cap += f" | {dom}"
                _render_image(img_p, caption=cap)
            else:
                st.caption(f"{r['sector_id']}: image missing")

except Exception as exc:
    st.error(f"Satellite Recon failed with {type(exc).__name__}: {exc}")
    st.caption(f"Project root: `{ROOT}` | SAT_DIR exists: `{SAT_DIR.exists()}`")