import json
import os
import numpy as np
import pandas as pd
import planetary_computer
import pystac_client
import rasterio
from PIL import Image
from pystac.extensions.eo import EOExtension as eo
from rasterio import features, warp, windows

CSV_PATH = "data/processed/border_sectors_prototype_2023_2024.csv"
OUT_DIR = "data/satellite"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
sectors = (
    df[["sector_id", "sector_name", "state", "border_zone", "latitude", "longitude"]]
    .drop_duplicates(subset=["sector_id"])
    .sort_values("sector_id")
    .reset_index(drop=True)
)

catalog = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1",
    modifier=planetary_computer.sign_inplace,
)

DELTA_DEG = 0.05
metadata = []

for _, row in sectors.iterrows():
    sid = row["sector_id"]
    sname = row["sector_name"]
    lat, lon = float(row["latitude"]), float(row["longitude"])
    aoi = {
        "type": "Polygon",
        "coordinates": [[
            [lon - DELTA_DEG, lat - DELTA_DEG],
            [lon + DELTA_DEG, lat - DELTA_DEG],
            [lon + DELTA_DEG, lat + DELTA_DEG],
            [lon - DELTA_DEG, lat + DELTA_DEG],
            [lon - DELTA_DEG, lat - DELTA_DEG],
        ]],
    }
    search = catalog.search(
        collections=["sentinel-2-l2a"],
        intersects=aoi,
        datetime="2024-09-01/2024-12-31",
        query={"eo:cloud_cover": {"lt": 20}},
    )
    items = list(search.item_collection())
    if not items:
        search = catalog.search(
            collections=["sentinel-2-l2a"],
            intersects=aoi,
            datetime="2024-01-01/2024-12-31",
            query={"eo:cloud_cover": {"lt": 35}},
        )
        items = list(search.item_collection())
    if not items:
        print(f"[SKIP] {sid} ({sname})")
        continue

    best = min(items, key=lambda it: eo.ext(it).cloud_cover)
    cloud_pct = round(float(eo.ext(best).cloud_cover), 2)
    acq_date = best.datetime.strftime("%Y-%m-%d") if best.datetime else "unknown"

    with rasterio.open(best.assets["visual"].href) as ds:
        aoi_bounds = features.bounds(aoi)
        warped_bounds = warp.transform_bounds("epsg:4326", ds.crs, *aoi_bounds)
        window = windows.from_bounds(transform=ds.transform, *warped_bounds)
        band_data = ds.read(window=window)

    img = Image.fromarray(np.transpose(band_data, (1, 2, 0)))
    img.thumbnail((512, 512))
    out_file = f"{sid}_{sname}.png"
    img.save(os.path.join(OUT_DIR, out_file), optimize=True)

    metadata.append({
        "sector_id": sid,
        "sector_name": sname,
        "state": row["state"],
        "border_zone": row["border_zone"],
        "latitude": lat,
        "longitude": lon,
        "scene_id": best.id,
        "acquisition_date": acq_date,
        "cloud_cover_pct": cloud_pct,
        "image_file": f"data/satellite/{out_file}",
    })
    print(f"[OK] {sid} ({sname}) | {acq_date} | Cloud: {cloud_pct}%")

with open(os.path.join(OUT_DIR, "satellite_metadata.json"), "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)
print(f"Done: {len(metadata)}/10 chips saved to {OUT_DIR}/")