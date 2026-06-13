"""Export co-located Landsat 8 + NOAA OISST samples from Google Earth Engine.

This builds the training table for the SVR model: for the Bay of Bengal ROI it
samples Landsat 8 Collection-2 L2 thermal/optical bands over water and pairs each
sample with the NOAA OISST ground-truth sea-surface temperature for the same day.

Prerequisites
-------------
    pip install earthengine-api
    earthengine authenticate        # one-time Google login
    # then set your Cloud project below or via EARTHENGINE_PROJECT

Run
---
    python gee/export_landsat_sst.py
The CSV lands in your Google Drive as `landsat_noaa_samples.csv`; download it to
`data/` and train with `python -m sstml.train --csv data/landsat_noaa_samples.csv`.
"""
from __future__ import annotations

import os

import ee

# Bay of Bengal, off the Tamil Nadu coast.
ROI_COORDS = [79.5, 8.0, 86.0, 16.0]
START, END = "2020-01-01", "2023-12-31"
N_SAMPLES = 5000


def mask_l8_clouds(img: "ee.Image") -> "ee.Image":
    """Mask clouds/shadows using the QA_PIXEL bitmask (C2 L2)."""
    qa = img.select("QA_PIXEL")
    cloud = qa.bitwiseAnd(1 << 3).neq(0)
    shadow = qa.bitwiseAnd(1 << 4).neq(0)
    return img.updateMask(cloud.Or(shadow).Not())


def main() -> None:
    project = os.environ.get("EARTHENGINE_PROJECT", "your-ee-project")
    ee.Initialize(project=project)

    roi = ee.Geometry.Rectangle(ROI_COORDS)

    # Water mask from JRC Global Surface Water (occurrence > 50%).
    water = (
        ee.Image("JRC/GSW1_4/GlobalSurfaceWater")
        .select("occurrence")
        .gt(50)
        .selfMask()
    )

    # NOAA OISST (daily, 0.25°) — the ground-truth label, in °C.
    def noaa_sst_for(date):
        return (
            ee.ImageCollection("NOAA/CDR/OISST/V2_1")
            .filterDate(date, ee.Date(date).advance(1, "day"))
            .first()
            .select("sst")
            .multiply(0.01)  # scale to °C
            .rename("noaa_sst")
        )

    # Landsat 8 C2 L2 over water, cloud-masked.
    l8 = (
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
        .filterBounds(roi)
        .filterDate(START, END)
        .filter(ee.Filter.lt("CLOUD_COVER", 20))
        .map(mask_l8_clouds)
        .select(["ST_B10", "SR_B4", "SR_B5"], ["st_b10", "sr_b4", "sr_b5"])
    )

    def add_samples(img):
        date = ee.Date(img.get("system:time_start")).format("YYYY-MM-dd")
        stacked = (
            img.updateMask(water)
            .addBands(noaa_sst_for(date))
            .addBands(ee.Image.pixelLonLat().rename(["lon", "lat"]))
            .set("date", date)
        )
        pts = stacked.sample(
            region=roi, scale=1000, numPixels=80, geometries=False, dropNulls=True
        )
        return pts.map(lambda f: f.set("date", date))

    samples = l8.map(add_samples).flatten().limit(N_SAMPLES)

    task = ee.batch.Export.table.toDrive(
        collection=samples,
        description="landsat_noaa_samples",
        fileFormat="CSV",
        selectors=["st_b10", "sr_b4", "sr_b5", "lat", "lon", "date", "noaa_sst"],
    )
    task.start()
    print("Export started. Watch progress at https://code.earthengine.google.com/tasks")


if __name__ == "__main__":
    main()
