"""Export Landsat 8 TIRS samples at CERSAT in-situ points (Google Earth Engine).

For each CERSAT in-situ SST observation in the Bay of Bengal, this finds the
Landsat 8 overpass within ±5 hours, samples the Band 10 / Band 11 digital numbers
at that location, and writes a CSV the SVR pipeline can train on.

Prerequisites
-------------
    pip install earthengine-api
    earthengine authenticate
    # upload your in-situ table as an Earth Engine asset, or adapt the FeatureCollection below

Output columns: b10_dn, b11_dn, lat, lon, date, insitu_sst
(`sstml/data.py` converts the DNs to brightness temperature in °C.)
"""
from __future__ import annotations

import os

import ee

# Bay of Bengal, SW Indian coastline: 12–22°N, 82–95°E.
ROI = [82.0, 12.0, 95.0, 22.0]
START, END = "2013-01-01", "2015-12-31"

# In-situ points live in an EE asset: each feature has {lat, lon, date, insitu_sst}.
INSITU_ASSET = "users/your_username/cersat_bob_insitu"


def main() -> None:
    ee.Initialize(project=os.environ.get("EARTHENGINE_PROJECT", "your-ee-project"))
    roi = ee.Geometry.Rectangle(ROI)
    insitu = ee.FeatureCollection(INSITU_ASSET)

    # Landsat 8 Collection-1 Tier-1 (raw DN) — thermal bands B10, B11.
    l8 = (
        ee.ImageCollection("LANDSAT/LC08/C01/T1")
        .filterBounds(roi)
        .filterDate(START, END)
        .select(["B10", "B11"])
    )

    def sample_point(feat):
        """Match a Landsat overpass within ±5 h of the in-situ observation."""
        t = ee.Date(feat.get("date"))
        img = (
            l8.filterDate(t.advance(-5, "hour"), t.advance(5, "hour"))
            .filterBounds(feat.geometry())
            .first()
        )
        img = ee.Image(ee.Algorithms.If(img, img, ee.Image.constant([0, 0]).rename(["B10", "B11"])))
        vals = img.reduceRegion(ee.Reducer.first(), feat.geometry(), 30)
        return feat.set({
            "b10_dn": vals.get("B10"),
            "b11_dn": vals.get("B11"),
            "lat": feat.geometry().coordinates().get(1),
            "lon": feat.geometry().coordinates().get(0),
        })

    sampled = insitu.map(sample_point).filter(ee.Filter.gt("b10_dn", 0))

    ee.batch.Export.table.toDrive(
        collection=sampled,
        description="landsat_insitu",
        fileFormat="CSV",
        selectors=["b10_dn", "b11_dn", "lat", "lon", "date", "insitu_sst"],
    ).start()
    print("Export started — watch https://code.earthengine.google.com/tasks")
    print("GEE caps table size; split the in-situ asset into ≤1000-point chunks if needed.")


if __name__ == "__main__":
    main()
