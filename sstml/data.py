"""Load the GEE-exported, NOAA-matched sample table and engineer features.

The expected input is a CSV exported by `gee/export_landsat_sst.py`, with one row
per Landsat pixel co-located with a NOAA OISST value:

    st_b10, sr_b4, sr_b5, lat, lon, date, noaa_sst
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Landsat 8 Collection-2 Level-2 scaling (USGS).
# Surface temperature: DN * 0.00341802 + 149.0  -> Kelvin
ST_SCALE, ST_OFFSET = 0.00341802, 149.0
SR_SCALE, SR_OFFSET = 0.0000275, -0.2


def _to_celsius_kelvin(dn: pd.Series) -> pd.Series:
    return dn * ST_SCALE + ST_OFFSET - 273.15  # -> °C


def _scale_reflectance(dn: pd.Series) -> pd.Series:
    return dn * SR_SCALE + SR_OFFSET


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw exported columns into the model feature matrix."""
    out = df.copy()
    # Convert Landsat thermal DN to a real temperature predictor.
    out["st_b10"] = _to_celsius_kelvin(out["st_b10"])
    out["sr_b4"] = _scale_reflectance(out["sr_b4"])
    out["sr_b5"] = _scale_reflectance(out["sr_b5"])
    # NDWI (green/NIR) approximated here with red/NIR as a water/turbidity proxy.
    out["ndwi"] = (out["sr_b4"] - out["sr_b5"]) / (out["sr_b4"] + out["sr_b5"] + 1e-6)
    # Seasonal encoding of day-of-year.
    doy = pd.to_datetime(out["date"]).dt.dayofyear
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return out


def load(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return engineer(df).dropna()
