"""Load the GEE export and build the SVR feature table.

Expected raw CSV (one row per in-situ point matched to a Landsat 8 overpass,
exported by `gee/export_landsat_sst.py`):

    b10_dn, b11_dn, lat, lon, date, insitu_sst

`b10_dn` / `b11_dn` are Level-1 digital numbers; this module converts them to
brightness temperature in °C (radiance -> Kelvin -> Celsius) exactly as done in
the original study, and derives the Julian day.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import TIRS


def dn_to_brightness_c(dn: pd.Series | np.ndarray, band: str) -> np.ndarray:
    """Landsat 8 TIRS DN -> at-sensor brightness temperature in °C."""
    k = TIRS[band]
    radiance = k["ML"] * np.asarray(dn, dtype=float) + k["AL"]
    bt_kelvin = k["K2"] / np.log(k["K1"] / radiance + 1.0)
    return bt_kelvin - 273.15


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["bt_b10"] = dn_to_brightness_c(out["b10_dn"], "b10")
    out["bt_b11"] = dn_to_brightness_c(out["b11_dn"], "b11")
    out["julian_day"] = pd.to_datetime(out["date"]).dt.dayofyear
    return out


def load(csv_path: Path) -> pd.DataFrame:
    """Load a raw GEE export and return the engineered feature table."""
    return engineer(pd.read_csv(csv_path)).dropna()


def split_by_year(df: pd.DataFrame):
    """Original protocol: train on 2013–2014, test on 2015."""
    year = pd.to_datetime(df["date"]).dt.year
    return df[year <= 2014].copy(), df[year == 2015].copy()
