"""Configuration — cloud-free SST from Landsat 8 TIRS via SVR (IIT Bombay).

Reproduces the methodology of:
  "Estimation of Cloud-Free Sea Surface Temperature from Landsat 8 Data using
   Machine Learning Algorithms" — Amirtha Varshini R.L., guided by
   Dr. Raaj Ramsankaran (IIT Bombay), following Sunder et al. (2020).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ASSETS_DIR = ROOT / "assets"
MODEL_DIR = ROOT / "models"

# Study area: Bay of Bengal, south-western Indian coastline.
ROI = {"lat_min": 12.0, "lat_max": 22.0, "lon_min": 82.0, "lon_max": 95.0}

# Predictors (Sunder et al. 2020): brightness temperature at the two Landsat 8
# thermal bands, plus geometry and season.
#   bt_b10 : brightness temperature, Band 10 (10.6–11.19 µm)  [°C]
#   bt_b11 : brightness temperature, Band 11 (11.50–12.51 µm) [°C]
#   lat, lon, julian_day
FEATURES = ["bt_b10", "bt_b11", "lat", "lon", "julian_day"]
TARGET = "insitu_sst"  # CERSAT in-situ SST (°C) — the training label

# Landsat 8 TIRS Collection-1 conversion constants (USGS metadata).
# DN -> spectral radiance:  L = ML * DN + AL
# radiance -> brightness temperature (K):  T = K2 / ln(K1 / L + 1)
TIRS = {
    "b10": {"ML": 3.3420e-4, "AL": 0.1, "K1": 774.8853, "K2": 1321.0789},
    "b11": {"ML": 3.3420e-4, "AL": 0.1, "K1": 480.8883, "K2": 1201.1442},
}

# Reported results (this study vs Sunder et al. 2020 MODIS), w.r.t. in-situ, 2015.
RESULTS = {
    "landsat8_svr": {"r2": 0.7421, "rmse": 1.0907, "mae": 0.6989, "res_m": 30},
    "modis_svr": {"r2": 0.9676, "rmse": 0.4575, "mae": 0.2580, "res_m": 1000},
}


@dataclass
class SVRConfig:
    # SMOreg/PUK in the original Weka study; RBF is the closest scikit-learn kernel.
    kernel: str = "rbf"
    C: float = 10.0
    gamma: str | float = "scale"
    epsilon: float = 0.2
    cv_folds: int = 10
    seed: int = 42
    features: list[str] = field(default_factory=lambda: list(FEATURES))
    target: str = TARGET
