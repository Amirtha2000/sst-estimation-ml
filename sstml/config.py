"""Configuration for SST estimation from Landsat 8 with SVR."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ASSETS_DIR = ROOT / "assets"
MODEL_DIR = ROOT / "models"

# Region of interest (Bay of Bengal, off the Tamil Nadu / Chennai coast).
ROI = {"lon_min": 79.5, "lon_max": 86.0, "lat_min": 8.0, "lat_max": 16.0}

# Predictors derived from Landsat 8 Collection-2 L2 + geometry.
# ST_B10  : surface temperature band (Kelvin, scaled) — the key signal
# SR_B4/5 : red / NIR for water masking + turbidity proxy (NDWI/NDTI)
# lat/lon : spatial position; doy: seasonal cycle
FEATURES = ["st_b10", "sr_b4", "sr_b5", "ndwi", "lat", "lon", "doy_sin", "doy_cos"]
TARGET = "noaa_sst"  # NOAA OISST, the ground-truth label (°C)


@dataclass
class SVRConfig:
    kernel: str = "rbf"
    # Grid searched by train.py; these are sensible defaults.
    C: float = 10.0
    gamma: str | float = "scale"
    epsilon: float = 0.2
    test_size: float = 0.2
    cv_folds: int = 5
    seed: int = 42
    features: list[str] = field(default_factory=lambda: list(FEATURES))
    target: str = TARGET
