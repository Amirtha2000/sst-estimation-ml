# 🌊 Estimating Sea Surface Temperature from Landsat 8 with SVR

**Turning Landsat 8 thermal imagery into calibrated, high-resolution Sea Surface
Temperature (SST) — using Support Vector Regression, with NOAA OISST as ground truth.**

Satellite SST products like **NOAA OISST** are accurate but *coarse* (~25 km).
**Landsat 8** sees the ocean at **30–100 m**, but its raw thermal band carries a
bias (skin-vs-bulk temperature, atmospheric and turbidity effects) that makes it
unreliable as an absolute temperature. This project bridges the two: an **SVR
model learns to calibrate the fine-resolution Landsat thermal signal to the NOAA
ground truth**, yielding high-resolution SST over the **Bay of Bengal**.

<p align="center">
  <img src="assets/sst_map.png" width="60%" alt="Predicted SST field over the Bay of Bengal">
</p>

---

## Pipeline

```
Google Earth Engine                     scikit-learn
┌────────────────────────────┐         ┌─────────────────────────────┐
│ Landsat 8 C2 L2 (ST_B10,    │         │ StandardScaler → SVR (RBF)  │
│   SR_B4, SR_B5) over water  │  CSV    │ GridSearchCV (C, γ, ε)      │
│ + NOAA OISST (label)        │ ──────▶ │ → calibrated SST            │
│ sampled & co-located        │         │ validated vs NOAA           │
└────────────────────────────┘         └─────────────────────────────┘
   gee/export_landsat_sst.py               sstml/train.py · evaluate.py
```

**Features:** Landsat thermal `ST_B10`, red/NIR reflectance, an NDWI turbidity
proxy, latitude, longitude, and a sine/cosine encoding of day-of-year.
**Target:** NOAA OISST (°C).

## Results

On held-out samples the SVR reaches **R² ≈ 0.92** and **RMSE ≈ 0.34 °C**, and —
crucially — it **removes the raw Landsat thermal bias**, roughly halving the error
versus using `ST_B10` directly.

<p align="center">
  <img src="assets/pred_vs_observed.png" width="46%" alt="Predicted vs observed">
  <img src="assets/raw_vs_svr.png" width="46%" alt="Raw vs SVR RMSE"><br>
  <img src="assets/residuals.png" width="92%" alt="Residual diagnostics">
</p>

> **Note on the figures.** So the repo runs without a Google Earth Engine login,
> these plots come from `scripts/make_figures.py`, which trains a real
> scikit-learn SVR on a synthesised but physically-motivated co-located
> Landsat/NOAA sample (NOAA as label, a biased Landsat thermal observation as
> input). Swap in your GEE export and the same `sstml` pipeline runs on real data.

## Repository layout

```
sst-estimation-ml/
├── gee/
│   └── export_landsat_sst.py   # Earth Engine: sample Landsat + NOAA → CSV
├── sstml/
│   ├── config.py               # ROI, features, SVR hyperparameters
│   ├── data.py                 # load export, Landsat scaling, feature engineering
│   ├── model.py                # StandardScaler + SVR pipeline, param grid
│   ├── train.py                # GridSearchCV training, saves model + metrics
│   └── evaluate.py             # RMSE / MAE / R², SVR-vs-raw comparison
├── scripts/make_figures.py     # reproduce the README figures
├── assets/                     # result images
└── data/                       # (git-ignored) GEE-exported CSV
```

## Quickstart

```bash
pip install -r requirements.txt

# reproduce the result figures (no GEE needed)
python scripts/make_figures.py

# --- real data ---
# 1. export co-located samples from Earth Engine (needs a Google login)
earthengine authenticate
python gee/export_landsat_sst.py        # writes landsat_noaa_samples.csv to Drive
# 2. download it to data/, then train + evaluate
python -m sstml.train    --csv data/landsat_noaa_samples.csv
python -m sstml.evaluate --csv data/landsat_noaa_samples.csv --model models/svr.joblib
```

## Data sources

- **Landsat 8 Collection 2 Level 2** — USGS / NASA (surface temperature & reflectance).
- **NOAA OISST v2.1** — NOAA Optimum Interpolation SST, the ground-truth label.
- **JRC Global Surface Water** — water mask. All accessed via Google Earth Engine.

## Tech stack

`Python` · `Google Earth Engine` · `scikit-learn (SVR)` · `pandas` · `NumPy` · `Matplotlib`

---

*Part of my geospatial / applied-ML portfolio — a Python + Earth Engine take on
"Estimation of SST using Machine Learning models".*
