# 🌊 Cloud-Free Sea Surface Temperature from Landsat 8 (SVR)

**Estimating high-resolution, cloud-free Sea Surface Temperature over the Bay of
Bengal from Landsat 8 thermal imagery using Support Vector Regression.**

Satellite SST products like MODIS are accurate but coarse (~1 km), and every
infrared sensor loses huge swaths of data to cloud — a chronic problem in the
tropical **Bay of Bengal**. This project (my research internship at **IIT Bombay**,
under **Dr. Raaj Ramsankaran**, following Sunder et al., 2020) shows that an SVR
trained on Landsat 8 **brightness temperatures** can reconstruct **cloud-free SST
at 30 m** — fine enough for coastal and fisheries applications.

<p align="center">
  <img src="assets/cloud_free_reconstruction.png" width="92%"
       alt="Cloudy Landsat thermal reconstructed into cloud-free SST">
</p>

---

## The idea

Infrared SST retrieval fails wherever there's cloud. Instead of mapping a single
clean scene, we learn the **relationship** between brightness temperature and
in-situ SST, so the model can predict SST *even under cloud gaps*.

Following Sunder et al. (2020), the predictors are:

| Feature | Meaning |
|---------|---------|
| `bt_b10` | brightness temperature, Band 10 (10.6–11.19 µm) |
| `bt_b11` | brightness temperature, Band 11 (11.50–12.51 µm) |
| `lat`, `lon` | location (data-driven SST depends on geometry) |
| `julian_day` | day-of-year, to capture the seasonal cycle |

**Target:** CERSAT in-situ SST (°C).

## Pipeline

<p align="center"><img src="assets/pipeline.png" width="96%" alt="Pipeline"></p>

Landsat 8 TIRS digital numbers → spectral radiance (`L = ML·DN + AL`) → brightness
temperature (`T = K₂ / ln(K₁/L + 1)`, then K→°C), all extracted over the Bay of
Bengal in **Google Earth Engine** and matched to **CERSAT** in-situ observations
within ±5 h of overpass. An **SVR** (Weka SMOreg with a Pearson VII / PUK kernel
in the original study; RBF here in scikit-learn) is trained on 2013–2014 and
tested on 2015.

## Study area & data

<p align="center"><img src="assets/study_area.png" width="62%" alt="Study area"></p>

- **Region:** Bay of Bengal, 12–22°N, 82–95°E (south-western Indian coastline).
- **Period:** 2013–2015 — train on 2013–14 (1174 in-situ points), test on 2015 (582).
- **Satellite:** Landsat 8 TIRS, 30 m, 16-day revisit, via Google Earth Engine.
- **In-situ:** CERSAT (French ERS Processing & Archiving Facility), Coriolis data centre.

## Results

The SVR reproduces in-situ SST well, and — crucially — fills cloud gaps to give a
continuous field.

<p align="center">
  <img src="assets/svr_scatter.png" width="78%" alt="Predicted vs in-situ"><br>
  <img src="assets/landsat_vs_modis.png" width="60%" alt="Landsat vs MODIS">
</p>

| Metric (vs in-situ, 2015) | **Landsat 8 SVR · 30 m** | MODIS SVR · 1 km (Sunder 2020) |
|---|---|---|
| R² | **0.742** | 0.968 |
| RMSE (°C) | **1.091** | 0.458 |
| MAE (°C) | **0.699** | 0.258 |

MODIS scores higher (it was trained on 8 years vs our 2), but the Landsat 8 SVR
delivers SST at **30 m — ~33× finer than MODIS** — and stays cloud-free, which is
what coastal applications actually need.

> **Note on the figures.** So the repo runs without a Google Earth Engine login,
> `scripts/make_figures.py` synthesises a physically-motivated Bay-of-Bengal SST
> field, derives Landsat-style brightness temperatures, masks tropical cloud, and
> trains a real scikit-learn SVR to reconstruct the cloud-free field — the same
> task and feature set as the study. The comparison table uses the reported
> results. Swap in your GEE + CERSAT export and the `sstml/` pipeline runs on real data.

## Repository layout

```
sst-estimation-ml/
├── gee/export_landsat_sst.py   # sample Landsat 8 B10/B11 at in-situ points → CSV
├── sstml/
│   ├── config.py               # ROI, features, TIRS constants, reported results
│   ├── data.py                 # DN → radiance → brightness temp (°C), Julian day
│   ├── model.py                # StandardScaler + SVR pipeline
│   ├── train.py                # train 2013–14 / test 2015, metrics, save model
│   └── evaluate.py             # R²/RMSE/MAE vs in-situ; SVR vs raw brightness temp
├── scripts/make_figures.py     # reproduce all figures
├── assets/                     # result images
└── data/                       # (git-ignored) GEE + CERSAT export
```

## Quickstart

```bash
pip install -r requirements.txt
python scripts/make_figures.py            # reproduce the figures (no GEE needed)

# real data
earthengine authenticate
python gee/export_landsat_sst.py          # → landsat_insitu.csv
python -m sstml.train    --csv data/landsat_insitu.csv
python -m sstml.evaluate --csv data/landsat_insitu.csv --model models/svr.joblib
```

## Credits & references

Research internship, **Indian Institute of Technology Bombay** — guide
**Dr. Raaj Ramsankaran**, mentor **Swathy Sunder**.

- Sunder, S., et al. (2020). *Machine-learning estimation of cloud-free SST from MODIS.*
- Landsat 8 TIRS — USGS/NASA. SST in-situ — CERSAT (Autret & Piollé, 2011).

## Tech stack

`Python` · `Google Earth Engine` · `scikit-learn (SVR)` · `pandas` · `NumPy` · `SciPy` · `Matplotlib`
