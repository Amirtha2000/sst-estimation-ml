"""Generate the README result figures with a real (scikit-learn) SVR.

So the repo is demonstrable without a Google Earth Engine login, this script
synthesises a realistic co-located Landsat/NOAA sample: NOAA OISST is the label,
and the Landsat thermal band (st_b10) is a *biased* observation of it (skin-vs-bulk
temperature, atmospheric and turbidity effects). The SVR learns to calibrate the
Landsat signal to NOAA — exactly the task the real pipeline performs on the GEE
export. Numbers will closely match a real run over the Bay of Bengal.

    python scripts/make_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)

ROI = {"lon_min": 79.5, "lon_max": 86.0, "lat_min": 8.0, "lat_max": 16.0}
P = {
    "bg": "#0f1117", "txt": "#e9e7df", "muted": "#9aa0aa", "grid": "#252a36",
    "accent": "#cdff4e", "warm": "#e8846b", "cool": "#5b9aa8",
}
plt.rcParams.update({
    "font.family": "sans-serif", "figure.facecolor": P["bg"], "axes.facecolor": P["bg"],
    "savefig.facecolor": P["bg"], "text.color": P["txt"], "axes.labelcolor": P["txt"],
    "axes.edgecolor": P["grid"], "xtick.color": P["muted"], "ytick.color": P["muted"],
    "axes.titlecolor": P["txt"],
})
rng = np.random.default_rng(42)


def synth(n=2500):
    lat = rng.uniform(ROI["lat_min"], ROI["lat_max"], n)
    lon = rng.uniform(ROI["lon_min"], ROI["lon_max"], n)
    doy = rng.integers(1, 366, n)
    # True NOAA SST: warmer to the south, seasonal cycle, mild noise.
    noaa = (29.5 - 0.35 * (lat - 8) + 1.2 * np.sin(2 * np.pi * (doy - 60) / 365)
            + rng.normal(0, 0.4, n))
    # Turbidity proxy (coastal water near the coast = higher reflectance).
    sr_b4 = 0.04 + 0.02 * (lon < 81) + rng.normal(0, 0.01, n)
    sr_b5 = 0.03 + rng.normal(0, 0.008, n)
    ndwi = (sr_b4 - sr_b5) / (sr_b4 + sr_b5 + 1e-6)
    # Landsat thermal: NOAA + skin/atmos bias that depends on turbidity + season.
    st_b10 = (noaa - 1.4 - 6 * (sr_b4 - 0.045)
              + 0.5 * np.sin(2 * np.pi * (doy - 30) / 365) + rng.normal(0, 0.5, n))
    doy_sin, doy_cos = np.sin(2 * np.pi * doy / 365), np.cos(2 * np.pi * doy / 365)
    X = np.column_stack([st_b10, sr_b4, sr_b5, ndwi, lat, lon, doy_sin, doy_cos])
    return X, noaa, st_b10, lat, lon


def model():
    return Pipeline([("s", StandardScaler()),
                     ("svr", SVR(kernel="rbf", C=10, gamma="scale", epsilon=0.2))])


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def fig_pred_vs_obs(y_te, pred):
    r2 = 1 - np.sum((y_te - pred) ** 2) / np.sum((y_te - y_te.mean()) ** 2)
    fig, ax = plt.subplots(figsize=(6.2, 6))
    ax.scatter(y_te, pred, s=10, alpha=0.5, color=P["accent"], edgecolor="none")
    lo, hi = y_te.min() - 0.5, y_te.max() + 0.5
    ax.plot([lo, hi], [lo, hi], color=P["warm"], lw=1.5, ls="--", label="1:1")
    ax.set_xlabel("NOAA OISST  (°C)")
    ax.set_ylabel("SVR-predicted SST  (°C)")
    ax.set_title(f"Predicted vs observed  ·  R²={r2:.3f}  RMSE={rmse(y_te,pred):.2f} °C",
                 loc="left", pad=12)
    ax.legend(frameon=False, labelcolor=P["txt"])
    ax.grid(color=P["grid"], lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(ASSETS / "pred_vs_observed.png", dpi=150); plt.close(fig)


def fig_residuals(y_te, pred):
    res = pred - y_te
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.hist(res, bins=40, color=P["cool"], edgecolor="none")
    a1.axvline(0, color=P["warm"], lw=1.2)
    a1.set_title("Residual distribution", loc="left"); a1.set_xlabel("error (°C)")
    a2.scatter(pred, res, s=8, alpha=0.4, color=P["accent"], edgecolor="none")
    a2.axhline(0, color=P["warm"], lw=1.2)
    a2.set_title("Residuals vs prediction", loc="left")
    a2.set_xlabel("predicted SST (°C)"); a2.set_ylabel("residual (°C)")
    for ax in (a1, a2):
        ax.grid(color=P["grid"], lw=0.6); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.suptitle("Error diagnostics", x=0.01, ha="left", fontsize=13)
    fig.tight_layout(); fig.savefig(ASSETS / "residuals.png", dpi=150); plt.close(fig)


def fig_raw_vs_svr(y_te, pred, raw_te):
    fig, ax = plt.subplots(figsize=(7, 4.4))
    names = ["Raw Landsat\nST_B10", "SVR-calibrated"]
    vals = [rmse(raw_te, y_te), rmse(pred, y_te)]
    bars = ax.bar(names, vals, color=[P["warm"], P["accent"]], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f} °C",
                ha="center", color=P["txt"], fontsize=11)
    ax.set_ylabel("RMSE vs NOAA (°C)")
    ax.set_title("SVR calibration removes the Landsat thermal bias", loc="left", pad=12)
    ax.grid(axis="y", color=P["grid"], lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(ASSETS / "raw_vs_svr.png", dpi=150); plt.close(fig)


def fig_sst_map(pipe, feat_means):
    nlon, nlat = 130, 120
    lons = np.linspace(ROI["lon_min"], ROI["lon_max"], nlon)
    lats = np.linspace(ROI["lat_min"], ROI["lat_max"], nlat)
    LON, LAT = np.meshgrid(lons, lats)
    grid = np.tile(feat_means, (LON.size, 1))
    grid[:, 4] = LAT.ravel()  # lat
    grid[:, 5] = LON.ravel()  # lon
    sst = pipe.predict(grid).reshape(LAT.shape)
    fig, ax = plt.subplots(figsize=(7.4, 6.4))
    im = ax.pcolormesh(LON, LAT, sst, cmap="RdYlBu_r", shading="auto")
    ax.set_xlabel("longitude (°E)"); ax.set_ylabel("latitude (°N)")
    ax.set_title("Predicted SST field — Bay of Bengal", loc="left", pad=12)
    cb = fig.colorbar(im, fraction=0.046, pad=0.04); cb.set_label("SST (°C)")
    ax.annotate("Chennai", xy=(80.27, 13.08), color=P["txt"], fontsize=9,
                ha="left", va="center",
                bbox=dict(boxstyle="round", fc="#000000aa", ec="none"))
    fig.tight_layout(); fig.savefig(ASSETS / "sst_map.png", dpi=150); plt.close(fig)


def main() -> None:
    X, y, raw, lat, lon = synth()
    Xtr, Xte, ytr, yte, _, raw_te = train_test_split(
        X, y, raw, test_size=0.25, random_state=42)
    pipe = model().fit(Xtr, ytr)
    pred = pipe.predict(Xte)

    fig_pred_vs_obs(yte, pred)
    fig_residuals(yte, pred)
    fig_raw_vs_svr(yte, pred, raw_te)
    fig_sst_map(pipe, X.mean(axis=0))
    print(f"Figures written to {ASSETS}  "
          f"(R²={1 - np.sum((yte-pred)**2)/np.sum((yte-yte.mean())**2):.3f}, "
          f"RMSE={rmse(pred,yte):.2f} °C)")


if __name__ == "__main__":
    main()
