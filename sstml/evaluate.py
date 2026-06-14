"""Evaluate a trained SVR model against CERSAT in-situ SST.

Example:
    python -m sstml.evaluate --csv data/landsat_insitu.csv --model models/svr.joblib
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np

from .config import SVRConfig
from .data import load
from .train import metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate SVR SST estimator")
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    model, features = bundle["model"], bundle["features"]
    cfg = SVRConfig()

    df = load(args.csv)
    X = df[features].to_numpy()
    y = df[cfg.target].to_numpy()
    pred = model.predict(X)

    m = metrics(y, pred)
    print(f"SVR SST vs CERSAT in-situ:  R²={m['r2']:.3f}  "
          f"RMSE={m['rmse']:.3f} °C  MAE={m['mae']:.3f} °C")

    # baseline: raw Band-10 brightness temperature against in-situ SST
    raw = df["bt_b10"].to_numpy()
    raw_rmse = float(np.sqrt(np.mean((raw - y) ** 2)))
    print(f"Raw B10 brightness temp vs in-situ RMSE={raw_rmse:.3f} °C  "
          f"→ SVR improves by {raw_rmse - m['rmse']:.2f} °C")


if __name__ == "__main__":
    main()
