"""Train the SVR SST estimator on a GEE-exported, NOAA-matched CSV.

Example:
    python -m sstml.train --csv data/landsat_noaa_samples.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import GridSearchCV, train_test_split

from .config import MODEL_DIR, SVRConfig
from .data import load
from .model import PARAM_GRID, build_svr


def metrics(y_true, y_pred) -> dict:
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot else 0.0
    return {"rmse": rmse, "mae": mae, "r2": r2}


def main() -> None:
    ap = argparse.ArgumentParser(description="Train SVR SST estimator")
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--no-search", action="store_true", help="skip grid search")
    args = ap.parse_args()

    cfg = SVRConfig()
    df = load(args.csv)
    X = df[cfg.features].to_numpy()
    y = df[cfg.target].to_numpy()

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=cfg.test_size, random_state=cfg.seed
    )

    pipe = build_svr(cfg)
    if args.no_search:
        model = pipe.fit(X_tr, y_tr)
        best_params = {}
    else:
        search = GridSearchCV(
            pipe, PARAM_GRID, cv=cfg.cv_folds, scoring="neg_root_mean_squared_error",
            n_jobs=-1,
        )
        search.fit(X_tr, y_tr)
        model = search.best_estimator_
        best_params = search.best_params_

    test_metrics = metrics(y_te, model.predict(X_te))
    print(f"Best params: {best_params}")
    print(f"Test  RMSE={test_metrics['rmse']:.3f} °C  "
          f"MAE={test_metrics['mae']:.3f}  R²={test_metrics['r2']:.3f}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": cfg.features}, MODEL_DIR / "svr.joblib")
    (MODEL_DIR / "metrics.json").write_text(
        json.dumps({"test": test_metrics, "best_params": best_params}, indent=2)
    )


if __name__ == "__main__":
    main()
