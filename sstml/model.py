"""SVR model factory: standardisation + Support Vector Regression."""
from __future__ import annotations

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from .config import SVRConfig


def build_svr(cfg: SVRConfig) -> Pipeline:
    """SVR needs feature scaling — wrap it in a pipeline so the scaler is
    fit only on training folds and travels with the saved model."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "svr",
                SVR(
                    kernel=cfg.kernel,
                    C=cfg.C,
                    gamma=cfg.gamma,
                    epsilon=cfg.epsilon,
                ),
            ),
        ]
    )


# Hyperparameter grid for GridSearchCV (see train.py).
PARAM_GRID = {
    "svr__C": [1, 10, 100],
    "svr__gamma": ["scale", 0.05, 0.2],
    "svr__epsilon": [0.1, 0.2, 0.5],
}
