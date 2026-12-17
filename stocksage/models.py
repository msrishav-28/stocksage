"""Fixed predeclared comparators; no automatic random validation or tuning."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .features import FEATURES

MODEL_NAMES = ("zero", "train_mean", "ridge", "hist_gradient_boosting")
CHALLENGER = "cross_sectional_ridge"


def model_names(cross_sectional: bool) -> tuple[str, ...]:
    return (*MODEL_NAMES, CHALLENGER) if cross_sectional else MODEL_NAMES


def _relative(frame):
    if frame.groupby("date").symbol.nunique().min() < 2:
        raise ValueError("Cross-sectional ridge requires at least two symbols per session")
    return (frame[FEATURES] - frame.groupby("date")[FEATURES].transform("mean")).to_numpy()


TREE_PARAMS = {
    "max_iter": 100,
    "max_leaf_nodes": 7,
    "min_samples_leaf": 20,
    "learning_rate": 0.05,
    "l2_regularization": 1.0,
    "early_stopping": False,
}


def predict(train, test, model: str, seed: int = 28, *, include_median: bool = False) -> np.ndarray:
    """Return columns point, q10, q90. Optionally append q50. Never inspect test labels."""
    x, y, z = train[FEATURES].to_numpy(), train["target"].to_numpy(), test[FEATURES].to_numpy()
    if not len(train) or not np.isfinite(y).all():
        raise ValueError("Training labels must be observed and finite")
    if model not in model_names(True):
        raise ValueError(f"Unknown model: {model}")
    with threadpool_limits(limits=1):
        if model in ("zero", "train_mean"):
            point = np.full(len(test), 0.0 if model == "zero" else np.mean(y))
            median = np.full(len(test), np.median(y))
            low, high = (
                np.full(len(test), np.quantile(y, 0.1)),
                np.full(len(test), np.quantile(y, 0.9)),
            )
        elif model in ("ridge", CHALLENGER):
            if model == CHALLENGER:
                x, z = _relative(train), _relative(test)
            estimator = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
            estimator.fit(x, y)
            point = estimator.predict(z)
            residual = y - estimator.predict(x)
            median = point + np.median(residual)
            low, high = point + np.quantile(residual, 0.1), point + np.quantile(residual, 0.9)
        else:
            point = (
                HistGradientBoostingRegressor(**TREE_PARAMS, random_state=seed).fit(x, y).predict(z)
            )
            quantiles = [
                HistGradientBoostingRegressor(
                    **TREE_PARAMS, random_state=seed, loss="quantile", quantile=q
                )
                .fit(x, y)
                .predict(z)
                for q in ((0.1, 0.9, 0.5) if include_median else (0.1, 0.9))
            ]
            low, high = quantiles[:2]
            if include_median:
                median = quantiles[2]
    low, high = np.minimum.reduce([low, high, point]), np.maximum.reduce([low, high, point])
    result = np.column_stack([point, low, high])
    if include_median:
        result = np.column_stack([result, np.clip(median, low, high)])
    if not np.isfinite(result).all():
        raise ValueError("Non-finite model output")
    return result


def seed_predictions(train, test, seed: int):
    """Repeat the stochastic point estimator without changing any hyperparameters."""
    with threadpool_limits(limits=1):
        return (
            HistGradientBoostingRegressor(**TREE_PARAMS, random_state=seed)
            .fit(train[FEATURES].to_numpy(), train.target.to_numpy())
            .predict(test[FEATURES].to_numpy())
        )
