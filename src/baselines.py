"""Statistical baselines for the 28-day forecasting horizon."""

import numpy as np
from scipy.stats import poisson

from src.evaluation import HORIZON, QUANTILES


def seasonal_naive(history: np.ndarray, horizon: int = HORIZON, season: int = 7) -> np.ndarray:
    """Repeat the last `season` days of each series over the horizon.

    history: n_series x n_days. Returns n_series x horizon.
    """
    last_season = history[:, -season:]
    n_repeats = -(-horizon // season)
    return np.tile(last_season, (1, n_repeats))[:, :horizon].astype(np.float64)


def moving_average(
    history: np.ndarray,
    window: int = 28,
    horizon: int = HORIZON,
    excluded_days: np.ndarray | None = None,
) -> np.ndarray:
    """Flat forecast equal to the mean of the last `window` days of each series.

    excluded_days: boolean mask over the history days (e.g. Christmas), left out of the mean.
    """
    recent = history[:, -window:].astype(np.float64)
    if excluded_days is not None:
        recent[:, excluded_days[-window:]] = np.nan
    mean = np.nanmean(recent, axis=1, keepdims=True)
    return np.repeat(mean, horizon, axis=1)


def poisson_quantiles(
    mean_forecast: np.ndarray, quantiles: tuple[float, ...] = QUANTILES
) -> dict[float, np.ndarray]:
    """Quantile forecasts assuming sales follow a Poisson law around the mean forecast."""
    return {q: poisson.ppf(q, mean_forecast) for q in quantiles}
