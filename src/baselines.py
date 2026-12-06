"""Statistical baselines for the 28-day forecasting horizon."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import nbinom, poisson
 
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

def nbinom_quantiles(
    mean_forecast: np.ndarray, dispersion: float | np.ndarray, quantiles: tuple[float, ...] = QUANTILES
) -> dict[float, np.ndarray]:
    """Quantile forecasts assuming a negative binomial law around the mean forecast.

    Variance = mean + mean**2 / dispersion; a large dispersion gives back the Poisson law.
    dispersion is a scalar or an array broadcastable to mean_forecast (e.g. one value per series).
    """
    p = dispersion / (dispersion + mean_forecast)
    return {q: nbinom.ppf(q, dispersion, p) for q in quantiles}


def fit_nbinom_dispersion(
    actual: np.ndarray, mean_forecast: np.ndarray, bounds: tuple[float, float] = (1e-3, 1e4)
) -> float:
    """Maximum likelihood estimate of one negative binomial dispersion, given the mean forecasts.

    Use rows the model was not fitted on (the early-stopping window), never the validation window.
    """
    y = np.asarray(actual, dtype=np.float64).ravel()
    mu = np.clip(np.asarray(mean_forecast, dtype=np.float64).ravel(), 1e-6, None)

    def negative_log_likelihood(log_k: float) -> float:
        k = np.exp(log_k)
        return -nbinom.logpmf(y, k, k / (k + mu)).sum()

    result = minimize_scalar(negative_log_likelihood, bounds=np.log(bounds), method="bounded")
    return float(np.exp(result.x))

def fit_grouped_dispersion(
    actual: np.ndarray, mean_forecast: np.ndarray, groups: np.ndarray
) -> dict:
    """One negative binomial dispersion per group, fitted by maximum likelihood.

    groups labels each row (e.g. department or forecast-level bucket) and must be known at
    forecast time. Returns {group: dispersion}.
    """
    actual = np.asarray(actual).ravel()
    mean_forecast = np.asarray(mean_forecast).ravel()
    groups = np.asarray(groups).ravel()
    return {
        group: fit_nbinom_dispersion(actual[groups == group], mean_forecast[groups == group])
        for group in np.unique(groups)
    }
