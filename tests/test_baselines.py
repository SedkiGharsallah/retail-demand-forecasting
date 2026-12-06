import numpy as np

from src.baselines import (
    fit_grouped_dispersion,
    fit_nbinom_dispersion,
    moving_average,
    nbinom_quantiles,
    poisson_quantiles,
    seasonal_naive,
)
from src.evaluation import HORIZON


def test_seasonal_naive_repeats_last_week():
    history = np.array([[9, 1, 2, 3, 4, 5, 6, 7]])
    forecast = seasonal_naive(history, horizon=10, season=7)
    np.testing.assert_array_equal(forecast, [[1, 2, 3, 4, 5, 6, 7, 1, 2, 3]])


def test_seasonal_naive_handles_horizon_longer_than_four_weeks():
    history = np.arange(14).reshape(1, 14)
    assert seasonal_naive(history, horizon=30, season=7).shape == (1, 30)


def test_moving_average_skips_excluded_days():
    history = np.array([[9, 2, 0, 4]])
    excluded = np.array([False, False, True, False])
    forecast = moving_average(history, window=3, horizon=2, excluded_days=excluded)
    np.testing.assert_array_equal(forecast, [[3, 3]])


def test_poisson_quantiles_are_ordered_and_zero_for_zero_mean():
    mean = np.array([[0.0, 0.5, 3.0]])
    quantiles = poisson_quantiles(mean)
    np.testing.assert_array_equal(quantiles[0.05][0, 0], 0)
    np.testing.assert_array_equal(quantiles[0.95][0, 0], 0)
    assert (quantiles[0.05] <= quantiles[0.5]).all()
    assert (quantiles[0.5] <= quantiles[0.95]).all()

def test_nbinom_quantiles_match_example_and_widen_poisson():
    mean = np.full((1, HORIZON), 2.0)
    nb = nbinom_quantiles(mean, dispersion=1.0)
    pois = poisson_quantiles(mean)
    assert nb[0.95][0, 0] == 7 and pois[0.95][0, 0] == 5
    assert (nb[0.05] <= nb[0.5]).all() and (nb[0.5] <= nb[0.95]).all()


def test_nbinom_quantiles_are_zero_for_zero_mean():
    quantiles = nbinom_quantiles(np.zeros((2, HORIZON)), dispersion=1.0)
    assert all((forecast == 0).all() for forecast in quantiles.values())


def test_fit_nbinom_dispersion_recovers_true_value():
    rng = np.random.default_rng(0)
    mean = rng.uniform(0.5, 5.0, size=50_000)
    true_k = 2.0
    actual = rng.negative_binomial(true_k, true_k / (true_k + mean))
    assert abs(fit_nbinom_dispersion(actual, mean) - true_k) < 0.1


def test_fit_grouped_dispersion_recovers_each_group():
    rng = np.random.default_rng(1)
    mean = rng.uniform(0.5, 5.0, size=40_000)
    groups = np.repeat(["low", "high"], 20_000)
    true_k = np.where(groups == "low", 0.8, 5.0)
    actual = rng.negative_binomial(true_k, true_k / (true_k + mean))
    fitted = fit_grouped_dispersion(actual, mean, groups)
    assert abs(fitted["low"] - 0.8) < 0.1
    assert abs(fitted["high"] - 5.0) < 1.0
