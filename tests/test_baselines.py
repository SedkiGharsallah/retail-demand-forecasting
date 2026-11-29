import numpy as np

from src.baselines import moving_average, poisson_quantiles, seasonal_naive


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
