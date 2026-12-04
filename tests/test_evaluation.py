import numpy as np
import pandas as pd
import pytest

from src.data import TRAIN_END
from src.evaluation import (
    HORIZON,
    QUANTILES,
    Fold,
    aggregate,
    check_forecast,
    check_quantiles,
    compute_weights,
    evaluate_fold,
    interval_coverage,
    make_folds,
    rmsse,
    scaled_pinball_loss,
    weighted_scaled_pinball_loss,
    wrmsse,
)


def test_folds_have_horizon_length():
    for fold in make_folds():
        assert fold.valid_end - fold.valid_start + 1 == HORIZON
        assert len(fold.valid_days) == HORIZON


def test_train_ends_the_day_before_validation():
    for fold in make_folds():
        assert fold.train_end == fold.valid_start - 1


def test_folds_never_touch_final_test():
    for fold in make_folds():
        assert fold.valid_end <= TRAIN_END


def test_folds_do_not_overlap():
    folds = make_folds()
    for previous, current in zip(folds, folds[1:]):
        assert previous.valid_end < current.valid_start


def test_expected_windows():
    windows = [(f.valid_start, f.valid_end) for f in make_folds()]
    assert windows == [(1550, 1577), (1802, 1829), (1830, 1857), (1858, 1885), (1886, 1913)]

def test_rmsse_example():
    history = np.array([0, 0, 3, 1, 4])
    actual = np.array([2, 2])
    forecast = np.array([1, 3])
    assert np.isclose(rmsse(history, actual, forecast), np.sqrt(1 / 6.5))


def test_rmsse_perfect_forecast_is_zero():
    history = np.array([0, 3, 1, 4])
    actual = np.array([2, 5])
    assert rmsse(history, actual, actual) == 0


def test_rmsse_ignores_leading_zeros():
    history = np.array([3, 1, 4])
    actual = np.array([2, 2])
    forecast = np.array([1, 3])
    padded = np.concatenate([np.zeros(10), history])
    assert rmsse(history, actual, forecast) == rmsse(padded, actual, forecast)


def test_rmsse_not_launched_is_nan():
    assert np.isnan(rmsse(np.zeros(5), np.array([1, 0]), np.array([0, 0])))

def test_compute_weights_uses_revenue_and_ignores_unpriced_days():
    day_cols = [f"d_{d}" for d in range(1, HORIZON + 1)]
    sales = pd.DataFrame({"id": ["A", "B", "C"], "store_id": ["S1"] * 3, "item_id": ["A", "B", "C"]})
    sales[day_cols] = 1
    sales.loc[2, day_cols] = 0
    calendar = pd.DataFrame({"d": day_cols, "wm_yr_wk": 1})
    prices = pd.DataFrame(
        {"store_id": ["S1", "S1"], "item_id": ["A", "B"], "wm_yr_wk": [1, 1], "sell_price": [2.0, 6.0]}
    )
    weights = compute_weights(sales, prices, calendar, train_end=HORIZON)
    np.testing.assert_allclose(weights.to_numpy(), [0.25, 0.75, 0.0])

def test_aggregate_sums_by_level():
    ids = pd.DataFrame({"item_id": ["A", "A", "B"], "store_id": ["S1", "S2", "S1"]})
    values = np.array([[1, 2], [3, 4], [5, 6]])
    np.testing.assert_allclose(aggregate(ids, values, []), [[9, 12]])
    np.testing.assert_allclose(aggregate(ids, values, ["item_id"]), [[4, 6], [5, 6]])
    np.testing.assert_allclose(aggregate(ids, values, ["store_id"]), [[6, 8], [3, 4]])

def test_wrmsse_is_zero_for_perfect_forecast():
    ids = pd.DataFrame({
        "item_id": ["A", "B"], "dept_id": ["D"] * 2, "cat_id": ["C"] * 2,
        "store_id": ["S1"] * 2, "state_id": ["CA"] * 2,
    })
    history = np.array([[0, 1, 2, 1, 3], [2, 0, 1, 4, 2]])
    actual = np.array([[1, 2], [3, 1]])
    weights = np.array([0.4, 0.6])
    assert wrmsse(ids, history, actual, actual.astype(float), weights) == 0


def test_scaled_pinball_loss_matches_hand_computation():
    history = np.array([1, 2, 4])
    actual = np.array([2, 4])
    forecast = np.array([3, 3])
    assert np.isclose(scaled_pinball_loss(history, actual, forecast, 0.9), 0.5 / 1.5)


def test_scaled_pinball_loss_penalises_under_forecast_more_for_high_quantile():
    history = np.array([1, 2, 4])
    actual = np.array([5])
    under = scaled_pinball_loss(history, actual, np.array([4]), 0.95)
    over = scaled_pinball_loss(history, actual, np.array([6]), 0.95)
    assert under > over


def test_weighted_scaled_pinball_loss_is_zero_for_perfect_forecast():
    history = np.array([[0, 1, 2, 1, 3], [2, 0, 1, 4, 2]])
    actual = np.array([[1, 2], [3, 1]])
    forecasts = {q: actual.astype(float) for q in (0.05, 0.5, 0.95)}
    weights = np.array([0.4, 0.6])
    assert weighted_scaled_pinball_loss(history, actual, forecasts, weights) == 0


def test_interval_coverage_counts_bounds_as_inside():
    actual = np.array([1, 5, 3])
    lower = np.array([0, 0, 0])
    upper = np.array([2, 4, 3])
    assert np.isclose(interval_coverage(actual, lower, upper), 2 / 3)


TOY_FOLD = Fold(name="toy", train_end=40, valid_start=41, valid_end=40 + HORIZON)
TOY_DAYS = [f"d_{d}" for d in range(1, TOY_FOLD.valid_end + 3)]


def _toy_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Two series with history, a validation window and two extra days after it."""
    rng = np.random.default_rng(0)
    sales = pd.DataFrame({
        "id": ["A_S1", "B_S1"], "item_id": ["A", "B"], "dept_id": ["D", "D"],
        "cat_id": ["C", "C"], "store_id": ["S1", "S1"], "state_id": ["CA", "CA"],
    })
    sales[TOY_DAYS] = rng.integers(0, 5, size=(2, len(TOY_DAYS)))
    sales.loc[:, "d_1"] = 1
    calendar = pd.DataFrame({"d": TOY_DAYS, "wm_yr_wk": 1})
    prices = pd.DataFrame(
        {"store_id": ["S1", "S1"], "item_id": ["A", "B"], "wm_yr_wk": [1, 1], "sell_price": [2.0, 6.0]}
    )
    return sales, calendar, prices


def _toy_forecasts(n_series: int) -> tuple[np.ndarray, dict[float, np.ndarray]]:
    point = np.full((n_series, HORIZON), 2.0)
    quantiles = {0.05: np.zeros((n_series, HORIZON)), 0.5: point, 0.95: np.full((n_series, HORIZON), 4.0)}
    return point, quantiles


def test_weights_ignore_days_after_train_end():
    sales, calendar, prices = _toy_data()
    leaked = sales.copy()
    leaked[TOY_DAYS[TOY_FOLD.train_end:]] = 1000
    expected = compute_weights(sales, prices, calendar, TOY_FOLD.train_end)
    pd.testing.assert_series_equal(compute_weights(leaked, prices, calendar, TOY_FOLD.train_end), expected)


def test_evaluate_fold_ignores_days_after_validation_window():
    sales, calendar, prices = _toy_data()
    point, quantiles = _toy_forecasts(len(sales))
    future = sales.copy()
    future[TOY_DAYS[TOY_FOLD.valid_end:]] = 1000
    assert evaluate_fold(future, prices, calendar, TOY_FOLD, point, quantiles) == evaluate_fold(
        sales, prices, calendar, TOY_FOLD, point, quantiles
    )


def test_evaluate_fold_scales_use_training_days_only():
    sales, calendar, prices = _toy_data()
    point, quantiles = _toy_forecasts(len(sales))
    ids = sales[["item_id", "dept_id", "cat_id", "store_id", "state_id"]]
    history = sales[TOY_DAYS[: TOY_FOLD.train_end]].to_numpy()
    actual = sales[TOY_FOLD.valid_days].to_numpy()
    weights = compute_weights(sales, prices, calendar, TOY_FOLD.train_end).to_numpy()
    scores = evaluate_fold(sales, prices, calendar, TOY_FOLD, point, quantiles)
    assert np.isclose(scores["wrmsse"], wrmsse(ids, history, actual, point, weights))
    assert np.isclose(
        scores["wspl"], weighted_scaled_pinball_loss(history, actual, quantiles, weights)
    )


def test_evaluate_fold_is_zero_for_perfect_forecast():
    sales, calendar, prices = _toy_data()
    perfect = sales[TOY_FOLD.valid_days].to_numpy().astype(float)
    scores = evaluate_fold(sales, prices, calendar, TOY_FOLD, perfect, {q: perfect for q in QUANTILES})
    assert scores["wrmsse"] == 0
    assert scores["wspl"] == 0
    assert scores["coverage_90"] == 1


def test_check_forecast_rejects_invalid_forecasts():
    good = np.ones((2, HORIZON))
    check_forecast(good, n_series=2)
    for bad in (np.ones((2, HORIZON - 1)), np.full((2, HORIZON), np.nan), -good):
        with pytest.raises(ValueError):
            check_forecast(bad, n_series=2)


def test_check_quantiles_rejects_crossing_and_missing_quantiles():
    _, quantiles = _toy_forecasts(2)
    check_quantiles(quantiles, n_series=2)
    crossing = quantiles | {0.05: np.full((2, HORIZON), 5.0)}
    with pytest.raises(ValueError):
        check_quantiles(crossing, n_series=2)
    with pytest.raises(ValueError):
        check_quantiles({0.5: quantiles[0.5]}, n_series=2)
def test_rmsse_is_nan_for_constant_history():
    history = np.array([0, 2, 2, 2])
    assert np.isnan(rmsse(history, np.array([3, 1]), np.array([2.0, 2.0])))


def test_scaled_pinball_loss_is_nan_for_constant_history():
    history = np.array([0, 2, 2, 2])
    assert np.isnan(scaled_pinball_loss(history, np.array([3]), np.array([2.0]), 0.5))