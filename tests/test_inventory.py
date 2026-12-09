import numpy as np
import pandas as pd
import pytest

from src.inventory import daily_prices, nbinom_order, poisson_order, simulate


def test_cost_is_price_weighted_pinball_loss():
    demand = np.array([[3.0, 0.0]])
    orders = np.array([[1.0, 2.0]])
    price = np.array([[2.0, 5.0]])
    ratio = 0.8
    result = simulate(orders, demand, price, ratio)
    expected = (2.0 * 0.8 * 2 + 5.0 * 0.2 * 2) / (2.0 * 3)
    assert result["cost"] == pytest.approx(expected)
    assert result["fill_rate"] == pytest.approx(1 / 3)
    assert result["cycle_service"] == pytest.approx(0.5)
    assert result["cycle_service_positive"] == pytest.approx(0.0)


def test_perfect_orders_cost_nothing():
    demand = np.array([[0.0, 4.0, 1.0]])
    result = simulate(demand.copy(), demand, np.ones_like(demand), 0.9)
    assert result["cost"] == 0
    assert result["fill_rate"] == 1
    assert result["cycle_service"] == 1


def test_days_off_sale_are_ignored():
    demand = np.array([[2.0, 7.0]])
    orders = np.array([[2.0, 0.0]])
    price = np.array([[1.0, np.nan]])
    assert simulate(orders, demand, price, 0.9)["cost"] == 0


def test_orders_grow_with_the_ratio_and_the_dispersion_widens_them():
    mean = np.full(5, 3.0)
    low, high = nbinom_order(mean, 1.0, 0.5), nbinom_order(mean, 1.0, 0.95)
    assert (high >= low).all()
    assert nbinom_order(mean, 0.5, 0.95)[0] > poisson_order(mean, 0.95)[0]


def test_zero_mean_orders_nothing():
    assert nbinom_order(np.zeros(3), 1.0, 0.95).tolist() == [0, 0, 0]
    assert poisson_order(np.zeros(3), 0.95).tolist() == [0, 0, 0]


def test_daily_prices_follow_the_week_and_mark_missing_weeks():
    sales = pd.DataFrame({"store_id": ["S1", "S1"], "item_id": ["A", "B"]})
    calendar = pd.DataFrame({"d": ["d_1", "d_2", "d_3"], "wm_yr_wk": [100, 100, 101]})
    prices = pd.DataFrame({
        "store_id": ["S1", "S1", "S1"], "item_id": ["A", "A", "B"],
        "wm_yr_wk": [100, 101, 101], "sell_price": [1.5, 2.0, 3.0],
    })
    out = daily_prices(sales, prices, calendar, ["d_1", "d_2", "d_3"])
    np.testing.assert_allclose(out[0], [1.5, 1.5, 2.0])
    assert np.isnan(out[1, :2]).all() and out[1, 2] == 3.0
