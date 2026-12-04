import numpy as np
import pandas as pd

from src.evaluation import HORIZON
from src.features import FEATURE_SETS, build_features

N_TOY_DAYS = 500


def _toy_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Series A on sale from day 1, series B launched on day 29 (week 4)."""
    rng = np.random.default_rng(0)
    ids = pd.DataFrame({
        "id": ["A_S1", "B_S1"], "item_id": ["A", "B"], "dept_id": ["D", "D"],
        "cat_id": ["C", "C"], "store_id": ["S1", "S1"], "state_id": ["CA", "CA"],
    })
    day_cols = [f"d_{d}" for d in range(1, N_TOY_DAYS + 1)]
    units = pd.DataFrame(rng.integers(1, 5, size=(2, N_TOY_DAYS)), columns=day_cols)
    units.loc[1, day_cols[:28]] = 0
    sales = pd.concat([ids, units], axis=1)
    n_cal = N_TOY_DAYS + 10
    calendar = pd.DataFrame({
        "d": [f"d_{d}" for d in range(1, n_cal + 1)],
        "date": pd.date_range("2011-01-29", periods=n_cal),
        "wm_yr_wk": 11101 + np.arange(n_cal) // 7,
        "wday": np.arange(n_cal) % 7 + 1,
        "snap_CA": np.arange(n_cal) % 2,
        "snap_TX": 0,
        "snap_WI": 0,
        "event_name_1": None,
        "event_type_1": None,
    })
    calendar["month"] = calendar["date"].dt.month
    calendar.loc[50, ["event_name_1", "event_type_1"]] = ["SuperBowl", "Sporting"]
    weeks = 11101 + np.arange(n_cal // 7 + 1)
    prices = pd.concat([
        pd.DataFrame({"store_id": "S1", "item_id": "A", "wm_yr_wk": weeks, "sell_price": 2.0}),
        pd.DataFrame({"store_id": "S1", "item_id": "B", "wm_yr_wk": weeks[4:], "sell_price": 5.0}),
    ])
    return sales, prices, calendar


def test_sales_features_only_use_days_at_least_horizon_before():
    sales, prices, calendar = _toy_data()
    train_end = 440
    leaked = sales.copy()
    leaked[[f"d_{d}" for d in range(train_end + 1, N_TOY_DAYS + 1)]] = 999
    clean = build_features(sales, prices, calendar, max_day=N_TOY_DAYS)
    dirty = build_features(leaked, prices, calendar, max_day=N_TOY_DAYS)
    rows = clean["d"] <= train_end + HORIZON
    columns = sorted(set().union(*FEATURE_SETS.values()))
    pd.testing.assert_frame_equal(clean.loc[rows, columns], dirty.loc[rows, columns])


def test_lag_28_matches_sales_28_days_before():
    sales, prices, calendar = _toy_data()
    long = build_features(sales, prices, calendar, max_day=N_TOY_DAYS)
    row = long[(long["id"] == "A_S1") & (long["d"] == 40)].iloc[0]
    assert row["lag_28"] == sales.loc[0, "d_12"]


def test_pre_launch_rows_are_dropped_and_not_used_as_zero_lags():
    sales, prices, calendar = _toy_data()
    long = build_features(sales, prices, calendar, max_day=N_TOY_DAYS)
    new_item = long[long["id"] == "B_S1"]
    assert new_item["d"].min() == 29
    assert new_item.loc[new_item["d"] < 29 + 28, "lag_28"].isna().all()


def test_event_tomorrow_flags_the_day_before_an_event():
    sales, prices, calendar = _toy_data()
    long = build_features(sales, prices, calendar, max_day=N_TOY_DAYS)
    series_a = long[long["id"] == "A_S1"].set_index("d")
    assert series_a.loc[50, "event_tomorrow"] == 1
    assert series_a.loc[51, "event_name_1"] == "SuperBowl"

def test_lag_364_matches_sales_one_year_before():
    sales, prices, calendar = _toy_data()
    long = build_features(sales, prices, calendar, max_day=N_TOY_DAYS)
    row = long[(long["id"] == "A_S1") & (long["d"] == 400)].iloc[0]
    assert row["lag_364"] == sales.loc[0, "d_36"]