"""Feature engineering for direct and recursive LightGBM forecasts.

Direct sales features are lagged by at least HORIZON days, so one model serves the whole
28-day horizon. Recursive sales features also use shorter lags for one-day forecasts.
Prices, calendar and events are treated as known in advance (planned shelf prices).
No feature depends on a fold, so the table is built once and shared by all folds.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data import ID_COLS, N_DAYS, load_data, split_train_test
from src.evaluation import HORIZON

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
FEATURES_PATH = PROCESSED_DIR / "features.parquet"
FIRST_ROW_DAY = 1000

LAGS = (28, 35, 42, 49, 56)
ROLLING_WINDOWS = (7, 28, 91)
EVENT_COLS = ["event_name_1", "event_type_1"]
CATEGORICAL_FEATURES = ID_COLS + EVENT_COLS

FEATURES_V1 = [
    *ID_COLS,
    "sell_price",
    "price_change_1w",
    *[f"lag_{lag}" for lag in LAGS],
    *[f"rolling_mean_{window}_lag{HORIZON}" for window in ROLLING_WINDOWS],
    f"rolling_std_28_lag{HORIZON}",
    "days_since_launch",
    "snap",
    "wday",
    "month",
    "mday",
    *EVENT_COLS,
    "event_tomorrow",
]
FEATURES_V2 = [
    *FEATURES_V1,
    f"item_rolling_mean_28_lag{HORIZON}",
    f"store_dept_rolling_mean_28_lag{HORIZON}",
    f"store_rolling_mean_28_lag{HORIZON}",
]

FEATURES_V3 = [
    *FEATURES_V1,
    "lag_364",
    "last_year_rolling_mean_28",
    "last_year_growth",
    "trend_7_91",
]
FEATURES_RECURSIVE_V1 = [
    *FEATURES_V1,
    "lag_1",
    "lag_7",
    "rolling_mean_7_lag1",
]
FEATURES_RECURSIVE_V2=[
    *FEATURES_V1,
    "lag_1",
    "lag_7",
    "rolling_mean_7_lag1",
    "last_year_rolling_mean_28",
]
FEATURE_SETS = {
    "v1": FEATURES_V1,
    "v2": FEATURES_V2,
    "v3": FEATURES_V3,
    "v1_plus_last_year": [*FEATURES_V1, "last_year_rolling_mean_28"],
    "v1_plus_item": [*FEATURES_V1, f"item_rolling_mean_28_lag{HORIZON}"],
    "v1_plus_both": [*FEATURES_V1,"last_year_rolling_mean_28",f"item_rolling_mean_28_lag{HORIZON}",],
}
def _shift(values: np.ndarray, days: int) -> np.ndarray:
    """Shift each row right by `days` columns, filling the first columns with NaN."""
    shifted = np.full(values.shape, np.nan, dtype=np.float32)
    shifted[:, days:] = values[:, :-days]
    return shifted


def _rolling(values: np.ndarray, window: int, stat: str, min_periods: int = 1) -> np.ndarray:
    """Trailing rolling statistic over `window` columns, current column included."""
    rolled = getattr(pd.DataFrame(values.T).rolling(window, min_periods=min_periods), stat)()
    return rolled.to_numpy(dtype=np.float32).T

def _group_rolling_mean(base: np.ndarray, groups: np.ndarray, window: int) -> np.ndarray:
    """Mean of `base` over the series of each group (NaN ignored), then trailing rolling mean.

    Returns one row per series: every series gets the value of its group.
    """
    codes, _ = pd.factorize(groups)
    group_mean = pd.DataFrame(base).groupby(codes).mean().to_numpy(dtype=np.float32)
    return _rolling(group_mean, window, "mean")[codes]

def _safe_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """numerator / denominator, NaN where the denominator is 0 or missing."""
    ratio = np.full(numerator.shape, np.nan, dtype=np.float32)
    np.divide(numerator, denominator, out=ratio, where=denominator > 0)
    return ratio

def price_matrix(
    sales: pd.DataFrame, prices: pd.DataFrame, calendar: pd.DataFrame, n_days: int
) -> np.ndarray:
    """Shelf price of each series (rows of sales) on days 1..n_days, NaN when not on sale."""
    keys = sales["item_id"].astype(str) + "_" + sales["store_id"].astype(str)
    price_keys = prices["item_id"].astype(str) + "_" + prices["store_id"].astype(str)
    by_week = (
        prices.assign(key=price_keys)
        .pivot(index="key", columns="wm_yr_wk", values="sell_price")
        .reindex(keys.to_numpy())
    )
    weeks = calendar["wm_yr_wk"].to_numpy()[:n_days]
    return by_week.reindex(columns=weeks).to_numpy(dtype=np.float32)


def build_features(
    sales: pd.DataFrame,
    prices: pd.DataFrame,
    calendar: pd.DataFrame,
    min_day: int = 1,
    max_day: int = N_DAYS,
) -> pd.DataFrame:
    """Long table with one row per on-sale series and day in [min_day, max_day].

    Columns: id, hierarchy, d, sales (target, NaN for days missing from `sales`) and all
    features. `sales` may stop before max_day (e.g. the training split): the lags of the
    missing days read from the available history and return NaN for unavailable sales.
    """
    n_series = len(sales)
    available = [f"d_{d}" for d in range(1, max_day + 1) if f"d_{d}" in sales.columns]
    units = np.full((n_series, max_day), np.nan, dtype=np.float32)
    units[:, : len(available)] = sales[available].to_numpy(dtype=np.float32)

    price = price_matrix(sales, prices, calendar, max_day)
    on_sale = ~np.isnan(price)
    units[~on_sale] = np.nan

    features = {"sell_price": price, "price_change_1w": price / _shift(price, 7) - 1}
    for lag in LAGS:
        features[f"lag_{lag}"] = _shift(units, lag)
    base = features[f"lag_{HORIZON}"]
    for window in ROLLING_WINDOWS:
        features[f"rolling_mean_{window}_lag{HORIZON}"] = _rolling(base, window, "mean")
    features[f"rolling_std_28_lag{HORIZON}"] = _rolling(base, 28, "std", min_periods=2)
    groups = {
        "item": sales["item_id"].astype(str),
        "store_dept": sales["store_id"].astype(str) + "_" + sales["dept_id"].astype(str),
        "store": sales["store_id"].astype(str),
    }
    for name, keys in groups.items():
        features[f"{name}_rolling_mean_28_lag{HORIZON}"] = _group_rolling_mean(
            base, keys.to_numpy(), 28
        )
    features["lag_1"] = _shift(units, 1)
    features["lag_7"] = _shift(units, 7)
    features["lag_364"] = _shift(units, 364)
    features["rolling_mean_7_lag1"] = _rolling(features["lag_1"], 7, "mean")
    last_year = _rolling(_shift(units, 350), 28, "mean")
    last_year_base = _rolling(_shift(units, 392), 28, "mean")
    features["last_year_rolling_mean_28"] = last_year
    features["last_year_growth"] = _safe_ratio(last_year, last_year_base)
    features["trend_7_91"] = _safe_ratio(
        features[f"rolling_mean_7_lag{HORIZON}"], features[f"rolling_mean_91_lag{HORIZON}"]
    )
    launch_day = on_sale.argmax(axis=1)
    features["days_since_launch"] = (
        np.arange(max_day)[None, :] - launch_day[:, None]
    ).astype(np.float32)

    keep = on_sale.copy()
    keep[:, : min_day - 1] = False
    series_idx, day_idx = np.nonzero(keep)

    long = sales[["id", *ID_COLS]].iloc[series_idx].reset_index(drop=True)
    long["d"] = (day_idx + 1).astype(np.int16)
    long["sales"] = units[series_idx, day_idx]
    for name, values in features.items():
        long[name] = values[series_idx, day_idx]

    snap = calendar[["snap_CA", "snap_TX", "snap_WI"]].to_numpy()
    state_idx = sales["state_id"].astype(str).map({"CA": 0, "TX": 1, "WI": 2}).to_numpy()
    long["snap"] = snap[day_idx, state_idx[series_idx]].astype(np.int8)
    long["wday"] = calendar["wday"].to_numpy()[day_idx].astype(np.int8)
    long["month"] = calendar["month"].to_numpy()[day_idx].astype(np.int8)
    long["mday"] = calendar["date"].dt.day.to_numpy()[day_idx].astype(np.int8)
    for col in EVENT_COLS:
        categories = calendar[col].dropna().unique()
        long[col] = pd.Categorical(calendar[col].to_numpy()[day_idx], categories=categories)
    has_event = calendar["event_name_1"].notna().to_numpy()
    long["event_tomorrow"] = has_event[day_idx + 1].astype(np.int8)
    return long


def main() -> None:
    """Build the feature table from the training split only and save it as Parquet."""
    sales, calendar, prices = load_data()
    train, _ = split_train_test(sales)
    del sales
    features = build_features(train, prices, calendar, min_day=FIRST_ROW_DAY)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    features.to_parquet(FEATURES_PATH, index=False)
    print(f"Saved {len(features):,} rows x {features.shape[1]} columns to {FEATURES_PATH}")


if __name__ == "__main__":
    main()
