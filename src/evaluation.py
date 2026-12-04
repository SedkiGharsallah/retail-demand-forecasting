"""Backtesting folds and M5 evaluation metrics (RMSSE, WRMSSE, scaled pinball loss)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data import ID_COLS, TRAIN_END

HORIZON = 28
WEEKS_PER_YEAR_IN_DAYS = 364
N_RECENT_FOLDS = 4
QUANTILES = (0.05, 0.5, 0.95)
LEVELS: list[list[str]] = [
    [],
    ["state_id"],
    ["store_id"],
    ["cat_id"],
    ["dept_id"],
    ["state_id", "cat_id"],
    ["state_id", "dept_id"],
    ["store_id", "cat_id"],
    ["store_id", "dept_id"],
    ["item_id"],
    ["item_id", "state_id"],
    ["item_id", "store_id"],
]


@dataclass(frozen=True)
class Fold:
    """One backtest window: train on days <= train_end, validate on [valid_start, valid_end]."""

    name: str
    train_end: int
    valid_start: int
    valid_end: int

    @property
    def valid_days(self) -> list[str]:
        """Day column names of the validation window."""
        return [f"d_{d}" for d in range(self.valid_start, self.valid_end + 1)]


def _make_fold(name: str, valid_start: int) -> Fold:
    """Build a fold whose validation window starts on valid_start and lasts HORIZON days."""
    return Fold(
        name=name,
        train_end=valid_start - 1,
        valid_start=valid_start,
        valid_end=valid_start + HORIZON - 1,
    )


def make_folds() -> list[Fold]:
    """Return the backtest folds, in chronological order.

    - one fold 52 weeks before the final test (same season and weekdays);
    - the last N_RECENT_FOLDS consecutive 28-day windows before the final test.
    """
    test_start = TRAIN_END + 1
    folds = [_make_fold("one_year_before_test", test_start - WEEKS_PER_YEAR_IN_DAYS)]
    for k in range(N_RECENT_FOLDS, 0, -1):
        folds.append(_make_fold(f"recent_{k}", test_start - k * HORIZON))
    return folds

def rmsse(history: np.ndarray, actual: np.ndarray, forecast: np.ndarray) -> float:
    """Root mean squared scaled error of one series (M5 definition).

    The scale is the in-sample mean squared one-step naive error, computed from the first
    non-zero sale. Returns NaN if the history has fewer than two days after that sale.
    """
    nonzero = np.flatnonzero(history)
    if len(nonzero) == 0:
        return np.nan
    active_history = history[nonzero[0]:]
    if len(active_history) < 2:
        return np.nan

    scale = np.mean(np.diff(active_history.astype(np.float64)) ** 2)
    if scale == 0:
        return np.nan

    mse = np.mean(np.subtract(actual, forecast, dtype=np.float64) ** 2)
    return float(np.sqrt(mse / scale))

def compute_weights(
    sales: pd.DataFrame, prices: pd.DataFrame, calendar: pd.DataFrame, train_end: int
) -> pd.Series:
    """Revenue share of each bottom-level series over the HORIZON days ending at train_end.

    Days without a price (item not on sale) count as zero revenue. Returns a Series indexed
    by id, in the order of `sales`, summing to 1.
    """
    day_cols = [f"d_{d}" for d in range(train_end - HORIZON + 1, train_end + 1)]
    key_cols = ["id", "store_id", "item_id"]

    long = sales[key_cols + day_cols].melt(
        id_vars=key_cols, value_vars=day_cols, var_name="d", value_name="units"
    )
    long = long.merge(calendar[["d", "wm_yr_wk"]], on="d", how="left", validate="many_to_one")
    long = long.merge(
        prices, on=["store_id", "item_id", "wm_yr_wk"], how="left", validate="many_to_one"
    )
    long["revenue"] = (long["units"] * long["sell_price"]).fillna(0)

    revenue = long.groupby("id", observed=True)["revenue"].sum().reindex(sales["id"])
    return revenue / revenue.sum()


def aggregate(ids: pd.DataFrame, values: np.ndarray, level: list[str]) -> np.ndarray:
    """Sum bottom-level rows of `values` (n_series x n_days) by the columns of `level`.

    `ids` holds the hierarchy columns, row-aligned with `values`. An empty level gives the total.
    Groups are sorted, so the output order is the same for any `values` with the same `ids`.
    """
    values = np.asarray(values, dtype=np.float64)
    if not level:
        return values.sum(axis=0, keepdims=True)
    keys = [ids[col].to_numpy() for col in level]
    return pd.DataFrame(values).groupby(keys).sum().to_numpy()

def wrmsse(
    ids: pd.DataFrame,
    history: np.ndarray,
    actual: np.ndarray,
    forecast: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Weighted RMSSE over the 12 M5 aggregation levels, each level weighted equally.

    history: n_series x n_train_days, actual and forecast: n_series x HORIZON,
    weights: n_series revenue shares (from compute_weights), all row-aligned with ids.
    """
    level_scores = []
    for level in LEVELS:
        h = aggregate(ids, history, level)
        a = aggregate(ids, actual, level)
        f = aggregate(ids, forecast, level)
        w = aggregate(ids, weights[:, None], level).ravel()
        scores = np.array([rmsse(h[i], a[i], f[i]) for i in range(len(h))])
        level_scores.append(np.nansum(w * scores))
    return float(np.mean(level_scores))

def scaled_pinball_loss(
    history: np.ndarray, actual: np.ndarray, forecast: np.ndarray, quantile: float
) -> float:
    """Scaled pinball loss of one quantile forecast for one series (M5 uncertainty definition).

    The scale is the in-sample mean absolute one-step naive error, computed from the first
    non-zero sale. Returns NaN if the history has fewer than two days after that sale.
    """
    nonzero = np.flatnonzero(history)
    if len(nonzero) == 0:
        return np.nan
    active_history = history[nonzero[0]:]
    if len(active_history) < 2:
        return np.nan

    scale = np.mean(np.abs(np.diff(active_history)))
    if scale == 0:
        return np.nan
    error = actual - forecast
    loss = np.mean(np.maximum(quantile * error, (quantile - 1) * error))
    return float(loss / scale)


def weighted_scaled_pinball_loss(
    history: np.ndarray,
    actual: np.ndarray,
    quantile_forecasts: dict[float, np.ndarray],
    weights: np.ndarray,
) -> float:
    """Revenue-weighted scaled pinball loss at the bottom level, averaged over quantiles.

    quantile_forecasts maps each quantile to an n_series x HORIZON array. Quantile forecasts
    are not summed across levels, because a sum of quantiles is not a quantile of the sum.
    """
    quantile_scores = []
    for quantile, forecast in quantile_forecasts.items():
        losses = np.array([
            scaled_pinball_loss(history[i], actual[i], forecast[i], quantile)
            for i in range(len(history))
        ])
        quantile_scores.append(np.nansum(weights * losses))
    return float(np.mean(quantile_scores))


def interval_coverage(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Share of observations inside [lower, upper], bounds included."""
    return float(np.mean((actual >= lower) & (actual <= upper)))


def check_forecast(forecast: np.ndarray, n_series: int) -> None:
    """Raise if a forecast is not n_series x HORIZON, finite and non-negative."""
    if forecast.shape != (n_series, HORIZON):
        raise ValueError(f"forecast shape {forecast.shape}, expected {(n_series, HORIZON)}")
    if not np.isfinite(forecast).all():
        raise ValueError("forecast contains NaN or infinite values")
    if (forecast < 0).any():
        raise ValueError("forecast contains negative values")


def check_quantiles(quantile_forecasts: dict[float, np.ndarray], n_series: int) -> None:
    """Raise if quantile forecasts miss a quantile, are invalid or cross each other."""
    if sorted(quantile_forecasts) != sorted(QUANTILES):
        raise ValueError(f"quantiles {sorted(quantile_forecasts)}, expected {list(QUANTILES)}")
    for forecast in quantile_forecasts.values():
        check_forecast(forecast, n_series)
    ordered = [quantile_forecasts[q] for q in sorted(QUANTILES)]
    for lower, upper in zip(ordered, ordered[1:]):
        if (lower > upper).any():
            raise ValueError("quantile forecasts cross: sort them before evaluation")


def evaluate_fold(
    sales: pd.DataFrame,
    prices: pd.DataFrame,
    calendar: pd.DataFrame,
    fold: Fold,
    point_forecast: np.ndarray,
    quantile_forecasts: dict[float, np.ndarray],
) -> dict[str, float]:
    """Score one fold: WRMSSE of the point forecast, WSPL and calibration of the quantiles.

    Only days <= fold.train_end are used for the scales and weights; only the fold's
    validation days are used as actuals. Rows of the forecasts must follow the rows of sales.
    """
    check_forecast(point_forecast, len(sales))
    check_quantiles(quantile_forecasts, len(sales))

    ids = sales[ID_COLS]
    history = sales[[f"d_{d}" for d in range(1, fold.train_end + 1)]].to_numpy()
    actual = sales[fold.valid_days].to_numpy()
    weights = compute_weights(sales, prices, calendar, fold.train_end).to_numpy()
    lower = quantile_forecasts[min(QUANTILES)]
    upper = quantile_forecasts[max(QUANTILES)]

    return {
        "wrmsse": wrmsse(ids, history, actual, point_forecast, weights),
        "wspl": weighted_scaled_pinball_loss(history, actual, quantile_forecasts, weights),
        "coverage_90": interval_coverage(actual, lower, upper),
        "share_below_q05": float(np.mean(actual < lower)),
        "share_above_q95": float(np.mean(actual > upper)),
    }
