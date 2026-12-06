"""Windows for the LSTM: past sales and covariates of a series -> its next HORIZON days.

A window is (series, origin T). Inputs use days <= T for sales and days T+1..T+HORIZON for
covariates known in advance (shelf prices, calendar, SNAP). Sales are divided by a scale
computed on the input window only, so the target window never leaks into the inputs.
Day d is stored in column d - 1 of every (series x day) array.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data import ID_COLS, N_DAYS
from src.evaluation import HORIZON
from src.features import price_matrix

EVENT_TYPES = ["Cultural", "National", "Religious", "Sporting"]
STATES = ["CA", "TX", "WI"]
CHRISTMAS_COL = -1


@dataclass
class SeriesArrays:
    """Day-indexed arrays shared by all folds (one row per series, in the order of sales)."""

    sales: np.ndarray
    price: np.ndarray
    calendar: np.ndarray
    snap: np.ndarray
    static: np.ndarray
    cardinalities: list[int]
    launch_day: np.ndarray

    @property
    def n_past_features(self) -> int:
        return 3 + self.calendar.shape[1] + 1

    @property
    def n_future_features(self) -> int:
        return 2 + self.calendar.shape[1] + 1


def calendar_features(calendar: pd.DataFrame, n_days: int = N_DAYS) -> np.ndarray:
    """n_days x 15: weekday one-hot, month (sin, cos), day of month, event types, Christmas (last)."""
    cal = calendar.iloc[:n_days]
    wday = np.eye(7, dtype=np.float32)[cal["wday"].to_numpy() - 1]
    angle = 2 * np.pi * (cal["month"].to_numpy() - 1) / 12
    month = np.stack([np.sin(angle), np.cos(angle)], axis=1)
    mday = (cal["date"].dt.day.to_numpy() / 31)[:, None]
    events = np.stack(
        [(cal["event_type_1"].eq(t) | cal["event_type_2"].eq(t)).to_numpy() for t in EVENT_TYPES],
        axis=1,
    )
    christmas = ((cal["date"].dt.month == 12) & (cal["date"].dt.day == 25)).to_numpy()[:, None]
    return np.concatenate([wday, month, mday, events, christmas], axis=1).astype(np.float32)


def build_arrays(sales: pd.DataFrame, prices: pd.DataFrame, calendar: pd.DataFrame) -> SeriesArrays:
    """Arrays over days 1..N_DAYS; sales after the last column of `sales` are NaN (unknown)."""
    price = price_matrix(sales, prices, calendar, N_DAYS)
    on_sale = np.isfinite(price)
    day_cols = [col for col in sales.columns if col.startswith("d_")]
    units = np.full(price.shape, np.nan, dtype=np.float32)
    units[:, : len(day_cols)] = sales[day_cols].to_numpy(dtype=np.float32)
    units[~on_sale] = np.nan

    state_idx = sales["state_id"].astype(str).map({s: i for i, s in enumerate(STATES)}).to_numpy()
    snap_by_state = calendar[[f"snap_{s}" for s in STATES]].to_numpy(dtype=np.uint8)[:N_DAYS]
    static = np.stack([sales[col].cat.codes.to_numpy() for col in ID_COLS], axis=1).astype(np.int64)

    return SeriesArrays(
        sales=units,
        price=price,
        calendar=calendar_features(calendar),
        snap=np.ascontiguousarray(snap_by_state[:, state_idx].T),
        static=static,
        cardinalities=[len(sales[col].cat.categories) for col in ID_COLS],
        launch_day=on_sale.argmax(axis=1) + 1,
    )


def _row_mean(values: np.ndarray) -> np.ndarray:
    """Mean of the finite values of each row, NaN for rows without any."""
    finite = np.isfinite(values)
    count = finite.sum(axis=1)
    total = np.where(finite, values, 0).sum(axis=1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _relative(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """values / reference per row, 0 where undefined."""
    return np.nan_to_num(values / reference[:, None], nan=0.0, posinf=0.0, neginf=0.0)


def make_batch(
    arrays: SeriesArrays, series: np.ndarray, origins: np.ndarray, context: int
) -> dict[str, np.ndarray]:
    """Inputs and targets of the windows (series[i], origins[i]).

    past: batch x context x n_past_features (days origin-context+1..origin);
    future: batch x HORIZON x n_future_features (days origin+1..origin+HORIZON);
    y and mask: batch x HORIZON (mask = on sale, known and not Christmas).
    """
    rows = series[:, None]
    past_cols = origins[:, None] - context + np.arange(context)
    future_cols = origins[:, None] + np.arange(HORIZON)
    in_range = past_cols >= 0
    past_cols = np.clip(past_cols, 0, None)

    past_sales = arrays.sales[rows, past_cols]
    past_sales[~in_range] = np.nan
    observed = np.isfinite(past_sales)
    scale = 1.0 + np.nan_to_num(_row_mean(past_sales), nan=0.0)

    past_price = arrays.price[rows, past_cols]
    past_price[~in_range] = np.nan
    reference_price = _row_mean(past_price)
    future_price = arrays.price[rows, future_cols]
    future_on_sale = np.isfinite(future_price)

    past = np.concatenate([
        np.nan_to_num(past_sales / scale[:, None])[..., None],
        observed[..., None],
        _relative(past_price, reference_price)[..., None],
        arrays.calendar[past_cols],
        arrays.snap[rows, past_cols][..., None],
    ], axis=-1)
    future_calendar = arrays.calendar[future_cols]
    future = np.concatenate([
        _relative(future_price, reference_price)[..., None],
        future_on_sale[..., None],
        future_calendar,
        arrays.snap[rows, future_cols][..., None],
    ], axis=-1)

    y = arrays.sales[rows, future_cols]
    mask = np.isfinite(y) & (future_calendar[..., CHRISTMAS_COL] == 0)
    return {
        "past": past.astype(np.float32),
        "future": future.astype(np.float32),
        "static": arrays.static[series],
        "scale": scale.astype(np.float32),
        "y": np.nan_to_num(y).astype(np.float32),
        "mask": mask.astype(np.float32),
        "future_on_sale": future_on_sale,
    }


def sample_training_windows(
    arrays: SeriesArrays,
    train_end: int,
    n_windows: int,
    rng: np.random.Generator,
    min_origin: int,
    min_history: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Random (series, origin) pairs whose targets end before the early-stopping window.

    Origins satisfy launch_day + min_history - 1 <= origin <= train_end - 2 * HORIZON.
    """
    last_origin = train_end - 2 * HORIZON
    first_origin = np.maximum(arrays.launch_day + min_history - 1, min_origin)
    candidates = np.flatnonzero(first_origin <= last_origin)
    series = rng.choice(candidates, size=n_windows)
    origins = rng.integers(first_origin[series], last_origin + 1)
    return series, origins


def stop_windows(arrays: SeriesArrays, train_end: int) -> tuple[np.ndarray, np.ndarray]:
    """One window per launched series whose targets are the last HORIZON training days."""
    origin = train_end - HORIZON
    series = np.flatnonzero(arrays.launch_day <= origin)
    return series, np.full(len(series), origin)


def forecast_windows(arrays: SeriesArrays, train_end: int) -> tuple[np.ndarray, np.ndarray]:
    """One window per series (all rows of sales), forecasting the HORIZON days after train_end."""
    series = np.arange(len(arrays.sales))
    return series, np.full(len(series), train_end)
