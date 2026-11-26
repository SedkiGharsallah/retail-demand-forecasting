"""Data loading and preparation for the M5 dataset."""

from pathlib import Path

import pandas as pd
import numpy as np 

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

N_DAYS = 1941
TRAIN_END = 1913
DAY_COLS = [f"d_{i}" for i in range(1, N_DAYS + 1)]
ID_COLS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]


def load_data(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load sales, calendar and prices with memory-efficient dtypes."""
    sales_dtypes = {col: "category" for col in ["id"] + ID_COLS} | {col: "int16" for col in DAY_COLS}
    sales = pd.read_csv(data_dir / "sales_train_evaluation.csv", dtype=sales_dtypes)

    calendar = pd.read_csv(
        data_dir / "calendar.csv",
        dtype={"wm_yr_wk": "int16"},
        parse_dates=["date"],
    )

    prices = pd.read_csv(
        data_dir / "sell_prices.csv",
        dtype={"store_id": "category", "item_id": "category", "wm_yr_wk": "int16", "sell_price": "float32"},
    )
    return sales, calendar, prices

def split_train_test(sales: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split sales into training days and final test days."""
    id_cols = ["id"] + ID_COLS
    train_days = DAY_COLS[:TRAIN_END]
    test_days = DAY_COLS[TRAIN_END:]
    train = sales[id_cols + train_days]
    test = sales[id_cols + test_days]
    return train, test

def to_long(sales: pd.DataFrame, calendar: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Reshape sales to one row per series and day, add week and price, drop pre-launch rows."""
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    day_nums = np.array([int(c.removeprefix("d_")) for c in day_cols], dtype=np.int16)

    long = sales[["id"] + ID_COLS].loc[sales.index.repeat(len(day_cols))].reset_index(drop=True)
    long["d"] = np.tile(day_nums, len(sales))
    long["sales"] = sales[day_cols].to_numpy().ravel()

    cal = calendar[["d", "date", "wm_yr_wk"]].assign(
        d=lambda df: df["d"].str.removeprefix("d_").astype("int16")
    )
    long = long.merge(cal, on="d", how="left", validate="many_to_one")

    return long.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="inner", validate="many_to_one")