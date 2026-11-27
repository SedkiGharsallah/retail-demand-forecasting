import numpy as np

from src.data import TRAIN_END, load_data, split_train_test, to_long


def test_split_has_no_overlap():
    sales, _, _ = load_data()
    train, test = split_train_test(sales)

    train_days = [c for c in train.columns if c.startswith("d_")]
    test_days = [c for c in test.columns if c.startswith("d_")]

    assert set(train_days) & set(test_days) == set()
    assert train_days[-1] == f"d_{TRAIN_END}"
    assert test_days[0] == f"d_{TRAIN_END + 1}"
    assert len(test_days) == 28

def test_to_long():
    sales,calendar,prices = load_data()
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    long = to_long(sales,calendar,prices)
    assert sales[day_cols].to_numpy().sum(dtype=np.int64) == long["sales"].to_numpy().sum(dtype=np.int64)
    assert not long.duplicated(["id", "d"]).any()
    assert long["sell_price"].notna().all()

