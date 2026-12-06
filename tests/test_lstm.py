import numpy as np
import pytest
import torch
from scipy.stats import nbinom

from src.evaluation import HORIZON
from src.lstm import LSTMForecaster, negative_binomial_nll
from src.lstm_data import SeriesArrays, make_batch, sample_training_windows, stop_windows

N_SERIES, N_DAYS, N_CALENDAR = 4, 400, 15
CONTEXT = 56


def _toy_arrays() -> SeriesArrays:
    rng = np.random.default_rng(0)
    sales = rng.poisson(2.0, size=(N_SERIES, N_DAYS)).astype(np.float32)
    price = rng.uniform(1, 5, size=(N_SERIES, N_DAYS)).astype(np.float32)
    launch_day = np.array([1, 1, 100, 360])
    for i, day in enumerate(launch_day):
        sales[i, : day - 1] = np.nan
        price[i, : day - 1] = np.nan
    calendar = rng.uniform(size=(N_DAYS, N_CALENDAR)).astype(np.float32)
    calendar[:, -1] = 0
    return SeriesArrays(
        sales=sales,
        price=price,
        calendar=calendar,
        snap=rng.integers(0, 2, size=(N_SERIES, N_DAYS)).astype(np.uint8),
        static=np.zeros((N_SERIES, 5), dtype=np.int64),
        cardinalities=[2, 2, 2, 2, 2],
        launch_day=launch_day,
    )


def test_negative_binomial_nll_matches_scipy():
    y = torch.tensor([[0.0, 1.0, 3.0, 10.0]])
    mu = torch.tensor([[0.5, 1.2, 2.0, 6.0]])
    k = torch.tensor([[0.8, 1.5, 3.0, 2.0]])
    expected = -nbinom.logpmf(y.numpy(), k.numpy(), (k / (k + mu)).numpy()).mean()
    loss = negative_binomial_nll(y, mu, k, torch.ones_like(y))
    assert loss.item() == pytest.approx(expected, rel=1e-5)


def test_negative_binomial_nll_ignores_masked_cells():
    y = torch.tensor([[1.0, 50.0]])
    mu = torch.tensor([[1.0, 1.0]])
    k = torch.tensor([[2.0, 2.0]])
    masked = negative_binomial_nll(y, mu, k, torch.tensor([[1.0, 0.0]]))
    first_only = negative_binomial_nll(y[:, :1], mu[:, :1], k[:, :1], torch.ones(1, 1))
    assert masked.item() == pytest.approx(first_only.item())


def test_model_outputs_positive_mean_and_dispersion():
    arrays = _toy_arrays()
    batch = make_batch(arrays, np.array([0, 1, 2]), np.array([200, 250, 350]), CONTEXT)
    model = LSTMForecaster(arrays.n_past_features, arrays.n_future_features, arrays.cardinalities, hidden_size=8)
    mu, k = model(*(torch.as_tensor(batch[name]) for name in ("past", "future", "static", "scale")))
    assert mu.shape == k.shape == (3, HORIZON)
    assert (mu > 0).all() and (k > 0).all()


def test_inputs_ignore_sales_after_the_origin():
    arrays = _toy_arrays()
    series, origins = np.array([0, 1, 2, 3]), np.array([150, 200, 250, 320])
    before = make_batch(arrays, series, origins, CONTEXT)
    for i, origin in zip(series, origins):
        arrays.sales[i, origin:] = 1000.0
    after = make_batch(arrays, series, origins, CONTEXT)
    for name in ("past", "future", "static", "scale"):
        np.testing.assert_array_equal(before[name], after[name])
    assert not np.array_equal(before["y"], after["y"])


def test_training_targets_end_before_the_early_stopping_window():
    arrays = _toy_arrays()
    train_end = 380
    series, origins = sample_training_windows(
        arrays, train_end, 5000, np.random.default_rng(1), min_origin=1, min_history=28
    )
    assert (origins + HORIZON <= train_end - HORIZON).all()
    assert (origins >= arrays.launch_day[series] + 27).all()
    stop_series, stop_origins = stop_windows(arrays, train_end)
    assert (stop_origins == train_end - HORIZON).all()
    assert 3 not in stop_series
