import numpy as np
import pytest
import torch

from src.evaluation import HORIZON
from src.lstm_data import make_batch
from src.patchtst import PatchEncoder, PatchTSTForecaster, patchify
from tests.test_lstm import CONTEXT, _toy_arrays


def test_patchify_cuts_overlapping_windows_day_by_day():
    x = torch.arange(2 * 10 * 3, dtype=torch.float32).reshape(2, 10, 3)
    patches = patchify(x, patch_len=4, stride=2)
    assert patches.shape == (2, 4, 4 * 3)
    for j in range(4):
        expected = x[:, 2 * j : 2 * j + 4, :].reshape(2, -1)
        torch.testing.assert_close(patches[:, j], expected)


def test_encoder_rejects_contexts_not_covered_by_the_patches():
    with pytest.raises(ValueError):
        PatchEncoder(5, context=110, patch_len=14, stride=7, d_model=8, n_heads=2,
                     num_layers=1, dropout=0.0, output_size=8)


def test_model_outputs_positive_mean_and_dispersion():
    arrays = _toy_arrays()
    batch = make_batch(arrays, np.array([0, 1, 2]), np.array([200, 250, 350]), CONTEXT)
    model = PatchTSTForecaster(arrays.n_past_features, arrays.n_future_features, arrays.cardinalities,
                               context=CONTEXT, patch_len=14, stride=7, d_model=8, n_heads=2, hidden_size=8)
    assert model.encoder.n_patches == 7
    mu, k = model(*(torch.as_tensor(batch[name]) for name in ("past", "future", "static", "scale")))
    assert mu.shape == k.shape == (3, HORIZON)
    assert (mu > 0).all() and (k > 0).all()


def test_every_patch_reaches_the_summary():
    torch.manual_seed(0)
    encoder = PatchEncoder(3, context=28, patch_len=14, stride=7, d_model=8, n_heads=2,
                           num_layers=1, dropout=0.0, output_size=4).eval()
    x = torch.randn(1, 28, 3, requires_grad=True)
    encoder(x).sum().backward()
    assert (x.grad.abs().sum(dim=2) > 0).all()
