import numpy as np
import pandas as pd

from src.evaluation import HORIZON, Fold
from src.train_lgbm_recursive import predict_recursive_fold

RECURSIVE_COLS = ["lag_1", "lag_7", "rolling_mean_7_lag1"]


class _EchoModel:
    """Predicts lag_1 + 1, so each forecast reveals which lag the model received."""

    best_iteration = 0

    def predict(self, features: pd.DataFrame, num_iteration: int | None = None) -> np.ndarray:
        return features["lag_1"].fillna(0).to_numpy() + 1


def test_recursive_forecast_feeds_on_its_own_predictions_not_on_actuals():
    fold = Fold(name="toy", train_end=30, valid_start=31, valid_end=30 + HORIZON)
    days = np.arange(1, fold.valid_end + 1)
    features = pd.DataFrame({"id": "A", "d": days, "sales": 5.0})
    for col in RECURSIVE_COLS:
        features[col] = 5.0
    in_valid = features["d"] >= fold.valid_start
    features.loc[in_valid, ["sales", *RECURSIVE_COLS]] = 1000.0

    forecast = predict_recursive_fold(
        _EchoModel(), features, fold, RECURSIVE_COLS, pd.Series(["A"])
    )
    np.testing.assert_array_equal(forecast[0], np.arange(6, 6 + HORIZON))