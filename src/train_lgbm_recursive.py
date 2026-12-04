"""Backtest LightGBM with recursive one-day forecasts."""

import argparse

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd

from src.baselines import poisson_quantiles
from src.data import TRAIN_END, load_data, split_train_test
from src.evaluation import Fold, evaluate_fold, make_folds
from src.features import FEATURES_PATH, FEATURES_RECURSIVE_V1, FEATURES_RECURSIVE_V2
from src.train_lgbm import EXPERIMENT, MLFLOW_URI, PARAMS, christmas_days, train_fold

FEATURE_SETS = {
    "recursive_v1": FEATURES_RECURSIVE_V1,
    "recursive_v2": FEATURES_RECURSIVE_V2,
}


def predict_recursive_fold(
    model: lgb.Booster,
    features: pd.DataFrame,
    fold: Fold,
    feature_cols: list[str],
    series_ids: pd.Series,
) -> np.ndarray:
    """Predict each day using actual training sales and earlier predictions."""
    series_index = pd.Index(series_ids.astype(str))
    horizon = fold.valid_end - fold.valid_start + 1
    forecast = np.zeros((len(series_index), horizon), dtype=np.float64)

    recent_days = 7
    history_days = range(fold.train_end - recent_days + 1, fold.train_end + 1)
    past = features.loc[features["d"].isin(history_days), ["id", "d", "sales"]].copy()
    past["id"] = past["id"].astype(str)
    last_sales = past.pivot(index="id", columns="d", values="sales").reindex(
        index=series_index, columns=history_days
    )

    history = np.full((len(series_index), recent_days + horizon), np.nan, dtype=np.float32)
    history[:, :recent_days] = last_sales.to_numpy(dtype=np.float32)

    valid = features.loc[
        features["d"].between(fold.valid_start, fold.valid_end), ["id", "d", *feature_cols]
    ]

    for step, day in enumerate(range(fold.valid_start, fold.valid_end + 1)):
        day_rows = valid.loc[valid["d"].eq(day)].copy()
        if day_rows.empty:
            continue

        series_idx = series_index.get_indexer(day_rows["id"].astype(str))
        if (series_idx < 0).any():
            raise ValueError(f"Unknown series ID on day {day}")

        window = history[series_idx, step : step + recent_days]
        day_rows["lag_1"] = window[:, -1]
        day_rows["lag_7"] = window[:, 0]

        observed = np.sum(~np.isnan(window), axis=1)
        recent_mean = np.full(len(day_rows), np.nan, dtype=np.float32)
        np.divide(
            np.nansum(window, axis=1, dtype=np.float64),
            observed,
            out=recent_mean,
            where=observed > 0,
        )
        day_rows["rolling_mean_7_lag1"] = recent_mean

        predictions = model.predict(day_rows[feature_cols], num_iteration=model.best_iteration)
        forecast[series_idx, step] = predictions
        history[series_idx, recent_days + step] = predictions

    return forecast


def main() -> None:
    available_folds = make_folds()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-set", choices=FEATURE_SETS, default="recursive_v1")
    parser.add_argument("--folds", nargs="+", choices=[fold.name for fold in available_folds])
    parser.add_argument("--seed", type=int, default=PARAMS["seed"])
    args = parser.parse_args()

    feature_cols = FEATURE_SETS[args.feature_set]
    params = PARAMS | {"seed": args.seed}
    folds = [fold for fold in available_folds if args.folds is None or fold.name in args.folds]

    sales, calendar, prices = load_data()
    train, _ = split_train_test(sales)
    del sales
    christmas = christmas_days(calendar)
    features = pd.read_parquet(
        FEATURES_PATH,
        columns=["id", "d", "sales", *feature_cols],
        filters=[("d", "<=", TRAIN_END)],
    )

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"lgbm_tweedie_{args.feature_set}_seed{args.seed}"):
        mlflow.log_params(params | {"feature_set": args.feature_set, "strategy": "recursive"})
        fold_scores = []
        for fold in folds:
            with mlflow.start_run(run_name=fold.name, nested=True):
                model = train_fold(features, fold, feature_cols, christmas, params)
                point = predict_recursive_fold(model, features, fold, feature_cols, train["id"])
                scores = evaluate_fold(train, prices, calendar, fold, point, poisson_quantiles(point))

                mlflow.log_params(
                    {"fold": fold.name, "feature_set": args.feature_set, "seed": args.seed}
                )
                mlflow.log_metrics(scores | {"best_iteration": model.best_iteration})
                fold_scores.append({"fold": fold.name, **scores})

        results = pd.DataFrame(fold_scores).set_index("fold")
        mlflow.log_metrics({f"mean_{key}": score for key, score in results.mean().items()})
        print(results.round(3).to_string())


if __name__ == "__main__":
    main()