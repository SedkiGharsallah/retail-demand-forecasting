"""Backtest LightGBM (Tweedie, direct strategy) on the folds and log the runs to MLflow.

Usage: python -m src.train_lgbm --feature-set v1 --folds recent_1 one_year_before_test
"""

import argparse
import tempfile
import time
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd

from src.baselines import fit_nbinom_dispersion, nbinom_quantiles, poisson_quantiles
from src.data import TRAIN_END, load_data, split_train_test
from src.evaluation import HORIZON, Fold, evaluate_fold, make_folds
from src.features import FEATURE_SETS, FEATURES_PATH

ROOT = Path(__file__).resolve().parents[1]
MLFLOW_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
EXPERIMENT = "lightgbm_backtest"

PARAMS = {
    "objective": "tweedie",
    "tweedie_variance_power": 1.1,
    "metric": "tweedie",
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 0.1,
    "max_bin": 255,
    "seed": 42,
    "verbose": -1,
}
OPTUNA_TRIAL_017 = {
    "learning_rate": 0.020098,
    "num_leaves": 55,
    "min_data_in_leaf": 220,
    "feature_fraction": 0.845761,
    "bagging_fraction": 0.695659,
    "lambda_l2": 0.126941,
}
PARAM_SETS = {
    "default": {},
    "optuna_trial_017": OPTUNA_TRIAL_017,
    "optuna_trial_017_p1.2": OPTUNA_TRIAL_017 | {"tweedie_variance_power": 1.2},
    "optuna_trial_017_p1.3": OPTUNA_TRIAL_017 | {"tweedie_variance_power": 1.3},
}
NUM_BOOST_ROUND = 2000
EARLY_STOPPING_ROUNDS = 100


def christmas_days(calendar: pd.DataFrame) -> np.ndarray:
    """Day numbers of Dec 25 (stores closed)."""
    is_christmas = (calendar["date"].dt.month == 12) & (calendar["date"].dt.day == 25)
    return calendar.loc[is_christmas, "d"].str.removeprefix("d_").astype(int).to_numpy()


def split_rows(
    features: pd.DataFrame, fold: Fold, christmas: np.ndarray
) -> tuple[pd.Series, pd.Series]:
    """Masks of the fit rows and of the early-stopping rows (last HORIZON training days)."""
    day = features["d"]
    usable = features["sales"].notna() & ~day.isin(christmas)
    fit_rows = usable & (day <= fold.train_end - HORIZON)
    stop_rows = usable & (day > fold.train_end - HORIZON) & (day <= fold.train_end)
    return fit_rows, stop_rows


def train_fold(
    features: pd.DataFrame, fold: Fold, feature_cols: list[str], christmas: np.ndarray, params: dict,
) -> lgb.Booster:
    """Fit on days <= train_end - HORIZON, early-stop on the last HORIZON training days.

    The validation window of the fold is never used for early stopping.
    """
    fit_rows, stop_rows = split_rows(features, fold, christmas)

    fit_set = lgb.Dataset(
        features.loc[fit_rows, feature_cols], label=features.loc[fit_rows, "sales"]
    )
    stop_set = lgb.Dataset(
        features.loc[stop_rows, feature_cols],
        label=features.loc[stop_rows, "sales"],
        reference=fit_set,
    )
    return lgb.train(
        params,
        fit_set,
        num_boost_round=NUM_BOOST_ROUND,
        valid_sets=[stop_set],
        valid_names=["early_stopping"],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS), lgb.log_evaluation(100)],
    )


def predict_fold(
    model: lgb.Booster,
    features: pd.DataFrame,
    fold: Fold,
    feature_cols: list[str],
    series_ids: pd.Series,
) -> np.ndarray:
    """Point forecast (n_series x HORIZON) in the order of series_ids, 0 for series not on sale."""
    rows = (features["d"] >= fold.valid_start) & (features["d"] <= fold.valid_end)
    valid = features.loc[rows, ["id", "d", *feature_cols]]
    predictions = model.predict(valid[feature_cols], num_iteration=model.best_iteration)

    series_idx = pd.Index(series_ids.astype(str)).get_indexer(valid["id"].astype(str))
    assert (series_idx >= 0).all(), "unknown series id in the feature table"
    day_idx = valid["d"].to_numpy().astype(int) - fold.valid_start

    forecast = np.zeros((len(series_ids), HORIZON))
    forecast[series_idx, day_idx] = predictions
    return forecast


def predict_stop_window(
    model: lgb.Booster,
    features: pd.DataFrame,
    fold: Fold,
    feature_cols: list[str],
    christmas: np.ndarray,
) -> pd.DataFrame:
    """Mean forecast and actual sales on the early-stopping window (last HORIZON training days).

    Used to fit the negative binomial dispersion, never the validation window.
    """
    _, stop_rows = split_rows(features, fold, christmas)
    stop = features.loc[stop_rows, ["id", "d", "sales"]].copy()
    stop["mean"] = model.predict(
        features.loc[stop_rows, feature_cols], num_iteration=model.best_iteration
    )
    return stop


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--param-set", default="default", choices=sorted(PARAM_SETS))
    parser.add_argument("--feature-set", default="v1", choices=sorted(FEATURE_SETS))
    parser.add_argument("--folds", nargs="+", default=None, help="fold names (default: all)")
    parser.add_argument("--seed", type=int, default=PARAMS["seed"])
    args = parser.parse_args()
    
    feature_cols = FEATURE_SETS[args.feature_set]
    params = PARAMS | PARAM_SETS[args.param_set] | {"seed": args.seed}
    folds = [f for f in make_folds() if args.folds is None or f.name in args.folds]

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
    rows = []
    with mlflow.start_run(run_name = f"lgbm_tweedie_{args.feature_set}_{args.param_set}_seed{args.seed}"):
        mlflow.log_params(params | {
            "feature_set": args.feature_set,
            "param_set": args.param_set,
            "num_boost_round": NUM_BOOST_ROUND,
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "folds": ",".join(f.name for f in folds),
        })
        for fold in folds:
            with mlflow.start_run(run_name=fold.name, nested=True):
                start = time.time()
                model = train_fold(features, fold, feature_cols, christmas, params)
                point = predict_fold(model, features, fold, feature_cols, train["id"])
                stop = predict_stop_window(model, features, fold, feature_cols, christmas)
                dispersion = fit_nbinom_dispersion(stop["sales"].to_numpy(), stop["mean"].to_numpy())
                scores = evaluate_fold(train, prices, calendar, fold, point, poisson_quantiles(point))
                nb_scores = evaluate_fold(
                    train, prices, calendar, fold, point, nbinom_quantiles(point, dispersion)
                )
                nb_scores = {f"nb_{name}": value for name, value in nb_scores.items() if name != "wrmsse"}

                mlflow.log_params(
                    {"fold": fold.name, "feature_set": args.feature_set,"param_set": args.param_set, "seed": args.seed}
                )
                mlflow.log_metrics(scores | nb_scores | {
                    "nb_dispersion": dispersion,
                    "best_iteration": model.best_iteration,
                    "train_minutes": (time.time() - start) / 60,
                })
                with tempfile.TemporaryDirectory() as tmp:
                    forecast_path = Path(tmp) / "point_forecast.npy"
                    np.save(forecast_path, point.astype(np.float32))
                    mlflow.log_artifact(str(forecast_path))
                    stop_path = Path(tmp) / "stop_forecast.parquet"
                    stop.to_parquet(stop_path, index=False)
                    mlflow.log_artifact(str(stop_path))
                importance = pd.Series(
                    model.feature_importance("gain"), index=model.feature_name()
                ).sort_values(ascending=False)
                mlflow.log_text(importance.to_string(), "feature_importance_gain.txt")

                rows.append({
                    "fold": fold.name, **scores, **nb_scores, "nb_dispersion": dispersion,
                    "best_iteration": model.best_iteration,
                })
                print(fold.name, {k: round(v, 3) for k, v in (scores | nb_scores).items()})

        results = pd.DataFrame(rows)
        mean_scores = results.drop(columns="fold").mean()
        mlflow.log_metrics({f"mean_{name}": value for name, value in mean_scores.items()})
        print(results.round(3).to_string(index=False))


if __name__ == "__main__":
    main()