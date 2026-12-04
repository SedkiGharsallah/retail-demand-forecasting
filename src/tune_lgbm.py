"""Tune direct LightGBM v1 on the development backtest folds."""

import argparse
from statistics import mean

import mlflow
import optuna
import pandas as pd

from src.baselines import poisson_quantiles
from src.data import load_data, split_train_test
from src.evaluation import Fold, evaluate_fold, make_folds
from src.features import FEATURES_PATH, FEATURE_SETS
from src.train_lgbm import (
    MLFLOW_URI,
    PARAMS,
    christmas_days,
    predict_fold,
    train_fold,
)


def evaluate_lgbm_fold(
    params: dict,
    fold: Fold,
    features: pd.DataFrame,
    feature_cols: list[str],
    train: pd.DataFrame,
    prices: pd.DataFrame,
    calendar: pd.DataFrame,
) -> float:
    """Train and score one configuration on one validation fold."""
    christmas = christmas_days(calendar)
    model = train_fold(features, fold, feature_cols, christmas, params)
    point = predict_fold(model, features, fold, feature_cols, train["id"])

    quantiles = poisson_quantiles(point)
    scores = evaluate_fold(train, prices, calendar, fold, point, quantiles)
    return float(scores["wrmsse"])


def main() -> None:
    available_folds = make_folds()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument(
        "--folds", nargs="+", choices=[fold.name for fold in available_folds]
    )
    parser.add_argument("--seed", type=int, default=PARAMS["seed"])
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be at least 1")

    folds = [
        fold for fold in available_folds
        if args.folds is None or fold.name in args.folds
    ]
    feature_cols = FEATURE_SETS["v1"]
    base_params = PARAMS | {"seed": args.seed}

    sales, calendar, prices = load_data()
    train, _ = split_train_test(sales)
    del sales

    features = pd.read_parquet(
        FEATURES_PATH,
        columns=["id", "d", "sales", *feature_cols],
        filters=[("d", "<=", max(fold.valid_end for fold in folds))],
    )

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=4),
    )
    study.enqueue_trial({
        name: base_params[name]
        for name in (
            "num_leaves",
            "min_data_in_leaf",
            "learning_rate",
            "lambda_l2",
            "feature_fraction",
            "bagging_fraction",
        )
    })

    def objective(trial: optuna.Trial) -> float:
        tuned_params = {
            "num_leaves": trial.suggest_int("num_leaves", 31, 191),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 50, 500, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.10, log=True),
            "lambda_l2": trial.suggest_float("lambda_l2", 0.01, 3.0, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.65, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.65, 1.0),
        }
        params = base_params | tuned_params
        fold_scores = []

        with mlflow.start_run(run_name=f"trial_{trial.number:03d}", nested=True):
            mlflow.log_params(tuned_params)

            for fold in folds:
                score = evaluate_lgbm_fold(
                    params, fold, features, feature_cols, train, prices, calendar
                )
                fold_scores.append(score)
                mlflow.log_metric(f"wrmsse_{fold.name}", score)
                print(f"Trial {trial.number} | {fold.name} | WRMSSE {score:.4f}")

            mean_wrmsse = mean(fold_scores)
            mlflow.log_metric("mean_wrmsse", mean_wrmsse)

        return mean_wrmsse

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("lightgbm_optuna_v1")

    with mlflow.start_run(run_name=f"direct_v1_optuna_seed{args.seed}"):
        mlflow.log_params({
            **base_params,
            "feature_set": "v1",
            "folds": ",".join(fold.name for fold in folds),
            "n_trials": args.trials,
        })

        study.optimize(objective, n_trials=args.trials, n_jobs=1)

        baseline_wrmsse = study.trials[0].value
        mlflow.log_metrics({
            "baseline_wrmsse": baseline_wrmsse,
            "best_wrmsse": study.best_value,
        })
        mlflow.log_params({
            f"best_{name}": value for name, value in study.best_params.items()
        })

    print(f"\nBaseline WRMSSE: {baseline_wrmsse:.4f}")
    print(f"Best WRMSSE:     {study.best_value:.4f}")
    print(f"Best parameters: {study.best_params}")


if __name__ == "__main__":
    main()