"""Average the LSTM forecasts of several seeds per fold (seed ensemble) and score them.

Reads the point_forecast.npy and dispersion.npy artifacts of finished lstm_backtest runs,
so no model is refit. Quantiles: negative binomial around the mean mu with the mean k
(a simple approximation of the mixture of the seeds' distributions).

Usage: python -m src.ensemble_lstm --seeds 42 7 123
"""

import argparse
import tempfile
from pathlib import Path

import mlflow
import numpy as np

from src.baselines import nbinom_quantiles
from src.data import load_data, split_train_test
from src.evaluation import evaluate_fold, make_folds
from src.train_lgbm import MLFLOW_URI
from src.train_lstm import CONFIG, EXPERIMENT


def fold_forecasts(run_name: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{fold name: (mean, dispersion)} from the latest finished parent run with this name."""
    parents = mlflow.search_runs(
        experiment_names=[EXPERIMENT],
        filter_string=f"attributes.run_name = '{run_name}' and attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
    )
    if parents.empty:
        raise ValueError(f"no finished run named {run_name}")
    children = mlflow.search_runs(
        experiment_names=[EXPERIMENT],
        filter_string=f"tags.mlflow.parentRunId = '{parents['run_id'].iloc[0]}'",
    )
    forecasts = {}
    for run_id, fold in zip(children["run_id"], children["params.fold"]):
        mu, k = (
            np.load(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=name))
            for name in ("point_forecast.npy", "dispersion.npy")
        )
        forecasts[fold] = (mu.astype(np.float64), k.astype(np.float64))
    return forecasts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123])
    args = parser.parse_args()

    mlflow.set_tracking_uri(MLFLOW_URI)
    prefix = f"lstm_nb_h{CONFIG['hidden_size']}_c{CONFIG['context']}"
    per_seed = [fold_forecasts(f"{prefix}_seed{seed}") for seed in args.seeds]

    sales, calendar, prices = load_data()
    train, _ = split_train_test(sales)
    del sales

    mlflow.set_experiment(EXPERIMENT)
    seeds = "_".join(map(str, args.seeds))
    with mlflow.start_run(run_name=f"{prefix}_ensemble_{seeds}"):
        mlflow.log_params({"seeds": seeds, "ensemble": "mean_mu_mean_k"})
        rows = []
        for fold in make_folds():
            mu = np.mean([forecasts[fold.name][0] for forecasts in per_seed], axis=0)
            k = np.mean([forecasts[fold.name][1] for forecasts in per_seed], axis=0)
            scores = evaluate_fold(train, prices, calendar, fold, mu, nbinom_quantiles(mu, k))
            with mlflow.start_run(run_name=fold.name, nested=True):
                mlflow.log_params({"fold": fold.name, "seeds": seeds})
                mlflow.log_metrics(scores)
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "point_forecast.npy"
                    np.save(path, mu.astype(np.float32))
                    mlflow.log_artifact(str(path))
            rows.append(scores)
            print(fold.name, {name: round(value, 4) for name, value in scores.items()})

        means = {f"mean_{name}": float(np.mean([row[name] for row in rows])) for name in rows[0]}
        mlflow.log_metrics(means)
        print(means)


if __name__ == "__main__":
    main()