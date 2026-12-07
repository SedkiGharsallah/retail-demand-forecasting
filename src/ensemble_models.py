"""Seed ensembles of LightGBM, the LSTM and PatchTST, and their combinations, on the backtest folds.

Reads the saved forecasts of finished runs, so no model is refit. Each ensemble averages the
means mu of its members with fixed equal weights, set before looking at the ensemble scores.
Quantiles: negative binomial around the ensemble mean, with
- lgbm_seeds: the mean over seeds of the global k fitted on the early-stopping window;
- lstm_seeds and lgbm_lstm: the mean over seeds of the LSTM's k (one per series and day);
- with --patchtst: patchtst_seeds uses PatchTST's k; lstm_patchtst (1/2 + 1/2) and
  lgbm_lstm_patchtst (1/3 each) use the mean of the LSTM's and PatchTST's k.
  These weights were fixed before any PatchTST result was seen.

Usage: python -m src.ensemble_models --seeds 42 7 123
       python -m src.ensemble_models --seeds 42 7 123 --patchtst
"""

import argparse

import mlflow
import numpy as np
import pandas as pd

from src.baselines import nbinom_quantiles
from src.data import load_data, split_train_test
from src.evaluation import evaluate_fold, make_folds
from src.train_lgbm import EXPERIMENT as LGBM_EXPERIMENT
from src.train_lgbm import MLFLOW_URI
from src.train_lstm import CONFIG
from src.train_lstm import EXPERIMENT as LSTM_EXPERIMENT
from src.train_patchtst import CONFIG as PATCHTST_CONFIG
from src.train_patchtst import EXPERIMENT as PATCHTST_EXPERIMENT

EXPERIMENT = "ensemble_backtest"
LGBM_RUN = "lgbm_tweedie_v1_optuna_trial_017_p1.2_seed{seed}"


def fold_runs(experiment: str, run_name: str) -> pd.DataFrame:
    """Child runs (indexed by fold name) of the latest finished parent run with this name."""
    parents = mlflow.search_runs(
        experiment_names=[experiment],
        filter_string=f"attributes.run_name = '{run_name}' and attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
    )
    if parents.empty:
        raise ValueError(f"no finished run named {run_name} in {experiment}")
    children = mlflow.search_runs(
        experiment_names=[experiment],
        filter_string=f"tags.mlflow.parentRunId = '{parents['run_id'].iloc[0]}'",
    )
    return children.set_index("params.fold")


def load_artifact(run_id: str, name: str) -> np.ndarray:
    path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=name)
    return np.load(path).astype(np.float64)


def mean_artifact(runs: list[pd.DataFrame], fold: str, name: str) -> np.ndarray:
    return np.mean([load_artifact(r.loc[fold, "run_id"], name) for r in runs], axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123])
    parser.add_argument("--context", type=int, default=CONFIG["context"])
    parser.add_argument("--hidden-size", type=int, default=CONFIG["hidden_size"])
    parser.add_argument("--patchtst", action="store_true", help="add the PatchTST ensembles")
    args = parser.parse_args()

    mlflow.set_tracking_uri(MLFLOW_URI)
    lstm_tag = f"h{args.hidden_size}_c{args.context}"
    patchtst_tag = "p{patch_len}_s{stride}_d{d_model}_c{context}".format(**PATCHTST_CONFIG)
    tag = f"{lstm_tag}_{patchtst_tag}" if args.patchtst else lstm_tag
    lgbm = [fold_runs(LGBM_EXPERIMENT, LGBM_RUN.format(seed=seed)) for seed in args.seeds]
    lstm = [fold_runs(LSTM_EXPERIMENT, f"lstm_nb_{lstm_tag}_seed{seed}") for seed in args.seeds]
    patchtst = [
        fold_runs(PATCHTST_EXPERIMENT, f"patchtst_nb_{patchtst_tag}_seed{seed}") for seed in args.seeds
    ] if args.patchtst else []

    sales, calendar, prices = load_data()
    train, _ = split_train_test(sales)
    del sales

    rows = []
    for fold in make_folds():
        lgbm_mu = mean_artifact(lgbm, fold.name, "point_forecast.npy")
        lgbm_k = float(np.mean([r.loc[fold.name, "metrics.nb_dispersion"] for r in lgbm]))
        lstm_mu = mean_artifact(lstm, fold.name, "point_forecast.npy")
        lstm_k = mean_artifact(lstm, fold.name, "dispersion.npy")
        ensembles = {
            "lgbm_seeds": (lgbm_mu, lgbm_k),
            "lstm_seeds": (lstm_mu, lstm_k),
            "lgbm_lstm": (0.5 * lgbm_mu + 0.5 * lstm_mu, lstm_k),
        }
        if args.patchtst:
            patchtst_mu = mean_artifact(patchtst, fold.name, "point_forecast.npy")
            patchtst_k = mean_artifact(patchtst, fold.name, "dispersion.npy")
            neural_k = 0.5 * lstm_k + 0.5 * patchtst_k
            ensembles |= {
                "patchtst_seeds": (patchtst_mu, patchtst_k),
                "lstm_patchtst": (0.5 * lstm_mu + 0.5 * patchtst_mu, neural_k),
                "lgbm_lstm_patchtst": ((lgbm_mu + lstm_mu + patchtst_mu) / 3, neural_k),
            }
        for name, (mu, k) in ensembles.items():
            scores = evaluate_fold(train, prices, calendar, fold, mu, nbinom_quantiles(mu, k))
            rows.append({"ensemble": name, "fold": fold.name, **scores})
            print(name, fold.name, {key: round(value, 4) for key, value in scores.items()})

    table = pd.DataFrame(rows)
    seeds = "_".join(map(str, args.seeds))
    mlflow.set_experiment(EXPERIMENT)
    for name, group in table.groupby("ensemble", sort=False):
        with mlflow.start_run(run_name=f"{name}_{tag}_{seeds}"):
            mlflow.log_params({"ensemble": name, "seeds": seeds, "lstm_config": lstm_tag}
                              | ({"patchtst_config": patchtst_tag} if args.patchtst else {}))
            for row in group.to_dict("records"):
                with mlflow.start_run(run_name=row["fold"], nested=True):
                    mlflow.log_param("fold", row["fold"])
                    mlflow.log_metrics({key: row[key] for key in group.columns[2:]})
            mlflow.log_metrics({f"mean_{key}": float(group[key].mean()) for key in group.columns[2:]})

    for metric in ("wrmsse", "wspl"):
        pivot = table.pivot(index="fold", columns="ensemble", values=metric)
        pivot.loc["mean"] = pivot.mean()
        print(f"\n{metric}\n{pivot.round(4)}")


if __name__ == "__main__":
    main()