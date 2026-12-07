"""Final test: refit every frozen model on days <= TRAIN_END and score it ONCE on d_1914..d_1941.

Pre-registered before any test score was seen (see CLAUDE.md):
- main recipe: lgbm_lstm = 1/2 LightGBM seed ensemble + 1/2 LSTM seed ensemble,
  quantiles = negative binomial around that mean with the LSTM's k;
- also reported, never used to pick a model: seasonal naive and moving average 28 (Poisson
  quantiles), LightGBM (negative binomial, global k), LSTM, PatchTST, Chronos-2 univariate and
  with covariates, and the other ensembles of src/ensemble_models.py.
Configurations, seeds and weights are those of the backtest; nothing is tuned here.

Leakage guards: the models only receive `train` (days <= TRAIN_END) and the features built from
it (checked: no sales after TRAIN_END); the full sales table is only read by evaluate_fold, for
the actuals of the test window. Early stopping uses the last HORIZON training days, as in the
backtest. A model already scored on the test is skipped, so a crash can be resumed without
refitting (or re-looking at) what is done.

--smoke runs the same code on the recent_1 fold, inside the training days (the test window is
not read), with tiny budgets, one seed and 500 Chronos series, logged to a separate experiment.

Usage: python -m src.final_test --smoke --device mps
       python -m src.final_test --device mps
"""

import argparse
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from chronos import BaseChronosPipeline

from src import predict_chronos
from src.baselines import (
    fit_nbinom_dispersion,
    moving_average,
    nbinom_quantiles,
    poisson_quantiles,
    seasonal_naive,
)
from src.data import TRAIN_END, load_data, split_train_test
from src.ensemble_models import load_artifact
from src.evaluation import HORIZON, QUANTILES, Fold, evaluate_fold, make_folds
from src.features import FEATURE_SETS, FEATURES_PATH
from src.lstm_data import SeriesArrays, build_arrays, forecast_windows
from src.train_lgbm import MLFLOW_URI, PARAM_SETS, PARAMS, christmas_days, predict_stop_window
from src.train_lgbm import predict_fold as lgbm_predict
from src.train_lgbm import train_fold as lgbm_train
from src.train_lstm import CONFIG as LSTM_CONFIG
from src.train_lstm import ModelBuilder, build_lstm, pick_device
from src.train_lstm import predict as nn_predict
from src.train_lstm import train_fold as nn_train
from src.train_patchtst import CONFIG as PATCHTST_CONFIG
from src.train_patchtst import build_patchtst

EXPERIMENT = "final_test"
SMOKE_EXPERIMENT = "final_test_smoke"
SEEDS = (42, 7, 123)
LGBM_FEATURE_SET = "v1"
LGBM_PARAM_SET = "optuna_trial_017_p1.2"
MAIN_RECIPE = "lgbm_lstm"
TEST_FOLD = Fold("test", train_end=TRAIN_END, valid_start=TRAIN_END + 1, valid_end=TRAIN_END + HORIZON)
STAGES = ("baselines", "lgbm", "lstm", "patchtst", "chronos", "ensembles")
SMOKE_CHRONOS_SERIES = 500


@dataclass
class Context:
    sales: pd.DataFrame
    train: pd.DataFrame
    prices: pd.DataFrame
    calendar: pd.DataFrame
    fold: Fold
    seeds: tuple[int, ...]
    smoke: bool
    device: torch.device
    experiment: str
    rows: list[dict] = field(default_factory=list)
    _arrays: SeriesArrays | None = None

    @property
    def arrays(self) -> SeriesArrays:
        if self._arrays is None:
            self._arrays = build_arrays(self.train, self.prices, self.calendar)
            assert np.isnan(self._arrays.sales[:, TRAIN_END:]).all(), "sales after TRAIN_END in the arrays"
        return self._arrays


def finished_run_id(ctx: Context, run_name: str) -> str | None:
    """Id of the latest finished run with this name in the context's experiment, if any."""
    runs = mlflow.search_runs(
        experiment_names=[ctx.experiment],
        filter_string=f"attributes.run_name = '{run_name}' and attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
    )
    return None if runs.empty else str(runs["run_id"].iloc[0])


def already_scored(ctx: Context, run_name: str) -> bool:
    if ctx.smoke or finished_run_id(ctx, run_name) is None:
        return False
    print(f"{run_name}: already scored on {ctx.fold.name}, skipped")
    return True


def log_model(
    ctx: Context, run_name: str, mu: np.ndarray, quantiles: dict[float, np.ndarray],
    params: dict, artifacts: dict[str, np.ndarray], extra: dict[str, float] | None = None,
) -> dict[str, float]:
    """Score the forecasts on the context's fold and log params, scores and arrays to MLflow."""
    scores = evaluate_fold(ctx.sales, ctx.prices, ctx.calendar, ctx.fold, mu, quantiles)
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params | {"fold": ctx.fold.name, "main_recipe": MAIN_RECIPE, "smoke": ctx.smoke})
        mlflow.log_metrics(scores | (extra or {}))
        with tempfile.TemporaryDirectory() as tmp:
            stacked = np.stack([quantiles[q] for q in QUANTILES], axis=-1)
            for name, values in (artifacts | {"quantiles.npy": stacked}).items():
                path = Path(tmp) / name
                np.save(path, np.asarray(values, dtype=np.float32))
                mlflow.log_artifact(str(path))
    ctx.rows.append({"model": run_name, **scores})
    print(run_name, {name: round(value, 4) for name, value in scores.items()}, flush=True)
    return scores


def run_baselines(ctx: Context) -> None:
    days = np.arange(1, ctx.fold.train_end + 1)
    history = ctx.train[[f"d_{d}" for d in days]].to_numpy(dtype=np.float64)
    christmas = np.isin(days, christmas_days(ctx.calendar))
    forecasts = {
        "seasonal_naive": seasonal_naive(history),
        "moving_average_28": moving_average(history, excluded_days=christmas),
    }
    for name, mu in forecasts.items():
        if not already_scored(ctx, name):
            log_model(ctx, name, mu, poisson_quantiles(mu), {"model": name, "quantiles": "poisson"},
                      {"point_forecast.npy": mu})


def run_lgbm(ctx: Context) -> None:
    feature_cols = FEATURE_SETS[LGBM_FEATURE_SET]
    features = pd.read_parquet(
        FEATURES_PATH, columns=["id", "d", "sales", *feature_cols], filters=[("d", "<=", ctx.fold.valid_end)]
    )
    assert features.loc[features["d"] > TRAIN_END, "sales"].isna().all(), "test sales in the feature table"
    christmas = christmas_days(ctx.calendar)
    for seed in ctx.seeds:
        run_name = f"lgbm_seed{seed}"
        if already_scored(ctx, run_name):
            continue
        params = PARAMS | PARAM_SETS[LGBM_PARAM_SET] | {"seed": seed}
        if ctx.smoke:
            params |= {"num_iterations": 20}
        start = time.time()
        model = lgbm_train(features, ctx.fold, feature_cols, christmas, params)
        point = lgbm_predict(model, features, ctx.fold, feature_cols, ctx.train["id"])
        stop = predict_stop_window(model, features, ctx.fold, feature_cols, christmas)
        k = fit_nbinom_dispersion(stop["sales"].to_numpy(), stop["mean"].to_numpy())
        log_model(
            ctx, run_name, point, nbinom_quantiles(point, k),
            params | {"model": "lgbm", "feature_set": LGBM_FEATURE_SET, "param_set": LGBM_PARAM_SET},
            {"point_forecast.npy": point, "dispersion.npy": np.array(k)},
            {"nb_dispersion": k, "best_iteration": model.best_iteration,
             "train_minutes": (time.time() - start) / 60},
        )


def run_neural(ctx: Context, name: str, base_config: dict, build_model: ModelBuilder) -> None:
    config, max_batches = dict(base_config), None
    if ctx.smoke:
        config["max_epochs"], max_batches = 2, 20
    for seed in ctx.seeds:
        run_name = f"{name}_seed{seed}"
        if already_scored(ctx, run_name):
            continue
        start = time.time()
        model, history = nn_train(ctx.arrays, ctx.fold, config, seed, ctx.device, max_batches, build_model)
        series, origins = forecast_windows(ctx.arrays, ctx.fold.train_end)
        mu, k = nn_predict(model, ctx.arrays, series, origins, config["context"], ctx.device)
        best = min(history, key=lambda record: record["stop_loss"])
        log_model(
            ctx, run_name, mu, nbinom_quantiles(mu, k), config | {"model": name, "seed": seed},
            {"point_forecast.npy": mu, "dispersion.npy": k},
            {"best_epoch": best["epoch"], "best_stop_loss": best["stop_loss"],
             "train_minutes": (time.time() - start) / 60},
        )


def run_chronos(ctx: Context) -> None:
    variants = [False] if ctx.smoke else [False, True]
    names = {False: "chronos2_univariate", True: "chronos2_covariates"}
    variants = [v for v in variants if not already_scored(ctx, names[v])]
    if not variants:
        return
    pipeline = BaseChronosPipeline.from_pretrained(predict_chronos.MODEL_ID, device_map=str(ctx.device))
    levels = np.array(pipeline.quantiles, dtype=np.float64)
    mass = predict_chronos.probability_mass(levels)
    level_index = {round(float(q), 4): j for j, q in enumerate(levels)}
    n_series = len(ctx.arrays.sales)
    series = np.arange(SMOKE_CHRONOS_SERIES if ctx.smoke else n_series)
    future = slice(ctx.fold.train_end, ctx.fold.train_end + HORIZON)
    on_sale = np.isfinite(ctx.arrays.price[:, future])
    for covariates in variants:
        start = time.time()
        forecasts = np.zeros((n_series, len(levels), HORIZON), dtype=np.float32)
        forecasts[series] = predict_chronos.predict_fold(
            pipeline, ctx.arrays, ctx.fold, series, covariates, batch_size=256
        )
        mean, median, quantiles = predict_chronos.summarize(forecasts, on_sale, mass, level_index)
        median_wrmsse = evaluate_fold(ctx.sales, ctx.prices, ctx.calendar, ctx.fold, median, quantiles)["wrmsse"]
        log_model(
            ctx, names[covariates], mean, quantiles,
            {"model": predict_chronos.MODEL_ID, "covariates": covariates, "point_forecast": "quantile_mean"},
            {"point_forecast.npy": mean},
            {"median_wrmsse": median_wrmsse, "predict_minutes": (time.time() - start) / 60},
        )


def run_ensembles(ctx: Context) -> None:
    """Fixed equal-weight ensembles of the saved forecasts (same recipes as src/ensemble_models.py)."""

    def member_mean(prefix: str, artifact: str) -> np.ndarray:
        run_ids = [finished_run_id(ctx, f"{prefix}_seed{seed}") for seed in ctx.seeds]
        if None in run_ids:
            raise ValueError(f"missing finished {prefix} runs: run that stage first")
        return np.mean([load_artifact(run_id, artifact) for run_id in run_ids], axis=0)

    lgbm_mu, lgbm_k = member_mean("lgbm", "point_forecast.npy"), member_mean("lgbm", "dispersion.npy")
    lstm_mu, lstm_k = member_mean("lstm", "point_forecast.npy"), member_mean("lstm", "dispersion.npy")
    patch_mu, patch_k = member_mean("patchtst", "point_forecast.npy"), member_mean("patchtst", "dispersion.npy")
    neural_k = 0.5 * lstm_k + 0.5 * patch_k
    ensembles = {
        "lgbm_seeds": (lgbm_mu, lgbm_k),
        "lstm_seeds": (lstm_mu, lstm_k),
        "patchtst_seeds": (patch_mu, patch_k),
        "lgbm_lstm": (0.5 * lgbm_mu + 0.5 * lstm_mu, lstm_k),
        "lstm_patchtst": (0.5 * lstm_mu + 0.5 * patch_mu, neural_k),
        "lgbm_lstm_patchtst": ((lgbm_mu + lstm_mu + patch_mu) / 3, neural_k),
    }
    seeds = "_".join(map(str, ctx.seeds))
    for name, (mu, k) in ensembles.items():
        run_name = f"ensemble_{name}"
        if not already_scored(ctx, run_name):
            log_model(ctx, run_name, mu, nbinom_quantiles(mu, k),
                      {"model": "ensemble", "ensemble": name, "seeds": seeds, "is_main_recipe": name == MAIN_RECIPE},
                      {"point_forecast.npy": mu})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="recent_1 fold, tiny budgets, separate experiment")
    parser.add_argument("--device", default="auto", help="auto, cpu or mps")
    parser.add_argument("--stages", nargs="+", default=list(STAGES), choices=STAGES)
    args = parser.parse_args()

    sales, calendar, prices = load_data()
    train, _ = split_train_test(sales)
    fold = next(f for f in make_folds() if f.name == "recent_1") if args.smoke else TEST_FOLD
    ctx = Context(
        sales=sales, train=train, prices=prices, calendar=calendar, fold=fold,
        seeds=SEEDS[:1] if args.smoke else SEEDS, smoke=args.smoke, device=pick_device(args.device),
        experiment=SMOKE_EXPERIMENT if args.smoke else EXPERIMENT,
    )
    print(f"fold {fold}, seeds {ctx.seeds}, device {ctx.device}, experiment {ctx.experiment}")

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(ctx.experiment)
    runners = {
        "baselines": run_baselines,
        "lgbm": run_lgbm,
        "lstm": lambda c: run_neural(c, "lstm", LSTM_CONFIG, build_lstm),
        "patchtst": lambda c: run_neural(c, "patchtst", PATCHTST_CONFIG, build_patchtst),
        "chronos": run_chronos,
        "ensembles": run_ensembles,
    }
    for stage in args.stages:
        print(f"--- {stage}", flush=True)
        runners[stage](ctx)

    if ctx.rows:
        print(pd.DataFrame(ctx.rows).set_index("model").round(4).to_string())


if __name__ == "__main__":
    main()
