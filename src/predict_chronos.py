"""Zero-shot Chronos-2 forecasts on the backtest folds, logged to MLflow (no training, no seed).

For each series the context is its sales from the launch day to the fold's train_end, with
Christmas days set to NaN (missing). Chronos-2 returns 21 quantile levels for each of the
HORIZON days. Point forecast for the WRMSSE: the mean of the predictive distribution,
approximated from the quantiles (each level weighted by the probability mass around it).
The library's own point forecast is the median; its WRMSSE is logged as `median_wrmsse`.

Optional known covariates (--covariates): shelf price, SNAP, event flag and weekday, past and future.
Series launched after train_end have no history: their forecast is 0.

Usage: python -m src.predict_chronos --folds recent_1 --max-series 1000 --device mps   (timing only)
       python -m src.predict_chronos --device mps
       python -m src.predict_chronos --device mps --covariates
"""

import argparse
import tempfile
import time
from pathlib import Path

import mlflow
import numpy as np
import torch
from chronos import BaseChronosPipeline

from src.data import load_data, split_train_test
from src.evaluation import HORIZON, QUANTILES, Fold, evaluate_fold, make_folds
from src.lstm_data import CHRISTMAS_COL, SeriesArrays, build_arrays
from src.train_lgbm import MLFLOW_URI

EXPERIMENT = "chronos_backtest"
MODEL_ID = "amazon/chronos-2"
CHUNK_SIZE = 2048
WEEKDAY_COLS = slice(0, 7)
EVENT_COLS = slice(10, 14)


def probability_mass(levels: np.ndarray) -> np.ndarray:
    """Weight of each quantile level: (tau[j+1] - tau[j-1]) / 2 with tau = 0 and 1 at the ends, normalized."""
    padded = np.concatenate([[0.0], levels, [1.0]])
    mass = (padded[2:] - padded[:-2]) / 2
    return mass / mass.sum()


def summarize(
    forecasts: np.ndarray, on_sale: np.ndarray, mass: np.ndarray, level_index: dict[float, int]
) -> tuple[np.ndarray, np.ndarray, dict[float, np.ndarray]]:
    """Mean (quantile-weighted), median and QUANTILES of n_series x n_levels x HORIZON forecasts,
    each n_series x HORIZON and 0 on days the item is not on sale."""
    mean = np.where(on_sale, np.einsum("l,nlh->nh", mass, forecasts), 0.0)
    median = np.where(on_sale, forecasts[:, level_index[0.5]], 0.0)
    quantiles = {q: np.where(on_sale, forecasts[:, level_index[q]], 0.0) for q in QUANTILES}
    return mean, median, quantiles


def series_inputs(arrays: SeriesArrays, i: int, train_end: int, covariates: bool) -> np.ndarray | dict:
    """Context of series i: days launch_day..train_end (columns launch_day - 1 .. train_end - 1)."""
    past = slice(arrays.launch_day[i] - 1, train_end)
    target = arrays.sales[i, past].astype(np.float32)
    target[arrays.calendar[past, CHRISTMAS_COL] == 1] = np.nan
    if not covariates:
        return target

    future = slice(train_end, train_end + HORIZON)

    def known(cols: slice) -> dict[str, np.ndarray]:
        calendar = arrays.calendar[cols]
        return {
            "price": arrays.price[i, cols].astype(np.float32),
            "snap": arrays.snap[i, cols].astype(np.float32),
            "event": calendar[:, EVENT_COLS].any(axis=1).astype(np.float32),
            "weekday": calendar[:, WEEKDAY_COLS].argmax(axis=1).astype(str),
        }

    return {"target": target, "past_covariates": known(past), "future_covariates": known(future)}


def predict_fold(
    pipeline: BaseChronosPipeline, arrays: SeriesArrays, fold: Fold, series: np.ndarray,
    covariates: bool, batch_size: int,
) -> np.ndarray:
    """Quantile forecasts, n_series x n_levels x HORIZON, sorted along the levels (Chronos-2 quantiles
    can cross) and clipped at 0; 0 for series without history."""
    n_levels = len(pipeline.quantiles)
    forecasts = np.zeros((len(series), n_levels, HORIZON), dtype=np.float32)
    launched = np.flatnonzero(arrays.launch_day[series] <= fold.train_end)
    for start in range(0, len(launched), CHUNK_SIZE):
        rows = launched[start : start + CHUNK_SIZE]
        inputs = [series_inputs(arrays, series[r], fold.train_end, covariates) for r in rows]
        predictions = pipeline.predict(inputs, prediction_length=HORIZON, batch_size=batch_size)
        forecasts[rows] = torch.stack([p[0] for p in predictions]).float().cpu().numpy()
        print(f"{fold.name}: {min(start + CHUNK_SIZE, len(launched))}/{len(launched)} series", flush=True)
    crossing = float(np.mean(np.any(np.diff(forecasts, axis=1) < 0, axis=1)))
    print(f"{fold.name}: {crossing:.2%} of series x days with crossing quantiles (sorted)")
    return np.clip(np.sort(forecasts, axis=1), 0.0, None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", nargs="+", default=None, help="fold names (default: all)")
    parser.add_argument("--device", default="cpu", help="cpu or mps")
    parser.add_argument("--covariates", action="store_true")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-series", type=int, default=None, help="timing check on the first series, no scores")
    args = parser.parse_args()

    sales, calendar, prices = load_data()
    train, _ = split_train_test(sales)
    del sales
    arrays = build_arrays(train, prices, calendar)
    folds = [f for f in make_folds() if args.folds is None or f.name in args.folds]

    pipeline = BaseChronosPipeline.from_pretrained(MODEL_ID, device_map=args.device)
    levels = np.array(pipeline.quantiles, dtype=np.float64)
    mass = probability_mass(levels)
    level_index = {round(float(q), 4): j for j, q in enumerate(levels)}

    if args.max_series is not None:
        series = np.arange(args.max_series)
        for fold in folds:
            start = time.time()
            predict_fold(pipeline, arrays, fold, series, args.covariates, args.batch_size)
            seconds = time.time() - start
            print(f"{fold.name}: {seconds:.1f} s for {len(series)} series "
                  f"-> about {seconds * len(arrays.sales) / len(series) / 60:.1f} min for all series")
        return

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)
    variant = "covariates" if args.covariates else "univariate"
    series = np.arange(len(arrays.sales))
    with mlflow.start_run(run_name=f"chronos2_{variant}"):
        mlflow.log_params({"model": MODEL_ID, "variant": variant, "device": args.device,
                           "batch_size": args.batch_size, "point_forecast": "quantile_mean"})
        rows = []
        for fold in folds:
            with mlflow.start_run(run_name=fold.name, nested=True):
                start = time.time()
                forecasts = predict_fold(pipeline, arrays, fold, series, args.covariates, args.batch_size)
                minutes = (time.time() - start) / 60

                future = slice(fold.train_end, fold.train_end + HORIZON)
                on_sale = np.isfinite(arrays.price[:, future])
                mean, median, quantiles = summarize(forecasts, on_sale, mass, level_index)

                scores = evaluate_fold(train, prices, calendar, fold, mean, quantiles)
                scores["median_wrmsse"] = evaluate_fold(train, prices, calendar, fold, median, quantiles)["wrmsse"]
                mlflow.log_params({"fold": fold.name})
                mlflow.log_metrics(scores | {"predict_minutes": minutes})
                with tempfile.TemporaryDirectory() as tmp:
                    stacked = np.stack([quantiles[q] for q in QUANTILES], axis=-1)
                    for name, values in (("point_forecast.npy", mean), ("quantiles.npy", stacked)):
                        path = Path(tmp) / name
                        np.save(path, values.astype(np.float32))
                        mlflow.log_artifact(str(path))

                rows.append(scores)
                print(fold.name, {name: round(value, 4) for name, value in scores.items()}, f"{minutes:.1f} min")

        means = {f"mean_{name}": float(np.mean([row[name] for row in rows])) for name in rows[0]}
        mlflow.log_metrics(means)
        print(means)


if __name__ == "__main__":
    main()
