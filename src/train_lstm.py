"""Backtest the LSTM forecaster (negative binomial head) on the folds and log the runs to MLflow.

Usage: python -m src.train_lstm --smoke              (one fold, a few batches: pipeline + timing)
       python -m src.train_lstm --seed 42 --device mps
"""

import argparse
import copy
import math
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import mlflow
import numpy as np
import torch
from torch import nn

from src.baselines import nbinom_quantiles
from src.data import load_data, split_train_test
from src.evaluation import Fold, evaluate_fold, make_folds
from src.lstm import LSTMForecaster, negative_binomial_nll
from src.lstm_data import (
    SeriesArrays,
    build_arrays,
    forecast_windows,
    make_batch,
    sample_training_windows,
    stop_windows,
)
from src.train_lgbm import MLFLOW_URI

EXPERIMENT = "lstm_backtest"
SMOKE_EXPERIMENT = "lstm_smoke"
EVAL_BATCH_SIZE = 4096
CONFIG = {
    "context": 112,
    "hidden_size": 64,
    "num_layers": 2,
    "dropout": 0.1,
    "head_size": 64,
    "lr": 1e-3,
    "batch_size": 512,
    "windows_per_epoch": 200_000,
    "max_epochs": 50,
    "patience": 5,
    "grad_clip": 1.0,
    "min_origin": 1000,
    "min_history": 28,
}


def pick_device(name: str) -> torch.device:
    if name == "auto":
        name = "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(name)


def to_tensors(batch: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    return {name: torch.as_tensor(values).to(device) for name, values in batch.items()}


def forward(model: nn.Module, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    return model(batch["past"], batch["future"], batch["static"], batch["scale"])


@torch.no_grad()
def evaluate_loss(
    model: nn.Module, arrays: SeriesArrays, series: np.ndarray, origins: np.ndarray,
    context: int, device: torch.device,
) -> float:
    """Negative log-likelihood over all masked cells of the given windows."""
    model.eval()
    total, count = 0.0, 0.0
    for start in range(0, len(series), EVAL_BATCH_SIZE):
        chunk = slice(start, start + EVAL_BATCH_SIZE)
        batch = to_tensors(make_batch(arrays, series[chunk], origins[chunk], context), device)
        mu, k = forward(model, batch)
        n_cells = batch["mask"].sum().item()
        total += negative_binomial_nll(batch["y"], mu, k, batch["mask"]).item() * n_cells
        count += n_cells
    return total / max(count, 1.0)


@torch.no_grad()
def predict(
    model: nn.Module, arrays: SeriesArrays, series: np.ndarray, origins: np.ndarray,
    context: int, device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and dispersion (n_windows x HORIZON); the mean is 0 on days the item is not on sale."""
    model.eval()
    means, dispersions = [], []
    for start in range(0, len(series), EVAL_BATCH_SIZE):
        chunk = slice(start, start + EVAL_BATCH_SIZE)
        batch = make_batch(arrays, series[chunk], origins[chunk], context)
        mu, k = forward(model, to_tensors(batch, device))
        means.append(np.where(batch["future_on_sale"], mu.cpu().numpy(), 0.0))
        dispersions.append(k.cpu().numpy())
    return np.concatenate(means).astype(np.float64), np.concatenate(dispersions).astype(np.float64)


def build_lstm(arrays: SeriesArrays, config: dict) -> LSTMForecaster:
    return LSTMForecaster(
        arrays.n_past_features, arrays.n_future_features, arrays.cardinalities,
        hidden_size=config["hidden_size"], num_layers=config["num_layers"],
        dropout=config["dropout"], head_size=config["head_size"],
    )


ModelBuilder = Callable[[SeriesArrays, dict], nn.Module]


def train_fold(
    arrays: SeriesArrays, fold: Fold, config: dict, seed: int, device: torch.device,
    max_batches: int | None = None, build_model: ModelBuilder = build_lstm,
) -> tuple[nn.Module, list[dict]]:
    """Fit on windows whose targets end before the last HORIZON training days, early-stop on them.

    The fold's validation window is never used. Returns the weights of the best epoch.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = build_model(arrays, config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    stop_series, stop_origins = stop_windows(arrays, fold.train_end)

    best_loss, best_state, wait, history = math.inf, None, 0, []
    for epoch in range(1, config["max_epochs"] + 1):
        start = time.time()
        model.train()
        series, origins = sample_training_windows(
            arrays, fold.train_end, config["windows_per_epoch"], rng,
            config["min_origin"], config["min_history"],
        )
        n_batches = math.ceil(len(series) / config["batch_size"])
        if max_batches is not None:
            n_batches = min(n_batches, max_batches)
        train_losses = []
        for b in range(n_batches):
            chunk = slice(b * config["batch_size"], (b + 1) * config["batch_size"])
            batch = to_tensors(make_batch(arrays, series[chunk], origins[chunk], config["context"]), device)
            mu, k = forward(model, batch)
            loss = negative_binomial_nll(batch["y"], mu, k, batch["mask"])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            optimizer.step()
            train_losses.append(loss.item())

        stop_loss = evaluate_loss(model, arrays, stop_series, stop_origins, config["context"], device)
        record = {
            "epoch": epoch, "train_loss": float(np.mean(train_losses)), "stop_loss": stop_loss,
            "epoch_minutes": (time.time() - start) / 60,
        }
        history.append(record)
        print(fold.name, {name: round(value, 4) for name, value in record.items()})

        if stop_loss < best_loss:
            best_loss, best_state, wait = stop_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= config["patience"]:
                break

    model.load_state_dict(best_state)
    return model, history


def parse_config(description: str, defaults: dict) -> tuple[argparse.Namespace, dict]:
    """Command-line options shared by the neural backtests: seed, folds, device, smoke, config."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", nargs="+", default=None, help="fold names (default: all)")
    parser.add_argument("--device", default="auto", help="auto, cpu or mps")
    parser.add_argument("--smoke", action="store_true", help="recent_1 only, 2 epochs of 20 batches")
    for name, value in defaults.items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value)
    args = parser.parse_args()
    return args, {name: getattr(args, name) for name in defaults}


def run_backtest(
    args: argparse.Namespace, config: dict, build_model: ModelBuilder,
    experiment: str, smoke_experiment: str, run_name: str,
) -> None:
    """Train one model per fold, forecast the fold's HORIZON days, score and log everything to MLflow."""
    max_batches = None
    folds = [f for f in make_folds() if args.folds is None or f.name in args.folds]
    if args.smoke:
        folds, config["max_epochs"], max_batches = [f for f in make_folds() if f.name == "recent_1"], 2, 20
    device = pick_device(args.device)
    print("device:", device)

    sales, calendar, prices = load_data()
    train, _ = split_train_test(sales)
    del sales
    arrays = build_arrays(train, prices, calendar)

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(smoke_experiment if args.smoke else experiment)
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(config | {"seed": args.seed, "device": str(device), "smoke": args.smoke})
        rows = []
        for fold in folds:
            with mlflow.start_run(run_name=fold.name, nested=True):
                start = time.time()
                model, history = train_fold(arrays, fold, config, args.seed, device, max_batches, build_model)
                for record in history:
                    mlflow.log_metrics(
                        {"train_loss": record["train_loss"], "stop_loss": record["stop_loss"]},
                        step=record["epoch"],
                    )
                best = min(history, key=lambda record: record["stop_loss"])

                series, origins = forecast_windows(arrays, fold.train_end)
                mu, k = predict(model, arrays, series, origins, config["context"], device)
                scores = evaluate_fold(train, prices, calendar, fold, mu, nbinom_quantiles(mu, k))

                mlflow.log_params({"fold": fold.name, "seed": args.seed})
                mlflow.log_metrics(scores | {
                    "best_epoch": best["epoch"],
                    "best_stop_loss": best["stop_loss"],
                    "train_minutes": (time.time() - start) / 60,
                })
                with tempfile.TemporaryDirectory() as tmp:
                    for name, values in (("point_forecast.npy", mu), ("dispersion.npy", k)):
                        path = Path(tmp) / name
                        np.save(path, values.astype(np.float32))
                        mlflow.log_artifact(str(path))

                rows.append({"fold": fold.name, **scores, "best_epoch": best["epoch"]})
                print(fold.name, {name: round(value, 4) for name, value in scores.items()})

        means = {f"mean_{name}": float(np.mean([row[name] for row in rows])) for name in rows[0] if name != "fold"}
        mlflow.log_metrics(means)
        print(means)


def main() -> None:
    args, config = parse_config(__doc__, CONFIG)
    run_name = f"lstm_nb_h{config['hidden_size']}_c{config['context']}_seed{args.seed}"
    run_backtest(args, config, build_lstm, EXPERIMENT, SMOKE_EXPERIMENT, run_name)


if __name__ == "__main__":
    main()
