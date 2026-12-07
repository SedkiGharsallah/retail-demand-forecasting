"""Backtest the PatchTST forecaster (negative binomial head) on the folds and log the runs to MLflow.

Same data windows, head, loss, training loop, early stopping and evaluation as src/train_lstm.py:
only the encoder differs.

Usage: python -m src.train_patchtst --smoke              (one fold, a few batches: pipeline + timing)
       python -m src.train_patchtst --seed 42 --device mps
"""

from src.lstm_data import SeriesArrays
from src.patchtst import PatchTSTForecaster
from src.train_lstm import CONFIG as LSTM_CONFIG
from src.train_lstm import parse_config, run_backtest

EXPERIMENT = "patchtst_backtest"
SMOKE_EXPERIMENT = "patchtst_smoke"
ENCODER_CONFIG = {
    "patch_len": 14,
    "stride": 7,
    "d_model": 64,
    "n_heads": 4,
}
CONFIG = LSTM_CONFIG | ENCODER_CONFIG


def build_patchtst(arrays: SeriesArrays, config: dict) -> PatchTSTForecaster:
    return PatchTSTForecaster(
        arrays.n_past_features, arrays.n_future_features, arrays.cardinalities,
        context=config["context"], patch_len=config["patch_len"], stride=config["stride"],
        d_model=config["d_model"], n_heads=config["n_heads"], num_layers=config["num_layers"],
        dropout=config["dropout"], hidden_size=config["hidden_size"], head_size=config["head_size"],
    )


def main() -> None:
    args, config = parse_config(__doc__, CONFIG)
    run_name = (f"patchtst_nb_p{config['patch_len']}_s{config['stride']}_d{config['d_model']}"
                f"_c{config['context']}_seed{args.seed}")
    run_backtest(args, config, build_patchtst, EXPERIMENT, SMOKE_EXPERIMENT, run_name)


if __name__ == "__main__":
    main()
