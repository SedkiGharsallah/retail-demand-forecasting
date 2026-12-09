# Probabilistic retail demand forecasting (Walmart M5)

Forecast daily unit sales of 30,490 Walmart item × store series, 28 days ahead, with a mean forecast and
quantiles 0.05 / 0.50 / 0.95. Compare classical ML (LightGBM), deep learning written from scratch in PyTorch
(LSTM, PatchTST) and a zero-shot time series foundation model (Chronos-2), under one backtest protocol and a
pre-registered final test. Then turn the quantiles into order decisions with a newsvendor simulation.

## Headline results

Final test d_1914–d_1941, run once after every model was frozen. Lower is better.

| | WRMSSE (point) | WSPL (quantiles) |
|---|---|---|
| **Pre-registered recipe** (½ LightGBM + ½ LSTM, NB quantiles) | **0.6022** (backtest 0.5997) | **0.2702** (backtest 0.2692) |
| Seasonal naive | 0.8697 | 0.4467 |

- The backtest predicted the test well for the recipe (+0.0025 WRMSSE).
- In an order simulation, ordering the recipe's quantiles costs 42% less than ordering its mean when a
  stockout costs 9 times more than a leftover unit (r = 0.9).

## Data

[M5 Forecasting – Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data):
`sales_train_evaluation.csv` (1,941 days, 2011-01-29 to 2016-05-22), `calendar.csv`, `sell_prices.csv`.
Audit and analysis in notebooks 01–02. Key facts that shaped the models:

- Sales are **intermittent**: most item × store days are zero, so Gaussian errors and MAPE do not fit.
- A missing price means the item is not on sale; rows before an item's launch week are dropped.
- Stores close on Christmas (sales ≈ 0): those days are excluded from training.
- Models forecast **observed sales**, not latent demand: stockouts cannot be identified without inventory data.

## Evaluation protocol (`src/evaluation.py`)

- **Final test:** d_1914–d_1941, never used for tuning, scored once (`src/final_test.py`). The recipe and the
  list of reported models were committed before any test score was seen.
- **Backtest:** 5 folds of 28 days before the test (4 consecutive recent windows + the same window one year
  earlier), expanding training window. All model choices were made on these folds.
- **Point forecast:** WRMSSE, the official M5 metric (12 aggregation levels, revenue weights, scale from the
  first non-zero sale). It scores the mean, not the median, which is often 0 for intermittent series.
- **Quantiles:** revenue-weighted scaled pinball loss (WSPL) at the bottom level, plus coverage of
  [q05, q95]. Coverage is inflated by zero sales (q05 = 0 and actual = 0 counts as covered).
- **Decision rule**, fixed before the runs: a change is adopted only if it gains > 0.005 WRMSSE **and** wins
  at least 4 of 5 folds, judged over 3 seeds (42, 7, 123). LightGBM seed noise alone moves WRMSSE by up to 0.008.
- **Leakage:** direct LightGBM features are lagged ≥ 28 days; tests check that no target leaks into the
  features or the final-test inputs. Prices, SNAP days and events are treated as known in advance.

## Models

| Model | Point forecast | Quantiles |
|---|---|---|
| Seasonal naive, MA28 | last week repeated / 28-day mean | Poisson |
| LightGBM (`src/train_lgbm.py`) | Tweedie (p = 1.2), direct strategy, lags ≥ 28, Optuna-tuned | negative binomial around the mean, dispersion fitted by MLE on the early-stopping window |
| LSTM (`src/lstm.py`) | global model: LSTM encoder (2 × 64, 112-day context) + MLP head over the 28 days with future covariates, static embeddings and horizon embedding | negative binomial NLL (μ and k per series and day), DeepAR-style scaling |
| PatchTST (`src/patchtst.py`) | same data, head, loss and training loop as the LSTM; only the encoder changes (patches of 14 days, stride 7, 2 Transformer layers) | same as the LSTM |
| Chronos-2 (`src/predict_chronos.py`) | zero-shot; mean from its 21 quantiles; univariate or with covariates (price, SNAP, events, weekday) | its own quantiles, sorted |
| Ensembles (`src/ensemble_models.py`) | fixed equal weights of seed ensembles, no refit | NB with the neural k |

LSTM and PatchTST are written from scratch in PyTorch (PatchTST uses `nn.TransformerEncoder` as a building
block), so that the comparison isolates the encoder and keeps future and static covariates.

## Results

Backtest = mean of the 5 folds. Every test score falls inside its model's backtest fold range.

| Model | WRMSSE backtest | WRMSSE test | WSPL backtest | WSPL test |
|---|---|---|---|---|
| **lgbm_lstm (recipe)** | **0.5997** | **0.6022** | **0.2692** | **0.2702** |
| lgbm_lstm_patchtst | 0.5949 | 0.6055 | 0.2680 | 0.2696 |
| LightGBM seed ensemble | 0.6248 | 0.5938 | 0.2938 | 0.2902 |
| LSTM seed ensemble | 0.6069 | 0.6372 | 0.2676 | 0.2681 |
| PatchTST seed ensemble | 0.6071 | 0.6227 | 0.2693 | 0.2711 |
| LSTM + PatchTST | 0.6034 | 0.6281 | 0.2677 | 0.2689 |
| Chronos-2 with covariates (zero-shot) | 0.6912 | 0.6957 | 0.2701 | 0.2731 |
| Chronos-2 univariate (zero-shot) | 0.7816 | 0.7680 | 0.2685 | 0.2705 |
| Seasonal naive | 0.9449 | 0.8697 | 0.4575 | 0.4467 |
| MA28 | 1.0663 | 1.0823 | 0.3022 | 0.2997 |

Seed instability (WRMSSE range over seeds 42 / 7 / 123):

| | Backtest | Test |
|---|---|---|
| LightGBM | 0.0055 | 0.0045 |
| LSTM | 0.0226 | 0.0527 |
| PatchTST | 0.0382 | 0.1191 |

### What the results say

- **Combining a tree model and a neural model is the most robust choice.** The recipe ranks 2nd on both the
  backtest and the test. On the test alone, LightGBM is better (0.5938), but it ranked 6th on the backtest:
  picking it after seeing the test would be selection on the test set.
- **Neural models give the best quantiles** (WSPL 0.268 vs 0.290 for LightGBM): the negative binomial head
  learns a dispersion per series and day, where LightGBM uses one global dispersion.
- **Neural models are unstable across seeds**, and more so on the test. Seed ensembles reduce this (LSTM
  0.6460 mean of seeds vs 0.6372 ensemble on the test).
- **Chronos-2 zero-shot** beats the baselines without any training, and covariates help (0.782 → 0.691
  backtest), but it stays behind the trained models on WRMSSE. Its 90% interval is the best calibrated
  (88.7% coverage on the test); M5 is not in its training data. Using the library's median as the point
  forecast gives WRMSSE 1.76–1.78, worse than seasonal naive.
- **PatchTST matches the LSTM** but does not improve the recipe enough to pass the decision rule (gain 0.0048,
  3/5 folds), so it was not adopted.

## From quantiles to decisions (notebook 08, `src/inventory.py`)

Daily newsvendor: each day the store orders Q units, then sees the sales. A lost sale costs c_u, a leftover
unit c_o. The optimal order is the quantile of the forecast law at r = c_u / (c_u + c_o), and the cost is
exactly the pinball loss at r. r is a business input (margins, waste), so it is swept from 0.5 to 0.95.

| Policy (test, r = 0.9) | Cost / revenue | Fill rate |
|---|---|---|
| **Recipe quantile, NB(μ, k)** | **0.235** | **0.90** |
| LightGBM quantile, NB global k | 0.251 | 0.90 |
| MA28 quantile, Poisson | 0.261 | 0.83 |
| Recipe mean, rounded | 0.408 | 0.62 |

- The recipe's quantiles have the lowest cost at every r, on 5/5 backtest folds and on the test.
- Ordering the mean is only competitive near r = 0.5: it ignores the cost asymmetry.
- Assumptions: no stock carried over, no lead time, demand = observed sales (censored by real stockouts).

## Limitations and next steps

- **Neural seed instability.** Likely causes: early stopping on a single 28-day window (choosing the minimum
  of a noisy curve) and a fixed learning rate. Next: early stopping over several origins, learning-rate decay,
  weight averaging, more seeds.
- **Loss vs metric.** The neural loss weights every series equally, while WRMSSE weights them by revenue.
- **Untested leads:** a 224-day context for the LSTM (5/5 folds but gain 0.0047, below the rule); pinball-loss
  models for the quantiles; LightGBM dispersion per forecast level (WSPL 0.2891 vs 0.2940 in the backtest,
  notebook 05, not in the final test).
- **Mildly optimistic backtest:** the ensemble recipe was chosen after seeing backtest scores; the final test
  is the unbiased number.
- **Scope:** quantiles are scored at the bottom level only (the 12-level M5 uncertainty score is out of scope).
  No item is discontinued in M5 (probable survivorship bias).
- Any model work after the final test would be reported as post-test, never as a new test score.

## Reproduce

```bash
conda create -n forecasting python=3.11
conda activate forecasting
pip install -r requirements-dev.txt
```

Put the three M5 CSV files in `data/raw/`, then:

```bash
python -m src.features
python -m src.train_lgbm --feature-set v1 --param-set optuna_trial_017_p1.2 --seed 42
python -m src.train_lstm --seed 42 --device mps
python -m src.train_patchtst --seed 42 --device mps
python -m src.predict_chronos --device mps --covariates
python -m src.ensemble_models --seeds 42 7 123 --patchtst
python -m src.final_test --device mps
pytest
```

Runs, scores and forecasts are tracked with MLflow (`mlflow.db`); notebooks read them back.

## Project structure

```
src/
  data.py, features.py        loading, long format, leakage-safe features
  evaluation.py               folds, WRMSSE, scaled pinball loss, coverage
  baselines.py                seasonal naive, MA28, Poisson / negative binomial quantiles
  train_lgbm*.py, tune_lgbm.py   LightGBM direct / recursive, Optuna
  lstm*.py, train_lstm.py     LSTM data windows, model, training
  patchtst.py, train_patchtst.py   PatchTST encoder
  predict_chronos.py          Chronos-2 zero-shot
  ensemble_models.py          seed ensembles and combinations
  final_test.py               pre-registered one-shot final test
  inventory.py                newsvendor simulation
notebooks/
  01 EDA · 02 time series analysis · 03 baselines · 04 LightGBM · 05 LightGBM quantiles
  06 LSTM and ensembles · 07 final test · 08 inventory simulation
tests/                        unit and leakage tests
```
