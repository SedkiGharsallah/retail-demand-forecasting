"""Newsvendor simulation: turn probabilistic forecasts into daily order quantities and score them.

Each day and series, the store orders Q units and then sees the demand D:
- D > Q: lost sales, each unit costs c_u (lost margin);
- D < Q: leftover units, each unit costs c_o (holding, waste, markdown).
The expected cost is minimised by the quantile of D at the critical ratio r = c_u / (c_u + c_o).

Costs are expressed per unit of price: c_u = r * price and c_o = (1 - r) * price, so the cost of
an order is the price-weighted pinball loss at level r. Simplifications: one order per day, no stock
carried over, no lead time (perishable newsvendor). Demand is approximated by observed sales,
which are censored by real stockouts.
"""

import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson


def daily_prices(sales: pd.DataFrame, prices: pd.DataFrame, calendar: pd.DataFrame, days: list[str]) -> np.ndarray:
    """Shelf price of each series (rows of sales) on each day of `days`; NaN when not on sale."""
    keys = sales[["store_id", "item_id"]].astype(str).reset_index(drop=True)
    weeks = calendar.set_index("d").loc[days, "wm_yr_wk"].to_numpy()
    lookup = prices.assign(store_id=prices["store_id"].astype(str), item_id=prices["item_id"].astype(str))
    lookup = lookup.set_index(["store_id", "item_id", "wm_yr_wk"])["sell_price"]
    out = np.full((len(keys), len(days)), np.nan)
    for week in np.unique(weeks):
        index = pd.MultiIndex.from_arrays([keys["store_id"], keys["item_id"], np.full(len(keys), week)])
        out[:, weeks == week] = lookup.reindex(index).to_numpy(dtype=np.float64)[:, None]
    return out


def nbinom_order(mean: np.ndarray, dispersion: float | np.ndarray, ratio: float) -> np.ndarray:
    """Order quantity = quantile `ratio` of a negative binomial law (variance = mu + mu**2 / k)."""
    mean = np.clip(np.asarray(mean, dtype=np.float64), 1e-9, None)
    return nbinom.ppf(ratio, dispersion, dispersion / (dispersion + mean))


def poisson_order(mean: np.ndarray, ratio: float) -> np.ndarray:
    """Order quantity = quantile `ratio` of a Poisson law."""
    return poisson.ppf(ratio, np.clip(np.asarray(mean, dtype=np.float64), 1e-9, None))


def simulate(
    orders: np.ndarray, demand: np.ndarray, price: np.ndarray, ratio: float, on_sale: np.ndarray | None = None
) -> dict[str, float]:
    """Score one order policy against the realised demand (all arrays n_series x n_days).

    Only days where the item is on sale (finite price, or `on_sale`) are counted.
    - cost: (r * lost units + (1 - r) * leftover units) valued at the price, divided by the
      revenue of the realised demand, so policies and folds are comparable;
    - cycle_service: share of series-days without a stockout (D <= Q), inflated by zero-demand days;
    - cycle_service_positive: the same on days with D > 0 only;
    - fill_rate: share of demanded units that were served;
    - lost_share / leftover_share: lost and leftover units, as a share of demanded units.
    """
    mask = np.isfinite(price) if on_sale is None else on_sale & np.isfinite(price)
    q, d, p = orders[mask].astype(np.float64), demand[mask].astype(np.float64), price[mask]
    lost, leftover = np.maximum(d - q, 0), np.maximum(q - d, 0)
    positive = d > 0
    return {
        "cost": float(np.sum(p * (ratio * lost + (1 - ratio) * leftover)) / np.sum(p * d)),
        "cycle_service": float(np.mean(d <= q)),
        "cycle_service_positive": float(np.mean(d[positive] <= q[positive])),
        "fill_rate": float(1 - lost.sum() / d.sum()),
        "lost_share": float(lost.sum() / d.sum()),
        "leftover_share": float(leftover.sum() / d.sum()),
    }
