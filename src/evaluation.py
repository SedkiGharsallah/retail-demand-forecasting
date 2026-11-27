"""Backtesting folds for the 28-day forecasting horizon."""

from dataclasses import dataclass

from src.data import TRAIN_END

HORIZON = 28
WEEKS_PER_YEAR_IN_DAYS = 364
N_RECENT_FOLDS = 4


@dataclass(frozen=True)
class Fold:
    """One backtest window: train on days <= train_end, validate on [valid_start, valid_end]."""

    name: str
    train_end: int
    valid_start: int
    valid_end: int

    @property
    def valid_days(self) -> list[str]:
        """Day column names of the validation window."""
        return [f"d_{d}" for d in range(self.valid_start, self.valid_end + 1)]


def _make_fold(name: str, valid_start: int) -> Fold:
    """Build a fold whose validation window starts on valid_start and lasts HORIZON days."""
    return Fold(
        name=name,
        train_end=valid_start - 1,
        valid_start=valid_start,
        valid_end=valid_start + HORIZON - 1,
    )


def make_folds() -> list[Fold]:
    """Return the backtest folds, in chronological order.

    - one fold 52 weeks before the final test (same season and weekdays);
    - the last N_RECENT_FOLDS consecutive 28-day windows before the final test.
    """
    test_start = TRAIN_END + 1
    folds = [_make_fold("one_year_before_test", test_start - WEEKS_PER_YEAR_IN_DAYS)]
    for k in range(N_RECENT_FOLDS, 0, -1):
        folds.append(_make_fold(f"recent_{k}", test_start - k * HORIZON))
    return folds