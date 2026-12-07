from src.data import TRAIN_END
from src.evaluation import HORIZON, make_folds
from src.final_test import TEST_FOLD


def test_test_fold_is_the_28_days_after_the_training_split():
    assert TEST_FOLD.train_end == TRAIN_END
    assert TEST_FOLD.valid_days == [f"d_{d}" for d in range(TRAIN_END + 1, TRAIN_END + HORIZON + 1)]


def test_backtest_folds_end_before_the_test_window():
    assert all(fold.valid_end < TEST_FOLD.valid_start for fold in make_folds())
