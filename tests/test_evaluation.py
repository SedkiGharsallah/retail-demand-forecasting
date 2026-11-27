from src.data import TRAIN_END
from src.evaluation import HORIZON, make_folds


def test_folds_have_horizon_length():
    for fold in make_folds():
        assert fold.valid_end - fold.valid_start + 1 == HORIZON
        assert len(fold.valid_days) == HORIZON


def test_train_ends_the_day_before_validation():
    for fold in make_folds():
        assert fold.train_end == fold.valid_start - 1


def test_folds_never_touch_final_test():
    for fold in make_folds():
        assert fold.valid_end <= TRAIN_END


def test_folds_do_not_overlap():
    folds = make_folds()
    for previous, current in zip(folds, folds[1:]):
        assert previous.valid_end < current.valid_start


def test_expected_windows():
    windows = [(f.valid_start, f.valid_end) for f in make_folds()]
    assert windows == [(1550, 1577), (1802, 1829), (1830, 1857), (1858, 1885), (1886, 1913)]