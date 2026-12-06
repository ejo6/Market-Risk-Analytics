import pytest

from mra.ml.splits import Fold, walk_forward


def test_folds_cover_every_row_after_warm_up_once():
    folds = walk_forward(n_rows=100, min_train=40, step=25)
    assert [(f.start, f.stop) for f in folds] == [(40, 65), (65, 90), (90, 100)]


@pytest.mark.parametrize("horizon", [1, 5, 21])
def test_no_training_target_reaches_into_the_test_period(horizon):
    for fold in walk_forward(n_rows=500, min_train=100, step=30):
        last_labeled_row = fold.labeled(horizon).stop - 1
        last_row_in_its_target = last_labeled_row + horizon
        assert last_row_in_its_target < fold.start


def test_history_is_everything_before_the_test_rows():
    fold = Fold(start=50, stop=60)
    assert fold.history == slice(0, 50)
    assert fold.test == slice(50, 60)


def test_too_little_data_is_an_error():
    with pytest.raises(ValueError, match="no rows to test"):
        walk_forward(n_rows=100, min_train=100, step=10)