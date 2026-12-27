from datetime import date, timedelta

import pytest

from scripts.forward import cohort_scores, budget_recall


def test_equal_tenure_shares_budget_without_using_label_order():
    day = date(2019, 10, 1)
    rows = [(day, day + timedelta(days=92))] * 3 + [(day, None)] * 17
    result = budget_recall(*cohort_scores(rows, day))
    assert budget_recall(*cohort_scores(rows[::-1], day)) == result
    assert result == pytest.approx((2, .1))


def test_censored_window_rejected():
    with pytest.raises(ValueError, match="censored"):
        cohort_scores([(date(2018, 1, 1), None)], date(2020, 1, 1))
