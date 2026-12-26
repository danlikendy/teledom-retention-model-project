from datetime import date, timedelta

from src.cohort import cohort_row


def test_tenure_is_independent_of_future_exit():
    start = date(2019, 1, 1)
    cut = start + timedelta(days=100)
    end = cut + timedelta(days=30)
    for exit_date, label in [(end, 1), (end + timedelta(days=1), 0), (None, 0)]:
        assert cohort_row(start, exit_date, cut, end, 30) == (100, label)
    assert cohort_row(start, cut, cut, end, 30) is None
    assert cohort_row(start, None, cut, end, 31) is None
    assert cohort_row(end, None, cut, end, 30) is None
