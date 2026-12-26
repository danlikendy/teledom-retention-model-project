"""Construct labels only where a complete follow-up window exists."""
from datetime import date, timedelta


def cohort_row(start: date, exit_date: date | None, cutoff: date,
               observed_until: date, horizon_days: int) -> tuple[int, int] | None:
    """Return tenure and a future exit label, or None for ineligible rows."""
    if horizon_days < 1 or (exit_date is not None and exit_date < start):
        raise ValueError("Invalid horizon or contract dates")
    end = cutoff + timedelta(days=horizon_days)
    if start > cutoff or end > observed_until:
        return None
    if exit_date is not None and exit_date <= cutoff:
        return None
    return (cutoff - start).days, int(exit_date is not None and exit_date <= end)
