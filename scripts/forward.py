"""Backtest a tenure-only rule on contracts active at each cutoff."""

from dataclasses import dataclass
import json
import sqlite3
from datetime import date
from pathlib import Path

import numpy as np


from src.cohort import cohort_row
from src.config import DB_PATH, REFERENCE_DATE


def cohort_scores(rows, cutoff, horizon=92):
    cohort = [
        pair
        for start, end in rows
        if (pair := cohort_row(start, end, cutoff, REFERENCE_DATE, horizon)) is not None
    ]
    if not cohort:
        raise ValueError("Empty or censored cohort")
    tenure, label = np.array(cohort).T
    if len(set(label)) != 2:
        raise ValueError("Both outcomes are required")
    return -tenure, label


@dataclass(frozen=True)
class Selection:
    budget: int
    certain_hits: int
    tied: int
    tied_exits: int
    slots: int

    @property
    def minimum(self):
        return self.certain_hits + max(0, self.slots - (self.tied - self.tied_exits))

    @property
    def maximum(self):
        return self.certain_hits + min(self.slots, self.tied_exits)

    @property
    def expected(self):
        return self.certain_hits + self.slots * self.tied_exits / self.tied


def selection(score, label, budget):
    """Exact hit counts over all ways to fill a tied boundary group."""
    score, label = np.asarray(score), np.asarray(label)
    if score.ndim != 1 or label.shape != score.shape:
        raise ValueError("Expected equally sized vectors")
    if not np.isfinite(score).all() or not np.isin(label, [0, 1]).all():
        raise ValueError("Expected finite scores and binary labels")
    if not isinstance(budget, (int, np.integer)) or not 1 <= budget <= len(score):
        raise ValueError("Budget must be a positive count within the cohort")
    boundary = np.partition(score, len(score) - budget)[-budget]
    above, tied = score > boundary, score == boundary
    return Selection(
        int(budget),
        int(label[above].sum()),
        int(tied.sum()),
        int(label[tied].sum()),
        int(budget - above.sum()),
    )


def budget_recall(score, label):
    result = selection(score, label, len(score) // 10)
    exits = np.sum(label)
    if not exits:
        raise ValueError("Recall requires at least one exit")
    return result.budget, float(result.expected / exits)


def evaluate(rows, cutoff, horizon=92):
    from sklearn.metrics import average_precision_score, roc_auc_score

    score, label = cohort_scores(rows, cutoff, horizon)
    budget, recall = budget_recall(score, label)
    return dict(
        cutoff=str(cutoff),
        active=len(score),
        exits=int(label.sum()),
        prevalence=float(label.mean()),
        auc=float(roc_auc_score(label, score)),
        ap=float(average_precision_score(label, score)),
        budget=budget,
        recall=recall,
    )


def read_contracts(path: Path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        data = db.execute(
            "SELECT customerID, BeginDate, EndDate FROM contract"
        ).fetchall()
    finally:
        db.close()
    if len({r[0] for r in data}) != len(data):
        raise ValueError("Expected one contract per customer")
    return [
        (date.fromisoformat(s[:10]), None if e == "No" else date.fromisoformat(e[:10]))
        for _, s, e in data
    ]


if __name__ == "__main__":
    rows = read_contracts(DB_PATH)
    print(
        json.dumps(
            [evaluate(rows, date(2019, month, 1)) for month in (7, 10)], indent=2
        )
    )
