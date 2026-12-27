"""Backtest a tenure-only rule on contracts active at each cutoff."""
import json
import sqlite3
from datetime import date
from pathlib import Path

import numpy as np


from src.cohort import cohort_row
from src.config import DB_PATH, REFERENCE_DATE


def cohort_scores(rows, cutoff, horizon=92):
    cohort = [pair for start, end in rows
              if (pair := cohort_row(start, end, cutoff, REFERENCE_DATE, horizon)) is not None]
    if not cohort:
        raise ValueError("Empty or censored cohort")
    tenure, label = np.array(cohort).T
    if len(set(label)) != 2:
        raise ValueError("Both outcomes are required")
    return -tenure, label


def budget_recall(score, label):
    # Fixed direction, no fitting. Split the budget uniformly across boundary ties.
    budget = len(score) // 10
    if not budget:
        raise ValueError("Cohort too small for a 10% budget")
    boundary = np.sort(score)[-budget]
    above, tied = score > boundary, score == boundary
    fraction = (budget - above.sum()) / tied.sum()
    hits = label[above].sum() + fraction * label[tied].sum()
    return budget, float(hits / label.sum())


def evaluate(rows, cutoff, horizon=92):
    from sklearn.metrics import average_precision_score, roc_auc_score

    score, label = cohort_scores(rows, cutoff, horizon)
    budget, recall = budget_recall(score, label)
    return dict(cutoff=str(cutoff), active=len(score), exits=int(label.sum()),
                prevalence=float(label.mean()), auc=float(roc_auc_score(label, score)),
                ap=float(average_precision_score(label, score)), budget=budget,
                recall=recall)


def read_contracts(path: Path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        data = db.execute("SELECT customerID, BeginDate, EndDate FROM contract").fetchall()
    finally:
        db.close()
    if len({r[0] for r in data}) != len(data):
        raise ValueError("Expected one contract per customer")
    return [(date.fromisoformat(s[:10]), None if e == 'No' else date.fromisoformat(e[:10]))
            for _, s, e in data]


if __name__ == "__main__":
    rows = read_contracts(DB_PATH)
    print(json.dumps([evaluate(rows, date(2019, month, 1)) for month in (7, 10)], indent=2))
