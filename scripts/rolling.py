"""Rolling-window tenure model. Each training outcome is observable at scoring."""

from datetime import date, timedelta

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.forward import DB_PATH, budget_recall, cohort_scores, read_contracts

HORIZON = 92


def training_dates(cutoff):
    return [cutoff - timedelta(days=k * HORIZON) for k in range(4, 0, -1)]


def predict(rows, cutoff):
    past = [cohort_scores(rows, d, HORIZON) for d in training_dates(cutoff)]
    x, y = (np.concatenate(parts) for parts in zip(*past))
    model = LogisticRegression().fit((-x / 365.25)[:, None], y)
    score, actual = cohort_scores(rows, cutoff, HORIZON)
    prob = model.predict_proba((-score / 365.25)[:, None])[:, 1]
    return prob, actual, float(model.coef_[0, 0])


def backtest(rows, cutoff):
    prob, actual, slope = predict(rows, cutoff)
    return dict(
        cutoff=str(cutoff),
        active=len(actual),
        exits=int(actual.sum()),
        slope=slope,
        auc=roc_auc_score(actual, prob),
        ap=average_precision_score(actual, prob),
        recall=budget_recall(prob, actual)[1],
    )


if __name__ == "__main__":
    contracts = read_contracts(DB_PATH)
    for year in (2018, 2019):
        for month in (1, 4, 7, 10):
            print(backtest(contracts, date(year, month, 1)))
