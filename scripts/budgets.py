"""Regenerate the aggregate data embedded in the offline GitHub Pages demo."""

import json
from datetime import date
from pathlib import Path

from scripts.forward import DB_PATH, cohort_scores, read_contracts, selection
from scripts.rolling import predict

PAGE = Path(__file__).resolve().parents[1] / "docs" / "index.html"
START = '<script type="application/json" id="budgets">'
END = "</script>"


def curve(scores, labels):
    values = []
    for percent in range(1, 31):
        result = selection(scores, labels, len(labels) * percent // 100)
        values.append([result.minimum, round(result.expected, 8), result.maximum])
    return values


def build(rows):
    data = {}
    for year in (2018, 2019):
        for month in (1, 4, 7, 10):
            cutoff = date(year, month, 1)
            scores, labels, _ = predict(rows, cutoff)
            newest, actual = cohort_scores(rows, cutoff)
            if not (actual == labels).all():
                raise ValueError("Mismatched cohorts")
            data[str(cutoff)] = dict(
                active=len(labels),
                exits=int(labels.sum()),
                fitted=curve(scores, labels),
                newest=curve(newest, labels),
            )
    return data


if __name__ == "__main__":
    data = build(read_contracts(DB_PATH))
    before, tail = PAGE.read_text(encoding="utf-8").split(START)
    _, after = tail.split(END, 1)
    PAGE.write_text(
        before + START + json.dumps(data, separators=(",", ":")) + END + after,
        encoding="utf-8",
    )
