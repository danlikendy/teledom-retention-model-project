from itertools import combinations, product

import pytest

from scripts.forward import budget_recall, selection


def test_bounds_and_mean_match_exhaustive_lists():
    for scores in ([3, 2, 2, 2, 1], [1] * 5, [1, 4, 2, 5, 3]):
        for labels in product((0, 1), repeat=len(scores)):
            for k in range(1, len(scores) + 1):
                choices = list(combinations(range(len(scores)), k))
                totals = [sum(scores[i] for i in chosen) for chosen in choices]
                best = max(totals)
                hits = [
                    sum(labels[i] for i in chosen)
                    for chosen, total in zip(choices, totals)
                    if total == best
                ]
                result = selection(scores, labels, k)
                assert (result.minimum, result.maximum) == (min(hits), max(hits))
                assert result.expected == pytest.approx(sum(hits) / len(hits))


@pytest.mark.parametrize("budget", [0, 1.5, 3])
def test_invalid_budget(budget):
    with pytest.raises(ValueError):
        selection([1, 2], [0, 1], budget)


def test_undefined_recall():
    with pytest.raises(ValueError, match="exit"):
        budget_recall([1] * 10, [0] * 10)


@pytest.mark.parametrize("scores, labels", [([1], []), ([float("nan")], [1]), ([1], [2])])
def test_invalid_vectors(scores, labels):
    with pytest.raises(ValueError):
        selection(scores, labels, 1)
