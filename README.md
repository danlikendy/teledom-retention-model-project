# TeleDom · Retrospective churn classification

[Interactive study](https://danlikendy.github.io/teledom-retention-model-project/) · [Reproduction](#run)

Binary churn on a telecom snapshot: **7 043** customers at **2020-02-01**, four SQL tables (contract, personal, internet, phone). Target is `EndDate != 'No'` — **15.6%** leavers. This notebook distinguishes ended and active contracts in a historical snapshot.


**Evaluation limit.** The label and `ContractDuration` both depend on `EndDate`. The reported test ROC-AUC of 0.912 measures retrospective discrimination. A retention team scoring active customers would not know their future termination dates.

---

## Problem

Month-to-month contracts, high bill, short tenure. If you compute tenure as `snapshot − start` for people who already left, the clock keeps running after they churned. I stop tenure at `EndDate` for leavers.

Dummy classifier on the hold-out: AUC **0.50**. Trees without tuning: **0.64**. Untuned gradient boosting, 5-fold: **0.85**.

## What I shipped

| Piece | Choice |
|---|---|
| Label | `EndDate != 'No'` |
| Tenure | days to exit (leavers) or to snapshot (active) |
| Split | 75/25, stratified, `random_state=250826` |
| Metric | ROC-AUC |
| Search | Gradient boosting, Optuna, 30 trials, 5-fold on train |
| Serve | sklearn `Pipeline` (impute / scale / OHE → GB) |

| Model | ROC-AUC |
|---|---:|
| Dummy (stratified, test) | 0.504 |
| Decision tree (CV) | 0.636 ± 0.024 |
| Random forest (CV) | 0.796 ± 0.020 |
| Gradient boosting, default (CV) | 0.850 ± 0.018 |
| **GB + Optuna (CV)** | **0.891** |
| **GB + Optuna (test)** | **0.912** |
| Accuracy (test) | 0.918 |

`ContractDuration` accounts for about 0.46 of the fitted feature importance. That makes its availability at prediction time particularly important.

## Does short tenure predict an exit in the next 92 days?

Rank active contracts by shortest tenure first. The rule has no fitted parameters. Dates of exit determine eligibility and labels only. No charges, service attributes or exit-dependent durations enter the score.

| Scoring date | Active | Exits | Prevalence | AP | ROC-AUC | Recall at 10% budget |
|---|---:|---:|---:|---:|---:|---:|
| 2019-07-01 | 4,814 | 86 | 1.79% | 1.56% | 0.448 | 6.47% |
| 2019-10-01 | 5,348 | 107 | 2.00% | 1.66% | 0.450 | 3.02% |

With 534 contacts in October, uniform random selection would capture 534 / 5,348 ≈ 9.99% of exits in expectation. The tenure rule captures only 3.02%. Both windows give AP below prevalence. The historical AUC of 0.912 answers a different question.

[Backtest](scripts/forward.py) · [Cohort rules](src/cohort.py) · [Boundary tests](tests/test_forward.py)

Include contracts started by the scoring date and still active at that date. Count exits strictly after scoring through day 92 inclusive. Round the budget down and average over uniform random selection among customers tied at the boundary. Customers can recur across windows. Reconstructing past cohorts from a single snapshot may omit historical contracts. These two windows cannot establish transportability.

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
python -m scripts.forward
pytest tests/ -q
```

Notebook (join → tenure → Optuna → importances): `notebooks/eda_and_training.ipynb`.

Dump `artifacts/model.joblib` from that notebook if you want `ChurnPipeline` to score a frame.

More: [docs/RUN.md](docs/RUN.md) · [docs/API.md](docs/API.md)

## Layout

```
src/           churn label, tenure, pipeline loader
scripts/       download SQLite dump
notebooks/     full training path
tests/         tenure leak tests (no DB)
data/          ds-plus-final.db (gitignored)
```

---

Artem Tsygantsov · [tsygantsov.ru](https://tsygantsov.ru) · MIT

## Can a model learn which customers to contact?

At each quarter start we fit logistic regression on tenure alone, using four earlier 92-day cohorts whose outcomes were observable by scoring time. The fitted slope was positive at all eight cutoffs, so the model prioritized the longest contracts.

At a 10% budget, recall was 14.35%, 13.38%, 12.49% and 10.04% in 2018. In 2019 it fell to 0%, 4.84%, 7.43% and 1.97%. October 2019 ROC-AUC was 0.5503 despite poor performance at the contact budget. Neither tenure rule supports deployment. Customers recur and some windows overlap, so these exploratory results are dependent.

Run `python -m scripts.rolling` from the repository root with the original dataset available.
