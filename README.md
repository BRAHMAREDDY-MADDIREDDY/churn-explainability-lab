# Churn Explainability Lab

[![Python CI](https://github.com/BRAHMAREDDY-MADDIREDDY/churn-explainability-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/BRAHMAREDDY-MADDIREDDY/churn-explainability-lab/actions/workflows/ci.yml)

A reproducible, AI-assisted **telecom churn analytics** learning prototype. It compares a training-prior baseline with logistic regression on 2,400 fully fictional customer snapshots and demonstrates both global model sensitivity and exact individual feature contributions.

**Provenance:** This educational project was implemented with AI assistance for Brahma Reddy Maddireddy's portfolio and practice. No real telecom customers, operator datasets, or identifying information are used. It is not affiliated with any telecom operator, not a production model, and does not establish real-world performance or causal effects.

## Quick start

Python 3.11+ with scikit-learn:

```bash
python -m pip install -r requirements.txt
python churn.py
python churn.py --output output.json
python -m unittest discover -s tests -v
```

The generator accepts `--seed` and `--per-cohort`; the default is seed 42, 300 independent fictional records per cohort. The program fails explicitly when either split lacks a class. A non-default, very small sample may trigger that validation. The first GitHub Actions run passed the tests and CLI on Python 3.11/3.12: [run 51371140447](https://github.com/BRAHMAREDDY-MADDIREDDY/churn-explainability-lab/actions/runs/51371140447).

## Design

- Eight ordered simulated monthly cohorts with unique fictional IDs; each observation has tenure, monthly charge, past 30-day support calls, past 90-day late payments, and a monthly-contract indicator. A stochastic synthetic future churn label is generated for the next 30 days.
- Cohorts 1–5 train; later cohorts 6–8 are held out. The synthetic time model assumes each training cohort's outcome window has closed before the first test snapshot. There are no overlapping customers.
- Inputs are checked for valid schema, finite/in-range values and unique identifiers. ID, cohort and target are excluded from model features. The scaler and model fit training records only.
- Baseline is scikit-learn's `DummyClassifier(strategy="prior")`. Model is standardized logistic regression. A fixed 0.5 probability threshold is used, not tuned on the test data.
- Global importance is **held-out permutation importance**, mean decrease in ROC-AUC across five shuffled repeats. It describes predictive sensitivity on this simulated holdout, not causation.
- Local explanation uses the exact standardized linear **log-odds contribution** per feature. The sum of contributions and intercept reconstructs the logit and logistic probability, verified by a test. It is not a SHAP explanation or a causal decomposition of churn.

## Verified baseline comparison

Default seed and cohort size; locally verified using Python 3.12.16, scikit-learn 1.8.0, NumPy 2.3.5 and SciPy 1.17.0.

| Metric at 0.5 threshold (unless AUC) | Prior baseline | Logistic regression |
|---|---:|---:|
| Accuracy | 0.783333 | 0.820000 |
| Precision | 0.000000 | 0.666667 |
| Recall | 0.000000 | 0.338462 |
| F1 | 0.000000 | 0.448980 |
| ROC-AUC | 0.500000 | 0.799513 |

Train: 1,500 observations, 24% simulated churn. Held-out test: 900 observations, 21.67% simulated churn. The baseline predicts no positives at this threshold, hence precision/recall/F1 zero (the undefined precision convention is explicitly set to zero). The trained model ranks better, yet detects only roughly one third of positive cases at 0.5. This illustrates why accuracy alone is inadequate. The numbers are outcomes of the synthetic generator only; actual results on real customers can differ substantially.

The first held-out example has a 36.94% model probability. Its simulated monthly charge adds about 0.960 log-odds relative to training feature means; this is a feature contribution within the fitted model, not evidence that changing pricing causes churn.

## Limitations

This simulator's outcome process is deliberately related to the model's features. There is no independent external validation, representative population sample, longitudinal real customer history, business cost model, or actual intervention. Test metrics must not be used to select hyperparameters or thresholds. In real work use earlier validation cohorts for selection, reserve later data for final evaluation, ensure target windows mature before splitting, confirm label definition, audit data provenance/privacy, check calibration and fairness, monitor drift and evaluate business interventions with appropriate experimental design.

Start with [INTERVIEW.md](INTERVIEW.md) for a practical walkthrough.
