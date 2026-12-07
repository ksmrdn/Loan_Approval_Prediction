# Loan Approval Prediction

Predicting whether a home-loan application is approved, from 614 past applications in a public [Kaggle dataset](http://www.kaggle.com/altruistdelhite04/loan-prediction-problem-dataset), served as a small Flask app.

**Headline:** credit history decides most of the outcome. Applicants with a credit history were approved 79.6% of the time (n = 475), without one 7.9% (n = 89). Six models were compared, and none beat a one-line rule ("approve unless there is no credit history") on accuracy.

## What changed in v2 (December 2026)

The original notebook (`loan_predict.ipynb`) is kept unchanged. `loan_analysis_v2.ipynb` re-does the analysis:

| v1 | v2 | Why |
|---|---|---|
| Accuracy reported alone (85% RF, 88% LR) | Majority-class baseline and a credit-history rule as baselines | On the v1 test split, predicting "approve" for everyone already scores 79.6%, and v1 LR gives the same prediction as the credit-history rule on all 93 rows |
| `Normalizer` on loan amount, term, income | `StandardScaler` per column | `Normalizer` scales each row, so total income became 0.97 to 1.00 for every applicant |
| One 85/15 split, 19 rejected rows in test | Stratified 80/20 holdout (38 rejected) + 5-fold CV repeated 10 times | One small split moves accuracy by several points |
| Missing values filled before the split | Imputation inside a sklearn `Pipeline` | Test rows no longer shape the fill values |
| Approved class downsampled 348 → 173 | All rows kept; `class_weight` tested | Downsampling discarded half the approved applicants |
| Missing credit history filled with 1 | Kept as its own category | 50 applicants have no value |
| `gnb.fit` called twice on one object | Fixed | Both "resampled" and "not resampled" scores came from the same model |

## Results (run 2026-12-07, scikit-learn 1.6.1)

Repeated CV on the 491 training rows, mean of 50 folds:

| Model | Accuracy | Rejected recall | Rejected precision |
|---|---:|---:|---:|
| Majority class | 68.6% | 0.0% | n/a |
| **Credit-history rule** | **79.8%** | 39.6% | 90.8% |
| Logistic regression | 79.5% | 39.9% | 88.2% |
| Random forest | 79.3% | 39.7% | 87.7% |
| Gradient boosting | 77.7% | 43.3% | 75.4% |
| Logistic regression, balanced | 72.5% | 51.4% | 57.4% |

On the 123-row holdout, logistic regression and the rule produce the same confusion matrix (85.4% accuracy, 21 of 38 rejections caught). All 17 wrongly approved applicants had a credit history. The model adds a graded probability (Brier score 0.116 vs 0.146 for the rule); inside the group with a credit history its ranking is weak (AUC 0.56).

Other patterns (correlation only): among applicants with a credit history, Semiurban was approved 87.7% (n = 187) vs Rural 71.5% (n = 137). Total income barely matters: 67.8%, 71.1% and 67.3% across income tertiles.

Full numbers: `analysis/results_v2.json`.

## The app

![form](./images/app_v2_form.png)
![result](./images/app_v2_result_approved.png)

The result page shows the approval probability against a 50% decision line, the four inputs that moved the estimate most (relative to the average training applicant), and the historical approval rate for the applicant's credit-history group. Gender is not asked and not used.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app_loan.py        # http://127.0.0.1:3000
```

To retrain: run `loan_analysis_v2.ipynb` top to bottom; it writes `models/loan_model_v2.joblib` and `analysis/results_v2.json`.

## Files

| Path | What |
|---|---|
| `loan_analysis_v2.ipynb` | v2 analysis, model comparison, error analysis |
| `loan_predict.ipynb` | original v1 notebook (unchanged) |
| `app_loan.py`, `templates/`, `static/` | Flask app |
| `models/loan_model_v2.joblib` | trained pipeline |
| `analysis/results_v2.json` | every number quoted above |
| `train.csv` | 614 labelled applications |
| `test.csv` | 367 applications without labels (not used for evaluation) |
| `rfc_model`, `fit_norm` | v1 model files, kept for reference |

## Data notes

- `Loan_Amount_Term` values (360, 180, 480 ...) read as months; the v1 README said days.
- Income and loan amount units are as published in the dataset; loan amount is in thousands.
- The dataset has no application date.
- Missing values: Credit_History 50, Self_Employed 32, LoanAmount 22, Dependents 15, Loan_Amount_Term 14, Gender 13, Married 3.

## Limitations

- 614 rows; the holdout has 38 rejected applications, so one row moves rejected recall by 2.6 points.
- The labels are past lender decisions, not repayment outcomes. The model learns what the lender did, not who repays.
- Married and Dependents are used as features; whether that is acceptable depends on local lending rules.
