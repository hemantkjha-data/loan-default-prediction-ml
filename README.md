# Loan Default Prediction (Machine Learning)
> End-to-end ML: SQL exploration → feature engineering → 3-model comparison → threshold policy for a lending review queue.

## Overview
Walk into any lending interview and the first question is prediction: *which applicants will default?* This project builds that system properly — EDA in SQL to understand risk segments, then a reproducible sklearn pipeline comparing Logistic Regression, Random Forest and Gradient Boosting on identical preprocessing, evaluated on a stratified hold-out with ROC-AUC/F1/recall (not just accuracy), plus a threshold sweep that turns model output into a business policy (auto-approve / manual review / decline bands).

## Business Questions
1. Which applicant segments default most (credit score, DTI, purpose, employment)?
2. Which model predicts default best out-of-sample?
3. Which features drive the prediction?
4. What probability threshold should trigger manual review vs auto-decision?

## Dataset
Synthetic dataset generated for portfolio purposes (`data/loan_applications.csv`, 8,000 applications from 2025): age, employment type, income, credit score, existing EMI, open loans, past default, loan purpose/amount/tenure, derived debt-to-income %, and `default_12m` target generated from a latent risk equation. Not real bank data.

## Tools Used
SQLite (SQL EDA with window functions), Python + pandas + scikit-learn (pipelines, ColumnTransformer, RandomForest/GradientBoosting/Logistic Regression), Jupyter notebook, HTML + Chart.js dashboard.

## Key Findings
- **Gradient Boosting** wins on the hold-out set: ROC-AUC **0.7977**, F1 0.5848, recall 0.498 at the 0.5 threshold (test n=1,600, base default rate 31.4%).
- Strongest drivers: debt to income pct (0.521), credit score (0.209), monthly income inr (0.102) — credit behaviour and existing debt burden dominate, which matches the SQL EDA (default rate by credit band: <620 = 60.0%, 620-699 = 41.0%, 700-749 = 26.1%, 750+ = 14.4%).
- Threshold matters more than the algorithm: dropping 0.5 → 0.35 lifts recall from 0.498 to 0.6972 (0.3 row) at a precision cost (0.7082 → 0.5804) — in lending a missed default costs far more than a manual review, so the review queue should use the lower threshold.
- Logistic Regression stays close to the tree models and gives auditable coefficients (useful for reason codes); the tree model wins on raw AUC. Report both — accuracy alone would hide the recall story on an imbalanced target.
- Caveat: age is included as a feature. In a real deployment, fairness/compliance review may require dropping age or constraining its use even if AUC drops slightly.

## SQL Approach
- Default rate by credit-score band (Q1)
- Default rate + avg ticket by loan purpose (Q2)
- Default rate by employment type (Q3)
- Default rate by income quartile using NTILE (Q4)
- Monthly volume and default trend (Q5)
- High-DTI (>40%) segment vs rest (Q6)

## Repository Structure
- `README.md` — this file
- `train_model.py` — full training pipeline (also used by the notebook)
- `notebook/loan_default_prediction.ipynb` — runnable notebook version
- `data/loan_applications.csv` — 8,000 applications
- `sql/queries.sql` — 6 EDA queries
- `sql/run_queries.py` — stdlib SQL runner
- `output/model_metrics.json` — model comparison + threshold sweep
- `output/feature_importance.csv` — ranked feature importances
- `output/test_predictions.csv` — hold-out probabilities from the best model
- `dashboard/index.html` — interactive dashboard
- `dashboard/agg_data.json` — dashboard aggregates

## How to Run
From the repo root: `pip install pandas scikit-learn`, then `python3 train_model.py` (trains + writes outputs) and `python3 sql/run_queries.py` (SQL EDA). Or open the notebook / dashboard.

## Recommendations
1. Use probability bands: auto-approve low risk, manual review in the middle band (threshold ~0.35), decline/price-up high risk.
2. Issue reason codes from the top drivers (credit score, DTI, past default) so declined applicants know why.
3. Monitor monthly: score-band default rates (Q1) drifting = retrain trigger.
4. Before production: fairness review (age feature), calibration check, and cost-based threshold with Finance (loss-given-default vs review cost).
