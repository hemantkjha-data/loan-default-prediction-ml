#!/usr/bin/env python3
"""Loan default prediction: EDA-ready tabular ML with model comparison (pandas + sklearn).

Trains Logistic Regression, RandomForest and GradientBoosting on the same
preprocessing (median imputation + scaling for numerics, one-hot for categoricals),
evaluates on a stratified 80/20 hold-out (ROC-AUC, F1, precision, recall), picks the
best model by ROC-AUC, and writes output/model_metrics.json, output/feature_importance.csv
and output/test_predictions.csv.
"""
import json
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
df = pd.read_csv(ROOT / 'data' / 'loan_applications.csv')
NUM = ['age', 'monthly_income_inr', 'credit_score', 'existing_emi_inr', 'open_loans',
       'past_default', 'loan_amount_inr', 'loan_tenure_months', 'debt_to_income_pct']
CAT = ['employment_type', 'loan_purpose']
TARGET = 'default_12m'
X = df[NUM + CAT]; y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

pre = ColumnTransformer([
    ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), NUM),
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CAT),
])
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, class_weight='balanced'),
    'Random Forest': RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1, class_weight='balanced_subsample'),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, learning_rate=0.06, max_depth=3, random_state=42),
}
results = {}; fitted = {}
for name, clf in models.items():
    pipe = Pipeline([('pre', pre), ('clf', clf)])
    pipe.fit(X_train, y_train)
    prob = pipe.predict_proba(X_test)[:, 1]; pred = (prob >= 0.5).astype(int)
    results[name] = {'accuracy': round(float(accuracy_score(y_test, pred)), 4),
                     'precision': round(float(precision_score(y_test, pred, zero_division=0)), 4),
                     'recall': round(float(recall_score(y_test, pred, zero_division=0)), 4),
                     'f1': round(float(f1_score(y_test, pred, zero_division=0)), 4),
                     'roc_auc': round(float(roc_auc_score(y_test, prob)), 4)}
    fitted[name] = (pipe, prob)
    print(name, results[name])

best = max(results, key=lambda m: results[m]['roc_auc'])
pipe, prob = fitted[best]
sweep = []
for th in [0.3, 0.4, 0.5, 0.6]:
    pred = (prob >= th).astype(int)
    sweep.append({'threshold': th, 'precision': round(float(precision_score(y_test, pred, zero_division=0)), 4),
                  'recall': round(float(recall_score(y_test, pred, zero_division=0)), 4),
                  'f1': round(float(f1_score(y_test, pred, zero_division=0)), 4)})

feat_names = list(pipe.named_steps['pre'].get_feature_names_out())
clf = pipe.named_steps['clf']
importance = []
if hasattr(clf, 'feature_importances_'):
    importance = sorted(zip(feat_names, clf.feature_importances_), key=lambda x: -x[1])
else:
    coefs = sorted(zip(feat_names, clf.coef_[0]), key=lambda x: -abs(x[1]))
    importance = [(n, abs(v)) for n, v in coefs]
imp_df = pd.DataFrame(importance, columns=['feature', 'importance'])

out = ROOT / 'output'; out.mkdir(exist_ok=True)
imp_df.to_csv(out / 'feature_importance.csv', index=False)
pred_df = pd.DataFrame({'application_id': df.loc[y_test.index, 'application_id'].values,
                        'actual_default': y_test.values, 'prob_default': prob.round(4),
                        'predicted_at_0.5': (prob >= 0.5).astype(int)})
pred_df.to_csv(out / 'test_predictions.csv', index=False)
summary = {'n_total': int(len(df)), 'n_train': int(len(X_train)), 'n_test': int(len(X_test)),
           'default_rate': round(float(y.mean()), 4), 'models': results, 'best_model': best,
           'threshold_sweep': sweep, 'top_features': [{'feature': n, 'importance': round(float(v), 4)} for n, v in importance[:10]]}
(out / 'model_metrics.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(json.dumps(summary, indent=2))
