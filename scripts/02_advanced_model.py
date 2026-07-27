"""
HR Analytics Dashboard — Advanced Model
----------------------------------------
Upgrades the baseline logistic regression (script 01) to a tuned XGBoost classifier,
wrapped in a single sklearn Pipeline (preprocessing + model) so it can be saved as one
artifact and loaded directly by the API — no separate encoder/scaler files to keep in sync.

What this adds over the baseline:
  - Uses the full raw feature set (numeric + categorical), not just 11 numeric columns
  - ColumnTransformer (OneHotEncoder for categoricals) inside the Pipeline
  - Class imbalance handled via scale_pos_weight (16% positive class), not just class_weight
  - RandomizedSearchCV with StratifiedKFold (5-fold), optimized on ROC-AUC
  - Evaluation: ROC-AUC, PR-AUC, confusion matrix, classification report (accuracy alone
    is misleading here — a model that always predicts "stays" still scores ~84%)
  - SHAP TreeExplainer for global feature importance + one worked local explanation
  - Saves the fitted pipeline + feature schema together as one bundle for the API to load

Run: python scripts/02_advanced_model.py
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, average_precision_score, classification_report,
    confusion_matrix, RocCurveDisplay,
)
from xgboost import XGBClassifier

DATA_PATH = "data/processed/hr_cleaned.csv"
MODEL_BUNDLE_PATH = "api/model_bundle.joblib"   # pipeline + feature schema in one artifact
SUMMARY_PATH = "outputs/summary.txt"             # shared with script 01 — see ADVANCED_MARKER below
ADVANCED_MARKER = "\n## Advanced Model (XGBoost) Summary\n"
CHART_DIR = "outputs/charts"

os.makedirs("api", exist_ok=True)
os.makedirs(CHART_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. LOAD + FEATURE SET
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)

NUMERIC_FEATURES = [
    "Age", "DailyRate", "DistanceFromHome", "Education", "EnvironmentSatisfaction",
    "HourlyRate", "JobInvolvement", "JobLevel", "JobSatisfaction", "MonthlyIncome",
    "MonthlyRate", "NumCompaniesWorked", "PercentSalaryHike", "PerformanceRating",
    "RelationshipSatisfaction", "StockOptionLevel", "TotalWorkingYears",
    "TrainingTimesLastYear", "WorkLifeBalance", "YearsAtCompany", "YearsInCurrentRole",
    "YearsSinceLastPromotion", "YearsWithCurrManager", "OverTime_Flag",
]
CATEGORICAL_FEATURES = [
    "BusinessTravel", "Department", "EducationField", "Gender", "JobRole", "MaritalStatus",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "Attrition_Flag"

X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------------------------------------------------------------
# 2. PIPELINE: preprocessing + XGBoost, tuned with RandomizedSearchCV
# ---------------------------------------------------------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ],
    remainder="passthrough",  # numeric features pass through unchanged
)

pos = y_train.sum()
neg = len(y_train) - pos
scale_pos_weight = neg / pos  # ~5.2 — tells XGBoost the positive class is rare

xgb = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    n_jobs=-1,
)

pipe = Pipeline([
    ("preprocess", preprocessor),
    ("clf", xgb),
])

param_dist = {
    "clf__n_estimators": [100, 200, 300, 400],
    "clf__max_depth": [3, 4, 5, 6],
    "clf__learning_rate": [0.01, 0.03, 0.05, 0.1],
    "clf__subsample": [0.7, 0.8, 0.9, 1.0],
    "clf__colsample_bytree": [0.6, 0.8, 1.0],
    "clf__min_child_weight": [1, 3, 5],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
search = RandomizedSearchCV(
    pipe, param_distributions=param_dist, n_iter=30, scoring="roc_auc",
    cv=cv, random_state=42, n_jobs=-1, verbose=0,
)
search.fit(X_train, y_train)
best_pipe = search.best_estimator_

print("Best CV ROC-AUC:", round(search.best_score_, 4))
print("Best params:", search.best_params_)

# ---------------------------------------------------------------------------
# 3. EVALUATE ON HELD-OUT TEST SET
# ---------------------------------------------------------------------------
y_proba = best_pipe.predict_proba(X_test)[:, 1]
y_pred = (y_proba >= 0.5).astype(int)

test_roc_auc = roc_auc_score(y_test, y_proba)
test_pr_auc = average_precision_score(y_test, y_proba)
report = classification_report(y_test, y_pred, target_names=["Stayed", "Left"])
cm = confusion_matrix(y_test, y_pred)

metrics_text = [
    f"Test ROC-AUC: {test_roc_auc:.4f}",
    f"Test PR-AUC (average precision): {test_pr_auc:.4f}",
    "",
    "Classification report (threshold = 0.5):",
    report,
    "Confusion matrix [[TN, FP], [FN, TP]]:",
    str(cm),
    "",
    f"For comparison, baseline logistic regression (script 01) test accuracy was 0.724 "
    f"with a plain 0.5 threshold and only 11 numeric features — this model uses the full "
    f"feature set, tuned hyperparameters, and is evaluated on ranking quality (ROC-AUC) "
    f"rather than accuracy, which is the right metric for a 16%-positive imbalanced target.",
]
existing_baseline_section = ""
try:
    with open(SUMMARY_PATH) as f:
        existing = f.read()
    existing_baseline_section = existing.split(ADVANCED_MARKER)[0].rstrip() + "\n"
except FileNotFoundError:
    pass

with open(SUMMARY_PATH, "w") as f:
    f.write(existing_baseline_section)
    f.write(ADVANCED_MARKER)
    f.write("\n")
    f.write("\n".join(metrics_text))
    f.write("\n")
print("\n".join(metrics_text))

# ROC curve plot
plt.figure(figsize=(5, 5))
RocCurveDisplay.from_predictions(y_test, y_proba)
plt.title("XGBoost — ROC Curve (test set)")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/xgb_roc_curve.png", bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# 4. SHAP — global feature importance + one local explanation
# ---------------------------------------------------------------------------
# Transform test data through the fitted preprocessor to get the matrix XGBoost actually saw
X_test_transformed = best_pipe.named_steps["preprocess"].transform(X_test)
feature_names = best_pipe.named_steps["preprocess"].get_feature_names_out()
X_test_df = pd.DataFrame(
    X_test_transformed.toarray() if hasattr(X_test_transformed, "toarray") else X_test_transformed,
    columns=feature_names,
)

explainer = shap.TreeExplainer(best_pipe.named_steps["clf"])
shap_values = explainer.shap_values(X_test_df)

plt.figure()
shap.summary_plot(shap_values, X_test_df, show=False, max_display=15)
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/shap_summary.png", bbox_inches="tight")
plt.close()

# Local explanation for the single highest-risk employee in the test set
top_idx = int(np.argmax(y_proba))
plt.figure()
shap.plots._waterfall.waterfall_legacy(
    explainer.expected_value, shap_values[top_idx], feature_names=list(feature_names),
    max_display=12, show=False,
)
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/shap_waterfall_top_risk_employee.png", bbox_inches="tight")
plt.close()
print(f"\nHighest test-set risk score: {y_proba[top_idx]:.3f} (employee row {top_idx}) — see shap_waterfall_top_risk_employee.png")

# ---------------------------------------------------------------------------
# 5. SAVE PIPELINE + SCHEMA AS ONE BUNDLE (for the API)
# ---------------------------------------------------------------------------
schema = {
    "numeric_features": NUMERIC_FEATURES,
    "categorical_features": CATEGORICAL_FEATURES,
    "categorical_options": {c: sorted(df[c].unique().tolist()) for c in CATEGORICAL_FEATURES},
    "target": TARGET,
    "test_roc_auc": round(test_roc_auc, 4),
    "test_pr_auc": round(test_pr_auc, 4),
    "best_params": search.best_params_,
}
joblib.dump({"pipeline": best_pipe, "schema": schema}, MODEL_BUNDLE_PATH)
print(f"\nSaved model bundle (pipeline + schema) -> {MODEL_BUNDLE_PATH}")

# ---------------------------------------------------------------------------
# 6. WRITE XGBOOST SCORES BACK INTO THE CLEANED DATASET
# ---------------------------------------------------------------------------
# The SQL/dashboard "High Risk Employees" KPI should use the stronger model, not the
# script-01 logistic regression baseline. Score every employee (not just the test split)
# and add new columns alongside the original ones — keeping both lets the dashboard show
# a "model comparison" view if you want one, and mirrors what a real team would do when
# an improved model ships: compare against the old one, don't just silently replace it.
df["AttritionRiskScore_XGB"] = best_pipe.predict_proba(df[FEATURES])[:, 1].round(4)
df["HighRiskFlag_XGB"] = (df["AttritionRiskScore_XGB"] >= 0.5).astype(int)
df.to_csv(DATA_PATH, index=False)
print(f"\nAdded AttritionRiskScore_XGB / HighRiskFlag_XGB columns -> {DATA_PATH}")
print(f"XGBoost flags {df['HighRiskFlag_XGB'].sum()} employees high-risk "
      f"(vs {df['HighRiskFlag'].sum()} from the script-01 logistic regression baseline)")
