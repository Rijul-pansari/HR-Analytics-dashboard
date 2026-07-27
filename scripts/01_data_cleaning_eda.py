"""
HR Analytics Dashboard — Data Cleaning & Exploratory Data Analysis
--------------------------------------------------------------------
Input : data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv  (IBM HR Analytics dataset, 1470 rows)
Output: data/processed/hr_cleaned.csv                    (cleaned + feature-engineered, ready for SQL/Power BI)
        outputs/charts/*.png                             (EDA visualizations)
        outputs/summary.txt                              (headline KPI numbers — "EDA & Baseline
                                                            Model" section; scripts/02_advanced_model.py
                                                            appends its own section to the same file)

Run: python scripts/01_data_cleaning_eda.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

RAW_PATH = "data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv"
OUT_CSV = "data/processed/hr_cleaned.csv"
CHART_DIR = "outputs/charts"
SUMMARY_PATH = "outputs/summary.txt"
ADVANCED_MARKER = "\n## Advanced Model (XGBoost) Summary\n"

# ---------------------------------------------------------------------------
# 1. LOAD
# ---------------------------------------------------------------------------
df = pd.read_csv(RAW_PATH)
print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")
print("Missing values total:", df.isnull().sum().sum())
print("Duplicate rows:", df.duplicated().sum())

# ---------------------------------------------------------------------------
# 2. CLEAN
# ---------------------------------------------------------------------------
# Columns that are constant across all 1470 rows (verified) — no analytical value
CONSTANT_COLS = ["EmployeeCount", "Over18", "StandardHours"]
df = df.drop(columns=[c for c in CONSTANT_COLS if c in df.columns])

# Standardize dtypes
df["Attrition_Flag"] = (df["Attrition"] == "Yes").astype(int)
df["OverTime_Flag"] = (df["OverTime"] == "Yes").astype(int)

# Note on "hiring trends": this dataset is a single snapshot with no hire date column.
# We approximate a HireYear using a fixed snapshot year (this dataset is commonly dated 2016)
# minus tenure. This is clearly labeled as an ESTIMATE, not ground truth — flag it in the
# dashboard/README so it isn't mistaken for real hire-date data.
SNAPSHOT_YEAR = 2016
df["EstHireYear"] = SNAPSHOT_YEAR - df["YearsAtCompany"]

# Convenience bands for dashboard slicers
df["AgeBand"] = pd.cut(df["Age"], bins=[17, 25, 35, 45, 55, 65],
                        labels=["18-25", "26-35", "36-45", "46-55", "56-65"])
df["SalaryBand"] = pd.cut(df["MonthlyIncome"], bins=[0, 3000, 6000, 10000, 15000, 20000],
                           labels=["<3k", "3k-6k", "6k-10k", "10k-15k", "15k-20k"])
df["TenureBand"] = pd.cut(df["YearsAtCompany"], bins=[-1, 1, 3, 5, 10, 40],
                           labels=["0-1", "2-3", "4-5", "6-10", "10+"])
df["RecentlyPromoted"] = (df["YearsSinceLastPromotion"] <= 1).astype(int)

# ---------------------------------------------------------------------------
# 3. HIGH-RISK EMPLOYEE MODEL (simple, interpretable logistic regression)
# ---------------------------------------------------------------------------
model_features = [
    "Age", "MonthlyIncome", "DistanceFromHome", "YearsAtCompany",
    "YearsSinceLastPromotion", "JobSatisfaction", "EnvironmentSatisfaction",
    "WorkLifeBalance", "OverTime_Flag", "NumCompaniesWorked", "TotalWorkingYears",
]
X = df[model_features]
y = df["Attrition_Flag"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler().fit(X_train)
X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
clf.fit(X_train_s, y_train)
train_acc = clf.score(X_train_s, y_train)
test_acc = clf.score(X_test_s, y_test)

# Attrition risk probability for every employee (full dataset, for the dashboard)
df["AttritionRiskScore"] = clf.predict_proba(scaler.transform(X[model_features]))[:, 1].round(3)
df["HighRiskFlag"] = (df["AttritionRiskScore"] >= 0.5).astype(int)

coef_table = pd.Series(clf.coef_[0], index=model_features).sort_values(key=abs, ascending=False)

# ---------------------------------------------------------------------------
# 4. HEADLINE KPIs
# ---------------------------------------------------------------------------
overall_attrition_rate = df["Attrition_Flag"].mean() * 100
avg_salary = df["MonthlyIncome"].mean()
attrition_by_dept = df.groupby("Department")["Attrition_Flag"].mean().mul(100).round(1)
avg_salary_by_dept = df.groupby("Department")["MonthlyIncome"].mean().round(0)
high_risk_count = df["HighRiskFlag"].sum()
hiring_by_year = df["EstHireYear"].value_counts().sort_index()

kpi_lines = [
    f"Overall Attrition Rate: {overall_attrition_rate:.1f}%",
    f"Average Monthly Income: ${avg_salary:,.0f}",
    f"Employees flagged High Risk (model prob >= 0.5): {high_risk_count} of {len(df)} ({high_risk_count/len(df)*100:.1f}%)",
    "",
    "Attrition Rate by Department:",
    attrition_by_dept.to_string(),
    "",
    "Average Monthly Income by Department:",
    avg_salary_by_dept.to_string(),
    "",
    f"Logistic Regression risk model — train acc: {train_acc:.3f}, test acc: {test_acc:.3f}",
    "Top risk drivers (|coefficient|, standardized):",
    coef_table.round(3).to_string(),
]
existing_advanced_section = ""
try:
    with open(SUMMARY_PATH) as f:
        existing = f.read()
    if ADVANCED_MARKER in existing:
        existing_advanced_section = ADVANCED_MARKER + existing.split(ADVANCED_MARKER, 1)[1]
except FileNotFoundError:
    pass

with open(SUMMARY_PATH, "w") as f:
    f.write("## EDA & Baseline Model Summary\n\n")
    f.write("\n".join(kpi_lines))
    f.write("\n")
    f.write(existing_advanced_section)
print("\n".join(kpi_lines))

# ---------------------------------------------------------------------------
# 5. CHARTS
# ---------------------------------------------------------------------------
import os
os.makedirs(CHART_DIR, exist_ok=True)

saved_charts = []

def savefig(name):
    plt.tight_layout()
    plt.savefig(f"{CHART_DIR}/{name}", bbox_inches="tight")
    plt.close()
    saved_charts.append(name)

# Attrition by department
plt.figure(figsize=(6, 4))
attrition_by_dept.sort_values().plot(kind="barh", color="#4C72B0")
plt.xlabel("Attrition Rate (%)"); plt.title("Attrition Rate by Department")
savefig("attrition_by_department.png")

# Attrition by overtime
plt.figure(figsize=(5, 4))
sns.barplot(data=df, x="OverTime", y="Attrition_Flag", errorbar=None, color="#DD8452")
plt.ylabel("Attrition Rate"); plt.title("Attrition Rate: OverTime vs No OverTime")
savefig("attrition_by_overtime.png")

# Monthly income distribution by attrition
plt.figure(figsize=(6, 4))
sns.boxplot(data=df, x="Attrition", y="MonthlyIncome", hue="Attrition",
            palette=["#4C72B0", "#C44E52"], legend=False)
plt.title("Monthly Income Distribution by Attrition")
savefig("income_by_attrition.png")

# Age distribution by attrition
plt.figure(figsize=(6, 4))
sns.kdeplot(data=df[df.Attrition == "No"], x="Age", label="Stayed", fill=True, alpha=0.4)
sns.kdeplot(data=df[df.Attrition == "Yes"], x="Age", label="Left", fill=True, alpha=0.4)
plt.legend(); plt.title("Age Distribution by Attrition")
savefig("age_by_attrition.png")

# Job satisfaction vs attrition
plt.figure(figsize=(5, 4))
sns.barplot(data=df, x="JobSatisfaction", y="Attrition_Flag", errorbar=None, color="#55A868")
plt.ylabel("Attrition Rate"); plt.title("Attrition Rate by Job Satisfaction (1=Low, 4=High)")
savefig("attrition_by_satisfaction.png")

# Estimated hiring trend
plt.figure(figsize=(6, 4))
hiring_by_year.plot(kind="line", marker="o", color="#8172B2")
plt.ylabel("Employees Hired (est.)"); plt.title("Estimated Hiring Trend by Year")
savefig("hiring_trend_estimated.png")

# Correlation heatmap (numeric features)
plt.figure(figsize=(9, 7))
numeric_df = df.select_dtypes(include=[np.number]).drop(columns=["Attrition_Flag"])
corr_with_attrition = df.select_dtypes(include=[np.number]).corr()["Attrition_Flag"].drop("Attrition_Flag").sort_values()
corr_with_attrition.plot(kind="barh", color="#4C72B0")
plt.title("Correlation of Numeric Features with Attrition")
savefig("correlation_with_attrition.png")

print(f"\nSaved {len(saved_charts)} charts to {CHART_DIR}/")

# ---------------------------------------------------------------------------
# 6. EXPORT CLEANED DATA (for SQL load + Power BI / Tableau / Excel)
# ---------------------------------------------------------------------------
df.to_csv(OUT_CSV, index=False)
print(f"Saved cleaned dataset -> {OUT_CSV}  ({df.shape[0]} rows, {df.shape[1]} columns)")
