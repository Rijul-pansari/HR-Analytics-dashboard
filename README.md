# HR Analytics Dashboard

End-to-end HR analytics project on the IBM HR Analytics Employee Attrition & Performance
dataset (1,470 employees, 35 raw attributes). Covers the full pipeline recruiters expect
to see: Python cleaning/EDA → advanced ML → SQL → BI dashboard → deployed API → Git-hosted
portfolio piece.

## What this answers
- What's our attrition rate, and where is it concentrated (department, role, age, tenure)?
- What drives attrition — satisfaction, overtime, promotions, pay, distance from home?
- Which currently-employed people look like the highest flight risk *right now*?
- What does average salary / hiring volume look like by department and time?

## Folder structure
```
hr-analytics-dashboard/
├── data/
│   ├── raw/                    # original Kaggle CSV, untouched
│   └── processed/              # hr_cleaned.csv — output of the scripts, feeds SQL + Power BI
├── scripts/
│   ├── 01_data_cleaning_eda.py   # cleaning, EDA, baseline logistic regression
│   └── 02_advanced_model.py      # tuned XGBoost + SHAP, writes scores back to hr_cleaned.csv
├── sql/
│   └── hr_analytics.sql          # schema + data load + every KPI/analysis query, one runnable file
├── api/                          # deployed risk-scoring service (FastAPI)
│   ├── main.py                     # /predict, /model-info, /health + SHAP explanations
│   ├── static/index.html           # manual test UI
│   ├── model_bundle.joblib         # fitted pipeline + feature schema, one artifact (from script 02)
│   └── test_api.py                 # pytest suite
├── outputs/
│   ├── charts/                   # EDA + model evaluation PNGs (incl. SHAP plots, ROC curve)
│   └── summary.txt                # headline numbers — baseline + advanced-model sections, one file
├── Dockerfile
├── requirements.txt               # one file for scripts/ and api/
├── .gitignore
└── README.md
```
Every file here earns its place — no duplicate configs, no orphaned outputs. Where two
files were doing overlapping jobs (two requirements files, two SQL files, two model
artifacts, two summary text files) they've been merged into one; see the note under each
section below for why.

## Setup
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python scripts/01_data_cleaning_eda.py
```
This produces `data/processed/hr_cleaned.csv`, the 7 EDA charts, and the "EDA & Baseline
Model" section of `outputs/summary.txt`.

### Advanced model (XGBoost + SHAP)
```bash
python scripts/02_advanced_model.py
```
Trains a tuned XGBoost classifier (RandomizedSearchCV over a 5-fold stratified CV, scored
on ROC-AUC), evaluates it properly for an imbalanced target, generates SHAP explainability
plots, and saves the fitted pipeline + feature schema together as `api/model_bundle.joblib`
for the API to load. It also scores every employee and writes `AttritionRiskScore_XGB` /
`HighRiskFlag_XGB` back into `hr_cleaned.csv`, so the SQL/dashboard "High Risk" KPI uses the
stronger model. Its metrics get appended as a second section in `outputs/summary.txt` —
both scripts preserve each other's section, so running one doesn't wipe out the other's.

### Load into PostgreSQL
```bash
createdb hr_analytics
psql hr_analytics -f sql/hr_analytics.sql
```
One file, one command: creates the table, loads `hr_cleaned.csv` via `\copy`, then runs
every KPI/analysis query in sequence (each `SELECT`'s result prints to the terminal — handy
for a quick end-to-end sanity check). MySQL users: `\copy` is psql-only, so run the schema
block, then the `LOAD DATA LOCAL INFILE` equivalent noted in the file's header comment, then
the query sections individually.

### Run the risk-scoring API
```bash
pip install -r requirements.txt   # from the project root, if you haven't already
cd api
pytest test_api.py -v             # 5 tests: health, model-info, predict x2, validation
uvicorn main:app --reload --port 8000
```
Open `http://127.0.0.1:8000/` for the manual test form, or `http://127.0.0.1:8000/docs`
for the auto-generated Swagger UI. `POST /predict` takes a raw employee profile and
returns a risk score, a Low/Medium/High tier, and the top SHAP-driven reasons — the
reasons are computed per-request, not just looked up from a static table.

### Or run it in Docker
```bash
docker build -t hr-risk-api .
docker run -p 8000:8000 hr-risk-api
```
The image installs the project's single `requirements.txt`, which is slightly heavier than
a serving-only dependency list (it also carries matplotlib/seaborn, used by the scripts, not
the API). Traded deliberately for keeping one requirements file — see the comment in
`Dockerfile` if you want to split it back out for a leaner production image later.

## Results from the current run
(see `outputs/summary.txt` for the full breakdown of both sections)
- Overall attrition rate: **16.1%**
- Average monthly income: **$6,503**
- Attrition is highest in **Sales (20.6%)**, lowest in **R&D (13.8%)**
- **Baseline** (logistic regression, script 01): 11 numeric features, plain 0.5 threshold,
  72.4% test accuracy — a naive "everyone stays" model would already score ~84% accuracy on
  this imbalanced data, which is exactly why accuracy alone is a misleading metric here.
- **Advanced model** (tuned XGBoost, script 02): full feature set, 5-fold CV hyperparameter
  search, **test ROC-AUC 0.783 / PR-AUC 0.517** (vs. a 0.161 no-skill baseline). Recall on
  the "Left" class is 36% at the default threshold — worth lowering the decision threshold
  in `api/main.py`'s `risk_tier()` if the business goal is "never miss a leaver" over
  "don't flag too many false positives."
- Top SHAP drivers (global): **overtime**, **monthly income**, **stock option level**, **age**,
  **distance from home** — see `outputs/charts/shap_summary.png`
- XGBoost flags **223 of 1,470 employees (15.2%)** high-risk, vs. 523 (35.6%) from the
  logistic regression baseline — the tuned model is more precise, not just more confident.

## ⚠️ One honest caveat to note in your portfolio write-up
This dataset is a **single snapshot**, not an event log — there's no real hire-date or
promotion-date field. `EstHireYear` in the cleaned data is *derived* (assumed snapshot
year 2016 minus `YearsAtCompany`), so the "hiring trend" is an approximation, not verified
history. Say this explicitly in your README/dashboard notes — it reads as analytical
maturity to a recruiter, not a weakness. It's also a good talking point in interviews:
"here's how I'd get real hire-date data in a production HRIS."

## Project roadmap (phases)

**Phase 1 — Data cleaning & EDA (done via `scripts/01_data_cleaning_eda.py`)**
Drop constant columns, engineer flags/bands, logistic regression risk score, 7 EDA charts.

**Phase 2 — Advanced modeling (done via `scripts/02_advanced_model.py`)**
Tuned XGBoost in a single sklearn Pipeline (preprocessing + model, so it saves/loads as one
artifact), RandomizedSearchCV over 5-fold stratified CV, imbalance handled via
`scale_pos_weight`, evaluated on ROC-AUC/PR-AUC instead of accuracy, SHAP for global +
per-employee explanations. Worth trying next: swap in `imblearn`'s SMOTE and compare, or
try `LightGBM` for a speed comparison on a bigger synthetic version of this dataset.

**Phase 3 — SQL (done via `sql/hr_analytics.sql`)**
Load `hr_cleaned.csv` into Postgres/MySQL, run the queries. This is your chance to practice
window functions too — the file ends with two examples (`RANK() OVER (...)` and a CTE
computing attrition rate by department *and* tenure band); try extending them yourself.

**Phase 4 — Excel**
Open `hr_cleaned.csv` in Excel, build a PivotTable + PivotChart for attrition rate by
department and a slicer by gender/age band. This is the fastest deliverable and a good
static screenshot for your README.

**Phase 5 — Power BI dashboard** (Tableau steps are the same concept, different UI)
1. Get Data → import `data/processed/hr_cleaned.csv` (or connect directly to Postgres).
2. Create measures (DAX):
   ```
   Attrition Rate = DIVIDE(SUM(employees[attrition_flag]), COUNTROWS(employees))
   Avg Salary = AVERAGE(employees[monthly_income])
   High Risk Count = CALCULATE(COUNTROWS(employees), employees[high_risk_flag_xgb] = 1)
   Headcount = COUNTROWS(employees)
   ```
3. Page 1 — Overview: 4 KPI cards (Attrition Rate, Avg Salary, Headcount, High Risk Count)
   + a bar chart of attrition rate by department + a line chart of hiring trend by
   `est_hire_year`.
4. Page 2 — Drivers: bar charts of attrition rate by overtime, satisfaction score, and
   tenure band; a scatter of monthly income vs age colored by attrition.
5. Page 3 — High-Risk Watchlist: a table filtered to `high_risk_flag_xgb = 1`, sorted by
   `attrition_risk_score_xgb` descending, with department/gender/age-band slicers.
6. Publish, export 2-3 screenshots into `outputs/dashboard_screenshots/` for your README/resume.

**Phase 6 — Deployment (done via `api/`)**
FastAPI service wrapping the saved pipeline: `/predict` (SHAP-explained risk score),
`/model-info`, `/health`, a minimal test UI, a pytest suite, and a Dockerfile. Worth trying
next: deploy it (Render/Fly.io/Railway all have free tiers), add request logging, or put it
behind a `/predict/batch` endpoint that scores a whole CSV at once.

**Phase 7 — Git & portfolio polish**
```bash
git init
git add .
git commit -m "HR Analytics Dashboard: cleaning, SQL, EDA, XGBoost risk model, deployed API"
```
`.gitignore` is already set up to keep `__pycache__/`, `.pytest_cache/`, and local venvs out
of the repo. Add dashboard screenshots to this README, push to GitHub, pin the repo. In your
resume/LinkedIn bullet, lead with the outcome, not the tools — e.g. "Built an HR analytics
pipeline identifying attrition drivers across 1,470 employees; trained and tuned an XGBoost
model (0.78 ROC-AUC) with SHAP explainability, deployed it as a REST API, and surfaced
findings in an interactive Power BI dashboard."

## Tech stack
Python (Pandas, NumPy, scikit-learn, XGBoost, SHAP) · SQL (PostgreSQL/MySQL) · FastAPI + Docker
· Power BI or Tableau · Excel · Git
