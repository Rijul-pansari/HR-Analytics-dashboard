-- ============================================================================
-- HR Analytics Dashboard — Schema, Load, and Analysis
-- Target: PostgreSQL. Run start to finish with:
--     psql hr_analytics -f sql/hr_analytics.sql
-- (drops/recreates the table each run, so it's safe to re-run after refreshing
-- data/processed/hr_cleaned.csv)
--
-- MySQL: \copy is psql-only. Run the CREATE TABLE block, then load with:
--     LOAD DATA LOCAL INFILE 'data/processed/hr_cleaned.csv'
--     INTO TABLE employees
--     FIELDS TERMINATED BY ',' ENCLOSED BY '"'
--     LINES TERMINATED BY '\n'
--     IGNORE 1 ROWS;
--     (MySQL needs LOCAL INFILE enabled — see mysqld's local_infile setting)
-- then run the query sections below individually.
-- ============================================================================

-- 1. SCHEMA

DROP TABLE IF EXISTS employees;

CREATE TABLE employees (
    employee_number            INTEGER PRIMARY KEY,
    age                        INTEGER,
    attrition                  VARCHAR(3),          -- 'Yes' / 'No'
    attrition_flag             SMALLINT,            -- 1 / 0
    business_travel            VARCHAR(30),
    daily_rate                 INTEGER,
    department                 VARCHAR(50),
    distance_from_home         INTEGER,
    education                  SMALLINT,
    education_field            VARCHAR(50),
    environment_satisfaction   SMALLINT,
    gender                     VARCHAR(10),
    hourly_rate                 INTEGER,
    job_involvement            SMALLINT,
    job_level                  SMALLINT,
    job_role                   VARCHAR(50),
    job_satisfaction           SMALLINT,
    marital_status              VARCHAR(20),
    monthly_income              INTEGER,
    monthly_rate                INTEGER,
    num_companies_worked         SMALLINT,
    overtime                    VARCHAR(3),
    overtime_flag                SMALLINT,
    percent_salary_hike          SMALLINT,
    performance_rating           SMALLINT,
    relationship_satisfaction    SMALLINT,
    stock_option_level           SMALLINT,
    total_working_years          SMALLINT,
    training_times_last_year     SMALLINT,
    work_life_balance            SMALLINT,
    years_at_company             SMALLINT,
    years_in_current_role        SMALLINT,
    years_since_last_promotion   SMALLINT,
    years_with_curr_manager      SMALLINT,
    recently_promoted            SMALLINT,
    est_hire_year                INTEGER,
    age_band                     VARCHAR(10),
    salary_band                  VARCHAR(10),
    tenure_band                  VARCHAR(10),
    attrition_risk_score         NUMERIC(5,3),        -- baseline: logistic regression (script 01)
    high_risk_flag                SMALLINT,
    attrition_risk_score_xgb     NUMERIC(5,4),        -- tuned XGBoost (script 02) — use this one
    high_risk_flag_xgb            SMALLINT
);

CREATE INDEX idx_employees_department ON employees (department);
CREATE INDEX idx_employees_attrition  ON employees (attrition_flag);
CREATE INDEX idx_employees_hire_year  ON employees (est_hire_year);

-- NOTE: hr_cleaned.csv has a few more columns than listed above (e.g. AgeBand's
-- source columns, JobRole text, etc.) — before loading, cross-check
-- `head -1 data/processed/hr_cleaned.csv` against this CREATE TABLE. Doing that
-- reconciliation yourself is good SQL practice and worth having in your portfolio notes.

-- 2. LOAD DATA

copy employees FROM 'data/processed/hr_cleaned.csv' WITH (FORMAT csv, HEADER true);


-- 3. KPI 1: ATTRITION RATE

SELECT ROUND(100.0 * SUM(attrition_flag) / COUNT(*), 1) AS attrition_rate_pct
FROM employees;

SELECT department,
       COUNT(*)                                        AS headcount,
       SUM(attrition_flag)                              AS left_count,
       ROUND(100.0 * SUM(attrition_flag) / COUNT(*), 1)  AS attrition_rate_pct
FROM employees
GROUP BY department
ORDER BY attrition_rate_pct DESC;

SELECT gender, ROUND(100.0 * SUM(attrition_flag) / COUNT(*), 1) AS attrition_rate_pct
FROM employees GROUP BY gender;

SELECT age_band, ROUND(100.0 * SUM(attrition_flag) / COUNT(*), 1) AS attrition_rate_pct
FROM employees GROUP BY age_band ORDER BY age_band;


-- 4. KPI 2: AVERAGE SALARY

SELECT ROUND(AVG(monthly_income), 0) AS avg_monthly_income FROM employees;

SELECT department, ROUND(AVG(monthly_income), 0) AS avg_monthly_income
FROM employees GROUP BY department ORDER BY avg_monthly_income DESC;

SELECT job_role, ROUND(AVG(monthly_income), 0) AS avg_monthly_income, COUNT(*) AS headcount
FROM employees GROUP BY job_role ORDER BY avg_monthly_income DESC;

SELECT gender, ROUND(AVG(monthly_income), 0) AS avg_monthly_income
FROM employees GROUP BY gender;

SELECT tenure_band, ROUND(AVG(monthly_income), 0) AS avg_monthly_income
FROM employees GROUP BY tenure_band ORDER BY tenure_band;


-- 5. KPI 3: HIRING TRENDS (estimated hire year — see README for the caveat)

SELECT est_hire_year, COUNT(*) AS employees_hired
FROM employees GROUP BY est_hire_year ORDER BY est_hire_year;

SELECT est_hire_year, department, COUNT(*) AS employees_hired
FROM employees GROUP BY est_hire_year, department ORDER BY est_hire_year, department;


-- 6. KPI 4: HIGH-RISK EMPLOYEES
-- Uses attrition_risk_score_xgb (tuned XGBoost, script 02) — meaningfully better
-- ranking quality (test ROC-AUC 0.78) than the script-01 logistic regression baseline.
-- Both columns are kept in the table so you can compare.

SELECT COUNT(*) AS high_risk_headcount FROM employees WHERE high_risk_flag_xgb = 1;

SELECT employee_number, department, job_role, monthly_income,
       years_at_company, overtime, job_satisfaction, attrition_risk_score_xgb
FROM employees
WHERE high_risk_flag_xgb = 1
ORDER BY attrition_risk_score_xgb DESC
LIMIT 25;

SELECT department,
       COUNT(*) FILTER (WHERE high_risk_flag_xgb = 1) AS high_risk_count,   -- MySQL: SUM(CASE WHEN...) instead of FILTER
       COUNT(*)                                         AS headcount,
       ROUND(100.0 * COUNT(*) FILTER (WHERE high_risk_flag_xgb = 1) / COUNT(*), 1) AS pct_high_risk
FROM employees
GROUP BY department;

-- Model comparison: where do the two models disagree? (worth a callout in your write-up)
SELECT high_risk_flag AS logistic_regression_flag, high_risk_flag_xgb AS xgboost_flag,
       COUNT(*) AS employee_count
FROM employees
GROUP BY high_risk_flag, high_risk_flag_xgb
ORDER BY logistic_regression_flag, xgboost_flag;


-- 7. EMPLOYEE SATISFACTION vs attrition

SELECT job_satisfaction, COUNT(*) AS headcount,
       ROUND(100.0 * SUM(attrition_flag) / COUNT(*), 1) AS attrition_rate_pct
FROM employees GROUP BY job_satisfaction ORDER BY job_satisfaction;

SELECT environment_satisfaction,
       ROUND(100.0 * SUM(attrition_flag) / COUNT(*), 1) AS attrition_rate_pct
FROM employees GROUP BY environment_satisfaction ORDER BY environment_satisfaction;

SELECT work_life_balance,
       ROUND(100.0 * SUM(attrition_flag) / COUNT(*), 1) AS attrition_rate_pct
FROM employees GROUP BY work_life_balance ORDER BY work_life_balance;


-- 8. PROMOTIONS

SELECT recently_promoted, COUNT(*) AS headcount,
       ROUND(100.0 * SUM(attrition_flag) / COUNT(*), 1) AS attrition_rate_pct
FROM employees GROUP BY recently_promoted;

SELECT years_since_last_promotion, COUNT(*) AS headcount,
       ROUND(100.0 * SUM(attrition_flag) / COUNT(*), 1) AS attrition_rate_pct
FROM employees GROUP BY years_since_last_promotion ORDER BY years_since_last_promotion;


-- 9. EXPERIENCE (tenure at company vs. total career experience)

SELECT tenure_band, COUNT(*) AS headcount,
       ROUND(100.0 * SUM(attrition_flag) / COUNT(*), 1) AS attrition_rate_pct
FROM employees GROUP BY tenure_band ORDER BY tenure_band;

SELECT department, ROUND(AVG(total_working_years), 1) AS avg_total_experience_years
FROM employees GROUP BY department;


-- 10. PRACTICE: window functions (see README Phase 3 — try extending these yourself)

SELECT department,
       ROUND(100.0 * SUM(attrition_flag) / COUNT(*), 1) AS attrition_rate_pct,
       RANK() OVER (ORDER BY 100.0 * SUM(attrition_flag) / COUNT(*) DESC) AS attrition_rank
FROM employees
GROUP BY department;

WITH dept_tenure AS (
    SELECT department, tenure_band,
           COUNT(*) AS headcount,
           SUM(attrition_flag) AS left_count
    FROM employees
    GROUP BY department, tenure_band
)
SELECT department, tenure_band, headcount,
       ROUND(100.0 * left_count / headcount, 1) AS attrition_rate_pct
FROM dept_tenure
ORDER BY department, tenure_band;