"""
Basic tests for the HR Attrition Risk Scoring API.
Run: cd api && pytest test_api.py -v
"""
import pytest
from fastapi.testclient import TestClient
from main import app

SAMPLE_EMPLOYEE = {
    "Age": 34, "DailyRate": 800, "DistanceFromHome": 5, "Education": 3,
    "EnvironmentSatisfaction": 3, "HourlyRate": 65, "JobInvolvement": 3, "JobLevel": 2,
    "JobSatisfaction": 3, "MonthlyIncome": 5500, "MonthlyRate": 15000,
    "NumCompaniesWorked": 2, "PercentSalaryHike": 13, "PerformanceRating": 3,
    "RelationshipSatisfaction": 3, "StockOptionLevel": 1, "TotalWorkingYears": 8,
    "TrainingTimesLastYear": 2, "WorkLifeBalance": 3, "YearsAtCompany": 5,
    "YearsInCurrentRole": 3, "YearsSinceLastPromotion": 1, "YearsWithCurrManager": 3,
    "OverTime_Flag": 0, "BusinessTravel": "Travel_Rarely",
    "Department": "Research & Development", "EducationField": "Life Sciences",
    "Gender": "Female", "JobRole": "Laboratory Technician", "MaritalStatus": "Single",
}


@pytest.fixture(scope="module")
def client():
    # Using TestClient as a context manager triggers FastAPI's lifespan
    # (startup/shutdown) events, which is where the model gets loaded.
    with TestClient(app) as c:
        yield c


def test_health(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_model_info(client):
    res = client.get("/model-info")
    assert res.status_code == 200
    body = res.json()
    assert "numeric_features" in body
    assert "categorical_features" in body


def test_predict_low_risk_profile(client):
    res = client.post("/predict", json=SAMPLE_EMPLOYEE)
    assert res.status_code == 200
    body = res.json()
    assert 0.0 <= body["attrition_risk_score"] <= 1.0
    assert body["risk_tier"] in {"Low", "Medium", "High"}
    assert isinstance(body["top_risk_factors"], list)
    assert isinstance(body["top_protective_factors"], list)


def test_predict_high_risk_profile(client):
    # young, low income, frequent travel, overtime, low satisfaction, no promotion, new hire
    high_risk = dict(SAMPLE_EMPLOYEE)
    high_risk.update({
        "Age": 22, "MonthlyIncome": 1800, "OverTime_Flag": 1,
        "BusinessTravel": "Travel_Frequently", "JobSatisfaction": 1,
        "EnvironmentSatisfaction": 1, "WorkLifeBalance": 1, "YearsAtCompany": 0,
        "TotalWorkingYears": 1, "DistanceFromHome": 25, "NumCompaniesWorked": 4,
    })
    res = client.post("/predict", json=high_risk)
    assert res.status_code == 200
    body = res.json()
    baseline_score = client.post("/predict", json=SAMPLE_EMPLOYEE).json()["attrition_risk_score"]
    assert body["attrition_risk_score"] > baseline_score


def test_predict_rejects_invalid_input(client):
    bad_employee = dict(SAMPLE_EMPLOYEE)
    bad_employee["JobSatisfaction"] = 9  # out of the valid 1-4 range
    res = client.post("/predict", json=bad_employee)
    assert res.status_code == 422
