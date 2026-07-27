# HR Attrition Risk Scoring API
FROM python:3.11-slim

WORKDIR /app

# Uses the single project-wide requirements.txt (shared with scripts/), so this image
# also carries matplotlib/seaborn/xgboost's build deps even though the API only needs
# fastapi/uvicorn/joblib/pandas/scikit-learn/xgboost/shap to serve predictions. Trade-off
# taken deliberately to keep the project at one requirements file — for a leaner
# production image, split this back into an api/requirements.txt with just the serving deps.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api/ .

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
