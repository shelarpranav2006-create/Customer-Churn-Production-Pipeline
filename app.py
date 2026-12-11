"""REST API for churn prediction.

Run:   uvicorn app:app --reload
Docs:  http://127.0.0.1:8000/docs
"""

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Customer Churn Prediction API")
model = joblib.load("churn_model.joblib")  # created by train.py


class Customer(BaseModel):
    gender: str = "Female"
    SeniorCitizen: str = "No"
    Partner: str = "Yes"
    Dependents: str = "No"
    tenure: int = Field(1, ge=0)
    PhoneService: str = "No"
    MultipleLines: str = "No phone service"
    InternetService: str = "DSL"
    OnlineSecurity: str = "No"
    OnlineBackup: str = "Yes"
    DeviceProtection: str = "No"
    TechSupport: str = "No"
    StreamingTV: str = "No"
    StreamingMovies: str = "No"
    Contract: str = "Month-to-month"
    PaperlessBilling: str = "Yes"
    PaymentMethod: str = "Electronic check"
    MonthlyCharges: float = Field(29.85, gt=0)
    TotalCharges: float = Field(29.85, ge=0)


@app.get("/")
def home():
    return {"message": "Churn API is running. Go to /docs to try it."}


@app.post("/predict")
def predict(customer: Customer):
    data = pd.DataFrame([customer.model_dump()])
    probability = float(model.predict_proba(data)[0, 1])
    return {
        "churn_probability": round(probability, 3),
        "churn_prediction": probability >= 0.5,
    }
