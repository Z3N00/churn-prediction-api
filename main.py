from fastapi import FastAPI
import joblib
import pandas as pd

from pydantic import BaseModel, validator, Field

app = FastAPI()

# Load pipeline
pipeline = joblib.load('churn_pipeline.pkl')

# Define input schema
class Customer(BaseModel):
    gender: int = Field(ge=0, le=1)
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: int = Field(ge=0, le=1)
    Dependents: int = Field(ge=0, le=1)
    tenure: int = Field(ge=0)
    PhoneService: int = Field(ge=0, le=1)
    MultipleLines: int = Field(ge=0, le=2)
    InternetService: int = Field(ge=0, le=2)
    OnlineSecurity: int = Field(ge=0, le=2)
    OnlineBackup: int = Field(ge=0, le=2)
    DeviceProtection: int = Field(ge=0, le=2)
    TechSupport: int = Field(ge=0, le=2)
    StreamingTV: int = Field(ge=0, le=2)
    StreamingMovies: int = Field(ge=0, le=2)
    Contract: int = Field(ge=0, le=2)
    PaperlessBilling: int = Field(ge=0, le=1)
    PaymentMethod: int = Field(ge=0, le=3)
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)

@app.get("/")
def home():
    return {"message": "Churn Prediction API is running!"}

@app.post("/predict")
def predict(customer: Customer):
    data = pd.DataFrame([customer.dict()])
    prediction = pipeline.predict(data)[0]
    probability = pipeline.predict_proba(data)[0][1]
    
    return {
        "churn_prediction": "Yes" if prediction == 1 else "No",
        "churn_probability": f"{probability * 100:.2f}%"
    }

@app.get("/health")
def health():
    return {"status": "healthy", "model": "churn_prediction_v1"}