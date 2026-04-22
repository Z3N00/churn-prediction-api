# Churn Prediction API

## Overview
A production-ready REST API that predicts customer churn for a telecom company 
using Machine Learning. Built with FastAPI and Scikit-learn Pipeline.

## How It Works
1. Send customer data as JSON to the /predict endpoint
2. API validates the input data
3. Pipeline preprocesses and predicts automatically
4. Returns churn prediction and probability

## How To Run

### Install dependencies
pip install fastapi uvicorn scikit-learn pandas joblib xgboost

### Start the API
uvicorn main:app --reload

### Open Swagger UI
http://127.0.0.1:8000/docs

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | / | Check if API is running |
| GET | /health | Health check |
| POST | /predict | Predict customer churn |

## Example Request
POST /predict
{
    "gender": 1,
    "SeniorCitizen": 0,
    "Partner": 1,
    "Dependents": 0,
    "tenure": 2,
    "PhoneService": 1,
    "MultipleLines": 0,
    "InternetService": 1,
    "OnlineSecurity": 0,
    "OnlineBackup": 0,
    "DeviceProtection": 0,
    "TechSupport": 0,
    "StreamingTV": 0,
    "StreamingMovies": 0,
    "Contract": 0,
    "PaperlessBilling": 1,
    "PaymentMethod": 2,
    "MonthlyCharges": 70.5,
    "TotalCharges": 141.0
}

## Example Response
{
    "churn_prediction": "Yes",
    "churn_probability": "63.35%"
}

## Model Performance
- Algorithm: Random Forest Classifier
- Accuracy: 79.46%
- Best Parameters: n_estimators=90, max_depth=6, min_samples_split=2

## Tech Stack
- Python
- FastAPI
- Scikit-learn
- XGBoost
- Pandas
- Joblib
- Pydantic

## Key Learnings
- Scikit-learn Pipeline for automated preprocessing
- Model serialization with joblib
- REST API development with FastAPI
- Input validation with Pydantic
- Production ML deployment patterns