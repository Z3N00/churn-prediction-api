import joblib
import pandas as pd

# Load the saved pipeline
pipeline = joblib.load('churn_pipeline.pkl')

# Simulate a new customer
new_customer = pd.DataFrame([{
    'gender': 1,
    'SeniorCitizen': 0,
    'Partner': 1,
    'Dependents': 0,
    'tenure': 2,
    'PhoneService': 1,
    'MultipleLines': 0,
    'InternetService': 1,
    'OnlineSecurity': 0,
    'OnlineBackup': 0,
    'DeviceProtection': 0,
    'TechSupport': 0,
    'StreamingTV': 0,
    'StreamingMovies': 0,
    'Contract': 0,
    'PaperlessBilling': 1,
    'PaymentMethod': 2,
    'MonthlyCharges': 70.5,
    'TotalCharges': 141.0
}])

# Predict
prediction = pipeline.predict(new_customer)
probability = pipeline.predict_proba(new_customer)[0][1]

print(f"Churn Prediction: {'Yes' if prediction[0] == 1 else 'No'}")
print(f"Churn Probability: {probability * 100:.2f}%")