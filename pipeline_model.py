import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Load and preprocess data
df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')

# Basic cleaning
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df = df.dropna(subset=['TotalCharges'])
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
df = df.drop(columns=['customerID'])

# Encode categorical columns
le = LabelEncoder()
categorical_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines', 
                    'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
                    'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract', 
                    'PaperlessBilling', 'PaymentMethod']

for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

X = df.drop(columns=['Churn']).copy()
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build Pipeline
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', RandomForestClassifier(n_estimators=90, max_depth=6, random_state=42))
])

# Train pipeline
pipeline.fit(X_train, y_train)

# Evaluate
print(f"Accuracy: {pipeline.score(X_test, y_test) * 100:.2f}%")
print(classification_report(y_test, pipeline.predict(X_test)))

# Save pipeline
joblib.dump(pipeline, 'churn_pipeline.pkl')
print("Pipeline saved successfully!")