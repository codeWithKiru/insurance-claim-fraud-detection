
import pandas as pd
import joblib
import json

from src.feature_engineering import add_engineered_features


# Load the trained Version 2 model
model = joblib.load("models/fraud_detection_model_v2.pkl")

# Load the selected threshold
with open("models/fraud_detection_threshold.json", "r") as file:
    threshold = json.load(file)["threshold"]

# Load cleaned data
df = pd.read_csv("data/processed/fraud_cleaned.csv")

# Separate input features from target and identifier
X = df.drop(columns=["FraudFound_P", "PolicyNumber"])

# Match training preprocessing
X["RepNumber"] = X["RepNumber"].astype(str)

# Apply the same feature engineering used during training
X = add_engineered_features(X)

# Select one sample
sample = X.iloc[[0]]

# Generate prediction
probability = model.predict_proba(sample)[0][1]
prediction = int(probability >= threshold)

print("Version 2 model loaded successfully!")
print("Fraud probability:", round(probability * 100, 2), "%")
print("Decision threshold:", threshold)
print("Prediction:", "Fraud" if prediction == 1 else "Genuine")
