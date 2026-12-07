
import pandas as pd
import joblib

# Load the saved model
model = joblib.load("models/fraud_detection_model.pkl")

# Load one sample claim
df = pd.read_csv("data/processed/fraud_cleaned.csv")

X = df.drop(columns=["FraudFound_P", "PolicyNumber"])
X["RepNumber"] = X["RepNumber"].astype(str)

sample = X.iloc[[0]]

# Generate prediction
probability = model.predict_proba(sample)[0][1]

threshold = 0.10
prediction = int(probability >= threshold)

print("Model loaded successfully!")
print("Fraud probability:", round(probability * 100, 2), "%")
print("Prediction:", "Fraud" if prediction == 1 else "Genuine")
