
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from src.feature_engineering import add_engineered_features

# Load data and recreate the original split
df = pd.read_csv("data/processed/fraud_cleaned.csv")
df = add_engineered_features(df)

X = df.drop(columns=["FraudFound_P", "PolicyNumber"])
y = df["FraudFound_P"]

X["RepNumber"] = X["RepNumber"].astype(str)

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25,
    random_state=42, stratify=y_temp
)

# Load existing model
model = joblib.load("models/fraud_detection_model_v2.pkl")

# Get validation probabilities
val_prob = model.predict_proba(X_val)[:, 1]

# Convert probabilities to logits
epsilon = 1e-6
val_clipped = np.clip(val_prob, epsilon, 1 - epsilon)

val_logits = np.log(
    val_clipped / (1 - val_clipped)
).reshape(-1, 1)

# Fit sigmoid calibrator
calibrator = LogisticRegression()
calibrator.fit(val_logits, y_val)

val_calibrated = calibrator.predict_proba(val_logits)[:, 1]

# Calculate risk boundaries from validation data
boundaries = {
    "low_boundary": float(np.quantile(val_calibrated, 0.50)),
    "medium_boundary": float(np.quantile(val_calibrated, 0.80)),
    "high_boundary": float(np.quantile(val_calibrated, 0.95))
}

# Save artifacts
joblib.dump(
    calibrator,
    "models/fraud_probability_calibrator.pkl"
)

with open("models/risk_boundaries.json", "w") as file:
    json.dump(boundaries, file, indent=4)

print("Calibration and risk artifacts saved!")
print(boundaries)
